"""SQLite persistence: saved IPOs, locked decision snapshots, realised outcomes, calibration.

A *snapshot* freezes the inputs, scores and GMP at decision time. Outcomes are joined to
snapshots only, so you cannot accidentally back-fit the scorer to what happened later.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import pandas as pd

from .config import DATA_DIR

DB_PATH = DATA_DIR / "ipo_scorer.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS ipos (name TEXT PRIMARY KEY, data TEXT NOT NULL, updated TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS snapshots (
  name TEXT PRIMARY KEY, taken TEXT NOT NULL, data TEXT NOT NULL,
  listing_score REAL, long_score REAL, listing_verdict TEXT, long_verdict TEXT, coverage REAL, gmp_pct REAL);
CREATE TABLE IF NOT EXISTS sub_history (
  ts TEXT NOT NULL, ipo_id TEXT NOT NULL, name TEXT, qib REAL, nii REAL, retail REAL, total REAL);
CREATE TABLE IF NOT EXISTS my_ipos (
  name TEXT PRIMARY KEY, applied_on TEXT, board TEXT,
  app_headline TEXT, app_listing_verdict TEXT, app_listing_score REAL, app_long_verdict TEXT, app_long_score REAL, app_confidence TEXT,
  gmp_pct REAL, predicted_gain_pct REAL,
  issue_price REAL, lot_size INTEGER, lots_applied INTEGER, shares_allotted INTEGER,
  listing_price REAL, sell_price REAL, charges REAL, notes TEXT, updated TEXT, shares_sold INTEGER);
CREATE TABLE IF NOT EXISTS outcomes (
  name TEXT PRIMARY KEY, listing_gain_pct REAL, ret_30d REAL, ret_180d REAL, applied INTEGER, notes TEXT, recorded TEXT);
"""


# columns added after the first release: an older database is upgraded in place (no data is touched)
UPGRADES = {"my_ipos": [("shares_sold", "INTEGER")]}


def _conn(path: Path | None = None) -> sqlite3.Connection:
    p = Path(path or DB_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p)
    c.executescript(SCHEMA)
    for table, cols in UPGRADES.items():
        have = {r[1] for r in c.execute(f"PRAGMA table_info({table})")}
        for col, typ in cols:
            if col not in have:
                c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
        c.commit()
    return c


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def save_ipo(name: str, data: dict, path=None) -> None:
    name = name.strip()
    if not name:
        raise ValueError("IPO needs a name before it can be saved.")
    with _conn(path) as c:
        c.execute("INSERT INTO ipos(name,data,updated) VALUES(?,?,?) ON CONFLICT(name) DO UPDATE SET data=excluded.data, updated=excluded.updated",
                  (name, json.dumps(data), _now()))


def load_ipo(name: str, path=None) -> dict | None:
    with _conn(path) as c:
        r = c.execute("SELECT data FROM ipos WHERE name=?", (name,)).fetchone()
    return json.loads(r[0]) if r else None


def list_ipos(path=None) -> list[str]:
    with _conn(path) as c:
        return [r[0] for r in c.execute("SELECT name FROM ipos ORDER BY updated DESC")]


def delete_ipo(name: str, path=None) -> None:
    with _conn(path) as c:
        c.execute("DELETE FROM ipos WHERE name=?", (name,))


def lock_snapshot(name: str, data: dict, result, path=None) -> None:
    """Freeze the decision. `result` is a scoring.ScoreResult."""
    name = name.strip()
    if not name:
        raise ValueError("IPO needs a name.")
    lst, lt = result.horizons["listing"], result.horizons["long_term"]
    with _conn(path) as c:
        c.execute(
            "INSERT INTO snapshots VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET taken=excluded.taken, data=excluded.data, "
            "listing_score=excluded.listing_score, long_score=excluded.long_score, listing_verdict=excluded.listing_verdict, "
            "long_verdict=excluded.long_verdict, coverage=excluded.coverage, gmp_pct=excluded.gmp_pct",
            (name, _now(), json.dumps(data), lst.score, lt.score, lst.verdict, lt.verdict, lst.coverage, data.get("gmp_pct")))


def get_snapshot(name: str, path=None) -> dict | None:
    with _conn(path) as c:
        c.row_factory = sqlite3.Row
        r = c.execute("SELECT * FROM snapshots WHERE name=?", (name,)).fetchone()
    return dict(r) if r else None


def snapshot_names(path=None) -> list[str]:
    with _conn(path) as c:
        return [r[0] for r in c.execute("SELECT name FROM snapshots ORDER BY taken DESC")]


def save_outcome(name: str, listing_gain_pct=None, ret_30d=None, ret_180d=None, applied=None, notes="", path=None) -> None:
    with _conn(path) as c:
        c.execute(
            "INSERT INTO outcomes VALUES(?,?,?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET listing_gain_pct=excluded.listing_gain_pct, "
            "ret_30d=excluded.ret_30d, ret_180d=excluded.ret_180d, applied=excluded.applied, notes=excluded.notes, recorded=excluded.recorded",
            (name.strip(), listing_gain_pct, ret_30d, ret_180d, None if applied is None else int(bool(applied)), notes, _now()))


def calibration_frame(path=None) -> pd.DataFrame:
    """One row per IPO that has BOTH a locked snapshot and a recorded outcome."""
    with _conn(path) as c:
        return pd.read_sql_query(
            "SELECT s.name, s.taken, s.listing_score, s.long_score, s.listing_verdict, s.long_verdict, s.coverage, s.gmp_pct, "
            "o.listing_gain_pct, o.ret_30d, o.ret_180d, o.applied FROM snapshots s JOIN outcomes o ON o.name = s.name ORDER BY s.taken", c)


def _rank_corr(a: pd.Series, b: pd.Series):
    m = a.notna() & b.notna()
    if m.sum() < 3 or a[m].nunique() < 2 or b[m].nunique() < 2:
        return None
    return float(a[m].rank().corr(b[m].rank()))


def calibration_report(df: pd.DataFrame) -> dict:
    """Does the scorer predict outcomes better than GMP? Small samples are flagged, not hidden."""
    n = len(df)
    rep: dict = {"n": n, "warning": None}
    if n < 8:
        rep["warning"] = f"Only {n} closed IPO(s). Treat everything below as anecdotal until you have 20+."
    rep["score_vs_listing_gain_rank_corr"] = _rank_corr(df["listing_score"], df["listing_gain_pct"]) if n else None
    rep["gmp_vs_listing_gain_rank_corr"] = _rank_corr(df["gmp_pct"], df["listing_gain_pct"]) if n else None
    rep["longscore_vs_180d_rank_corr"] = _rank_corr(df["long_score"], df["ret_180d"]) if n else None
    if n:
        g = df.dropna(subset=["listing_gain_pct"])
        pos = g[g["listing_verdict"].isin(["APPLY", "LEAN APPLY"])]
        neg = g[g["listing_verdict"].isin(["AVOID", "NEUTRAL"])]
        rep["apply_n"], rep["avoid_n"] = len(pos), len(neg)
        rep["apply_hit_rate"] = float((pos["listing_gain_pct"] > 0).mean()) if len(pos) else None
        rep["apply_avg_gain"] = float(pos["listing_gain_pct"].mean()) if len(pos) else None
        rep["avoid_avg_gain"] = float(neg["listing_gain_pct"].mean()) if len(neg) else None
        gm = g.dropna(subset=["gmp_pct"])
        if len(gm):
            rep["gmp_sign_accuracy"] = float(((gm["gmp_pct"] > 0) == (gm["listing_gain_pct"] > 0)).mean())
            rep["gmp_mean_abs_error_pct"] = float((gm["gmp_pct"] - gm["listing_gain_pct"]).abs().mean())
    return rep


def log_subscriptions(rows: list[dict], path=None) -> int:
    """Append a point-in-time subscription reading for each open/closed IPO (builds an intraday history)."""
    pts = [(_now(), r["id"], r["name"], r.get("qib_x"), r.get("nii_x"), r.get("retail_x"), r.get("total_x"))
           for r in rows if any(r.get(k) is not None for k in ("qib_x", "nii_x", "retail_x", "total_x"))]
    with _conn(path) as c:
        c.executemany("INSERT INTO sub_history VALUES(?,?,?,?,?,?,?)", pts)
    return len(pts)


def sub_history(ipo_id: str, path=None) -> pd.DataFrame:
    with _conn(path) as c:
        return pd.read_sql_query("SELECT ts, qib, nii, retail, total FROM sub_history WHERE ipo_id=? ORDER BY ts", c, params=(ipo_id,))


MY_COLS = ("name", "applied_on", "board", "app_headline", "app_listing_verdict", "app_listing_score", "app_long_verdict", "app_long_score",
           "app_confidence", "gmp_pct", "predicted_gain_pct", "issue_price", "lot_size", "lots_applied", "shares_allotted",
           "listing_price", "sell_price", "charges", "notes", "shares_sold")


def save_my_ipo(row: dict, path=None) -> None:
    """Insert or update one ledger entry (an IPO you applied to). Unknown columns are ignored; missing ones become NULL."""
    name = (row.get("name") or "").strip()
    if not name:
        raise ValueError("IPO needs a name.")
    vals = {c: row.get(c) for c in MY_COLS}
    vals["name"], vals["updated"] = name, _now()
    cols = list(vals)
    with _conn(path) as c:
        c.execute(f"INSERT INTO my_ipos({','.join(cols)}) VALUES({','.join(':' + k for k in cols)}) "
                  f"ON CONFLICT(name) DO UPDATE SET {','.join(f'{k}=excluded.{k}' for k in cols if k != 'name')}", vals)


def list_my_ipos(path=None) -> list[dict]:
    with _conn(path) as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute("SELECT * FROM my_ipos ORDER BY COALESCE(applied_on, updated) DESC, name")]


def get_my_ipo(name: str, path=None) -> dict | None:
    with _conn(path) as c:
        c.row_factory = sqlite3.Row
        r = c.execute("SELECT * FROM my_ipos WHERE name=?", (name,)).fetchone()
    return dict(r) if r else None


def delete_my_ipo(name: str, path=None) -> None:
    with _conn(path) as c:
        c.execute("DELETE FROM my_ipos WHERE name=?", (name,))


def get_outcome(name: str, path=None) -> dict | None:
    with _conn(path) as c:
        c.row_factory = sqlite3.Row
        r = c.execute("SELECT * FROM outcomes WHERE name=?", (name,)).fetchone()
    return dict(r) if r else None


def rename_my_ipo(old: str, new: str, path=None) -> None:
    """Rename an IPO in the ledger and in the saved inputs, decision snapshot and outcome that share its name, so nothing is orphaned."""
    old, new = old.strip(), new.strip()
    if not new:
        raise ValueError("IPO needs a name.")
    with _conn(path) as c:
        if old.casefold() != new.casefold() and any(c.execute(f"SELECT 1 FROM {t} WHERE name=?", (new,)).fetchone() for t in ("my_ipos", "ipos", "snapshots", "outcomes")):
            raise ValueError(f"“{new}” already exists.")
        for t in ("my_ipos", "ipos", "snapshots", "outcomes"):
            c.execute(f"UPDATE {t} SET name=? WHERE name=?", (new, old))
