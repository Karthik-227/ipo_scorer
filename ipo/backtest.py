"""Backtest the scorer on past IPOs from a CSV that YOU supply.

Where the data comes from is up to you (an NSE/BSE download, an export you are entitled to, your own records). This module
only reads the file; it never fetches anything.

What it does
  1. Maps your column names to the scorer's fields (flexible aliases, overridable).
  2. Scores each IPO at the decision point "bidding closed, before listing", using ONLY pre-listing columns.
  3. Compares the score with the real listing gain and with simple baselines (QIB subscription alone, GMP, "always apply").
  4. Validates out of sample: the newest IPOs are held out; nothing is tuned on them.
  5. Optionally suggests weight changes learned on the older IPOs only, and says whether they held up on the newer ones.

No hindsight leakage: listing price, listing-day close and listing gain are used ONLY as the answer key. They are never
passed to the scorer (see INPUT_COLUMNS and the test that enforces it).
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG
from .schema import clean
from .scoring import score_ipo

# ----------------------------------------------------------------------------------------------- column mapping
# canonical column -> accepted header spellings (compared after lower-casing and dropping everything but letters/digits)
ALIASES: dict[str, list[str]] = {
    "name": ["name", "company", "companyname", "ipo", "iponame", "issuer", "issuername"],
    "listing_date": ["listingdate", "listedon", "listeddate", "dateoflisting", "listdate"],
    "board": ["board", "segment", "platform", "issuetype", "listingat"],
    # --- answer key (never fed to the scorer)
    "issue_price": ["issueprice", "issuepricers", "finalissueprice", "offerprice", "cutoffprice", "ipoprice"],
    "listing_price": ["listingprice", "listingopen", "openprice", "openingprice", "listingdayopen", "listopen", "open", "listingopenprice"],
    "close_price": ["listingdayclose", "closeprice", "listingclose", "lasttrade", "listingdaylasttrade", "closingprice", "listingdayclosingprice"],
    "listing_gain_pct": ["listinggain", "listinggainpct", "listingdaygain", "gainonlisting", "listinggainpercent", "listingpop", "listinggainloss"],
    # --- known before listing (fed to the scorer)
    "qib_x": ["qib", "qibx", "qibsubscription", "qualifiedinstitutional", "qibtimes", "qibsubscribed", "qibsubscriptiontimes"],
    "nii_x": ["nii", "niix", "hni", "hnix", "niisubscription", "noninstitutional", "noninstitutionalinvestors", "hnisubscription"],
    "retail_x": ["retail", "retailx", "rii", "retailsubscription", "retailindividual", "individualinvestors", "riisubscription"],
    "total_x": ["total", "totalx", "overall", "totalsubscription", "overallsubscription", "totalsubscribed"],
    "anchor_marquee_share": ["anchormarqueeshare", "marqueeanchorshare", "anchormarquee", "marqueeshare"],
    "issue_size_cr": ["issuesize", "issuesizecr", "issueamount", "totalissueamount", "issuesizercr", "issuesizecrore"],
    "fresh_issue_cr": ["freshissue", "freshcapital", "freshissuecr", "freshissuesize"],
    "ofs_cr": ["ofs", "offerforsale", "ofscr", "ofssize"],
    "ipo_pe": ["ipope", "pe", "peratio", "issuepe", "pepostissue", "priceearnings"],
    "peer_median_pe": ["peermedianpe", "peerpe", "industrype", "peerspe", "peermedian"],
    "roce": ["roce", "returnoncapitalemployed"],
    "ebitda_margin": ["ebitdamargin", "ebitdam"],
    "debt_equity": ["debtequity", "de", "debttoequity", "debtequityratio"],
    "pat_cagr_3y": ["patcagr", "patcagr3y", "profitcagr", "patgrowth"],
    "rev_cagr_3y": ["revcagr", "revenuecagr", "revcagr3y", "revenuegrowth"],
    "gmp_pct": ["gmp", "gmppct", "gmppercent", "greymarketpremium"],
    "nifty_30d_return": ["nifty30d", "nifty30dreturn", "niftyreturn30d", "nifty30day"],
    "india_vix": ["vix", "indiavix"],
    "post_issue_promoter_holding": ["promoterholdingpostissue", "postissuepromoterholding", "promoterholdingafteripo"],
    "promoter_sell_pct": ["promotersellpct", "promotersellingpct"],
}
ANSWER_KEY = ("issue_price", "listing_price", "close_price", "listing_gain_pct")
# canonical columns that become scorer inputs (total_x is a baseline only: the scorer has no field for it)
INPUT_COLUMNS = ["qib_x", "nii_x", "retail_x", "anchor_marquee_share", "issue_size_cr", "fresh_issue_cr", "ofs_cr", "ipo_pe",
                 "peer_median_pe", "roce", "ebitda_margin", "debt_equity", "pat_cagr_3y", "rev_cagr_3y", "gmp_pct",
                 "nifty_30d_return", "india_vix", "post_issue_promoter_holding", "promoter_sell_pct"]
assert not set(INPUT_COLUMNS) & set(ANSWER_KEY), "answer-key columns must never be scorer inputs"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def detect_mapping(columns) -> dict[str, str]:
    """{canonical: your column}. The first alias that matches wins; an exact canonical name is preferred."""
    by_norm: dict[str, str] = {}
    for c in columns:
        by_norm.setdefault(_norm(c), c)
    out = {}
    for canon, aliases in ALIASES.items():
        for a in [_norm(canon)] + aliases:
            if a in by_norm and by_norm[a] not in out.values():
                out[canon] = by_norm[a]
                break
    return out


# ----------------------------------------------------------------------------------------------- parsing
_NUM = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def to_num(x) -> float:
    """'₹1,234.5' -> 1234.5 ; '54%' -> 54 ; '3.2x' -> 3.2 ; '512 to 539' -> 539 (upper end) ; '', 'NA', '-' -> nan."""
    if x is None:
        return float("nan")
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).replace("₹", " ").replace("−", "-").strip()
    if not s or s.lower() in ("na", "n/a", "nan", "-", "--", "nil", "none", "[.]", "not announced yet"):
        return float("nan")
    neg = s.startswith("(") and s.endswith(")")
    nums = _NUM.findall(s.replace("(", " ").replace(")", " "))
    if not nums:
        return float("nan")
    v = float(nums[-1].replace(",", ""))  # for a range ("a to b") take the upper end
    return -abs(v) if neg else v


def to_date(x):
    s = re.sub(r"(?<=\d{4})\s*[A-Za-z]+$", "", str(x).strip())  # 'Wed, Dec 24, 2026 T' / '18-Dec-2026T'
    return pd.to_datetime(s, errors="coerce", dayfirst=True)


@dataclass
class LoadReport:
    mapping: dict = field(default_factory=dict)
    rows_in: int = 0
    rows_kept: int = 0
    dropped_no_target: int = 0
    dropped_sme: int = 0
    dropped_duplicate: int = 0
    notes: list = field(default_factory=list)


def load(raw: pd.DataFrame, mapping: dict | None = None, include_sme: bool = False) -> tuple[pd.DataFrame, LoadReport]:
    """Raw CSV frame -> tidy frame with canonical columns, a listing_gain_pct target and a board column."""
    rep = LoadReport(rows_in=len(raw))
    m = {**detect_mapping(raw.columns), **{k: v for k, v in (mapping or {}).items() if v}}
    m = {k: v for k, v in m.items() if v in raw.columns}
    rep.mapping = m
    df = pd.DataFrame(index=raw.index)
    for canon in ALIASES:
        if canon in m:
            col = raw[m[canon]]
            if canon == "name" or canon == "board":
                df[canon] = col.astype(str)
            elif canon == "listing_date":
                df[canon] = col.map(to_date)
            else:
                df[canon] = col.map(to_num)
    if "name" not in df:
        df["name"] = [f"IPO {i + 1}" for i in range(len(df))]
        rep.notes.append("No name column found; rows are numbered.")
    # board: from a board column or from 'Listing At' style text; default mainboard when the file has no such column
    if "board" in df:
        df["board"] = df["board"].map(lambda s: "SME" if "sme" in s.lower() else "Mainboard")
    else:
        df["board"] = "Mainboard"
        rep.notes.append("No board / 'Listing At' column: every row is treated as mainboard.")
    # target: a given gain, else computed from prices (open-based, as 'listing gain' is usually quoted)
    given = df["listing_gain_pct"] if "listing_gain_pct" in df else pd.Series(np.nan, index=df.index)
    if "listing_price" in df and "issue_price" in df:
        comp = (df["listing_price"] / df["issue_price"] - 1) * 100
        both = given.notna() & comp.notna()
        if both.sum() >= 5 and ((given[both] - comp[both]).abs() > 5).mean() > 0.2:
            rep.notes.append("Your listing-gain column disagrees with the gain computed from issue and listing prices for over 20% of rows "
                             "(is it a fraction rather than a percent, or measured at the close?). The given column was used.")
        given = given.fillna(comp)
    elif "listing_gain_pct" not in df:
        raise ValueError("Need a listing gain column, or both issue price and listing price, to know what actually happened.")
    df["listing_gain_pct"] = given
    if "close_price" in df and "issue_price" in df:
        df["close_gain_pct"] = (df["close_price"] / df["issue_price"] - 1) * 100
    before = len(df)
    df = df[df["listing_gain_pct"].notna()]
    rep.dropped_no_target = before - len(df)
    if not include_sme:
        n = len(df)
        df = df[df["board"] == "Mainboard"]
        rep.dropped_sme = n - len(df)
    n = len(df)
    df = df.drop_duplicates(subset=["name"] + (["listing_date"] if "listing_date" in df else []))
    rep.dropped_duplicate = n - len(df)
    if "listing_date" in df and df["listing_date"].notna().any():
        df = df.sort_values("listing_date", kind="stable")
    else:
        rep.notes.append("No usable listing dates: the 'newest IPOs held out' test uses the file's row order, so put oldest first.")
    df = df.reset_index(drop=True)
    rep.rows_kept = len(df)
    return df, rep


# ----------------------------------------------------------------------------------------------- scoring at the decision point
def row_fields(r: pd.Series) -> dict:
    """The scorer's inputs for one IPO: pre-listing columns only. Bidding is over, so subscription is final."""
    d = {c: float(r[c]) for c in INPUT_COLUMNS if c in r.index and pd.notna(r[c])}
    if any(k in d for k in ("qib_x", "nii_x", "retail_x")):
        d["subs_final"] = True
    return d


CATS = list(DEFAULT_CONFIG["category_weights"]["listing"])


def score_frame(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Adds: score_raw / score_adj (listing view), verdict, confidence, coverage, long_raw, and one `cat_<name>` column per category."""
    cfg = cfg or DEFAULT_CONFIG
    out = df.copy()
    rows, dropped = [], 0
    for _, r in df.iterrows():
        d, errs = clean(row_fields(r))
        dropped += len(errs)
        res = score_ipo(d, cfg)
        L, T = res.horizons["listing"], res.horizons["long_term"]
        row = {"score_raw": L.raw_score, "score_adj": L.score, "verdict": L.verdict, "confidence": L.confidence, "coverage": L.coverage,
               "long_raw": T.raw_score, "n_flags": len([f for f in res.flags if f["level"] in ("hard", "soft")])}
        row.update({f"cat_{c}": res.categories[c].score for c in CATS})
        rows.append(row)
    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out.attrs["invalid_values_ignored"] = dropped
    return out


def listing_raw_from_categories(cat_df: pd.DataFrame, weights: dict) -> pd.Series:
    """The listing-view raw score recomputed from stored category scores for any weights (same rule as scoring.py).
    Lets tuning try many weightings without re-scoring every IPO."""
    w = pd.Series({c: float(weights.get(c, 0)) for c in CATS})
    vals = cat_df[[f"cat_{c}" for c in CATS]].astype(float)
    vals.columns = CATS
    avail = vals.notna() & (w > 0)
    num = (vals.fillna(0) * w).where(avail, 0).sum(axis=1)
    den = (avail * w).sum(axis=1)
    return (num / den).where(den > 0)


# ----------------------------------------------------------------------------------------------- statistics
def spearman(x: pd.Series, y: pd.Series):
    m = x.notna() & y.notna()
    if m.sum() < 3 or x[m].nunique() < 2 or y[m].nunique() < 2:
        return None
    return float(x[m].rank().corr(y[m].rank()))


def _boot(x: pd.Series, y: pd.Series, z: pd.Series | None, n: int, seed: int):
    m = x.notna() & y.notna() & (z.notna() if z is not None else True)
    xa, ya = x[m].to_numpy(), y[m].to_numpy()
    za = z[m].to_numpy() if z is not None else None
    if len(xa) < 8:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(xa), len(xa))
        a = pd.Series(xa[i]).rank().corr(pd.Series(ya[i]).rank())
        if za is not None:
            a = a - pd.Series(za[i]).rank().corr(pd.Series(ya[i]).rank())
        if a == a:
            vals.append(a)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) > n * 0.5 else None


def corr_ci(x: pd.Series, y: pd.Series, n: int = 1000, seed: int = 0):
    """95% bootstrap interval for the rank correlation."""
    return _boot(x, y, None, n, seed)


def corr_diff_ci(x: pd.Series, z: pd.Series, y: pd.Series, n: int = 1000, seed: int = 0):
    """95% bootstrap interval for corr(x, y) - corr(z, y): does x beat the baseline z, or is it noise?"""
    return _boot(x, y, z, n, seed)


def summarise(g: pd.Series) -> dict:
    g = g.dropna()
    if not len(g):
        return {"n": 0, "mean_gain": None, "median_gain": None, "pct_positive": None, "pct_over_10": None}
    return {"n": int(len(g)), "mean_gain": float(g.mean()), "median_gain": float(g.median()),
            "pct_positive": float((g > 0).mean() * 100), "pct_over_10": float((g > 10).mean() * 100)}


def bucket_table(df: pd.DataFrame, score_col: str = "score_raw", q: int = 3) -> pd.DataFrame:
    """Listing gain by score bucket (equal-size groups, lowest score first)."""
    d = df[df[score_col].notna()]
    if len(d) < q * 2 or d[score_col].nunique() < q:
        return pd.DataFrame()
    labels = ["Lowest", "Middle", "Highest"] if q == 3 else [f"Q{i + 1}" for i in range(q)]
    b = pd.qcut(d[score_col].rank(method="first"), q, labels=labels)
    rows = []
    for lab in labels:
        g = d.loc[b == lab]
        rows.append({"bucket": lab, "score_range": f"{g[score_col].min():.0f}-{g[score_col].max():.0f}", **summarise(g["listing_gain_pct"])})
    return pd.DataFrame(rows)


def verdict_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in ("APPLY", "LEAN APPLY", "NEUTRAL", "AVOID", "INSUFFICIENT DATA"):
        g = df.loc[df["verdict"] == v, "listing_gain_pct"]
        if len(g):
            rows.append({"verdict": v, **summarise(g)})
    return pd.DataFrame(rows)


def baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Rank correlation of simple single signals with the listing gain, to compare the scorer against."""
    rows = []
    for col, label in (("score_raw", "This scorer (listing view, raw)"), ("qib_x", "QIB subscription alone"), ("total_x", "Total subscription alone"),
                       ("nii_x", "NII subscription alone"), ("retail_x", "Retail subscription alone"), ("gmp_pct", "GMP alone"),
                       ("anchor_marquee_share", "Marquee anchor share alone")):
        if col in df and df[col].notna().sum() >= 5:
            rows.append({"signal": label, "n": int(df[col].notna().sum()), "rank_corr": spearman(df[col], df["listing_gain_pct"])})
    return pd.DataFrame(rows)


def time_split(df: pd.DataFrame, train_frac: float = 0.6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Oldest `train_frac` for learning, newest for the untouched test (df must already be in date order)."""
    k = int(len(df) * train_frac)
    return df.iloc[:k].copy(), df.iloc[k:].copy()


# ----------------------------------------------------------------------------------------------- tuning (suggestion only)
def tune_listing_weights(train: pd.DataFrame, cfg: dict | None = None, mult=(0.5, 1.0, 1.5, 2.0), rounds: int = 2, shrink: float = 0.5) -> dict:
    """Coordinate search over category weights of the LISTING view, maximising rank correlation with listing gain on TRAIN only.
    The result is blended `shrink` of the way back toward the defaults, to limit overfitting. Never applied automatically."""
    cfg = cfg or DEFAULT_CONFIG
    base = dict(cfg["category_weights"]["listing"])
    movable = [c for c in CATS if train[f"cat_{c}"].notna().sum() >= 10 and base.get(c, 0) > 0]  # only categories the data can speak to
    w = dict(base)
    y = train["listing_gain_pct"]
    best = spearman(listing_raw_from_categories(train, w), y) or 0.0
    start = best
    for _ in range(rounds):
        for c in movable:
            for mlt in mult:
                trial = dict(w)
                trial[c] = base[c] * mlt
                s = spearman(listing_raw_from_categories(train, trial), y)
                if s is not None and s > best + 1e-9:
                    best, w = s, trial
    blended = {c: (1 - shrink) * base[c] + shrink * w.get(c, base[c]) for c in base}
    return {"suggested": {c: round(v, 2) for c, v in blended.items()}, "defaults": base, "movable": movable,
            "train_corr_before": start, "train_corr_after_search": best,
            "train_corr_blended": spearman(listing_raw_from_categories(train, blended), y)}


# ----------------------------------------------------------------------------------------------- the whole evaluation
def evaluate(df_scored: pd.DataFrame, train_frac: float = 0.6, tune: bool = False, cfg: dict | None = None, boot: int = 1000) -> dict:
    """Everything the report shows. `df_scored` comes from score_frame()."""
    df = df_scored
    y = df["listing_gain_pct"]
    res: dict = {"n": int(len(df)), "base_rate": summarise(y)}
    res["rank_corr"] = spearman(df["score_raw"], y)
    res["rank_corr_ci"] = corr_ci(df["score_raw"], y, boot)
    res["avg_coverage"] = float(df["coverage"].mean()) if len(df) else None
    res["buckets"] = bucket_table(df)
    res["verdicts"] = verdict_table(df)
    res["baselines"] = baselines(df)
    if "qib_x" in df and df["qib_x"].notna().sum() >= 8:
        res["vs_qib_ci"] = corr_diff_ci(df["score_raw"], df["qib_x"], y, boot)
    train, test = time_split(df, train_frac)
    res["split"] = {"train_n": len(train), "test_n": len(test)}
    res["test"] = {"n": len(test), "rank_corr": spearman(test["score_raw"], test["listing_gain_pct"]),
                   "rank_corr_ci": corr_ci(test["score_raw"], test["listing_gain_pct"], boot), "buckets": bucket_table(test),
                   "base_rate": summarise(test["listing_gain_pct"])}
    if "qib_x" in test:
        res["test"]["qib_corr"] = spearman(test["qib_x"], test["listing_gain_pct"])
    if tune and len(train) >= 20:
        t = tune_listing_weights(train, cfg)
        base_w, new_w = t["defaults"], t["suggested"]
        yt = test["listing_gain_pct"]
        a, b = listing_raw_from_categories(test, base_w), listing_raw_from_categories(test, new_w)
        t["test_corr_default"], t["test_corr_suggested"] = spearman(a, yt), spearman(b, yt)
        t["test_diff_ci"] = corr_diff_ci(b, a, yt, boot) if len(test) >= 8 else None
        ci = t["test_diff_ci"]
        t["justified"] = bool(ci and ci[0] > 0 and (t["test_corr_suggested"] or 0) > (t["test_corr_default"] or 0))
        res["tuning"] = t
    res["verdict_text"] = interpret(res)
    return res


def interpret(res: dict) -> list[str]:
    """Plain-words conclusions, with the caveats attached. Deliberately conservative."""
    out = []
    n, rc, ci = res["n"], res["rank_corr"], res["rank_corr_ci"]
    if n < 30:
        out.append(f"Only {n} IPOs: far too few to conclude anything. Treat every number below as an anecdote.")
    elif n < 100:
        out.append(f"{n} IPOs is a small sample; the intervals below are wide for a reason.")
    if rc is None:
        out.append("Could not compute a correlation (too little variation in the scores or gains).")
    else:
        if ci is None:
            out.append(f"Score vs listing gain: rank correlation {rc:+.2f} (sample too small for an interval).")
        elif ci[0] > 0:
            out.append(f"Score vs listing gain: rank correlation {rc:+.2f} (95% interval {ci[0]:+.2f} to {ci[1]:+.2f}). The interval excludes zero: "
                       "the score ranks listing gains better than chance on this data. That is not proof it would have made money.")
        elif ci[1] < 0:
            out.append(f"Score vs listing gain: rank correlation {rc:+.2f} (95% interval {ci[0]:+.2f} to {ci[1]:+.2f}). The relationship is NEGATIVE here: "
                       "on this data the scorer pointed the wrong way.")
        else:
            out.append(f"Score vs listing gain: rank correlation {rc:+.2f} (95% interval {ci[0]:+.2f} to {ci[1]:+.2f}). The interval includes zero: "
                       "no reliable evidence that the score predicts listing gains on this data.")
    d = res.get("vs_qib_ci")
    if d:
        out.append("Versus simply ranking by QIB subscription: " + ("the scorer is reliably better." if d[0] > 0 else "the scorer is reliably worse." if d[1] < 0
                   else "no reliable difference (the interval includes zero). If QIB alone does as well, the extra complexity is not earning its keep on this data."))
    t = res.get("test", {})
    if t.get("rank_corr") is not None:
        out.append(f"On the newest {t['n']} IPOs (held out, nothing tuned on them): rank correlation {t['rank_corr']:+.2f}.")
    tu = res.get("tuning")
    if tu:
        out.append("Suggested weights " + ("held up on the held-out IPOs and are reasonable to try."
                   if tu["justified"] else "did NOT clearly beat the defaults on the held-out IPOs: do not adopt them."))
    out.append("Caveats: listing-day gain is not the same as profit (allotment is uncertain and fees apply); GMP and buzz are usually missing from "
               "historical files, so the scorer runs on less than it has live; and a backtest only tells you about the past.")
    return out


def to_markdown(res: dict, rep: LoadReport | None = None) -> str:
    def tbl(df: pd.DataFrame) -> str:
        if df is None or df.empty:
            return "_not enough data_\n"
        d = df.copy()
        for c in d.columns:
            if d[c].dtype.kind == "f":
                d[c] = d[c].map(lambda v: "" if v != v else f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}")
        head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
        return head + "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in d.to_numpy())
    L = ["# Backtest report\n", f"IPOs scored: **{res['n']}** · average data coverage {res['avg_coverage']:.0%}\n" if res["avg_coverage"] is not None else ""]
    if rep:
        L.append(f"Rows in file {rep.rows_in}; kept {rep.rows_kept} (no target: {rep.dropped_no_target}, SME removed: {rep.dropped_sme}, duplicates: {rep.dropped_duplicate}).\n")
    L += ["## Conclusions\n"] + [f"- {t}\n" for t in res["verdict_text"]]
    b = res["base_rate"]
    L.append(f"\n## Base rate (every IPO)\n\nMean listing gain {b['mean_gain']:+.1f}% · median {b['median_gain']:+.1f}% · {b['pct_positive']:.0f}% gained · {b['pct_over_10']:.0f}% gained over 10%\n" if b["n"] else "")
    L += ["\n## Listing gain by score bucket\n", tbl(res["buckets"]), "\n## Listing gain by the app's verdict\n", tbl(res["verdicts"]),
          "\n## Versus simple baselines (rank correlation with listing gain)\n", tbl(res["baselines"])]
    t = res["test"]
    L += [f"\n## Held-out test: newest {t['n']} IPOs\n", f"Rank correlation {t['rank_corr']:+.2f}\n" if t.get("rank_corr") is not None else "", tbl(t.get("buckets"))]
    if "tuning" in res:
        tu = res["tuning"]
        L += ["\n## Weight tuning (suggestion only, never applied)\n",
              f"Trained on the oldest {res['split']['train_n']} IPOs; tested on the newest {res['split']['test_n']}.\n",
              f"Held-out rank correlation: defaults {tu['test_corr_default']:+.2f} → suggested {tu['test_corr_suggested']:+.2f}. Justified: **{'yes' if tu['justified'] else 'no'}**.\n",
              "| category | default | suggested |\n|---|---|---|\n" + "".join(f"| {c} | {tu['defaults'][c]} | {tu['suggested'][c]} |\n" for c in tu["defaults"])]
    return "".join(L)
