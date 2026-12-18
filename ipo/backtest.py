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
    # --- later outcomes, for testing the LONG-TERM view (optional; answer key only)
    "price_3m": ["price3m", "price3mo", "price3months", "priceafter3months", "priceafter3m", "threemonthprice", "price90d", "priceafter90days", "cmp3m", "approx3mpriceinr", "approx3mprice"],
    "ret_3m_pct": ["return3m", "return3mpct", "3mreturn", "returnafter3months", "ret3m", "threemonthreturn", "return90d", "3mprofitvsissue", "3mprofit"],
    "price_6m": ["price6m", "approx6mpriceinr", "approx6mprice", "price6mo", "price6months", "priceafter6months", "priceafter6m", "sixmonthprice", "price180d", "priceafter180days", "cmp6m"],
    "price_1y": ["price1y", "approx1ypriceinr", "approx1yprice", "price1yr", "price12m", "price12months", "priceafter1year", "priceafter12months", "oneyearprice", "price365d", "priceafter365days"],
    "ret_6m_pct": ["6mprofitvsissue", "6mprofit", "return6m", "return6mpct", "6mreturn", "returnafter6months", "ret6m", "sixmonthreturn", "return180d"],
    "ret_1y_pct": ["1yprofitvsissue", "1yprofit", "return1y", "return1ypct", "1yreturn", "returnafter1year", "ret1y", "oneyearreturn", "return365d"],
    # --- known before listing (fed to the scorer)
    "qib_x": ["qib", "qibx", "qibsubscription", "qualifiedinstitutional", "qibtimes", "qibsubscribed", "qibsubscriptiontimes"],
    "nii_x": ["nii", "niix", "hni", "hnix", "niisubscription", "noninstitutional", "noninstitutionalinvestors", "hnisubscription"],
    "retail_x": ["retail", "retailx", "rii", "retailsubscription", "retailindividual", "individualinvestors", "riisubscription"],
    "total_x": ["total", "totalx", "overall", "totalsubscription", "overallsubscription", "totalsubscribed"],
    "anchor_marquee_share": ["anchormarqueeshare", "marqueeanchorshare", "anchormarquee", "marqueeshare"],
    "issue_size_cr": ["issuesize", "issuesizecr", "issueamount", "totalissueamount", "issuesizercr", "issuesizerscr", "issuesizeinrcr", "issuesizecrore", "issueamountrscr"],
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
ANSWER_KEY = ("issue_price", "listing_price", "close_price", "listing_gain_pct", "price_3m", "price_6m", "price_1y", "ret_3m_pct", "ret_6m_pct", "ret_1y_pct")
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


_SLASH = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})")


def date_order(values) -> str:
    """'dmy' or 'mdy' for a column of numeric dates like 10/5/2026, decided by the column as a whole: any value whose first number is above 12 can only be day-first,
    any whose second number is above 12 can only be month-first. With no evidence either way, Indian day-first is assumed."""
    first = second = 0
    for v in values:
        m = _SLASH.match(str(v))
        if m:
            first += int(m.group(1)) > 12
            second += int(m.group(2)) > 12
    return "mdy" if second > first else "dmy"


def to_date(x, order: str = "dmy"):
    s = re.sub(r"(?<=\d{4})\s*[A-Za-z]+$", "", str(x).strip())  # 'Wed, Dec 24, 2026 T' / '18-Dec-2026T'
    if re.match(r"^\d{4}-\d{2}-\d{2}", s):  # ISO dates are unambiguous: never read them day-first
        return pd.to_datetime(s[:10], format="%Y-%m-%d", errors="coerce")
    if _SLASH.match(s):
        return pd.to_datetime(s, errors="coerce", dayfirst=(order == "dmy"))
    return pd.to_datetime(s, errors="coerce", dayfirst=True)


HOLD_HORIZONS = ("3m", "6m", "1y")
HOLD_DAYS = {"3m": 90, "6m": 182, "1y": 365}
HOLD_LABELS = {"3m": "3 months", "6m": "6 months", "1y": "1 year"}


def add_hold_returns(df: pd.DataFrame, today=None) -> pd.DataFrame:
    """From later prices (or given returns) compute, per horizon: ret_<h>_pct = return from the ISSUE price (what an allottee who held would have), and
    post_<h>_pct = return from the LISTING OPEN (what you would get by buying after listing). The second one isolates the long-term question: it does not
    contain the listing pop that the listing-day view is already judged on. A price dated after `today` cannot exist yet and is blanked."""
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    blanked = 0
    for h in HOLD_HORIZONS:
        p, r = f"price_{h}", f"ret_{h}_pct"
        if "listing_date" in df and (p in df or r in df):
            future = (df["listing_date"] + pd.Timedelta(days=HOLD_DAYS[h])) > today
            for c in (p, r):
                if c in df:
                    blanked += int((future & df[c].notna()).sum())
                    df[c] = df[c].mask(future)
        if p in df:
            df[p] = df[p].where(df[p] > 0)
        if p in df and "issue_price" in df:
            calc = (df[p] / df["issue_price"] - 1) * 100
            df[r] = df[r].fillna(calc) if r in df else calc
        if r in df and "listing_gain_pct" in df:
            df[f"post_{h}_pct"] = ((1 + df[r] / 100) / (1 + df["listing_gain_pct"] / 100) - 1) * 100
    df.attrs["future_prices_blanked"] = blanked
    return df


_ESTIMATE = re.compile(r"approx|estimat|\best\b|model", re.I)
_BASIS_HEADERS = {"databasis", "basis", "source", "datasource", "pricebasis", "type"}


_NAME_NOISE = re.compile(r"\b(limited|ltd|pvt|private|the|india|company|co)\b")


def _name_key(s) -> str:
    return re.sub(r"[^a-z0-9]", "", _NAME_NOISE.sub(" ", str(s).lower().replace("&", " and ")))


def attach_prices(df: pd.DataFrame, prices_raw: pd.DataFrame, mapping: dict | None = None, allow_estimates: bool = False, today=None) -> tuple[pd.DataFrame, dict]:
    """Add later prices / returns from a SEPARATE file (name + price after 3 months, 6 months and/or 1 year) to an already-loaded frame, matching IPOs by name
    (ignoring 'Ltd', 'Limited', punctuation and case). Returns the new frame and {"matched", "unmatched": [...], "columns": [...], "estimated_rows", "future_blanked"}.
    If the file labels its prices as estimates / modelled (a 'Data Basis' style column), this raises unless allow_estimates=True, and every such row is
    flagged in a `price_estimated` column so models fitted on them can say so."""
    m = {**detect_mapping(prices_raw.columns), **{k: v for k, v in (mapping or {}).items() if v}}
    cols = [c for c in ("price_3m", "price_6m", "price_1y", "ret_3m_pct", "ret_6m_pct", "ret_1y_pct") if c in m]
    if "name" not in m or not cols:
        raise ValueError("The prices file needs a name column and at least one of: price after 3 months, 6 months or 1 year (or the returns).")
    est = pd.Series(False, index=prices_raw.index)
    for c in prices_raw.columns:
        if _norm(c) in _BASIS_HEADERS:
            est |= prices_raw[c].astype(str).str.contains(_ESTIMATE)
    if est.any() and not allow_estimates:
        raise ValueError(f"{int(est.sum())} of {len(prices_raw)} rows in the prices file are labelled as estimates or model output, not actual prices. "
                         "Prices like that are an invention of whoever made them, so anything fitted on them describes that model, not the market. "
                         "To use them anyway, confirm explicitly (allow_estimates=True / --allow-estimated-prices); the result will be labelled as based on estimated prices.")
    px = pd.DataFrame({"name": prices_raw[m["name"]].astype(str), **{c: prices_raw[m[c]].map(to_num) for c in cols}, "est": est.to_numpy()})
    px["key"] = px["name"].map(_name_key)
    px = px[~px["key"].isin(["", "averagesummary", "average", "summary", "total", "mean", "median", "nan"])].drop_duplicates("key", keep="last").set_index("key")  # summary rows are not IPOs
    out = df.drop(columns=[c for c in cols + [f"post_{h}_pct" for h in HOLD_HORIZONS] + ["price_estimated"] if c in df]).copy()
    keys = out["name"].map(_name_key)
    for c in cols:
        out[c] = keys.map(px[c])
    out["price_estimated"] = keys.map(px["est"]).fillna(False).astype(bool)
    matched = int(keys.isin(px.index).sum())
    used = set(keys)
    unmatched = [str(n) for k, n in zip(px.index, px["name"]) if k not in used]
    out = add_hold_returns(out, today)
    return out, {"matched": matched, "unmatched": unmatched, "columns": cols, "rows": int(len(out)), "estimated_rows": int((out["price_estimated"] & keys.isin(px.index)).sum()),
                 "future_blanked": int(out.attrs.get("future_prices_blanked", 0))}


def read_price_tables(source, filename: str = "") -> list[pd.DataFrame]:
    """Tables with a name column and later prices from a CSV or an Excel workbook (every sheet; the header row is found automatically, so title rows above it
    and summary rows below it are fine). `source` is a path or an open file; the extension comes from `filename` or the path."""
    nm = (filename or str(source)).lower()
    if not nm.endswith((".xlsx", ".xlsm", ".xls")):
        return [pd.read_csv(source, sep=None, engine="python", encoding="utf-8-sig", encoding_errors="replace")]
    out = []
    xl = pd.ExcelFile(source)
    for sh in xl.sheet_names:
        for hr in range(0, 8):
            try:
                t = xl.parse(sh, header=hr)
            except ValueError:  # a sheet with fewer rows than the header row we are trying (a summary tab)
                break
            mp = detect_mapping(t.columns)
            if "name" in mp and any(c in mp for c in ("price_3m", "price_6m", "price_1y", "ret_3m_pct", "ret_6m_pct", "ret_1y_pct")):
                out.append(t[t[mp["name"]].notna()])
                break
    return out


def combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack several CSVs that cover different periods. Columns need not match; duplicates (same name and date) are dropped later by load()."""
    return pd.concat([f for f in frames if f is not None and len(f)], ignore_index=True, sort=False)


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
                order = date_order(col)
                df[canon] = col.map(lambda v: to_date(v, order))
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
    df = add_hold_returns(df)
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
               "long_raw": T.raw_score, "long_cov": T.coverage, "long_verdict": T.verdict, "long_confidence": T.confidence, "n_flags": len([f for f in res.flags if f["level"] in ("hard", "soft")])}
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
    res["forecast"] = forecast_report(df, train_frac)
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
    fc = res.get("forecast")
    if fc:
        m, b = fc["model"], fc["mean_only"]
        out.append(f"Forecast of the listing gain in %, fitted on the older {fc['train_n']} IPOs and tested on the newest {fc['test_n']}: typical miss "
                   f"{m['mae']:.1f} points; within ±3 points {m['within3']:.0f}% of the time, within ±5 {m['within5']:.0f}%, within ±10 {m['within10']:.0f}%. "
                   f"(Just predicting the average gain: typical miss {b['mae']:.1f}, within ±3 {b['within3']:.0f}%.)")
        g = fc.get("gmp")
        if g and g["n"]:
            out.append(f"Using the grey-market premium itself as the forecast (n={g['n']}): typical miss {g['mae']:.1f} points; within ±3 {g['within3']:.0f}%.")
        gmf = fc.get("gmp_model")
        if gmf:
            a, g, md = gmf["model"], gmf["gmp_raw"], gmf["median"]
            out.append(f"GMP-anchored forecast (a straight-line correction of the GMP plus total subscription; fitted on the older IPOs, tested on the newest {gmf['test_n']} that have a GMP): "
                       f"typical miss {a['mae']:.1f}, within ±3 {a['within3']:.0f}%, ±5 {a['within5']:.0f}%, ±10 {a['within10']:.0f}%. The raw GMP on the same IPOs: typical miss {g['mae']:.1f}, "
                       f"within ±3 {g['within3']:.0f}%. Predicting the median gain: {md['mae']:.1f}.")
        out.append("Whether a ±3-point target is reachable depends on how widely listing gains scatter around what is knowable beforehand "
                   f"(here the gains vary with a standard deviation of {fc['spread_sd']:.1f} points). Compare the 'within ±3' figures above with that spread.")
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
    fc = res.get("forecast")
    if fc:
        rows = [("Forecast model", fc["model"]), ("Predict the average gain", fc["mean_only"])] + ([("GMP as the forecast", fc["gmp"])] if fc.get("gmp") else [])
        gmf = fc.get("gmp_model")
        if gmf:
            rows2 = [("GMP-anchored forecast", gmf["model"]), ("Raw GMP", gmf["gmp_raw"]), ("Predict the median gain", gmf["median"])]
            L += [f"\n## GMP-anchored forecast (older IPOs train, the newest {gmf['test_n']} that have a GMP test)\n",
                  "| method | n | typical miss (pts) | within ±3 | within ±5 | within ±10 |\n|---|---|---|---|---|---|\n"
                  + "".join(f"| {n} | {a['n']} | {a['mae']:.1f} | {a['within3']:.0f}% | {a['within5']:.0f}% | {a['within10']:.0f}% |\n" for n, a in rows2)]
        L += [f"\n## Pooled fallback forecast (no GMP needed) (trained on the oldest {fc['train_n']}, tested on the newest {fc['test_n']})\n",
              "| method | n | typical miss (pts) | within ±3 | within ±5 | within ±10 |\n|---|---|---|---|---|---|\n"
              + "".join(f"| {n} | {a['n']} | {a['mae']:.1f} | {a['within3']:.0f}% | {a['within5']:.0f}% | {a['within10']:.0f}% |\n" for n, a in rows)]
    if "tuning" in res:
        tu = res["tuning"]
        L += ["\n## Weight tuning (suggestion only, never applied)\n",
              f"Trained on the oldest {res['split']['train_n']} IPOs; tested on the newest {res['split']['test_n']}.\n",
              f"Held-out rank correlation: defaults {tu['test_corr_default']:+.2f} → suggested {tu['test_corr_suggested']:+.2f}. Justified: **{'yes' if tu['justified'] else 'no'}**.\n",
              "| category | default | suggested |\n|---|---|---|\n" + "".join(f"| {c} | {tu['defaults'][c]} | {tu['suggested'][c]} |\n" for c in tu["defaults"])]
    return "".join(L)


# ============================================================================================ forecast: a % number with a range
# A score is not a percentage. This turns the pre-listing facts into an expected listing gain, fitted on YOUR historical file,
# and reports honestly how often it lands close. It is a plain ridge regression on a few robust inputs: nothing fancy, nothing hidden.
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from .config import DATA_DIR  # noqa: E402

MODEL_PATH = DATA_DIR / "gain_model.json"
FORECAST_FEATURES = ["log_total", "log_qib", "log_nii", "log_retail", "gmp_pct", "score_raw", "nifty_30d_return", "log_size"]
MIN_ROWS_TO_FIT = 40
CLIP_Q = 0.05  # inputs are capped to the 5th-95th percentile seen in training: the model never extrapolates to sizes/values it has not seen
FEATURE_LABELS = {"log_total": "total subscription", "log_qib": "QIB subscription", "log_nii": "NII subscription", "log_retail": "retail subscription",
                  "gmp_pct": "GMP", "score_raw": "the score", "nifty_30d_return": "the Nifty trend", "log_size": "issue size"}
BANDS = (3, 5, 10)  # "within ±N percentage points"


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return df[name].astype(float) if name in df else pd.Series(np.nan, index=df.index, dtype=float)


def forecast_features(df: pd.DataFrame) -> pd.DataFrame:
    """Inputs for the forecast. Only pre-listing columns: never the listing price, close or gain (test-enforced)."""
    f = pd.DataFrame(index=df.index)
    f["log_total"] = np.log1p(_col(df, "total_x").clip(lower=0))  # overall subscription: often the only demand figure that is freely available
    f["log_qib"] = np.log1p(_col(df, "qib_x").clip(lower=0))
    f["log_nii"] = np.log1p(_col(df, "nii_x").clip(lower=0))
    f["log_retail"] = np.log1p(_col(df, "retail_x").clip(lower=0))
    f["gmp_pct"] = _col(df, "gmp_pct")
    f["score_raw"] = _col(df, "score_raw")
    f["nifty_30d_return"] = _col(df, "nifty_30d_return")
    f["log_size"] = np.log1p(_col(df, "issue_size_cr").clip(lower=0))
    return f


def accuracy(pred: pd.Series, actual: pd.Series) -> dict:
    m = pred.notna() & actual.notna()
    if not m.any():
        return {"n": 0, "mae": None, "median_ae": None, **{f"within{b}": None for b in BANDS}}
    e = (pred[m] - actual[m]).abs()
    return {"n": int(m.sum()), "mae": float(e.mean()), "median_ae": float(e.median()), **{f"within{b}": float((e <= b).mean() * 100) for b in BANDS}}


def _fit_core(X: pd.DataFrame, y: pd.Series, ridge: float, clip_q: float | None = CLIP_Q) -> dict:
    lo = hi = None
    if clip_q:  # winsorise: cap each input to the range the training IPOs actually cover
        lo, hi = X.quantile(clip_q), X.quantile(1 - clip_q)
        X = X.clip(lower=lo, upper=hi, axis=1)
    mu, sd = X.mean(), X.std(ddof=0).replace(0, 1.0)
    Z = ((X - mu) / sd).fillna(0.0).to_numpy()
    yb = float(y.mean())
    beta = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ (y.to_numpy() - yb)) if Z.shape[1] else np.zeros(0)
    out = {"mu": {c: float(mu[c]) for c in X.columns}, "sd": {c: float(sd[c]) for c in X.columns}, "beta": [float(b) for b in beta], "intercept": yb,
           "cols": list(X.columns)}
    if lo is not None:
        out["lo"], out["hi"] = {c: float(lo[c]) for c in X.columns}, {c: float(hi[c]) for c in X.columns}
    return out


def _predict_core(m: dict, X: pd.DataFrame) -> pd.Series:
    if not m["cols"]:
        return pd.Series(m["intercept"], index=X.index)
    if m.get("lo"):
        X = X.copy()
        for c in m["cols"]:
            X[c] = X[c].clip(lower=m["lo"][c], upper=m["hi"][c])
    Z = pd.DataFrame({c: (X[c] - m["mu"][c]) / m["sd"][c] for c in m["cols"]}).fillna(0.0)  # a missing input counts as "average"
    return pd.Series(m["intercept"] + Z.to_numpy() @ np.array(m["beta"]), index=X.index)


def fit_gain_model(df: pd.DataFrame, ridge: float = 10.0, min_presence: float = 0.7, folds: int = 5) -> dict:
    """Fit on every IPO in `df` (must come from score_frame, in date order). Accuracy is measured OUT OF FOLD, never on rows the fit saw,
    and compared with two baselines on the same rows: 'predict the average gain' and 'use the GMP as the forecast'."""
    d = df[df["listing_gain_pct"].notna()].reset_index(drop=True)
    if len(d) < MIN_ROWS_TO_FIT:
        raise ValueError(f"Need at least {MIN_ROWS_TO_FIT} IPOs with a known listing gain to fit a forecast (have {len(d)}).")
    X, y = forecast_features(d), d["listing_gain_pct"]
    use = [c for c in FORECAST_FEATURES if X[c].notna().mean() >= min_presence and X[c].nunique() > 1]
    if not use:
        raise ValueError("None of the inputs the forecast uses (subscription, GMP, score, market, size) are present often enough in this file.")
    Xu = X[use]
    full = _fit_core(Xu, y, ridge)
    n = len(d)
    edges = np.linspace(0, n, folds + 1).astype(int)  # contiguous blocks (the file is in date order)
    oof, oof_mean = pd.Series(np.nan, index=d.index), pd.Series(np.nan, index=d.index)
    for k in range(folds):
        te = np.zeros(n, bool)
        te[edges[k]:edges[k + 1]] = True
        m = _fit_core(Xu[~te], y[~te], ridge)
        oof[te] = _predict_core(m, Xu[te]).to_numpy()
        oof_mean[te] = float(y[~te].mean())
    resid = (y - oof).dropna()
    q = {f"p{p}": float(np.percentile(resid, p)) for p in (10, 25, 50, 75, 90)}
    model = {"version": 1, **full, "features": use, "n_train": int(n), "ridge": ridge, "resid_q": q,
             "oof": accuracy(oof, y), "baseline_mean": accuracy(oof_mean, y),
             "baseline_gmp": accuracy(d["gmp_pct"], y) if "gmp_pct" in d and d["gmp_pct"].notna().sum() >= 10 else None,
             "dates": [str(d["listing_date"].min().date()), str(d["listing_date"].max().date())] if "listing_date" in d and d["listing_date"].notna().any() else None,
             "spread_sd": float(y.std())}
    if "gmp_pct" in d and (d["gmp_pct"].notna() & y.notna()).sum() >= 10:
        gm = d["gmp_pct"].notna()
        model["gmp_bias"] = {"n": int(gm.sum()), "mean_overstatement_pts": float((d.loc[gm, "gmp_pct"] - y[gm]).mean())}  # positive = GMP overstated the gain
    return model


def predict_gain(model: dict, fields: dict, score_raw: float | None = None) -> dict:
    """Expected listing gain for one IPO. `fields` uses the scorer's field names (qib_x, gmp_pct, ...).
    Returns point, an 80% range (from the model's out-of-fold errors), what was missing, and the model's own track record."""
    gm = model.get("gmp_model")
    g_in = fields.get("gmp_pct")
    if gm and isinstance(g_in, (int, float)) and not isinstance(g_in, bool) and g_in == g_in:
        t_in = fields.get("total_x")
        t_ok = isinstance(t_in, (int, float)) and not isinstance(t_in, bool) and t_in == t_in
        row = pd.DataFrame([{"gmp_pct": float(g_in), "total_x": float(t_in) if t_ok else np.nan}])
        point = float(_gmp_predict_rows(gm, row)[0])
        r = gm["resid"][_gmp_bucket(float(g_in))]
        capped = []
        if not (gm["lo_g"] <= g_in <= gm["hi_g"]):
            capped.append("GMP")
        if gm["use_total"] and t_ok and not (gm["lo_t"] <= float(np.log1p(max(t_in, 0))) <= gm["hi_t"]):
            capped.append("total subscription")
        return {"point": point, "low": point + r["p10"], "high": point + r["p90"], "missing": [] if (t_ok or not gm["use_total"]) else ["total subscription"],
                "n_train": gm["n_train"], "uses_subscription": bool(gm["use_total"] and t_ok), "accuracy": gm["oof"], "baseline_mean": gm["baseline_median"],
                "baseline_gmp": gm["baseline_gmp"], "gmp_bias": gm["gmp_bias"], "needs_gmp": True, "gmp_missing": False, "capped": capped,
                "gmp_credit": gm["coef"][1], "path": "gmp", "range_bucket": _gmp_bucket(float(g_in))}
    row = pd.DataFrame([{**{k: v for k, v in fields.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}, "score_raw": score_raw}])
    X = forecast_features(row)[model["features"]]
    sub = {"log_total", "log_qib", "log_nii", "log_retail"} & set(model["features"])
    missing = [c for c in model["features"] if pd.isna(X.iloc[0][c])]
    core = {k: model[k] for k in ("mu", "sd", "beta", "intercept", "lo", "hi") if k in model} | {"cols": model["features"]}
    point = float(_predict_core(core, X).iloc[0])
    capped = [FEATURE_LABELS.get(c, c) for c in model["features"] if c not in missing and "lo" in model
              and not (model["lo"][c] <= float(X.iloc[0][c]) <= model["hi"][c])]  # inputs outside what the model learned from
    gmp_credit = model["beta"][model["features"].index("gmp_pct")] / model["sd"]["gmp_pct"] if "gmp_pct" in model["features"] else None  # points of forecast per point of GMP
    q = model["resid_q"]
    return {"point": point, "low": point + q["p10"], "high": point + q["p90"], "missing": missing, "n_train": model["n_train"],
            "uses_subscription": bool(sub - set(missing)), "accuracy": model["oof"], "baseline_mean": model["baseline_mean"], "baseline_gmp": model.get("baseline_gmp"),
            "gmp_bias": model.get("gmp_bias"), "needs_gmp": "gmp_pct" in model["features"], "gmp_missing": "gmp_pct" in missing,
            "capped": capped, "gmp_credit": gmp_credit, "path": "ridge"}


# ---------------------------------------------------------------------------------------------- GMP-anchored forecast (the headline model)
# Out-of-sample tests on 3 years of IPOs showed that, once the grey-market premium is known, nothing else adds much, and that a pooled model carrying the
# average gain level from one market regime to the next did WORSE than the raw GMP. What was stable across regimes is how much GMP overstates the gain
# (about 5 points every year). So the headline model corrects GMP (a straight line) and nudges it for total subscription; its range widens with the size of
# the GMP, because misses grow with it. The pooled ridge model is kept only as a labelled fallback for when no GMP is available.
GMP_BUCKETS = ((-1e9, 5.0, "under 5%"), (5.0, 15.0, "5-15%"), (15.0, 30.0, "15-30%"), (30.0, 1e9, "30%+"))


def _gmp_bucket(g: float) -> str:
    return next(lab for lo, hi, lab in GMP_BUCKETS if lo <= g < hi)


def _gmp_rows(d: pd.DataFrame, m: dict) -> np.ndarray:
    g = d["gmp_pct"].astype(float).clip(lower=m["lo_g"], upper=m["hi_g"]).to_numpy()
    cols = [np.ones(len(d)), g]
    if m["use_total"]:
        t = _col(d, "total_x").fillna(m["median_total"]).clip(lower=0).to_numpy()
        cols.append(np.log1p(t).clip(m["lo_t"], m["hi_t"]))
    return np.column_stack(cols)


def _fit_gmp_core(d: pd.DataFrame) -> dict:
    use_total = "total_x" in d and d["total_x"].notna().mean() >= 0.7
    m = {"use_total": bool(use_total), "lo_g": float(d["gmp_pct"].quantile(0.01)), "hi_g": float(d["gmp_pct"].quantile(0.99)),
         "median_total": float(d["total_x"].median()) if use_total else None}
    if use_total:
        lt = np.log1p(d["total_x"].dropna().clip(lower=0))
        m["lo_t"], m["hi_t"] = float(lt.quantile(0.05)), float(lt.quantile(0.95))
    m["coef"] = [float(c) for c in np.linalg.lstsq(_gmp_rows(d, m), d["listing_gain_pct"].to_numpy(), rcond=None)[0]]
    return m


def _gmp_predict_rows(m: dict, d: pd.DataFrame) -> np.ndarray:
    return _gmp_rows(d, m) @ np.array(m["coef"])


def fit_gmp_model(df: pd.DataFrame, folds: int = 5) -> dict:
    """gain ~ a + b*GMP (+ c*ln total subscription), least squares on IPOs that have a GMP. Accuracy is measured out of fold (contiguous, time-ordered folds) and
    against two baselines on the same rows: the raw GMP and 'predict the median gain'. The range comes from out-of-fold errors, separately for each GMP size."""
    if "gmp_pct" not in df:
        raise ValueError("This data has no GMP column, so a GMP-anchored forecast cannot be fitted.")
    d = df[df["gmp_pct"].notna() & df["listing_gain_pct"].notna()].reset_index(drop=True)
    if len(d) < MIN_ROWS_TO_FIT:
        raise ValueError(f"Need at least {MIN_ROWS_TO_FIT} IPOs that have both a GMP and a known listing gain (have {len(d)}).")
    y, n = d["listing_gain_pct"], len(d)
    full = _fit_gmp_core(d)
    edges = np.linspace(0, n, folds + 1).astype(int)
    oof, med = pd.Series(np.nan, index=d.index), pd.Series(np.nan, index=d.index)
    for k in range(folds):
        te = np.zeros(n, bool)
        te[edges[k]:edges[k + 1]] = True
        mk = _fit_gmp_core(d[~te])
        oof[te] = _gmp_predict_rows(mk, d[te])
        med[te] = float(y[~te].median())
    resid = y - oof
    buckets = {}
    pooled = {"p10": float(np.percentile(resid, 10)), "p90": float(np.percentile(resid, 90)), "n": int(len(resid))}
    for lo, hi, lab in GMP_BUCKETS:
        r = resid[(d["gmp_pct"] >= lo) & (d["gmp_pct"] < hi)]
        buckets[lab] = {"p10": float(np.percentile(r, 10)), "p90": float(np.percentile(r, 90)), "n": int(len(r))} if len(r) >= 12 else pooled
    full.update({"kind": "gmp", "n_train": int(n), "resid": buckets, "resid_all": pooled, "oof": accuracy(oof, y), "baseline_gmp": accuracy(d["gmp_pct"], y),
                 "baseline_median": accuracy(med, y), "spread_sd": float(y.std()),
                 "gmp_bias": {"n": int(n), "mean_overstatement_pts": float((d["gmp_pct"] - y).mean())},
                 "dates": [str(d["listing_date"].min().date()), str(d["listing_date"].max().date())] if "listing_date" in d and d["listing_date"].notna().any() else None})
    return full


def fit_models(df: pd.DataFrame) -> dict:
    """The model saved for the app: the pooled ridge model (fallback, used only when no GMP is given) with the GMP-anchored model attached when there is enough GMP data."""
    ridge = fit_gain_model(df)
    try:
        ridge["gmp_model"] = fit_gmp_model(df)
    except ValueError:
        pass
    hold = fit_hold_models(df)
    if hold:
        ridge["hold_models"] = hold
    return ridge


def save_model(model: dict, path: Path | None = None) -> Path:
    p = Path(path or MODEL_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(model, indent=1), encoding="utf-8")
    return p


def load_model(path: Path | None = None) -> dict | None:
    p = Path(path or MODEL_PATH)
    try:
        m = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except (OSError, ValueError):
        return None
    return m if m and m.get("version") == 1 and m.get("features") else None


# ---------------------------------------------------------------------------------------------- "does this extra factor really help?"
# Each candidate is added, alone, to the GMP + subscription line and judged on data the fit never saw, two ways: repeated random 5-fold, and forward-chaining
# (fit on the older IPOs, predict the next one). A factor is only called helpful when the forward gain's 95% bootstrap interval is entirely on the good side.
def _derived(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "issue_size_cr" in d:
        d["log_size"] = np.log(d["issue_size_cr"].where(d["issue_size_cr"] > 0))
    if {"ofs_cr", "fresh_issue_cr"} <= set(d):
        d["ofs_share"] = d["ofs_cr"] / (d["ofs_cr"] + d["fresh_issue_cr"])
    if "ipo_pe" in d:
        d["log_pe"] = np.log(d["ipo_pe"].where(d["ipo_pe"] > 0))
    if "listing_date" in d:
        d["weekday"] = d["listing_date"].dt.dayofweek
        known = d[d["listing_gain_pct"].notna() & d["listing_date"].notna()]
        d["market_mood"] = _market_mood(d["listing_date"], known["listing_date"], known["listing_gain_pct"])
        d["crowding"] = [int(((d["listing_date"] - t).abs() <= pd.Timedelta(days=3)).sum()) - 1 if pd.notna(t) else np.nan for t in d["listing_date"]]
    return d


def _market_mood(dates, ref_dates, ref_gains, days: int = 45, min_n: int = 3) -> np.ndarray:
    """Average listing gain of the IPOs that listed in the `days` days BEFORE each date (so it is known at the time); NaN if fewer than `min_n`."""
    rd, rg = pd.to_datetime(pd.Series(list(ref_dates))).to_numpy(), np.asarray(list(ref_gains), float)
    out = []
    for t in pd.to_datetime(pd.Series(list(dates))):
        k = (rd < np.datetime64(t)) & (rd >= np.datetime64(t - pd.Timedelta(days=days))) if pd.notna(t) else np.zeros(len(rd), bool)
        out.append(float(rg[k].mean()) if k.sum() >= min_n else np.nan)
    return np.array(out, float)


FACTOR_CANDIDATES = ["market_mood", "log_size", "ofs_share", "anchor_marquee_share", "log_pe", "roce", "rev_cagr_3y", "pat_cagr_3y", "ebitda_margin", "debt_equity",
                     "post_issue_promoter_holding", "promoter_sell_pct", "nifty_30d_return", "india_vix", "crowding", "weekday"]


def _line_design(d: pd.DataFrame, extras: list[str], tr: pd.DataFrame) -> np.ndarray:
    g_lo, g_hi = tr["gmp_pct"].quantile(0.01), tr["gmp_pct"].quantile(0.99)
    lt_tr = np.log1p(tr["total_x"].clip(lower=0))
    lt = np.log1p(d["total_x"].fillna(tr["total_x"].median()).clip(lower=0)).clip(lt_tr.quantile(0.05), lt_tr.quantile(0.95))
    cols = [np.ones(len(d)), d["gmp_pct"].clip(g_lo, g_hi).to_numpy(), lt.to_numpy()]
    for e in extras:
        lo, hi = tr[e].quantile(0.05), tr[e].quantile(0.95)
        c = tr[e].clip(lo, hi)
        cols.append(((d[e].clip(lo, hi).fillna(c.mean()) - c.mean()) / (c.std() or 1.0)).to_numpy())
    return np.column_stack(cols)


def _line_fit_predict(tr: pd.DataFrame, te: pd.DataFrame, extras: list[str], lam: float) -> np.ndarray:
    X = _line_design(tr, extras, tr)
    pen = np.zeros(X.shape[1])
    pen[3:] = lam  # the intercept, GMP and subscription are free; every extra factor must earn its weight
    beta = np.linalg.solve(X.T @ X + np.diag(pen), X.T @ tr["listing_gain_pct"].to_numpy())
    return _line_design(te, extras, tr) @ beta


def factor_test(df: pd.DataFrame, factors: list[str] | None = None, lam: float = 20.0, reps: int = 20, start: int = 100, seed: int = 0) -> pd.DataFrame:
    """One row per candidate factor: coverage, how much it changes the typical miss (negative = better) under random 5-fold and under forward-chaining, a 95%
    bootstrap interval for the forward change, and a verdict. Needs gmp_pct, total_x and listing_gain_pct; listing_date enables the date-based factors."""
    need = {"gmp_pct", "total_x", "listing_gain_pct"}
    if not need <= set(df.columns):
        raise ValueError("Factor testing needs GMP, total subscription and the listing gain in the data.")
    d = _derived(df)
    if "listing_date" in d:
        d = d.sort_values("listing_date")
    g = d[d["gmp_pct"].notna() & d["listing_gain_pct"].notna()].reset_index(drop=True)
    if len(g) < max(MIN_ROWS_TO_FIT, start // 2):
        raise ValueError(f"Need more IPOs with a GMP and a known gain (have {len(g)}).")
    start = min(start, len(g) - 20)
    y = g["listing_gain_pct"].to_numpy()
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(len(g)) for _ in range(reps)]

    def cv_err(ex):
        errs = []
        for idx in perms:
            for f in np.array_split(idx, 5):
                te = np.zeros(len(g), bool)
                te[f] = True
                errs.append(np.abs(_line_fit_predict(g[~te], g[te], ex, lam) - y[te]))
        return np.concatenate(errs)

    def fwd_err(ex):
        return np.array([abs(_line_fit_predict(g.iloc[:k], g.iloc[[k]], ex, lam)[0] - y[k]) for k in range(start, len(g))])
    base_cv, base_fw = cv_err([]).mean(), fwd_err([])
    rows = []
    for f in (factors or FACTOR_CANDIDATES):
        if f not in g or g[f].notna().mean() < 0.4:
            continue
        fw = fwd_err([f])
        diff = fw - base_fw  # paired, negative = better
        boots = [rng.choice(diff, len(diff)).mean() for _ in range(1000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        dcv = cv_err([f]).mean() - base_cv
        verdict = "helps" if (dcv < 0 and hi < 0) else ("hurts" if (dcv > 0 and lo > 0) else "not shown to help")
        rows.append({"factor": f, "coverage_pct": round(float(g[f].notna().mean() * 100)), "d_random_cv": round(float(dcv), 2), "d_forward": round(float(diff.mean()), 2),
                     "forward_ci_low": round(float(lo), 2), "forward_ci_high": round(float(hi), 2), "verdict": verdict})
    out = pd.DataFrame(rows).sort_values("d_forward").reset_index(drop=True)
    out.attrs.update({"n": int(len(g)), "base_cv_mae": float(base_cv), "base_forward_mae": float(base_fw.mean()), "n_forward": int(len(base_fw))})
    return out


# ---------------------------------------------------------------------------------------------- testing the LONG-TERM view
# The long-term view asks "is this a good business at a fair price to hold?". Its score can only use the fundamentals that are in the file (ROCE, margins,
# growth, leverage, valuation, promoter holding...); the judgement inputs of the live app (management quality, moat, red flags read from the offer document)
# are absent, so this tests the data-driven part of the view, not the whole of it.
LT_MIN_N = 30
LT_BASELINES = {"score_raw": "Listing-view score", "listing_gain_pct": "The listing gain itself", "gmp_pct": "GMP", "total_x": "Total subscription", "roce": "ROCE",
                "ebitda_margin": "EBITDA margin", "rev_cagr_3y": "Revenue growth", "pat_cagr_3y": "Profit growth", "ipo_pe": "IPO P/E (higher = pricier)",
                "debt_equity": "Debt / equity", "anchor_marquee_share": "Marquee anchor share"}


def long_term_report(df_scored: pd.DataFrame, horizon: str = "6m", min_n: int = LT_MIN_N, boot: int = 1000) -> dict | None:
    """Does the long-term score rank IPOs by how they did AFTER listing? Primary target: return from the listing open to the later price, measured against the
    median of IPOs listed in the same quarter (so a rising or falling market does not decide the answer). Returns None if the file has no later prices,
    or {"too_few": True, ...} when fewer than `min_n` IPOs have both a long-term score and a later price."""
    t_raw, t_issue = f"post_{horizon}_pct", f"ret_{horizon}_pct"
    if "long_raw" not in df_scored or t_raw not in df_scored or df_scored[t_raw].notna().sum() == 0:
        return None
    d = df_scored[df_scored["long_raw"].notna() & df_scored[t_raw].notna()].copy()
    if len(d) < min_n:
        return {"horizon": horizon, "n": int(len(d)), "too_few": True, "min_n": min_n}
    d["rel"] = np.nan
    if "listing_date" in d and d["listing_date"].notna().any():
        q = d["listing_date"].dt.to_period("Q")
        cnt, med = d.groupby(q)[t_raw].transform("count"), d.groupby(q)[t_raw].transform("median")
        d["rel"] = (d[t_raw] - med).where(cnt >= 4)
    use_rel = d["rel"].notna().sum() >= min_n
    tgt = "rel" if use_rel else t_raw
    dd = d[d[tgt].notna()].copy()
    res: dict = {"horizon": horizon, "n": int(len(dd)), "target": "relative to IPOs listed in the same quarter" if use_rel else "raw return after listing",
                 "mean_long_coverage": float(dd["long_cov"].mean()) if "long_cov" in dd else None,
                 "pct_low_confidence": float((dd["long_confidence"] == "Low").mean() * 100) if "long_confidence" in dd else None,
                 "base": {"n": int(len(d)), "mean": float(d[t_raw].mean()), "median": float(d[t_raw].median()), "pct_positive": float((d[t_raw] > 0).mean() * 100)}}
    res["rank_corr"], res["rank_corr_ci"] = spearman(dd["long_raw"], dd[tgt]), corr_ci(dd["long_raw"], dd[tgt], n=boot)
    other = {"raw return after listing": t_raw, "return from the issue price": t_issue}
    res["other_targets"] = {k: spearman(d["long_raw"], d[c]) for k, c in other.items() if c in d and d[c].notna().sum() >= min_n}
    rows = []
    for c, lab in LT_BASELINES.items():
        if c in dd and dd[c].notna().sum() >= min_n:
            rows.append({"input": lab, "n": int(dd[c].notna().sum()), "rank_corr": spearman(dd[c], dd[tgt])})
    res["baselines"] = pd.DataFrame(rows).sort_values("rank_corr", key=lambda x: -x.abs()) if rows else pd.DataFrame()
    b = bucket_table(dd.rename(columns={"listing_gain_pct": "_lg"}).assign(listing_gain_pct=dd[t_raw]), "long_raw")
    res["buckets"] = b.rename(columns={"mean_gain": "mean_return", "median_gain": "median_return", "pct_over_10": "pct_over_10"}) if not b.empty else b
    if "listing_date" in dd and dd["listing_date"].notna().sum() >= 2 * min_n:
        s_ = dd.sort_values("listing_date")
        half = len(s_) // 2
        res["older_corr"], res["newer_corr"] = spearman(s_["long_raw"].iloc[:half], s_[tgt].iloc[:half]), spearman(s_["long_raw"].iloc[half:], s_[tgt].iloc[half:])
    return res


def interpret_long_term(res: dict) -> list[str]:
    """Plain-words conclusions. Deliberately conservative: a result only counts when its 95% interval excludes zero."""
    if res is None:
        return ["The file has no later prices, so the long-term view cannot be tested. Add the price after 6 months (and/or 1 year) for each IPO."]
    if res.get("too_few"):
        return [f"Only {res['n']} IPOs have both a long-term score and a later price; at least {res['min_n']} are needed for a meaningful test."]
    out = [f"Tested on {res['n']} IPOs, {res['horizon']} after listing, measured {res['target']}. Past IPOs in this set gained a median of {res['base']['median']:+.1f}% "
           f"after listing ({res['base']['pct_positive']:.0f}% were up)."]
    rho, ci = res["rank_corr"], res["rank_corr_ci"]
    if rho is None or not ci:
        out.append("Too little variation to compute a rank correlation.")
    elif ci[0] > 0:
        out.append(f"Higher long-term scores did go with better later returns (rank correlation {rho:+.2f}, 95% interval {ci[0]:+.2f} to {ci[1]:+.2f}).")
    elif ci[1] < 0:
        out.append(f"Higher long-term scores went with WORSE later returns ({rho:+.2f}, interval {ci[0]:+.2f} to {ci[1]:+.2f}). The view is not working on this data.")
    else:
        out.append(f"No reliable link between the long-term score and later returns (rank correlation {rho:+.2f}, 95% interval {ci[0]:+.2f} to {ci[1]:+.2f} includes zero): "
                   "on this data it cannot be told apart from chance. That is not proof the view is useless, only that this test cannot show it works.")
    bl = res.get("baselines")
    if bl is not None and len(bl) and rho is not None:
        better = bl[bl["rank_corr"].abs() > abs(rho) + 0.05]
        if len(better):
            r0 = better.iloc[0]
            out.append(f"A single plain input did better than the whole score: {r0['input']} ({r0['rank_corr']:+.2f}). Treat the score as no better than that input.")
    b = res.get("buckets")
    if b is not None and len(b) == 3 and b["median_return"].notna().all():
        out.append(f"Highest-scored third: median {b.iloc[2]['median_return']:+.1f}% after listing (n={int(b.iloc[2]['n'])}); lowest third: {b.iloc[0]['median_return']:+.1f}% (n={int(b.iloc[0]['n'])}).")
    if res.get("older_corr") is not None and res.get("newer_corr") is not None:
        out.append(f"Stability: older half {res['older_corr']:+.2f}, newer half {res['newer_corr']:+.2f}. A real effect should have the same sign in both.")
    if res.get("mean_long_coverage") is not None and res["mean_long_coverage"] < 0.6:
        out.append(f"The score rested on only {res['mean_long_coverage']:.0%} of the information the long-term view can use: files lack the judgement inputs (management, moat, red flags read from the offer document), "
                   "so this tests the fundamentals-only part.")
    out.append("Caveats: returns share the same market, so the same-quarter comparison is used where possible; IPOs still trading are the only ones with prices (delisted or suspended ones drop out); "
               "and a few hundred IPOs over a few years give wide intervals.")
    return out


def long_term_markdown(res: dict | None) -> str:
    lines = ["## Long-term view test"] + [f"- {t}" for t in interpret_long_term(res)]
    if res and not res.get("too_few"):
        if res["buckets"] is not None and len(res["buckets"]):
            lines += ["", "| Long-term score | Range | IPOs | Median return | Mean return | Up |", "|---|---|---|---|---|---|"]
            lines += [f"| {r.bucket} | {r.score_range} | {int(r.n)} | {r.median_return:+.1f}% | {r.mean_return:+.1f}% | {r.pct_positive:.0f}% |" for r in res["buckets"].itertuples()]
        if res["baselines"] is not None and len(res["baselines"]):
            lines += ["", "| Single input | IPOs | Rank corr |", "|---|---|---|"] + [f"| {r.input} | {int(r.n)} | {r.rank_corr:+.2f} |" for r in res["baselines"].itertuples()]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- expected return if you HOLD (3 months / 6 months / 1 year)
# Target: return from the ISSUE price at the later date (what an allottee who simply held would have). The honest starting point is "what past IPOs did": their
# median and an 80% range. A model is used instead ONLY if it beats that on IPOs it had not seen, with an interval that excludes zero; otherwise the answer is the
# plain past average. Inputs for the model: the listing forecast (out-of-fold, so it never saw the answer) and the long-term score.
HOLD_MIN_N = 40


def _ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 10.0):
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    Z = (X - mu) / sd
    ym = float(y.mean())
    beta = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return {"mu": mu.tolist(), "sd": sd.tolist(), "beta": beta.tolist(), "intercept": ym}


def _ridge_predict(m: dict, X: np.ndarray) -> np.ndarray:
    return ((X - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["beta"]) + m["intercept"]


def _oof_listing_forecast(df: pd.DataFrame) -> pd.Series:
    """Out-of-fold GMP-anchored listing forecast for every row that has a GMP (NaN elsewhere), aligned to df's index."""
    out = pd.Series(np.nan, index=df.index)
    if "gmp_pct" not in df or "listing_gain_pct" not in df:
        return out
    sub = df[df["gmp_pct"].notna() & df["listing_gain_pct"].notna()]
    if "listing_date" in sub:
        sub = sub.sort_values("listing_date")
    if len(sub) >= MIN_ROWS_TO_FIT:
        out.loc[sub.index] = gmp_oof_forecast(sub).to_numpy()
    return out


def fit_hold_model(df: pd.DataFrame, horizon: str, folds: int = 5, min_n: int = HOLD_MIN_N) -> dict | None:
    """One horizon. Returns None when fewer than `min_n` IPOs have a return at that horizon."""
    col = f"ret_{horizon}_pct"
    if col not in df or df[col].notna().sum() < min_n:
        return None
    d = df[df[col].notna()].copy()
    if "listing_date" in d and d["listing_date"].notna().any():
        d = d.sort_values("listing_date")
    d["listing_fc"] = _oof_listing_forecast(df).reindex(d.index)
    d["long_raw"] = d["long_raw"] if "long_raw" in d else np.nan
    y, n = d[col].to_numpy(), len(d)
    edges = np.linspace(0, n, folds + 1).astype(int)
    oof_avg = np.full(n, np.nan)
    for k in range(folds):
        te = np.zeros(n, bool)
        te[edges[k]:edges[k + 1]] = True
        oof_avg[te] = np.median(y[~te])
    feats = ["listing_fc", "long_raw"]
    rows = d[feats].notna().all(axis=1).to_numpy()
    use_linear, linear_info = False, None
    if rows.sum() >= max(min_n, 60):
        dd, yy = d[rows], y[rows]
        m_ = len(dd)
        e2 = np.linspace(0, m_, folds + 1).astype(int)
        oof_lin, oof_av2 = np.full(m_, np.nan), np.full(m_, np.nan)
        for k in range(folds):
            te = np.zeros(m_, bool)
            te[e2[k]:e2[k + 1]] = True
            fit = _ridge_fit(dd[feats].to_numpy()[~te], yy[~te])
            oof_lin[te], oof_av2[te] = _ridge_predict(fit, dd[feats].to_numpy()[te]), np.median(yy[~te])
        diff = np.abs(oof_lin - yy) - np.abs(oof_av2 - yy)  # negative = the model is closer
        rng = np.random.default_rng(0)
        boots = [rng.choice(diff, len(diff)).mean() for _ in range(1000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        linear_info = {"rows": int(m_), "mae_model": float(np.abs(oof_lin - yy).mean()), "mae_average": float(np.abs(oof_av2 - yy).mean()), "change_ci": [float(lo), float(hi)]}
        use_linear = bool(hi < 0)
    if use_linear:
        rows_idx = np.where(rows)[0]
        oof_use = np.full(n, np.nan)
        oof_use[rows_idx] = oof_lin
        resid = (y - oof_use)[rows_idx]
        fit = _ridge_fit(d[feats].to_numpy()[rows], y[rows])
        extra = {"model": {**fit, "features": feats, "lo": d.loc[rows, feats].quantile(0.05).tolist(), "hi": d.loc[rows, feats].quantile(0.95).tolist(),
                           "mean": d.loc[rows, feats].mean().tolist()}}
        mae = float(np.abs(resid).mean())
    else:
        resid, extra = y - oof_avg, {}
        mae = float(np.abs(resid).mean())
    est = int(d["price_estimated"].sum()) if "price_estimated" in d else 0
    return {"horizon": horizon, "n": int(n), "basis": "model" if use_linear else "average", "median": float(np.median(y)), "mean": float(y.mean()),
            "pct_positive": float((y > 0).mean() * 100), "p10": float(np.percentile(resid, 10)), "p90": float(np.percentile(resid, 90)), "mae": mae,
            "mae_average": float(np.abs(y - oof_avg).mean()), "model_test": linear_info, "estimated_rows": est, **extra}


def fit_hold_models(df: pd.DataFrame) -> dict | None:
    out = {h: m for h in HOLD_HORIZONS if (m := fit_hold_model(df, h))}
    return out or None


def predict_hold(hold_models: dict | None, listing_fc: float | None = None, long_raw: float | None = None) -> dict:
    """{horizon: {"point", "low", "high", "n", "basis", "pct_positive", "estimated_rows", "mae"}} for each fitted horizon (empty if none)."""
    res = {}
    for h, m in (hold_models or {}).items():
        point, basis = m["median"], "average"
        if m["basis"] == "model" and "model" in m and listing_fc is not None and listing_fc == listing_fc:
            mm = m["model"]
            lf = float(np.clip(listing_fc, mm["lo"][0], mm["hi"][0]))
            lr = float(np.clip(long_raw if long_raw is not None and long_raw == long_raw else mm["mean"][1], mm["lo"][1], mm["hi"][1]))
            point, basis = float(_ridge_predict(mm, np.array([[lf, lr]]))[0]), "model"
        res[h] = {"point": point, "low": point + m["p10"], "high": point + m["p90"], "n": m["n"], "basis": basis, "pct_positive": m["pct_positive"],
                  "estimated_rows": m.get("estimated_rows", 0), "mae": m["mae"], "mae_average": m["mae_average"]}
    return res


def gmp_oof_forecast(d: pd.DataFrame, folds: int = 5) -> pd.Series:
    """Out-of-fold GMP-anchored forecasts (time-ordered contiguous folds) for rows that have a GMP; the same scheme `fit_gmp_model` measures itself with."""
    d = d.reset_index(drop=True)
    n = len(d)
    edges = np.linspace(0, n, folds + 1).astype(int)
    oof = pd.Series(np.nan, index=d.index)
    for k in range(folds):
        te = np.zeros(n, bool)
        te[edges[k]:edges[k + 1]] = True
        oof[te] = _gmp_predict_rows(_fit_gmp_core(d[~te]), d[te])
    return oof


def reconciliation_check(df_scored: pd.DataFrame) -> dict | None:
    """Does making the verdict agree with the forecast help? Uses only out-of-fold forecasts, on IPOs with a GMP and a known result.
    Compares the favourable listing-day calls before and after `report.reconcile_verdict`, and counts contradictions (a favourable call beside a forecast
    under the favourable floor). Returns None when there is too little data."""
    from .report import FORECAST_FAVOURABLE_MIN, reconcile_verdict

    if "gmp_pct" not in df_scored or "verdict" not in df_scored:
        return None
    d = df_scored[df_scored["gmp_pct"].notna() & df_scored["listing_gain_pct"].notna()].sort_values("listing_date").reset_index(drop=True) if "listing_date" in df_scored \
        else df_scored[df_scored["gmp_pct"].notna() & df_scored["listing_gain_pct"].notna()].reset_index(drop=True)
    if len(d) < MIN_ROWS_TO_FIT:
        return None
    d["fc"] = gmp_oof_forecast(d)
    d["after"] = [reconcile_verdict(v, f, pd.notna(t), "gmp")[0] for v, f, t in zip(d["verdict"], d["fc"], _col(d, "total_x"))]
    fav = ("APPLY", "LEAN APPLY")

    def stats(mask):
        g = d.loc[mask, "listing_gain_pct"]
        return {"n": int(len(g)), "gained_pct": float((g > 0).mean() * 100) if len(g) else None, "mean_gain": float(g.mean()) if len(g) else None,
                "lost_over_5_pct": float((g < -5).mean() * 100) if len(g) else None}
    return {"n": int(len(d)), "changed": int((d["verdict"] != d["after"]).sum()),
            "before": stats(d["verdict"].isin(fav)), "after": stats(d["after"].isin(fav)),
            "contradictions_before": int((d["verdict"].isin(fav) & (d["fc"] < FORECAST_FAVOURABLE_MIN)).sum()),
            "contradictions_after": int((d["after"].isin(fav) & (d["fc"] < FORECAST_FAVOURABLE_MIN)).sum())}


def forecast_report(df_scored: pd.DataFrame, train_frac: float = 0.6) -> dict | None:
    """Train on the older IPOs, then measure on the newest ones the fit never saw. Returns None if there is not enough data."""
    train, test = time_split(df_scored, train_frac)
    if len(train) < MIN_ROWS_TO_FIT or len(test) < 10:
        return None
    m = fit_gain_model(train)
    Xt = forecast_features(test)[m["features"]]
    pred = _predict_core({k: m[k] for k in ("mu", "sd", "beta", "intercept", "lo", "hi") if k in m} | {"cols": m["features"]}, Xt)
    y = test["listing_gain_pct"]
    out = {"train_n": len(train), "test_n": len(test), "features": m["features"], "model": accuracy(pred, y),
           "mean_only": accuracy(pd.Series(float(train["listing_gain_pct"].mean()), index=test.index), y),
           "gmp": accuracy(test["gmp_pct"], y) if "gmp_pct" in test and test["gmp_pct"].notna().sum() >= 5 else None,
           "spread_sd": float(y.std())}
    try:
        gm = fit_gmp_model(train)
        tg = test[test["gmp_pct"].notna()].copy() if "gmp_pct" in test else test.iloc[0:0]
        if len(tg) >= 10:
            out["gmp_model"] = {"train_n": gm["n_train"], "test_n": int(len(tg)), "model": accuracy(pd.Series(_gmp_predict_rows(gm, tg), index=tg.index), tg["listing_gain_pct"]),
                                "gmp_raw": accuracy(tg["gmp_pct"], tg["listing_gain_pct"]), "median": accuracy(pd.Series(float(train["listing_gain_pct"].median()), index=tg.index), tg["listing_gain_pct"])}
    except ValueError:
        pass
    return out
