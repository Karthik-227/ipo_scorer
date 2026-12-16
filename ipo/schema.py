"""Single source of truth for every input the scorer understands.

The Streamlit forms, the chatbot tool schema and the scoring engine all read
this list, so adding a field here makes it appear everywhere.

Convention: a field that is absent from the IPO dict (or None) means UNKNOWN.
The scorer never guesses a value; unknown inputs lower the confidence instead.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CATEGORIES = {
    "business": "Business & your view",
    "financials": "Financial health",
    "valuation": "Valuation",
    "offer": "Offer structure",
    "governance": "Promoters & governance",
    "demand": "Demand (anchors & subscription)",
    "market": "Market mood",
    "gmp": "Grey market premium",
    "buzz": "Market buzz",
    "supply": "Supply & overhang",
}


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    category: str  # a CATEGORIES key, or "identity"
    kind: str  # num | int | bool | scale | text | choice
    help: str = ""
    unit: str = ""
    lo: float | None = None
    hi: float | None = None
    choices: tuple = ()
    source: str = "manual"  # human | prospectus | exchange | news | market


F = Field
FIELDS: list[Field] = [
    # ---- identity (not scored, but used for context / time-awareness) ----
    F("name", "IPO / company name", "identity", "text"),
    F("board", "Board", "identity", "choice", choices=("Mainboard", "SME")),
    F("sector", "Sector / industry", "identity", "text"),
    F("issue_size_cr", "Issue size", "identity", "num", "Total issue size", "₹ cr", 0, None, source="prospectus"),
    F("price_band_high", "Upper price band", "identity", "num", "", "₹", 0, None, source="prospectus"),
    F("issue_day", "Issue day (1-3)", "identity", "int",
      "Which day of the bidding window you are looking at. QIBs bid mostly on the LAST day, so early-day QIB numbers are not meaningful.",
      "", 1, 3, source="exchange"),
    F("subs_final", "Subscription is final (issue closed)?", "identity", "bool", source="exchange"),

    # ---- business: YOUR judgement (things an AI cannot perceive) ----
    F("industry_view", "Your view of the industry (1-10; 10 = best)", "business", "scale",
      "Long-term attractiveness: growth runway, cyclicality, regulation, pricing power.", "", 1, 10, source="human"),
    F("moat_view", "Competitive moat / differentiation (1-10; 10 = best)", "business", "scale",
      "Brand, switching costs, scale, distribution, tech, licences.", "", 1, 10, source="human"),
    F("mgmt_view", "Management & promoter quality (1-10; 10 = best)", "business", "scale",
      "Track record, capital allocation, reputation, skin in the game.", "", 1, 10, source="human"),
    F("sector_sentiment", "Current sector sentiment (1-10; 10 = best)", "business", "scale",
      "How hot is this sector with investors RIGHT NOW (affects listing more than long-term).", "", 1, 10, source="human"),
    F("gut_conviction", "Overall gut conviction (1-10; 10 = best)", "business", "scale",
      "Anything you sense that the numbers do not capture: product reviews, channel checks, industry contacts.", "", 1, 10, source="human"),
    F("human_red_flag", "You have a dealbreaker concern?", "business", "bool",
      "Tick if you know something serious (it hard-caps the verdict).", source="human"),
    F("human_notes", "Your notes", "business", "text", source="human"),

    # ---- financials (from prospectus; restated numbers) ----
    F("rev_cagr_3y", "Revenue CAGR (3 yr)", "financials", "num", "", "%", -100, 500, source="prospectus"),
    F("pat_cagr_3y", "PAT CAGR (3 yr)", "financials", "num", "", "%", -100, 1000, source="prospectus"),
    F("ebitda_margin", "EBITDA margin (latest FY)", "financials", "num", "Compare with the sector; thresholds are generic.", "%", -100, 100, source="prospectus"),
    F("roce", "ROCE (latest FY)", "financials", "num", "", "%", -100, 200, source="prospectus"),
    F("debt_equity", "Debt / equity", "financials", "num", "", "x", 0, 50, source="prospectus"),
    F("interest_coverage", "Interest coverage (EBIT / interest)", "financials", "num", "", "x", -50, 500, source="prospectus"),
    F("cfo_to_pat", "Operating cash flow / PAT (3-yr avg)", "financials", "num",
      "Near 1.0 = profits turn into cash. Negative while reporting profit is a red flag.", "x", -10, 10, source="prospectus"),
    F("customer_conc_top5", "Top-5 customer concentration", "financials", "num", "", "% of revenue", 0, 100, source="prospectus"),
    F("latest_year_loss", "Loss-making in latest FY?", "financials", "bool", source="prospectus"),

    # ---- valuation ----
    F("ipo_pe", "IPO P/E (post-issue, latest FY)", "valuation", "num", "Leave blank if loss-making.", "x", 0, 2000, source="prospectus"),
    F("peer_median_pe", "Listed-peer median P/E", "valuation", "num", "From the 'Basis for Offer Price' section.", "x", 0, 2000, source="prospectus"),
    F("ipo_ev_sales", "IPO EV / Sales", "valuation", "num", "Use for loss-making companies.", "x", 0, 500, source="prospectus"),
    F("peer_ev_sales", "Peer median EV / Sales", "valuation", "num", "", "x", 0, 500, source="prospectus"),

    # ---- offer structure ----
    F("fresh_issue_cr", "Fresh issue", "offer", "num", "Money that goes to the company.", "₹ cr", 0, None, source="prospectus"),
    F("ofs_cr", "Offer for sale (OFS)", "offer", "num", "Money that goes to selling shareholders.", "₹ cr", 0, None, source="prospectus"),
    F("promoter_sell_pct", "Promoters selling (% of their holding)", "offer", "num", "", "%", 0, 100, source="prospectus"),
    F("post_issue_promoter_holding", "Promoter holding after IPO", "offer", "num", "", "%", 0, 100, source="prospectus"),
    F("weak_use_pct", "Fresh issue going to debt repayment + 'general corporate purposes'", "offer", "num",
      "Growth capex is better than repaying debt or vague corporate use.", "% of fresh issue", 0, 100, source="prospectus"),
    F("preipo_stepup_x", "IPO price ÷ last pre-IPO round price", "offer", "num",
      "Large step-ups mean early investors are cashing out at a big markup.", "x", 0, 1000, source="prospectus"),
    F("pevc_share_of_ofs", "PE/VC share of the OFS", "offer", "num", "", "%", 0, 100, source="prospectus"),

    # ---- governance ----
    F("promoter_criminal_cases", "Criminal cases against promoters/directors", "governance", "int", "", "count", 0, 1000, source="prospectus"),
    F("sebi_action_promoter", "SEBI / regulatory action on promoters or company?", "governance", "bool", source="news"),
    F("auditor_qualification", "Auditor qualification / adverse remark on financials?", "governance", "bool", source="prospectus"),
    F("auditor_changes_3y", "Auditor changes (last 3 yrs)", "governance", "int", "", "count", 0, 20, source="prospectus"),
    F("rpt_pct_revenue", "Related-party transactions", "governance", "num", "", "% of revenue", 0, 100, source="prospectus"),
    F("promoter_pledge_pct", "Promoter shares pledged", "governance", "num", "", "%", 0, 100, source="prospectus"),
    F("litigation_pct_networth", "Material litigation as % of net worth", "governance", "num", "", "%", 0, 10000, source="prospectus"),
    F("mgmt_exits_12m", "Key management exits (last 12 months)", "governance", "int", "CFO / CEO / auditor resignations.", "count", 0, 50, source="news"),
    F("news_gov_severity", "Governance news severity (0-10)", "governance", "num",
      "Use the News tab to fetch headlines; 0 = nothing, 10 = fraud / probe.", "", 0, 10, source="news"),

    # ---- demand ----
    F("anchor_cr", "Anchor book size", "demand", "num", "", "₹ cr", 0, None, source="exchange"),
    F("anchor_marquee_share", "Share of anchor money from marquee investors", "demand", "num",
      "Use the Anchor tab to compute from the pasted anchor list.", "%", 0, 100, source="exchange"),
    F("anchor_quality_view", "Your view of anchor quality (1-10; 10 = best)", "demand", "scale", "", "", 1, 10, source="human"),
    F("qib_x", "QIB subscription", "demand", "num", "Institutional bids. The most informative demand signal, but only once final.", "x", 0, 10000, source="exchange"),
    F("nii_x", "NII / HNI subscription", "demand", "num", "", "x", 0, 10000, source="exchange"),
    F("retail_x", "Retail subscription", "demand", "num", "", "x", 0, 10000, source="exchange"),
    F("total_x", "Total subscription (x)", "demand", "num", "Overall subscription as shown on the exchange page. Used by the % forecast; the score itself uses the QIB / NII / retail figures above.", "x", 0, 10000, source="exchange"),

    # ---- market mood ----
    F("nifty_30d_return", "Nifty 30-day return", "market", "num", "Auto-fetch on the Market tab.", "%", -50, 50, source="market"),
    F("india_vix", "India VIX", "market", "num", "", "", 0, 100, source="market"),
    F("recent_ipo_avg_listing_gain", "Avg listing gain of recent IPOs (last ~10)", "market", "num", "", "%", -100, 500, source="human"),

    # ---- GMP ----
    F("gmp_pct", "GMP as % of upper price band", "gmp", "num", "GMP ÷ price band × 100. Unofficial and manipulable; the model weights it low.", "%", -100, 500, source="human"),

    # ---- buzz (auto: reviews, news stance, pasted posts) ----
    F("buzz_sentiment", "Buzz sentiment (net, -100 to +100)", "buzz", "num",
      "Net positive minus negative opinion across broker/member reviews, headlines and posts you pasted. Crude and gameable.", "", -100, 100, source="news"),
    F("buzz_volume", "Buzz attention (0-10)", "buzz", "num", "How much coverage the IPO is getting (log scale of headlines + pasted posts).", "", 0, 10, source="news"),

    # ---- supply ----
    F("lockin_overhang_6m_pct", "Shares unlocking within 6 months", "supply", "num", "% of post-issue equity held by pre-IPO / anchor holders freeing up.", "%", 0, 100, source="prospectus"),
]

FIELD_BY_KEY = {f.key: f for f in FIELDS}


def coerce(key: str, value: Any):
    """Validate/convert a raw value for `key`. Returns None for 'unknown'. Raises ValueError."""
    if key not in FIELD_BY_KEY:
        raise ValueError(f"unknown field '{key}'")
    f = FIELD_BY_KEY[key]
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    if f.kind == "text":
        return str(value)
    if f.kind == "choice":
        v = str(value)
        for c in f.choices:
            if c.lower() == v.lower():
                return c
        raise ValueError(f"{key} must be one of {f.choices}")
    if f.kind == "bool":
        if isinstance(value, bool):
            return value
        s = str(value).strip().lower()
        if s in ("true", "yes", "y", "1"):
            return True
        if s in ("false", "no", "n", "0"):
            return False
        raise ValueError(f"{key} must be true/false")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number, got {value!r}")
    if x != x or x in (float("inf"), float("-inf")):
        raise ValueError(f"{key} must be finite")
    if f.lo is not None and x < f.lo:
        raise ValueError(f"{key} must be >= {f.lo}")
    if f.hi is not None and x > f.hi:
        raise ValueError(f"{key} must be <= {f.hi}")
    if f.kind in ("int", "scale"):
        x = int(round(x))
    return x


def clean(raw: dict) -> tuple[dict, dict]:
    """Coerce a dict of raw values. Returns (accepted, errors)."""
    ok, errs = {}, {}
    for k, v in raw.items():
        try:
            ok[k] = coerce(k, v)
        except ValueError as e:
            errs[k] = str(e)
    return ok, errs
