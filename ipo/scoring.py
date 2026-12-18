"""Transparent IPO scoring engine.

Design rules
------------
* Every sub-factor maps an input to 0-100 with a simple, documented piecewise-linear
  rule (`lin`). No black boxes: each score comes with a one-line explanation.
* Unknown inputs are never guessed. A category is scored from the sub-factors that
  ARE known, and `coverage` reports how much of the total weight was knowable.
* Two horizons use different category weights: "listing" (demand/mood heavy) and
  "long_term" (fundamentals heavy).
* Red flags can cap the score regardless of the average ("hard" or "soft" caps).
* Subscription numbers are discounted before the issue closes, because QIBs bid
  mostly on the last day.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Callable

from .config import load_config
from .schema import CATEGORIES, FIELD_BY_KEY

# ----------------------------------------------------------------------------- helpers


def lin(x, bad, good):
    """0 at `bad`, 100 at `good`, linear in between, clipped. Works when bad > good."""
    if x is None:
        return None
    if bad == good:
        return 50.0
    t = (x - bad) / (good - bad)
    return max(0.0, min(1.0, t)) * 100.0


def loglin(x, bad_x, good_x):
    """Like lin, but on a log10 scale (for subscription multiples)."""
    if x is None:
        return None
    if x <= 0:
        return 0.0
    return lin(math.log10(max(x, 0.01)), math.log10(bad_x), math.log10(good_x))


def _g(d: dict, k: str):
    v = d.get(k)
    return None if v is None else v


def derived(d: dict) -> dict:
    """Quantities computed from inputs."""
    out: dict = {}
    fresh, ofs = _g(d, "fresh_issue_cr"), _g(d, "ofs_cr")
    if fresh is not None and ofs is not None and fresh + ofs > 0:
        out["ofs_pct"] = 100.0 * ofs / (fresh + ofs)
    pe, ppe = _g(d, "ipo_pe"), _g(d, "peer_median_pe")
    if pe and ppe and pe > 0 and ppe > 0:
        out["pe_premium_pct"] = 100.0 * (pe / ppe - 1.0)
    pat = _g(d, "pat_cagr_3y")
    if pe and pe > 0 and pat and pat > 0:
        out["peg"] = pe / pat
    ev, pev = _g(d, "ipo_ev_sales"), _g(d, "peer_ev_sales")
    if ev and pev and ev > 0 and pev > 0:
        out["evs_premium_pct"] = 100.0 * (ev / pev - 1.0)
    return out


@dataclass
class Sub:
    score: float | None
    note: str = ""
    conf: float = 1.0  # multiplies the sub-factor weight (used for live subscription)


@dataclass
class SubDef:
    key: str
    label: str
    weight: float
    needs: tuple
    fn: Callable[[dict, dict, dict], Sub]


def _fmt(x, nd=1):
    return f"{x:.{nd}f}"


# ----------------------------------------------------------------------------- sub-factors


def _scale_sub(field_key, label):
    def fn(d, dv, cfg):
        v = _g(d, field_key)
        if v is None:
            return Sub(None)
        return Sub(lin(v, 1, 10), f"{label}: {v}/10")
    return fn


def _simple(field_key, label, bad, good, unit="", nd=1):
    def fn(d, dv, cfg):
        v = _g(d, field_key)
        if v is None:
            return Sub(None)
        s = lin(v, bad, good)
        return Sub(s, f"{label} {_fmt(v, nd)}{unit}")
    return fn


def _pe_rel(d, dv, cfg):
    p = dv.get("pe_premium_pct")
    if p is None:
        return Sub(None)
    word = "premium" if p >= 0 else "discount"
    return Sub(lin(p, 60, -25), f"P/E {_fmt(d['ipo_pe'])}x vs peers {_fmt(d['peer_median_pe'])}x ({_fmt(abs(p),0)}% {word})")


def _peg(d, dv, cfg):
    g = dv.get("peg")
    if g is None:
        return Sub(None)
    return Sub(lin(g, 3.0, 0.8), f"PEG {_fmt(g, 2)} (P/E ÷ PAT CAGR)")


def _evs_rel(d, dv, cfg):
    p = dv.get("evs_premium_pct")
    if p is None:
        return Sub(None)
    word = "premium" if p >= 0 else "discount"
    return Sub(lin(p, 80, -30), f"EV/Sales {_fmt(d['ipo_ev_sales'])}x vs peers {_fmt(d['peer_ev_sales'])}x ({_fmt(abs(p),0)}% {word})")


def _ofs(d, dv, cfg):
    p = dv.get("ofs_pct")
    if p is None:
        return Sub(None)
    return Sub(lin(p, 100, 0), f"{_fmt(p,0)}% of the issue is OFS (money to sellers, not the company)")


def _promoter_sell(d, dv, cfg):
    return _simple("promoter_sell_pct", "Promoters selling", 60, 0, "% of their holding", 0)(d, dv, cfg)


def _promoter_hold(d, dv, cfg):
    return _simple("post_issue_promoter_holding", "Promoter holding after IPO", 35, 75, "%", 0)(d, dv, cfg)


def _weak_use(d, dv, cfg):
    v = _g(d, "weak_use_pct")
    if v is None:
        return Sub(None)
    if d.get("fresh_issue_cr") == 0:
        return Sub(None)
    return Sub(lin(v, 80, 10), f"{_fmt(v,0)}% of fresh issue is debt repayment / general corporate use")


def _stepup(d, dv, cfg):
    return _simple("preipo_stepup_x", "IPO price vs last pre-IPO round", 5, 1, "x", 1)(d, dv, cfg)


def _pevc(d, dv, cfg):
    return _simple("pevc_share_of_ofs", "PE/VC share of OFS", 100, 0, "%", 0)(d, dv, cfg)


def _clean_record(d, dv, cfg):
    crim = _g(d, "promoter_criminal_cases")
    sebi = _g(d, "sebi_action_promoter")
    aud = _g(d, "auditor_qualification")
    known = [x for x in (crim, sebi, aud) if x is not None]
    if not known:
        return Sub(None)
    bad = []
    if crim:
        bad.append(f"{int(crim)} criminal case(s)")
    if sebi:
        bad.append("regulatory action")
    if aud:
        bad.append("auditor qualification")
    if bad:
        return Sub(0.0, "Problem record: " + ", ".join(bad))
    return Sub(100.0 if len(known) == 3 else 80.0, "No criminal cases / regulatory action / audit qualification reported")


def _litigation(d, dv, cfg):
    return _simple("litigation_pct_networth", "Material litigation", 25, 0, "% of net worth", 1)(d, dv, cfg)


def _rpt(d, dv, cfg):
    return _simple("rpt_pct_revenue", "Related-party transactions", 20, 0, "% of revenue", 1)(d, dv, cfg)


def _pledge(d, dv, cfg):
    return _simple("promoter_pledge_pct", "Promoter pledge", 30, 0, "%", 0)(d, dv, cfg)


def _aud_changes(d, dv, cfg):
    v = _g(d, "auditor_changes_3y")
    if v is None:
        return Sub(None)
    return Sub(lin(v, 3, 0), f"{int(v)} auditor change(s) in 3 yrs")


def _exits(d, dv, cfg):
    v = _g(d, "mgmt_exits_12m")
    if v is None:
        return Sub(None)
    return Sub(lin(v, 4, 0), f"{int(v)} key management exit(s) in 12 months")


def _news(d, dv, cfg):
    v = _g(d, "news_gov_severity")
    if v is None:
        return Sub(None)
    return Sub(lin(v, 6, 0), f"Governance news severity {_fmt(v,0)}/10")


def _sub_conf(d, cfg) -> tuple[float, str]:
    table = cfg["live_sub_confidence"]
    if d.get("subs_final"):
        return table["final"], "final"
    day = d.get("issue_day")
    if day is None:
        return table["unknown"], "issue day unknown"
    return table.get(str(int(day)), table["unknown"]), f"day {int(day)}, not final"


def _anchor(d, dv, cfg):
    parts, notes = [], []
    m = _g(d, "anchor_marquee_share")
    if m is not None:
        parts.append(lin(m, 10, 60))
        notes.append(f"{_fmt(m,0)}% of anchor money from marquee investors")
    q = _g(d, "anchor_quality_view")
    if q is not None:
        parts.append(lin(q, 1, 10))
        notes.append(f"your anchor-quality view {q}/10")
    if not parts:
        return Sub(None)
    return Sub(sum(parts) / len(parts), "; ".join(notes))


def _subscription(field_key, label, bad_x, good_x):
    def fn(d, dv, cfg):
        v = _g(d, field_key)
        if v is None:
            return Sub(None)
        conf, state = _sub_conf(d, cfg)
        if conf <= 0:
            return Sub(None, f"{label} {_fmt(v,1)}x ignored ({state}: too early to mean much)")
        note = f"{label} {_fmt(v,1)}x ({state})"
        return Sub(loglin(v, bad_x, good_x), note, conf)
    return fn


def _nifty(d, dv, cfg):
    return _simple("nifty_30d_return", "Nifty 30-day", -5, 5, "%", 1)(d, dv, cfg)


def _vix(d, dv, cfg):
    return _simple("india_vix", "India VIX", 22, 12, "", 1)(d, dv, cfg)


def _recent_ipo(d, dv, cfg):
    return _simple("recent_ipo_avg_listing_gain", "Recent IPO avg listing gain", -5, 20, "%", 1)(d, dv, cfg)


def _gmp(d, dv, cfg):
    return _simple("gmp_pct", "GMP", -5, 30, "% of price band", 1)(d, dv, cfg)


def _lockin(d, dv, cfg):
    return _simple("lockin_overhang_6m_pct", "Shares unlocking within 6 months", 40, 0, "%", 0)(d, dv, cfg)


def _size(d, dv, cfg):
    v = _g(d, "issue_size_cr")
    if v is None or v <= 0:
        return Sub(None)
    return Sub(lin(math.log10(v), math.log10(6000), math.log10(150)),
               f"Issue size ₹{_fmt(v,0)} cr (smaller issues are easier to oversubscribe)")


CATEGORY_SUBS: dict[str, list[SubDef]] = {
    "business": [
        SubDef("industry", "Industry view", 25, ("industry_view",), _scale_sub("industry_view", "Industry view")),
        SubDef("moat", "Moat", 20, ("moat_view",), _scale_sub("moat_view", "Moat")),
        SubDef("mgmt", "Management", 20, ("mgmt_view",), _scale_sub("mgmt_view", "Management")),
        SubDef("sentiment", "Sector sentiment", 15, ("sector_sentiment",), _scale_sub("sector_sentiment", "Sector sentiment")),
        SubDef("gut", "Gut conviction", 20, ("gut_conviction",), _scale_sub("gut_conviction", "Gut conviction")),
    ],
    "financials": [
        SubDef("rev", "Revenue growth", 15, ("rev_cagr_3y",), _simple("rev_cagr_3y", "Revenue CAGR", 0, 25, "%")),
        SubDef("pat", "Profit growth", 15, ("pat_cagr_3y",), _simple("pat_cagr_3y", "PAT CAGR", 0, 30, "%")),
        SubDef("ebitda", "EBITDA margin", 10, ("ebitda_margin",), _simple("ebitda_margin", "EBITDA margin", 5, 25, "%")),
        SubDef("roce", "ROCE", 20, ("roce",), _simple("roce", "ROCE", 8, 25, "%")),
        SubDef("de", "Leverage", 15, ("debt_equity",), _simple("debt_equity", "Debt/equity", 2.0, 0.2, "x", 2)),
        SubDef("icr", "Interest cover", 8, ("interest_coverage",), _simple("interest_coverage", "Interest cover", 1.5, 6, "x")),
        SubDef("cash", "Cash conversion", 15, ("cfo_to_pat",), _simple("cfo_to_pat", "CFO/PAT", 0.3, 1.0, "x", 2)),
        SubDef("conc", "Customer concentration", 7, ("customer_conc_top5",), _simple("customer_conc_top5", "Top-5 customers", 60, 10, "% of revenue", 0)),
    ],
    "valuation": [
        SubDef("pe", "P/E vs peers", 45, ("ipo_pe", "peer_median_pe"), _pe_rel),
        SubDef("peg", "Growth-adjusted P/E", 25, ("ipo_pe", "pat_cagr_3y"), _peg),
        SubDef("evs", "EV/Sales vs peers", 30, ("ipo_ev_sales", "peer_ev_sales"), _evs_rel),
    ],
    "offer": [
        SubDef("ofs", "OFS share", 25, ("fresh_issue_cr", "ofs_cr"), _ofs),
        SubDef("psell", "Promoter selling", 20, ("promoter_sell_pct",), _promoter_sell),
        SubDef("phold", "Promoter stake after IPO", 15, ("post_issue_promoter_holding",), _promoter_hold),
        SubDef("weak", "Use of proceeds", 20, ("weak_use_pct",), _weak_use),
        SubDef("stepup", "Pre-IPO step-up", 10, ("preipo_stepup_x",), _stepup),
        SubDef("pevc", "PE/VC exit", 10, ("pevc_share_of_ofs",), _pevc),
    ],
    "governance": [
        SubDef("record", "Clean record", 30, ("promoter_criminal_cases", "sebi_action_promoter", "auditor_qualification"), _clean_record),
        SubDef("lit", "Litigation", 15, ("litigation_pct_networth",), _litigation),
        SubDef("rpt", "Related-party dealings", 10, ("rpt_pct_revenue",), _rpt),
        SubDef("pledge", "Promoter pledge", 7, ("promoter_pledge_pct",), _pledge),
        SubDef("audch", "Auditor changes", 8, ("auditor_changes_3y",), _aud_changes),
        SubDef("exits", "Management exits", 5, ("mgmt_exits_12m",), _exits),
        SubDef("news", "Governance news", 25, ("news_gov_severity",), _news),
    ],
    "demand": [
        SubDef("anchor", "Anchor quality", 30, ("anchor_marquee_share", "anchor_quality_view"), _anchor),
        SubDef("qib", "QIB subscription", 30, ("qib_x",), _subscription("qib_x", "QIB", 1, 50)),
        SubDef("nii", "NII subscription", 15, ("nii_x",), _subscription("nii_x", "NII", 1, 60)),
        SubDef("retail", "Retail subscription", 10, ("retail_x",), _subscription("retail_x", "Retail", 1, 20)),
    ],
    "market": [
        SubDef("nifty", "Nifty trend", 35, ("nifty_30d_return",), _nifty),
        SubDef("vix", "Volatility (VIX)", 25, ("india_vix",), _vix),
        SubDef("recent", "Recent IPO listings", 40, ("recent_ipo_avg_listing_gain",), _recent_ipo),
    ],
    "gmp": [SubDef("gmp", "GMP", 100, ("gmp_pct",), _gmp)],
    "buzz": [
        SubDef("sent", "Buzz sentiment", 60, ("buzz_sentiment",), _simple("buzz_sentiment", "Net buzz sentiment", -40, 60, "", 0)),
        SubDef("vol", "Buzz attention", 40, ("buzz_volume",), _simple("buzz_volume", "Attention index", 1, 7, "/10", 1)),
    ],
    "supply": [
        SubDef("lock", "Lock-in overhang", 50, ("lockin_overhang_6m_pct",), _lockin),
        SubDef("size", "Issue size", 50, ("issue_size_cr",), _size),
    ],
}

# ----------------------------------------------------------------------------- flags


def find_flags(d: dict, dv: dict, cfg: dict) -> list[dict]:
    """Red flags. level: hard (cap), soft (cap), info (display only)."""
    fl: list[dict] = []

    def add(level, msg):
        fl.append({"level": level, "message": msg})

    if (d.get("promoter_criminal_cases") or 0) > 0:
        add("hard", f"{int(d['promoter_criminal_cases'])} criminal case(s) against promoters/directors")
    if d.get("sebi_action_promoter"):
        add("hard", "Regulatory (SEBI/other) action on the company or promoters")
    if d.get("auditor_qualification"):
        add("hard", "Auditor qualification / adverse remark on the financials")
    if d.get("human_red_flag"):
        add("hard", "You flagged a dealbreaker concern")
    sev = d.get("news_gov_severity")
    if sev is not None and sev >= 9:
        add("hard", f"Severe governance news (severity {sev:.0f}/10)")
    elif sev is not None and sev >= 6:
        add("soft", f"Notable governance news (severity {sev:.0f}/10)")

    cfo = d.get("cfo_to_pat")
    if cfo is not None and cfo < 0 and not d.get("latest_year_loss"):
        add("soft", "Reports profits but operating cash flow is negative")
    prem, pat = dv.get("pe_premium_pct"), d.get("pat_cagr_3y")
    if prem is not None and prem > 100 and (pat is None or pat < 25):
        add("soft", f"P/E is {prem:.0f}% above peers without exceptional growth to justify it")
    ofs = dv.get("ofs_pct")
    if ofs is not None and ofs > 80:
        # An OFS-heavy issue is only a red flag when insiders are really exiting (or we can't tell who is selling).
        ps, pe = d.get("promoter_sell_pct"), d.get("pevc_share_of_ofs")
        if ps is None and pe is None:
            add("soft", f"{ofs:.0f}% of the issue is OFS and the seller split is unknown: check who is exiting")
        elif (ps is not None and ps > 30) or (pe is not None and pe > 50):
            add("soft", f"Mostly an exit: {ofs:.0f}% OFS, with promoters selling {ps if ps is not None else '?'}% of their stake / PE-VC {pe if pe is not None else '?'}% of the OFS")
    if (d.get("weak_use_pct") or 0) > 70 and d.get("fresh_issue_cr", 1) != 0:
        add("soft", f"{d['weak_use_pct']:.0f}% of fresh issue goes to debt repayment / general corporate use")
    if d.get("latest_year_loss") and (d.get("debt_equity") or 0) > 1.5:
        add("soft", "Loss-making and highly leveraged")
    conf, _ = _sub_conf(d, cfg)
    qib, retail = d.get("qib_x"), d.get("retail_x")
    if d.get("subs_final") and qib is not None and qib < 1.0:
        add("soft", f"QIBs undersubscribed ({qib:.1f}x) on a closed issue")
    if d.get("subs_final") and qib is not None and retail is not None and retail > 5 and retail > 5 * max(qib, 0.1):
        add("info", "Retail-driven hype: retail demand far exceeds institutional demand")
    if conf < 1.0 and (qib is not None or d.get("nii_x") is not None):
        add("info", "Issue is still open: subscription figures are discounted; QIBs mostly bid on the last day")
    gmp = d.get("gmp_pct")
    if gmp is not None and gmp > 25 and conf < 1.0:
        add("info", "High GMP on an open issue: GMP is unofficial and has often been wrong")
    return fl


# ----------------------------------------------------------------------------- engine


@dataclass
class CategoryResult:
    key: str
    label: str
    score: float | None
    coverage: float
    subs: list[dict] = field(default_factory=list)


@dataclass
class HorizonResult:
    horizon: str
    raw_score: float | None
    score: float | None
    coverage: float
    verdict: str
    cap_applied: str | None
    top_positives: list[dict]
    top_negatives: list[dict]
    missing: list[dict]
    adj_score: float | None = None  # raw score pulled toward 50 when data coverage is thin
    confidence: str = ""  # Low / Medium / High
    verdict_by_score: str | None = None  # set only when the forecast changed the verdict: what the score alone said
    forecast_note: str | None = None  # plain-words reason for that change


@dataclass
class ScoreResult:
    categories: dict[str, CategoryResult]
    horizons: dict[str, HorizonResult]
    flags: list[dict]
    derived: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _score_categories(d: dict, dv: dict, cfg: dict) -> dict[str, CategoryResult]:
    out: dict[str, CategoryResult] = {}
    for cat, subs in CATEGORY_SUBS.items():
        rows, wsum_all, wsum_av, acc = [], 0.0, 0.0, 0.0
        for sd in subs:
            r = sd.fn(d, dv, cfg)
            wsum_all += sd.weight
            eff_w = sd.weight * r.conf
            if r.score is not None and eff_w > 0:
                wsum_av += eff_w
                acc += eff_w * r.score
            rows.append({"key": sd.key, "label": sd.label, "score": r.score, "weight": sd.weight,
                         "eff_weight": eff_w if r.score is not None else 0.0, "note": r.note, "needs": sd.needs,
                         "conf": r.conf})
        score = acc / wsum_av if wsum_av > 0 else None
        # loss-making companies cannot score above 45 on financial health
        if cat == "financials" and score is not None and d.get("latest_year_loss"):
            score = min(score, 45.0)
            rows.append({"key": "loss_cap", "label": "Loss-making cap", "score": None, "weight": 0, "eff_weight": 0,
                         "note": "Financial health capped at 45 because latest year is loss-making", "needs": (), "conf": 1})
        cov = (wsum_av / wsum_all) if wsum_all else 0.0
        out[cat] = CategoryResult(cat, CATEGORIES[cat], score, min(cov, 1.0), rows)
    return out


def _not_applicable(cat: str, sub_key: str, d: dict, cats: dict) -> bool:
    """Don't nag for an input that wouldn't change anything (e.g. EV/Sales when a P/E comparison already exists)."""
    if cat == "valuation":
        scored = {s["key"] for s in cats["valuation"].subs if s["score"] is not None}
        if sub_key == "evs" and "pe" in scored:
            return True
        if sub_key in ("pe", "peg") and d.get("latest_year_loss"):
            return True
    return False


def _verdict(score, coverage, cfg) -> str:
    v = cfg["verdict"]
    if score is None or coverage < cfg["min_coverage"]:
        return "INSUFFICIENT DATA"
    if score >= v["apply"]:
        return "APPLY"
    if score >= v["lean_apply"]:
        return "LEAN APPLY"
    if score >= v["neutral"]:
        return "NEUTRAL"
    return "AVOID"


def score_ipo(d: dict, cfg: dict | None = None) -> ScoreResult:
    cfg = cfg or load_config()
    d = {k: v for k, v in d.items() if v is not None}
    dv = derived(d)
    cats = _score_categories(d, dv, cfg)
    flags = find_flags(d, dv, cfg)
    vol = d.get("buzz_volume")
    if vol is not None and vol >= 7:
        weak = [lbl for c, lbl in (("financials", "fundamentals"), ("valuation", "valuation")) if cats[c].score is not None and cats[c].score < 45]
        if weak:
            flags.append({"level": "info", "message": f"High buzz but weak {' and '.join(weak)}: hype risk"})
    cap = None
    if any(f["level"] == "hard" for f in flags):
        cap = ("hard", cfg["caps"]["hard"])
    elif any(f["level"] == "soft" for f in flags):
        cap = ("soft", cfg["caps"]["soft"])

    horizons: dict[str, HorizonResult] = {}
    for hz, weights in cfg["category_weights"].items():
        tot_w = sum(weights.values()) or 1.0
        avail = {c: w for c, w in weights.items() if w > 0 and cats[c].score is not None}
        aw = sum(avail.values())
        raw = sum(w * cats[c].score for c, w in avail.items()) / aw if aw else None
        cov = sum(w * cats[c].coverage for c, w in weights.items()) / tot_w

        contribs, missing = [], []
        for c, w in weights.items():
            if w <= 0:
                continue
            cat = cats[c]
            sub_tot = sum(s["weight"] for s in cat.subs if s["weight"] > 0) or 1.0
            sub_av = sum(s["eff_weight"] for s in cat.subs) or 0.0
            for s in cat.subs:
                if s["score"] is not None and aw and sub_av:
                    eff = (w / aw) * (s["eff_weight"] / sub_av)
                    contribs.append({"category": c, "label": s["label"], "note": s["note"],
                                     "score": s["score"], "impact": eff * (s["score"] - 50.0)})
                elif s["score"] is None and s["weight"] > 0 and not _not_applicable(c, s["key"], d, cats):
                    miss = [n for n in s["needs"] if d.get(n) is None]
                    if miss:
                        missing.append({"field": miss[0], "label": FIELD_BY_KEY[miss[0]].label if miss[0] in FIELD_BY_KEY else miss[0],
                                        "category": c, "importance": w * s["weight"] / sub_tot,
                                        "reason": s["label"]})
        # dedupe missing by field keeping the highest importance
        best: dict[str, dict] = {}
        for m in missing:
            if m["field"] not in best or m["importance"] > best[m["field"]]["importance"]:
                best[m["field"]] = m
        missing_sorted = sorted(best.values(), key=lambda m: -m["importance"])
        contribs.sort(key=lambda c: -c["impact"])
        pos = [c for c in contribs if c["impact"] > 0][:4]
        neg = [c for c in reversed(contribs) if c["impact"] < 0][:4]

        # Thin data -> pull the score toward neutral (50) so a verdict never claims more than the data supports.
        full = cfg.get("full_confidence_coverage", 0.7)
        adj = raw
        if raw is not None and full > 0:
            adj = 50.0 + (raw - 50.0) * min(1.0, cov / full)
        final, cap_applied = adj, None
        if adj is not None and cap is not None and adj > cap[1]:
            final, cap_applied = float(cap[1]), cap[0]
        confidence = "High" if cov >= full else ("Medium" if cov >= 0.4 else "Low")
        horizons[hz] = HorizonResult(hz, raw, final, cov, _verdict(final, cov, cfg), cap_applied, pos, neg, missing_sorted,
                                     adj_score=adj, confidence=confidence)

    return ScoreResult(cats, horizons, flags, dv)
