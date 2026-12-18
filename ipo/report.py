"""Plain-language reporting on top of a ScoreResult: clean favourable / unfavourable lists and one final verdict.

Pure functions (no UI, no network) so they are easy to test.
"""
from __future__ import annotations

from .glossary import explain

FAV_MIN = 60.0   # a factor scoring at or above this is "favourable"
UNFAV_MAX = 40.0  # at or below this is "unfavourable"; in between is mixed / neutral

_LEVEL = {"APPLY": 3, "LEAN APPLY": 2, "NEUTRAL": 1, "AVOID": 0}


def _matters(cfg: dict, cat: str) -> str:
    lw, tw = cfg["category_weights"]["listing"], cfg["category_weights"]["long_term"]
    a = lw.get(cat, 0) / (sum(lw.values()) or 1)
    b = tw.get(cat, 0) / (sum(tw.values()) or 1)
    if a > 1.5 * b:
        return "listing day"
    if b > 1.5 * a:
        return "long term"
    return "both"


def factor_lists(result, cfg: dict) -> dict:
    """{"favourable": [...], "unfavourable": [...], "mixed": [...], "flags": [...], "unknown": [...]}.
    Each factor: {category, factor, note, score, matters, weight}. Sorted most important first."""
    fav, unfav, mixed = [], [], []
    for ckey, cat in result.categories.items():
        sub_tot = sum(s["weight"] for s in cat.subs if s["weight"] > 0) or 1.0
        cat_w = max(cfg["category_weights"]["listing"].get(ckey, 0), cfg["category_weights"]["long_term"].get(ckey, 0))
        for s in cat.subs:
            if s["score"] is None or s["weight"] <= 0:
                continue
            item = {"category": cat.label, "factor": s["label"], "note": s["note"], "score": round(s["score"]),
                    "matters": _matters(cfg, ckey), "weight": cat_w * s["weight"] / sub_tot, "explain": explain(ckey, s["key"])}
            (fav if s["score"] >= FAV_MIN else unfav if s["score"] <= UNFAV_MAX else mixed).append(item)
    key = lambda x: -(x["weight"] * abs(x["score"] - 50))
    fav.sort(key=key), unfav.sort(key=key), mixed.sort(key=key)
    flags = [f for f in result.flags if f["level"] in ("hard", "soft")]
    unknown = []
    seen = set()
    for hz in result.horizons.values():
        for m in hz.missing:
            if m["field"] not in seen:
                seen.add(m["field"])
                unknown.append(m)
    unknown.sort(key=lambda m: -m["importance"])
    return {"favourable": fav, "unfavourable": unfav, "mixed": mixed, "flags": flags, "unknown": unknown[:5],
            "info_flags": [f for f in result.flags if f["level"] == "info"]}


def grouped(items: list[dict]) -> list[tuple[str, list[str]]]:
    """Group factors by category for a compact list: [(category, [note, ...])], most important category first."""
    groups: dict[str, list[dict]] = {}
    for x in items:
        groups.setdefault(x["category"], []).append(x)
    ranked = sorted(groups.items(), key=lambda kv: -sum(i["weight"] * abs(i["score"] - 50) for i in kv[1]))
    return [(cat, [i["note"] for i in sorted(v, key=lambda i: -(i["weight"] * abs(i["score"] - 50)))]) for cat, v in ranked]


def grouped_detail(items: list[dict]) -> list[tuple[str, list[tuple[str, str]]]]:
    """Like grouped(), but each entry is (what we found, plain-words explanation of that factor)."""
    groups: dict[str, list[dict]] = {}
    for x in items:
        groups.setdefault(x["category"], []).append(x)
    ranked = sorted(groups.items(), key=lambda kv: -sum(i["weight"] * abs(i["score"] - 50) for i in kv[1]))
    return [(cat, [(i["note"], i["explain"]) for i in sorted(v, key=lambda i: -(i["weight"] * abs(i["score"] - 50)))]) for cat, v in ranked]


# ---------------------------------------------------------------------------------------------- keeping the verdict and the forecast consistent
# The listing-day verdict is built from a score; the forecast is a separate, calibrated number. They could disagree (a favourable verdict next to a negative
# forecast). Measured on 181 past IPOs with out-of-fold forecasts: forecast <= 0 -> only 33% gained at all (average -1.8%); 0 to 6% -> about a coin flip
# (average +1%, 14-19% fell more than 5%); 6 to 15% -> 88% gained (average +9 to +17%); over 15% -> 94-100% gained. So:
FORECAST_FAVOURABLE_MIN = 6.0   # below this the forecast does not support a favourable listing-day call
FORECAST_APPLY_MIN = 15.0       # a full APPLY needs at least this; above it, a lukewarm score is lifted a step
_FAV = ("APPLY", "LEAN APPLY")


def reconcile_verdict(verdict: str, point: float | None, uses_subscription: bool = False, path: str = "gmp", hard_cap: bool = False) -> tuple[str, str | None]:
    """The listing-day verdict after checking it against the forecast. Returns (verdict, plain-words reason or None when nothing changed).
    Downgrades apply whenever there is a forecast; upgrades only when the forecast is the GMP-based one and subscription numbers were available."""
    if point is None or hard_cap or verdict in ("INSUFFICIENT DATA", None):
        return verdict, None
    pt = f"{point:+.0f}%"
    if verdict in _FAV and point < FORECAST_FAVOURABLE_MIN:
        how = ("Past IPOs with a forecast at or below zero gained only about a third of the time" if point <= 0
               else f"Past IPOs forecast below +{FORECAST_FAVOURABLE_MIN:.0f}% were roughly a coin flip to gain at all")
        return "NEUTRAL", f"The score alone said {verdict}, but the forecast listing gain is only {pt}. {how}, so no listing-gain call is made."
    if verdict == "APPLY" and point < FORECAST_APPLY_MIN:
        return "LEAN APPLY", f"The score alone said APPLY, but the forecast listing gain is {pt}: a full APPLY needs about +{FORECAST_APPLY_MIN:.0f}% or more."
    if verdict in ("NEUTRAL", "AVOID") and point >= FORECAST_APPLY_MIN and uses_subscription and path == "gmp":
        up = "LEAN APPLY" if verdict == "NEUTRAL" else "NEUTRAL"
        return up, (f"The score alone said {verdict}, but grey-market premium and subscription point to a listing gain of {pt}, which past IPOs with such a forecast "
                    f"almost always delivered. Lifted one step.")
    return verdict, None


def reconcile(result, fcast: dict | None):
    """A copy of the score result whose listing-day verdict agrees with the forecast. Everything that shows or saves the verdict should use this copy.
    The score itself is untouched; the original verdict is kept in `verdict_by_score`."""
    import dataclasses

    L = result.horizons.get("listing")
    if L is None or not fcast:
        return result
    new, note = reconcile_verdict(L.verdict, fcast.get("point"), bool(fcast.get("uses_subscription")), fcast.get("path", "gmp"), L.cap_applied == "hard")
    if not note:
        return result
    L2 = dataclasses.replace(L, verdict=new, verdict_by_score=L.verdict, forecast_note=note)
    return dataclasses.replace(result, horizons={**result.horizons, "listing": L2})


def final_verdict(result, cfg: dict, d: dict | None = None) -> dict:
    """One plain-words call. {"headline", "tone", "plain", "why": [...], "watch": [...], "provisional": bool}"""
    d = d or {}
    L, T = result.horizons["listing"], result.horizons["long_term"]
    lv, tv = _LEVEL.get(L.verdict), _LEVEL.get(T.verdict)
    lists = factor_lists(result, cfg)
    why = [f"{x['category']}: {x['note']}" for x in lists["favourable"][:2]] + [f"{x['category']}: {x['note']}" for x in lists["unfavourable"][:2]]
    if L.forecast_note:
        why.insert(0, L.forecast_note)
    watch = []
    if not d.get("subs_final"):
        watch.append("Subscription is not final yet. A strong QIB bid on the last day is the best listing-day signal, so re-run after the issue closes.")
    if lists["unknown"]:
        watch.append("Would firm this up: " + ", ".join(m["label"] for m in lists["unknown"][:3]) + ".")

    hard = [f for f in result.flags if f["level"] == "hard"]
    if hard or L.cap_applied == "hard" or T.cap_applied == "hard":
        msg = hard[0]["message"] if hard else "a serious red flag"
        return {"headline": "AVOID", "tone": "red", "plain": f"Do not apply: {msg}. This outweighs the positives.", "why": why, "watch": watch, "provisional": False}
    if lv is None and tv is None:
        return {"headline": "NOT ENOUGH DATA", "tone": "grey", "plain": "Too little is known to make a call. Run the analysis or add the inputs listed below.",
                "why": why, "watch": watch, "provisional": True}

    def good(x):
        return x is not None and x >= 2
    lgood, tgood = good(lv) and L.confidence != "Low", good(tv) and T.confidence != "Low"  # Low confidence = provisional, not confirmed
    lprov, tprov = good(lv) and not lgood, good(tv) and not tgood
    best = max(x for x in (lv, tv) if x is not None)
    strength = "APPLY" if best == 3 else "LEAN APPLY"
    tone = "green" if best == 3 else "lime"
    if lgood and tgood:
        head, plain = f"{strength}: for listing gains and for holding", "Both the listing-day and the long-term picture look favourable."
    elif lgood:
        head, plain = f"{strength}: for listing gains only", "The near-term picture is favourable, but the long-term case isn't strong enough to plan on holding. If you apply, think of it as a listing-gain trade."
    elif tgood and lprov:
        head = f"{strength}: good to hold long term; listing gain not confirmed yet"
        plain = ("The business and valuation support holding. The listing-day case also looks favourable, but it rests on too little data "
                 "(subscription and anchor demand aren't in yet), so don't count on a listing gain until they are.")
    elif tgood:
        head, plain = f"{strength}: only as a long-term hold", "The business and valuation look good, but nothing points to a strong listing-day gain. Apply only if you are happy to hold."
    elif tprov and not lprov and lv is not None and lv < 2:
        head, tone = "LEAN APPLY: provisional, long term only; no listing-gain call", "lime"
        plain = ("The long-term picture looks favourable but rests on too little data to act on, and the listing-day case is not favourable"
                 + (" (the forecast listing gain is too small)." if L.forecast_note else ".") + " Re-run once subscription numbers are in or add your inputs.")
    elif lprov or tprov:
        head, tone = "LEAN APPLY: provisional, wait for more data", "lime"
        plain = "The early picture is favourable, but it rests on too little data to act on. Re-run once subscription numbers are in or add your inputs."
    elif best == 1:
        head, tone, plain = "SKIP: no clear edge", "amber", "Neither the listing-day nor the long-term picture is clearly favourable. It is fine to skip this one."
    else:
        head, tone, plain = "AVOID", "red", "The factors weigh against this IPO on both horizons."
    if (lv is None) != (tv is None):
        plain += " (Only one horizon could be scored with the data available.)"
    deciding = [h for h in (L, T) if h.verdict in ("APPLY", "LEAN APPLY")] or [L, T]
    provisional = all(h.confidence == "Low" for h in deciding)
    if provisional and "provisional" not in head:
        plain += " This is provisional: it rests on limited data."
    return {"headline": head, "tone": tone, "plain": plain, "why": why, "watch": watch, "provisional": provisional}
