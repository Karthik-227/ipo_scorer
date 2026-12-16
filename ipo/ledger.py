"""Your personal ledger: IPOs you applied to on the strength of this app's verdict, and how they turned out.

Pure maths (no UI, no network) except lookup(), which resolves a name to Chittorgarh and reads the issue page.

Definitions (all before income tax):
  listing gain %   = (listing price / issue price - 1) * 100
  net profit (Rs)  = shares allotted * (sell price - issue price) - charges      (sell price defaults to the listing price)
  money used (Rs)  = shares allotted * issue price
  the app's call   = favourable when its listing-day verdict was APPLY or LEAN APPLY
  call was right   = favourable and the IPO gained, or not favourable and it did not gain
The app gives a score and a verdict, not a percentage forecast. "Predicted gain %" is therefore YOUR forecast, pre-filled
from the grey-market premium (GMP) at the time you recorded the decision.
"""
from __future__ import annotations

FAVOURABLE = ("APPLY", "LEAN APPLY")


def _f(x):
    return None if x is None or x != x else float(x)


def derive(r: dict) -> dict:
    """One ledger row -> the row plus computed fields."""
    d = dict(r)
    ip, lp = _f(r.get("issue_price")), _f(r.get("listing_price"))
    sell = _f(r.get("sell_price"))
    sell = sell if sell is not None else lp
    allotted = r.get("shares_allotted")
    allotted = None if allotted is None or allotted != allotted else int(allotted)
    charges = _f(r.get("charges")) or 0.0
    d["listing_gain_pct"] = (lp / ip - 1) * 100 if ip and lp is not None else None
    d["money_used"] = allotted * ip if allotted and ip else (0.0 if allotted == 0 else None)
    if allotted is None:
        net = None
    elif allotted == 0:
        net = 0.0
    elif ip is not None and sell is not None:
        net = allotted * (sell - ip) - charges
    else:
        net = None
    d["net_profit"] = net
    if allotted is None:
        d["status"] = "Listed, allotment not entered" if lp is not None else "Waiting for allotment"
    elif allotted == 0:
        d["status"] = "Not allotted"
    elif lp is None:
        d["status"] = "Allotted, awaiting listing"
    else:
        d["status"] = "Listed" + ("" if _f(r.get("sell_price")) is not None else " (sold at listing price assumed)")
    fav = None if not r.get("app_listing_verdict") else r["app_listing_verdict"] in FAVOURABLE
    d["app_favourable"] = fav
    g = d["listing_gain_pct"]
    d["call_right"] = None if fav is None or g is None else (fav == (g > 0))
    pg = _f(r.get("predicted_gain_pct"))
    d["prediction_error_pct"] = None if pg is None or g is None else g - pg
    return d


def summary(rows: list[dict]) -> dict:
    ds = [derive(r) for r in rows]
    allotted = [d for d in ds if (d.get("shares_allotted") or 0) > 0]
    not_allotted = [d for d in ds if d.get("shares_allotted") == 0]
    decided = len(allotted) + len(not_allotted)
    listed = [d for d in ds if d["listing_gain_pct"] is not None]
    nets = [d for d in ds if d["net_profit"] is not None]
    used = sum(d["money_used"] for d in ds if d["net_profit"] is not None and d["money_used"])
    rated = [d for d in ds if d["call_right"] is not None]
    errs = [abs(d["prediction_error_pct"]) for d in ds if d["prediction_error_pct"] is not None]
    total = sum(d["net_profit"] for d in nets) if nets else None
    best = max(nets, key=lambda d: d["net_profit"]) if nets else None
    worst = min(nets, key=lambda d: d["net_profit"]) if nets else None
    return {
        "applied": len(ds), "allotted": len(allotted), "not_allotted": len(not_allotted), "pending_allotment": len(ds) - decided,
        "allotment_rate": len(allotted) / decided if decided else None,
        "listed": len(listed), "avg_listing_gain_pct": sum(d["listing_gain_pct"] for d in listed) / len(listed) if listed else None,
        "total_net_profit": total, "money_used": used or None, "return_on_money_pct": total / used * 100 if total is not None and used else None,
        "calls_rated": len(rated), "calls_right": sum(1 for d in rated if d["call_right"]),
        "hit_rate": sum(1 for d in rated if d["call_right"]) / len(rated) if rated else None,
        "avg_abs_prediction_error_pct": sum(errs) / len(errs) if errs else None,
        "best": None if best is None else (best["name"], best["net_profit"]), "worst": None if worst is None else (worst["name"], worst["net_profit"]),
    }


def lookup(text: str) -> dict:
    """Resolve a name / link to an IPO on Chittorgarh and read what the ledger needs. Raises ValueError when nothing matches."""
    from . import search, sources

    found = search.find(text)
    if found["kind"] == "url":
        url = found["url"]
    elif found["candidates"]:
        url = found["candidates"][0]["url"]
    else:
        raise ValueError(f"No IPO found for “{found.get('query') or text}”.")
    parsed = sources.parse_issue_page(sources._get(sources._check_url(url)))
    f, e = parsed["fields"], parsed["extras"]
    return {"name": f.get("name"), "url": url, "issue_price": f.get("price_band_high"), "lot_size": e.get("lot_size"),
            "board": e.get("board"), "listing_date": e.get("listing_date")}
