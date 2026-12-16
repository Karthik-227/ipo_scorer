"""Your personal ledger: IPOs you applied to on the strength of this app's verdict, and how they turned out.

Pure maths (no UI, no network) except lookup(), which resolves a name to Chittorgarh and reads the issue page.

Definitions (all before income tax):
  listing gain %   = (listing price / issue price - 1) * 100
  net profit (Rs)  = shares SOLD * (sell price - issue price) - charges          (sell price defaults to the listing price;
                     shares sold defaults to all shares allotted; shares still held are not counted until sold)
  money used (Rs)  = shares sold * issue price
  money blocked    = lots applied * lot size * issue price                (what the application froze)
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
    sold_in = r.get("shares_sold")
    sold = allotted if sold_in is None or sold_in != sold_in else int(sold_in)  # blank = everything allotted was sold
    held = None if allotted is None or sold is None else max(0, allotted - sold)
    charges = _f(r.get("charges")) or 0.0
    lots, lot = _f(r.get("lots_applied")), _f(r.get("lot_size"))
    d["listing_gain_pct"] = (lp / ip - 1) * 100 if ip and lp is not None else None
    d["money_blocked"] = lots * lot * ip if lots and lot and ip else None
    d["money_used"] = allotted * ip if allotted and ip else (0.0 if allotted == 0 else None)
    d["money_realised"] = sold * ip if sold and ip else (0.0 if allotted == 0 else None)
    d["shares_held"] = held
    if allotted is None:
        net = None
    elif allotted == 0:
        net = 0.0
    elif sold == 0:
        net = None  # allotted but nothing sold yet: no realised profit to report
    elif ip is not None and sell is not None:
        net = sold * (sell - ip) - charges
    else:
        net = None
    d["net_profit"] = net
    if allotted is None:
        d["status"] = "Listed, allotment not entered" if lp is not None else "Waiting for allotment"
    elif allotted == 0:
        d["status"] = "Not allotted"
    elif lp is None:
        d["status"] = "Allotted, awaiting listing"
    elif sold == 0:
        d["status"] = "Allotted, holding (nothing sold yet)"
    elif held:
        d["status"] = f"Partly sold ({held} shares still held)"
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
    used = sum(d["money_realised"] for d in ds if d["net_profit"] is not None and d["money_realised"])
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


def _num(x):
    import re
    m = re.search(r"-?\d[\d,]*\.?\d*", str(x).replace("\u20b9", ""))
    return float(m.group(0).replace(",", "")) if m else None


def parse_listing_prices(html: str) -> dict:
    """What an issue page says about listing: final issue price and the BSE / NSE listing-day prices (the page's table has columns BSE then NSE).
    Fields are None until the IPO has listed."""
    import datetime as dt
    import re

    from bs4 import BeautifulSoup

    out = {"final_issue_price": None, "nse_open": None, "bse_open": None, "nse_last": None, "bse_last": None, "listing_date": None}
    soup = BeautifulSoup(html, "html.parser")
    for tb in soup.find_all("table"):
        rows = [[c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])] for tr in tb.find_all("tr")]
        if rows and rows[0][:3] == ["Price Details", "BSE", "NSE"]:
            for r in rows[1:]:
                if len(r) == 3:
                    key = r[0].lower()
                    if key == "final issue price":
                        out["final_issue_price"] = _num(r[2]) or _num(r[1])
                    elif key == "open":
                        out["bse_open"], out["nse_open"] = _num(r[1]), _num(r[2])
                    elif key == "last trade":
                        out["bse_last"], out["nse_last"] = _num(r[1]), _num(r[2])
        for r in rows:
            if len(r) >= 2 and r[0].strip().lower() in ("listed on", "listing date"):
                m = re.search(r"([A-Za-z]{3})[a-z]*\s+(\d{1,2}),\s*(\d{4})", r[1])
                if m:
                    try:
                        out["listing_date"] = dt.datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%b %d %Y").date().isoformat()
                    except ValueError:
                        pass
    return out


def lookup(text: str) -> dict:
    """Resolve a name / link to an IPO on Chittorgarh and read what the ledger needs. Raises ValueError when nothing matches.
    One page is read (the IPO's own issue page). Listing prices are filled only once the IPO has listed."""
    from . import search, sources

    found = search.find(text)
    if found["kind"] == "url":
        url = found["url"]
    elif found["candidates"]:
        url = found["candidates"][0]["url"]
    else:
        raise ValueError(f"No IPO found for \u201c{found.get('query') or text}\u201d.")
    html = sources._get(sources._check_url(url))
    parsed = sources.parse_issue_page(html)
    f, e = parsed["fields"], parsed["extras"]
    lst = parse_listing_prices(html)
    return {"name": f.get("name"), "url": url, "issue_price": lst["final_issue_price"] or f.get("price_band_high"), "price_is_final": bool(lst["final_issue_price"]),
            "lot_size": e.get("lot_size"), "board": e.get("board"), "listing_date": lst["listing_date"] or e.get("listing_date"),
            "listing_price": lst["nse_open"], "listing_price_bse": lst["bse_open"], "listed": lst["nse_open"] is not None}


# ------------------------------------------------------------------------------------------------ one-click edits (pure)
def mark_not_allotted(row: dict) -> dict:
    return {**row, "shares_allotted": 0}


def mark_all_allotted(row: dict) -> dict:
    lots, lot = row.get("lots_applied"), row.get("lot_size")
    if not lots or not lot:
        raise ValueError("Enter the lots applied and the lot size first.")
    return {**row, "shares_allotted": int(lots) * int(lot)}


def sold_at_listing(row: dict) -> dict:
    if row.get("listing_price") is None:
        raise ValueError("Enter the listing price first.")
    return {**row, "sell_price": row["listing_price"], "shares_sold": None}


def fill_from_listing(row: dict, info: dict, overwrite: bool = False) -> tuple[dict, list[str]]:
    """Fill blanks (or everything, with overwrite) from a lookup() result. Returns the new row and a plain list of what changed."""
    new, changes = dict(row), []
    for key, val, label in (("issue_price", info.get("issue_price"), "issue price"), ("lot_size", info.get("lot_size"), "lot size"),
                            ("listing_price", info.get("listing_price"), "listing price (NSE open)")):
        if val is not None and (overwrite or new.get(key) is None) and new.get(key) != val:
            changes.append(f"{label}: {new.get(key) if new.get(key) is not None else 'blank'} -> {val:g}")
            new[key] = val
    return new, changes


# ------------------------------------------------------------------------------------------------ editing the table
# (editor column label, ledger field). "App said" is the app's listing-day verdict at the time of your decision.
EDIT_COLUMNS = [("IPO", "name"), ("Applied on", "applied_on"), ("Lots applied", "lots_applied"), ("Lot size", "lot_size"), ("Issue price ₹", "issue_price"),
                ("Predicted %", "predicted_gain_pct"), ("App said", "app_listing_verdict"), ("Shares allotted", "shares_allotted"), ("Listing price ₹", "listing_price"),
                ("Shares sold", "shares_sold"), ("Sell price ₹", "sell_price"), ("Charges ₹", "charges"), ("Notes", "notes")]
EDIT_FIELDS = [f for _, f in EDIT_COLUMNS]
INT_FIELDS = {"lots_applied", "lot_size", "shares_allotted", "shares_sold"}
NUM_FIELDS = {"issue_price", "predicted_gain_pct", "listing_price", "sell_price", "charges"}
VERDICTS = ("APPLY", "LEAN APPLY", "NEUTRAL", "AVOID")
_STALE_APP_FIELDS = ("app_headline", "app_listing_score", "app_long_verdict", "app_long_score", "app_confidence")  # describe the old verdict once you change it by hand


def clean_cell(field: str, v):
    """A value from the editable table -> what the database stores (None for blank). Raises ValueError for nonsense."""
    import datetime as dt

    if v is None or (isinstance(v, float) and v != v) or (isinstance(v, str) and not v.strip()):
        return None
    try:
        import pandas as pd
        if v is pd.NaT:
            return None
    except Exception:
        pass
    if field in INT_FIELDS:
        x = float(v)
        if x != int(x):
            raise ValueError(f"{field.replace('_', ' ')} must be a whole number")
        return int(x)
    if field in NUM_FIELDS:
        return float(v)
    if field == "applied_on":
        if isinstance(v, (dt.date, dt.datetime)):
            return v.date().isoformat() if isinstance(v, dt.datetime) else v.isoformat()
        if hasattr(v, "date"):
            return v.date().isoformat()
        return dt.date.fromisoformat(str(v)[:10]).isoformat()
    if field == "app_listing_verdict":
        u = str(v).strip().upper()
        if u not in VERDICTS:
            raise ValueError(f"'App said' must be one of {', '.join(VERDICTS)} (or blank)")
        return u
    return str(v).strip()


def plan_changes(original_rows: list[dict], edited: dict[int, dict]) -> dict:
    """Turn the edited table into database actions.

    original_rows[i] is the entry that was shown at table position i. `edited` maps each position still in the table (and any new positions) to its cells
    (editor field names). Returns {"save": [rows], "renames": [(old, new)], "delete": [names], "errors": [messages], "unchanged": n}.
    Nothing is written here; the caller applies the plan (and asks before deleting)."""
    save, renames, errors, unchanged = [], [], [], 0
    present = set(edited)
    delete = [original_rows[i]["name"] for i in range(len(original_rows)) if i not in present]
    final_names = []
    for idx in sorted(edited):
        base = original_rows[idx] if idx < len(original_rows) else {}
        label = base.get("name") or f"new row {idx - len(original_rows) + 1}"
        try:
            cells = {f: clean_cell(f, edited[idx].get(f)) for f in EDIT_FIELDS}
        except ValueError as e:
            errors.append(f"{label}: {e}")
            continue
        if not cells["name"]:
            if any(v is not None for k, v in cells.items() if k != "name"):
                errors.append(f"{label}: every entry needs an IPO name")
            continue  # a completely blank new row is simply ignored
        row = {**base, **cells}
        if cells["app_listing_verdict"] != base.get("app_listing_verdict"):
            row.update({k: None for k in _STALE_APP_FIELDS})
            if base.get("app_listing_verdict") is not None or cells["app_listing_verdict"] is not None:
                row["app_headline"] = None
        row.setdefault("board", "Mainboard")
        row["board"] = row.get("board") or "Mainboard"
        if row.get("applied_on") is None:
            row["applied_on"] = __import__("datetime").date.today().isoformat()
        lots, lot, allot, sold = row.get("lots_applied"), row.get("lot_size"), row.get("shares_allotted"), row.get("shares_sold")
        for f in ("lots_applied", "lot_size"):
            if row.get(f) is not None and row[f] < 1:
                errors.append(f"{row['name']}: {f.replace('_', ' ')} must be at least 1")
        for f in ("issue_price", "listing_price", "sell_price", "charges", "shares_allotted", "shares_sold"):
            if row.get(f) is not None and row[f] < 0:
                errors.append(f"{row['name']}: {f.replace('_', ' ')} cannot be negative")
        if allot is not None and lots and lot and allot > lots * lot:
            errors.append(f"{row['name']}: allotted {allot} shares, but you applied for only {lots * lot} ({lots} lots of {lot})")
        if sold is not None and allot is not None and sold > allot:
            errors.append(f"{row['name']}: sold {sold} shares, but only {allot} were allotted")
        if sold is not None and allot is None:
            errors.append(f"{row['name']}: enter the shares allotted before the shares sold")
        final_names.append(row["name"])
        is_new = idx >= len(original_rows)
        if not is_new and row["name"] != base.get("name"):
            renames.append((base["name"], row["name"]))
        changed = is_new or any(cells[f] != base.get(f) for f in EDIT_FIELDS)
        if changed:
            save.append(row)
        else:
            unchanged += 1
    seen = {}
    for n in final_names:
        seen.setdefault(n.casefold(), []).append(n)
    for k, v in seen.items():
        if len(v) > 1:
            errors.append(f"Two entries are called “{v[0]}”: each IPO can appear only once")
    # a name that is being deleted and re-used by another row is a rename in disguise: leave that to the user, but never collide silently
    taken = {r["name"].casefold() for r in original_rows if r["name"] not in delete}
    for row in save:
        if row["name"].casefold() in taken and not any(row["name"] == old for old, _ in renames) and row["name"] not in [r["name"] for r in original_rows]:
            errors.append(f"“{row['name']}” already exists: edit that entry instead of adding it again")
    return {"save": save, "renames": renames, "delete": delete, "errors": errors, "unchanged": unchanged}
