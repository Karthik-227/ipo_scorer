"""IPO radar: every open / upcoming / awaiting-listing IPO, split into Mainboard and SME, with live subscription.

Source: chittorgarh.com list pages (links) + each issue page and subscription page. Board is taken from the site's own
mainboard list: anything on the combined list but not on the mainboard list is SME.
"""
from __future__ import annotations

import datetime as dt
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import sources

LIST_ALL = "https://www.chittorgarh.com/report/ipo-in-india-list-main-board-sme/82/"
LIST_MAIN = "https://www.chittorgarh.com/report/mainboard-ipo-list-in-india-bse-nse/83/"
_LINK = re.compile(r'href="(https://www\.chittorgarh\.com/ipo/([^/"]+)/(\d+)/?)"')
UPCOMING_WINDOW_DAYS = 14


def _links(url: str) -> list[dict]:
    seen, out = set(), []
    for m in _LINK.finditer(sources._get(url)):
        if m.group(3) not in seen:
            seen.add(m.group(3))
            out.append({"url": m.group(1), "slug": m.group(2), "id": m.group(3)})
    return out


def list_issues() -> list[dict]:
    main_ids = {i["id"] for i in _links(LIST_MAIN)}
    allx = _links(LIST_ALL)
    for i in allx:
        i["board"] = "Mainboard" if i["id"] in main_ids else "SME"
    return allx


def classify(open_d: dt.date | None, close_d: dt.date | None, listing_d: dt.date | None, today: dt.date) -> dict | None:
    """-> {'status', 'text', 'day', 'final'} or None if it should not be shown (listed already / too far away / undated)."""
    if not open_d or not close_d:
        return None
    if today < open_d:
        n = (open_d - today).days
        if n > UPCOMING_WINDOW_DAYS:
            return None
        return {"status": "Upcoming", "text": f"Opens in {n} day{'s' if n != 1 else ''} ({open_d:%d %b})", "day": None, "final": False}
    if today <= close_d:
        day = max(1, sum(1 for i in range((today - open_d).days + 1) if (open_d + dt.timedelta(days=i)).weekday() < 5))
        total = max(1, sum(1 for i in range((close_d - open_d).days + 1) if (open_d + dt.timedelta(days=i)).weekday() < 5))
        last = today == close_d
        return {"status": "Open", "text": f"Open: day {min(day, total)} of {total}" + (" (closes today)" if last else ""), "day": min(day, 3), "final": False}
    end = listing_d or (close_d + dt.timedelta(days=5))
    if today <= end:
        return {"status": "Closed", "text": "Listing today" if today == listing_d else f"Closed, listing {listing_d:%d %b}" if listing_d else "Closed, awaiting listing",
                "day": 3, "final": True}
    return None


def _iso(s):
    return dt.date.fromisoformat(s) if s else None


def _one(link: dict, today: dt.date, extra_marquee: list[str]) -> dict | None:
    try:
        parsed = sources.parse_issue_page(sources._get(link["url"]), today)
    except Exception:
        return None
    f, e = parsed["fields"], parsed["extras"]
    cls = classify(_iso(e.get("open_date")), _iso(e.get("close_date")), _iso(e.get("listing_date")), today)
    if cls is None:
        return None
    row = {"id": link["id"], "slug": link["slug"], "url": link["url"], "board": link["board"], "name": f.get("name") or link["slug"].replace("-", " ").title(),
           "open_date": e.get("open_date"), "close_date": e.get("close_date"), "listing_date": e.get("listing_date"),
           "status": cls["status"], "status_text": cls["text"], "day": cls["day"], "final": cls["final"],
           "price_band_high": f.get("price_band_high"), "issue_size_cr": f.get("issue_size_cr"), "reviews": e.get("reviews") or {},
           "qib_x": None, "nii_x": None, "retail_x": None, "total_x": None, "anchor_marquee_share": None, "anchor_cr": None,
           "daywise": [], "sub_error": None}
    if cls["status"] in ("Open", "Closed"):
        try:
            sub = sources.parse_subscription_page(sources._get(sources.sub_url_from_issue_url(link["url"])), extra_marquee)
            row.update({k: sub["fields"].get(k) for k in ("qib_x", "nii_x", "retail_x", "anchor_marquee_share", "anchor_cr")})
            row["total_x"], row["daywise"] = sub["total_x"], sub["daywise"]
        except Exception as ex:
            row["sub_error"] = f"{type(ex).__name__}: {ex}"
    return row


def snapshot(today: dt.date | None = None, workers: int = 8) -> list[dict]:
    today = today or dt.date.today()
    extra = sources.load_extra_marquee(Path(__file__).resolve().parent.parent / "data" / "marquee_extra.txt")
    links = list_issues()
    with ThreadPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(lambda l: _one(l, today, extra), links) if r]
    order = {"Open": 0, "Closed": 1, "Upcoming": 2}
    rows.sort(key=lambda r: (order[r["status"]], r["open_date"] or ""))
    return rows
