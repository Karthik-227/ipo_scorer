"""Market-mood inputs from Yahoo Finance's public chart endpoint (Nifty 50, India VIX)."""
from __future__ import annotations

import datetime as dt

import requests

UA = {"User-Agent": "Mozilla/5.0 (IPO-Scorer personal research tool)"}
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=3mo&interval=1d"


def _closes(sym: str) -> list[tuple[dt.date, float]]:
    r = requests.get(URL.format(sym=sym), headers=UA, timeout=20)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    ts, cl = res["timestamp"], res["indicators"]["quote"][0]["close"]
    return [(dt.datetime.fromtimestamp(t, dt.timezone.utc).date(), c) for t, c in zip(ts, cl) if c is not None]


def return_over_days(series: list[tuple[dt.date, float]], days: int = 30) -> float | None:
    if len(series) < 2:
        return None
    last_d, last_c = series[-1]
    cutoff = last_d - dt.timedelta(days=days)
    base = [c for d, c in series if d <= cutoff]
    if not base:
        return None
    return round(100.0 * (last_c / base[-1] - 1.0), 2)


def fetch_market() -> dict:
    out: dict = {"fields": {}, "notes": []}
    try:
        nifty = _closes("%5ENSEI")
        ret = return_over_days(nifty, 30)
        if ret is not None:
            out["fields"]["nifty_30d_return"] = ret
        out["asof"] = nifty[-1][0].isoformat()
    except Exception as e:  # network / format changes must not crash the app
        out["notes"].append(f"Nifty fetch failed: {e}")
    try:
        vix = _closes("%5EINDIAVIX")
        out["fields"]["india_vix"] = round(vix[-1][1], 2)
    except Exception as e:
        out["notes"].append(f"VIX fetch failed: {e}")
    return out
