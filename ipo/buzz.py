"""Market buzz: analyst / member reviews, news attention and stance, plus any posts you paste.

What is (and is not) covered: Reddit and X/Twitter do not allow free keyless access, so they are NOT scraped.
Paste posts/tweets/comments into the app and they are scored the same way. Keyword stance is crude;
review counts and headline stance are shown so you can sanity-check them. Buzz is a weak, noisy signal that can be
manufactured, so the model weights it low, especially for the long-term view.
"""
from __future__ import annotations

import math
import re

import requests

from .news import UA, _name_core, _parse, _query

# explicit recommendations beat generic keywords
_REC = [
    (re.compile(r"\bavoid\b|\bskip\b|\bnot recommended\b|\bstay away\b"), -1.0),
    (re.compile(r"\bmay apply\b|\bapply for long[- ]term\b"), 0.5),
    (re.compile(r"\bsubscribe\b|\bapply\b(?! for refund)"), 1.0),
    (re.compile(r"\bneutral\b|\bhold\b"), 0.0),
]
_POS = re.compile(r"strong demand|bumper|robust|attractive|reasonabl[ey] priced|fairly priced|oversubscribed|blockbuster|listing gains?|upgrade|stellar|healthy")
_NEG = re.compile(r"expensive|overvalued|richly priced|aggressive(ly)? priced|concern|weak|lacklustre|tepid|muted|undersubscribed|red flag|caution|dull|poor")


def stance(text: str) -> float | None:
    """+1 bullish, 0 neutral, -1 bearish, None if no opinion detectable."""
    t = text.lower()
    for rx, v in _REC:
        if rx.search(t):
            return v
    p, n = len(_POS.findall(t)), len(_NEG.findall(t))
    if p == n == 0:
        return None
    return 1.0 if p > n else (-1.0 if n > p else 0.0)


def attention_index(n_headlines: int) -> float:
    """0-10, logarithmic in the number of distinct headlines in the window (~120 headlines in 14 days is 10)."""
    return round(10.0 * min(1.0, math.log10(1 + n_headlines) / math.log10(121)), 1)


PRIOR_WEIGHT = 5.0  # pseudo-opinions of "neutral": a handful of opinions can't push sentiment to the extremes


def combine(reviews: dict | None, headlines: list[dict], pasted: list[str], min_opinions: int = 3) -> dict:
    """Weighted net sentiment (-100..+100), shrunk toward 0 by a neutral prior.
    Brokers weigh 3 per review, members 1, each opinionated headline / pasted line 1."""
    num = den = 0.0
    parts = {"brokers": 0, "members": 0, "headlines": 0, "pasted": 0}
    for who, w in (("brokers", 3.0), ("members", 1.0)):
        r = (reviews or {}).get(who) or {}
        for key, v in (("subscribe", 1.0), ("may_apply", 0.5), ("neutral", 0.0), ("avoid", -1.0)):
            c = int(r.get(key, 0) or 0)
            num += w * v * c
            den += w * c
            parts[who] += c
    for h in headlines:
        if h.get("stance") is not None:
            num += h["stance"]
            den += 1
            parts["headlines"] += 1
    for line in pasted:
        s = stance(line)
        if s is not None:
            num += s
            den += 1
            parts["pasted"] += 1
    n_op = sum(parts.values())
    return {"sentiment": round(100.0 * num / (den + PRIOR_WEIGHT), 1) if den and n_op >= min_opinions else None, "n_opinions": n_op, "parts": parts}


def scan_buzz(company: str, reviews: dict | None = None, pasted_text: str = "", days: int = 14) -> dict:
    core = _name_core(company)
    if not core:
        raise ValueError("Company name is empty.")
    seen, items, notes = set(), [], []
    for q in (f'"{core}" IPO when:{days}d', f'"{core}" IPO (subscribe OR avoid OR "may apply" OR review OR GMP) when:{days}d'):
        try:
            r = requests.get(_query(q), headers=UA, timeout=20)
            r.raise_for_status()
            for h in _parse(r.text):
                key = re.sub(r"\W+", " ", h["title"].lower()).strip()
                if key in seen or core.lower().split()[0] not in h["title"].lower():
                    continue
                seen.add(key)
                items.append({**h, "stance": stance(h["title"])})
        except Exception as e:
            notes.append(f"News query failed: {e}")
    pasted = [ln.strip() for ln in pasted_text.splitlines() if len(ln.strip()) > 8]
    comb = combine(reviews, items, pasted)
    return {"company": core, "headlines": items, "n_headlines": len(items), "sources": len({h["source"] for h in items if h["source"]}),
            "volume": attention_index(len(items) + len(pasted)), "sentiment": comb["sentiment"], "n_opinions": comb["n_opinions"],
            "parts": comb["parts"], "notes": notes,
            "caveat": "Keyword stance is crude. Broker views are often conflicted (they may be on the deal) and online hype can be manufactured."}
