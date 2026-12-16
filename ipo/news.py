"""Governance / red-flag news scan using Google News RSS (public, no key).

Keyword matching is crude and produces false positives, so the result is a
SUGGESTED severity; the UI shows every matched headline so you can verify and
override before it feeds the score.
"""
from __future__ import annotations

import re
import urllib.parse
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import requests

UA = {"User-Agent": "Mozilla/5.0 (IPO-Scorer personal research tool)"}

# (regex, points). 3 = serious, 1 = notable.
RED_TERMS = [
    (r"\bfraud", 3), (r"forgery", 3), (r"money laundering", 3), (r"\barrest", 3), (r"\bed raid|enforcement directorate", 3),
    (r"\bcbi\b", 3), (r"insolvency|\bnclt\b", 3), (r"loan default|defaulted|\bdefault\b", 3), (r"ponzi|siphon|diversion of funds", 3),
    (r"forensic audit", 3), (r"sebi (bars|bans|order|penal)", 3), (r"show[- ]cause", 2), (r"debar", 3), (r"criminal (case|complaint)|\bfir\b", 3),
    (r"\bprobe|investigation", 2), (r"penalt|\bfined?\b", 1), (r"resign", 1), (r"auditor", 1), (r"qualified opinion", 3),
    (r"non-?compliance", 1), (r"whistle ?blower", 2), (r"rating downgrade|downgrad", 1), (r"lawsuit|litigation", 1),
    (r"tax (raid|evasion|notice)", 2), (r"short[- ]seller", 2), (r"class action", 2),
]
GREEN_TERMS = [r"rating upgrade|upgrad", r"marquee", r"oversubscribed", r"anchor investors?"]


def _name_core(company: str) -> str:
    c = re.sub(r"\b(ipo|limited|ltd\.?|pvt\.?|private|india)\b", " ", company, flags=re.I)
    return re.sub(r"\s+", " ", c).strip()


def _query(q: str) -> str:
    return "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": q, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})


def _parse(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        src_el = it.find("source")
        src = src_el.text if src_el is not None else ""
        if src and title.endswith(" - " + src):
            title = title[: -(len(src) + 3)]
        date = None
        try:
            date = parsedate_to_datetime(it.findtext("pubDate")).date().isoformat()
        except Exception:
            pass
        out.append({"title": title, "source": src, "date": date, "link": it.findtext("link") or ""})
    return out


def classify(title: str) -> dict:
    t = title.lower()
    red = [(p, w) for p, w in RED_TERMS if re.search(p, t)]
    green = [p for p in GREEN_TERMS if re.search(p, t)]
    return {"points": sum(w for _, w in red), "red": [re.sub(r"\\b|\\", "", p) for p, _ in red], "green": bool(green)}


def severity_from(headlines: list[dict]) -> float:
    pts = sum(min(h["points"], 4) for h in headlines if h["points"] > 0)
    return float(min(10, round(pts * 0.8)))


def scan_news(company: str, max_items: int = 40) -> dict:
    core = _name_core(company)
    if not core:
        raise ValueError("Company name is empty.")
    queries = [
        f'"{core}" IPO when:1y',
        f'"{core}" (SEBI OR fraud OR probe OR litigation OR resigns OR penalty OR default OR auditor) when:1y',
    ]
    seen, items, notes = set(), [], []
    for q in queries:
        try:
            r = requests.get(_query(q), headers=UA, timeout=20)
            r.raise_for_status()
            for h in _parse(r.text):
                key = re.sub(r"\W+", " ", h["title"].lower()).strip()
                if key in seen or core.lower().split()[0] not in h["title"].lower():
                    continue
                seen.add(key)
                c = classify(h["title"])
                items.append({**h, **c})
        except Exception as e:
            notes.append(f"News query failed: {e}")
    items = sorted(items, key=lambda h: (h["points"], h["date"] or ""), reverse=True)[:max_items]
    return {"company": core, "headlines": items, "suggested_severity": severity_from(items), "notes": notes,
            "disclaimer": "Keyword-based. Read the headlines; false positives are common."}
