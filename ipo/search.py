"""Find a Chittorgarh IPO page from a company name, or from a link on another site (Groww etc.).

* The index of ~3,400 IPO pages comes from Chittorgarh's own public sitemap, cached in data/ for a day.
* If the name isn't in the index (very new IPO), the page address is guessed from the name and Chittorgarh's own
  redirect (`/ipo/<slug>/` -> `/ipo/<slug>/<id>/`) is followed.
* Links from other sites are NEVER fetched: only the company name in the address is read as text.
"""
from __future__ import annotations

import difflib
import html
import json
import re
import time
from urllib.parse import urlparse

import requests

from .config import DATA_DIR
from .sources import UA, TIMEOUT

SITEMAPS = [f"https://www.chittorgarh.com/google_sitemap_urlredirect.asp?a={n}" for n in (27, 61)]  # IPO page lists (as of Dec 2026)
_ITEM = re.compile(r"<loc>https://www\.chittorgarh\.com/ipo/([^<>/\s]+?)/(\d+)/?</loc>")  # older pages use underscores and symbols
CACHE = DATA_DIR / "ipo_index.json"
CACHE_TTL = 24 * 3600
STOP = {"ipo", "limited", "ltd", "pvt", "private", "public", "the", "invit", "reit", "fpo", "and", "of"}
CHITTORGARH_IPO_URL = re.compile(r"^https://(www\.)?chittorgarh\.com/ipo/[A-Za-z0-9_\-]+/\d+/?", re.I)


def tokens(text: str) -> list[str]:
    t = re.sub(r"[^a-z0-9]+", " ", (text or "").lower().replace("&", " and "))
    return [w for w in t.split() if w not in STOP]


def display_name(slug: str) -> str:
    return re.sub(r"[-_]+", " ", re.sub(r"[-_](ipo|invit|reit|fpo)$", "", slug, flags=re.I)).strip().title()


def is_chittorgarh_ipo_url(text: str) -> bool:
    return bool(CHITTORGARH_IPO_URL.match((text or "").strip()))


def text_from_link(link: str) -> str:
    """'https://groww.in/ipo/carlsberg-india-ipo' -> 'carlsberg india'. Pure string work: nothing is fetched."""
    try:
        parts = [p for p in urlparse(link.strip()).path.split("/") if p and not p.isdigit()]
    except ValueError:
        return ""
    cand = [p for p in parts if p.lower() not in ("ipo", "ipos", "mainboard", "sme", "details", "overview")]
    return " ".join(tokens(cand[-1].replace("_", "-"))) if cand else ""


# ------------------------------------------------------------------------------------------------ index
def parse_sitemap(xml: str) -> list[dict]:
    return [{"slug": html.unescape(s), "id": i} for s, i in _ITEM.findall(xml)]


def load_index(force: bool = False, fetch=None) -> list[dict]:
    """[{'slug','id'}]. Cached for a day; a stale cache is used if the network is down."""
    stale = None
    try:
        if CACHE.exists():
            c = json.loads(CACHE.read_text(encoding="utf-8"))
            stale = c["items"]
            if not force and time.time() - c["ts"] < CACHE_TTL:
                return stale
    except Exception:
        stale = None
    fetch = fetch or (lambda u: requests.get(u, headers=UA, timeout=TIMEOUT).text)
    items, seen = [], set()
    try:
        for u in SITEMAPS:
            for it in parse_sitemap(fetch(u)):
                if it["id"] not in seen:
                    seen.add(it["id"])
                    items.append(it)
        if len(items) < 100:
            raise ValueError("sitemap looked wrong")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps({"ts": time.time(), "items": items}), encoding="utf-8")
        return items
    except Exception:
        if stale:
            return stale
        raise


# ------------------------------------------------------------------------------------------------ matching
def score(query_tokens: list[str], slug: str) -> float:
    s = tokens(slug)
    if not query_tokens or not s:
        return 0.0
    if query_tokens == s:
        return 1.0
    extra = max(0, len(s) - len(query_tokens))
    if set(query_tokens) <= set(s):
        return max(0.7, 0.92 - 0.04 * extra)
    if all(any(w.startswith(q) for w in s) for q in query_tokens if len(q) >= 3) and any(len(q) >= 3 for q in query_tokens):
        return max(0.65, 0.8 - 0.04 * extra)
    r = difflib.SequenceMatcher(None, " ".join(query_tokens), " ".join(s)).ratio()
    return round(r * 0.85, 3) if r >= 0.7 else 0.0


def search_index(query: str, index: list[dict], limit: int = 8) -> list[dict]:
    q = tokens(query)
    out = []
    for it in index:
        sc = score(q, it["slug"])
        if sc >= 0.65:
            out.append({"name": display_name(it["slug"]), "slug": it["slug"], "id": it["id"], "score": round(sc, 3),
                        "url": f"https://www.chittorgarh.com/ipo/{it['slug']}/{it['id']}/", "source": "index"})
    out.sort(key=lambda r: (-r["score"], -int(r["id"])))  # same score: newest IPO first
    return out[:limit]


def probe_slug(query: str, get=None) -> dict | None:
    """Guess '/ipo/<name>-ipo/' and follow Chittorgarh's own redirect to learn the id."""
    q = tokens(query)
    if not q:
        return None
    get = get or (lambda u: requests.get(u, headers=UA, timeout=TIMEOUT, allow_redirects=False))
    for cand in dict.fromkeys(["-".join(q) + "-ipo", "-".join(q[:2]) + "-ipo"]):
        if not re.fullmatch(r"[a-z0-9\-]{3,80}", cand):
            continue
        try:
            r = get(f"https://www.chittorgarh.com/ipo/{cand}/")
        except Exception:
            continue
        loc = (getattr(r, "headers", {}) or {}).get("Location", "")
        m = re.match(r"^(?:https://www\.chittorgarh\.com)?/ipo/([a-z0-9\-]+)/(\d+)/?$", loc)
        if r.status_code in (301, 302, 308) and m:
            return {"name": display_name(m.group(1)), "slug": m.group(1), "id": m.group(2), "score": 0.9,
                    "url": f"https://www.chittorgarh.com/ipo/{m.group(1)}/{m.group(2)}/", "source": "redirect"}
    return None


def find(text: str, index: list[dict] | None = None, probe=probe_slug) -> dict:
    """Resolve anything the user typed. -> {"kind": "url"|"candidates"|"none", "url"?, "candidates": [...], "query": str, "auto": bool}
    'auto' is True when exactly one candidate is clearly the right one."""
    text = (text or "").strip()
    if is_chittorgarh_ipo_url(text):
        return {"kind": "url", "url": text, "candidates": [], "query": text, "auto": True}
    query = text_from_link(text) if re.match(r"^https?://", text, re.I) else text
    if not tokens(query):
        return {"kind": "none", "candidates": [], "query": query, "auto": False}
    cands = search_index(query, index if index is not None else load_index())
    if not cands or cands[0]["score"] < 0.9:
        hit = probe(query) if probe else None
        if hit and hit["id"] not in {c["id"] for c in cands}:
            cands.insert(0, hit)
    if not cands:
        return {"kind": "none", "candidates": [], "query": query, "auto": False}
    top = cands[0]
    auto = (len(cands) == 1 and top["score"] >= 0.8) or (top["score"] >= 0.9 and (len(cands) == 1 or top["score"] - cands[1]["score"] >= 0.08))
    return {"kind": "candidates", "candidates": cands, "query": query, "auto": auto}
