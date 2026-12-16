import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from ipo import search

IDX = [{"slug": s, "id": str(i)} for s, i in [
    ("carlsberg-india-ipo", 3190), ("carraro-india-ipo", 2700), ("tata-capital-ipo", 3100), ("tata-technologies-ipo", 2900),
    ("tata-consultancy-services-ipo", 1100), ("appl-containers-ipo", 3200), ("navi-ipo", 3408), ("navi-ipo", 3001),
    ("hdfc-life-ipo", 1500), ("hdfc-amc-ipo", 1400)]]
IDX[7] = {"slug": "navi-technologies-ipo", "id": "3001"}


def test_tokens_drop_noise_words_and_symbols():
    assert search.tokens("Carlsberg India Ltd.") == ["carlsberg", "india"]
    assert search.tokens("Tata & Sons Pvt Limited IPO") == ["tata", "sons"]
    assert search.display_name("carlsberg-india-ipo") == "Carlsberg India"


def test_link_from_other_sites_gives_only_a_name_and_is_never_fetched(monkeypatch):
    monkeypatch.setattr(search.requests, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not fetch other sites")))
    assert search.text_from_link("https://groww.in/ipo/carlsberg-india-ipo") == "carlsberg india"
    assert search.text_from_link("https://groww.in/ipo/carlsberg-india-ipo/?utm=1") == "carlsberg india"
    assert search.text_from_link("https://www.example.com/ipo/details/12345/carlsberg_india_ipo/") == "carlsberg india"
    assert search.text_from_link("https://groww.in/") == ""
    r = search.find("https://groww.in/ipo/carlsberg-india-ipo", IDX, probe=None)
    assert r["candidates"][0]["slug"] == "carlsberg-india-ipo" and r["auto"]


def test_chittorgarh_url_passes_straight_through():
    u = "https://www.chittorgarh.com/ipo/carlsberg-india-ipo/3190/"
    assert search.find(u, IDX) == {"kind": "url", "url": u, "candidates": [], "query": u, "auto": True}
    assert not search.is_chittorgarh_ipo_url("https://evil.example.com/?u=https://www.chittorgarh.com/ipo/x/1/")


def test_ranking_exact_partial_typo_and_ambiguity():
    assert search.find("Carlsberg India Ltd", IDX, probe=None)["auto"]
    one = search.find("carlsberg", IDX, probe=None)
    assert one["auto"] and one["candidates"][0]["name"] == "Carlsberg India"  # a single clear match runs by itself
    typo = search.find("carlsburg india", IDX, probe=None)
    assert typo["candidates"][0]["name"] == "Carlsberg India" and not typo["auto"]  # typo: ask first
    amb = search.find("tata", IDX, probe=None)
    assert not amb["auto"] and len(amb["candidates"]) == 3
    assert search.find("zzzz qqq", IDX, probe=None)["kind"] == "none"
    assert search.find("   ", IDX, probe=None)["kind"] == "none"


def test_same_score_prefers_the_newest_ipo():
    idx = [{"slug": "acme-ipo", "id": "100"}, {"slug": "acme-ipo", "id": "900"}]
    assert search.search_index("acme", idx)[0]["id"] == "900"


def test_redirect_probe_used_only_when_index_has_no_strong_match():
    calls = []
    def probe(q):
        calls.append(q)
        return {"name": "Newco", "slug": "newco-ipo", "id": "3500", "score": 0.9, "url": "https://www.chittorgarh.com/ipo/newco-ipo/3500/", "source": "redirect"}
    r = search.find("newco", IDX, probe=probe)
    assert r["candidates"][0]["id"] == "3500" and r["auto"] and calls == ["newco"]
    calls.clear()
    search.find("carlsberg india", IDX, probe=probe)
    assert calls == []  # exact match: no extra request


def test_probe_follows_only_chittorgarh_redirects():
    good = lambda u: NS(status_code=301, headers={"Location": "https://www.chittorgarh.com/ipo/carlsberg-india-ipo/3190/"})
    assert search.probe_slug("carlsberg india", get=good)["id"] == "3190"
    evil = lambda u: NS(status_code=301, headers={"Location": "https://evil.example.com/ipo/x/1/"})
    assert search.probe_slug("carlsberg india", get=evil) is None
    notfound = lambda u: NS(status_code=404, headers={})
    assert search.probe_slug("nothing here", get=notfound) is None
    assert search.probe_slug("!!!", get=good) is None


# ---- index loading and cache
SITEMAP = "<urlset>" + "".join(f"<url><loc>https://www.chittorgarh.com/ipo/co-{i}-ipo/{i}/</loc></url>" for i in range(1, 151)) + \
          "<url><loc>https://www.chittorgarh.com/news/foo/12/</loc></url></urlset>"


def test_parse_sitemap_keeps_only_ipo_pages():
    items = search.parse_sitemap(SITEMAP)
    assert len(items) == 150 and items[0] == {"slug": "co-1-ipo", "id": "1"}


def test_index_is_cached_then_reused_and_stale_cache_survives_network_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "DATA_DIR", tmp_path)
    monkeypatch.setattr(search, "CACHE", tmp_path / "ipo_index.json")
    n = []
    def fetch(u):
        n.append(u)
        return SITEMAP
    first = search.load_index(fetch=fetch)
    assert len(first) == 150 and len(n) == len(search.SITEMAPS)
    search.load_index(fetch=fetch)
    assert len(n) == len(search.SITEMAPS)  # served from cache
    c = json.loads(search.CACHE.read_text(encoding="utf-8")); c["ts"] = time.time() - 3 * 24 * 3600
    search.CACHE.write_text(json.dumps(c), encoding="utf-8")
    def down(u): raise OSError("offline")
    assert len(search.load_index(fetch=down)) == 150  # stale beats nothing


def test_garbage_sitemap_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "DATA_DIR", tmp_path)
    monkeypatch.setattr(search, "CACHE", tmp_path / "ipo_index.json")
    with pytest.raises(ValueError):
        search.load_index(fetch=lambda u: "<html>blocked</html>")
    assert not search.CACHE.exists()


def test_older_pages_with_underscores_and_symbols_are_indexed_and_found():
    xml = ("<urlset><url><loc>https://www.chittorgarh.com/ipo/hpl_electric_ipo/579/</loc></url>"
           "<url><loc>https://www.chittorgarh.com/ipo/l_t_technology_ipo/573/</loc></url>"
           "<url><loc>https://www.chittorgarh.com/ipo/a&amp;b_foods_ipo/12/</loc></url></urlset>")
    items = search.parse_sitemap(xml)
    assert [i["slug"] for i in items] == ["hpl_electric_ipo", "l_t_technology_ipo", "a&b_foods_ipo"]
    r = search.find("HPL Electric", items, probe=None)
    assert r["candidates"][0]["name"] == "Hpl Electric" and r["auto"]
    assert search.is_chittorgarh_ipo_url("https://www.chittorgarh.com/ipo/hpl_electric_ipo/579/")
