import copy
import datetime as dt
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from ipo import buzz, pipeline, radar, sources
from ipo.chat import ChatAgent
from ipo.config import DEFAULT_CONFIG
from ipo.scoring import score_ipo
from test_scoring import GOOD, BAD

FIX = Path(__file__).parent / "fixtures"
CFG = copy.deepcopy(DEFAULT_CONFIG)


def fx(name):
    return (FIX / name).read_text(encoding="utf-8")


# ------------------------------------------------------------- real subscription pages
def test_real_closed_mainboard_subscription_page():
    r = sources.parse_subscription_page(fx("sub_closed_mainboard.html"))
    assert r["fields"]["qib_x"] == 3.13 and r["fields"]["nii_x"] == 0.55 and r["fields"]["retail_x"] == 0.17
    assert r["total_x"] == 0.77
    assert r["anchors"]["n_investors"] >= 15 and r["anchors"]["weighted_by"] == "amount"
    assert 60 < r["fields"]["anchor_marquee_share"] < 80
    assert all(any(c.isalpha() for c in x["name"]) for x in r["anchors"]["rows"])  # no numeric junk rows


def test_real_open_sme_page_uses_individual_investors_as_retail_and_daywise():
    r = sources.parse_subscription_page(fx("sub_open_sme.html"))
    assert r["fields"] == {"qib_x": 3.76, "nii_x": 0.95, "retail_x": 0.08}  # NOT share counts like 2,580,000
    assert r["total_x"] == 0.35 and r["anchors"] is None
    assert r["daywise"][0]["label"].startswith("Dec 15") and r["daywise"][0]["qib_x"] == 3.76


def test_page_without_subscription_figures_yields_no_subscription_fields():
    r = sources.parse_subscription_page(fx("sub_not_started.html"))
    assert not {"qib_x", "nii_x", "retail_x"} & set(r["fields"])  # allocation percentages (50%, 35%) must never be read as multiples
    assert r["total_x"] is None


def test_review_table_and_document_links():
    html = ("<table><tr><th>Review By</th><th>Subscribe</th><th>May Apply</th><th>Neutral</th><th>Avoid</th></tr>"
            "<tr><td>Brokers</td><td>5</td><td>2</td><td>1</td><td>0</td></tr><tr><td>Members</td><td>10</td><td>3</td><td>4</td><td>6</td></tr></table>"
            "<a href='https://bank.example.com/docs/Acme%20-%20RHP.pdf'>RHP</a><a href='/x/report/1/'>Mainboard RHP &amp; DRHP</a>"
            "<a href='https://bank.example.com/a/Acme-DRHP.pdf'>DRHP</a><a href='/notapdf'>Prospectus</a>")
    assert sources.parse_review_table(html) == {"brokers": {"subscribe": 5, "may_apply": 2, "neutral": 1, "avoid": 0},
                                               "members": {"subscribe": 10, "may_apply": 3, "neutral": 4, "avoid": 6}}
    docs = sources.find_document_links(html)
    assert [d["label"] for d in docs] == ["RHP", "DRHP"] and docs[0]["host"] == "bank.example.com"


def test_download_pdf_safety(monkeypatch):
    # deterministic, offline name resolution: loopback names resolve to loopback, everything else to a public address
    import socket
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: [(2, 1, 6, "", ("127.0.0.1" if host in ("localhost", "127.0.0.1") else "93.184.216.34", 443))])
    for bad in ("http://example.com/a.pdf", "https://localhost/a.pdf", "https://127.0.0.1/a.pdf", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            sources.download_pdf(bad)

    class Resp:
        is_redirect = False
        def __init__(self, body): self.body = body
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def raise_for_status(self): pass
        def iter_content(self, n): yield self.body

    monkeypatch.setattr(sources, "_is_public_host", lambda h: True)
    monkeypatch.setattr(sources.requests, "get", lambda *a, **k: Resp(b"<html>not a pdf"))
    with pytest.raises(ValueError, match="PDF"):
        sources.download_pdf("https://docs.example.com/a.pdf")
    monkeypatch.setattr(sources.requests, "get", lambda *a, **k: Resp(b"%PDF-1.7 data"))
    assert sources.download_pdf("https://docs.example.com/a.pdf").startswith(b"%PDF")
    with pytest.raises(ValueError, match="larger"):
        monkeypatch.setattr(sources.requests, "get", lambda *a, **k: Resp(b"%PDF" + b"x" * (2 * 1024 * 1024)))
        sources.download_pdf("https://docs.example.com/a.pdf", max_mb=1)


# ------------------------------------------------------------- buzz
def test_stance():
    assert buzz.stance("Subscribe for Carlsberg India IPO; Anand Rathi") == 1.0
    assert buzz.stance("IPO review: avoid this expensive issue") == -1.0
    assert buzz.stance("Carlsberg IPO: may apply for long term") == 0.5
    assert buzz.stance("Neutral rating on the IPO") == 0.0
    assert buzz.stance("Carlsberg India Rs 3,672 Crore IPO From December 17") is None
    assert buzz.stance("Key risks, price band and financials") is None  # 'risk' alone is not an opinion


def test_sentiment_is_shrunk_and_needs_enough_opinions():
    few = buzz.combine(None, [{"stance": 1.0}] * 2, [])
    assert few["sentiment"] is None  # too few opinions
    four = buzz.combine(None, [{"stance": 1.0}] * 4, [])
    assert 0 < four["sentiment"] < 60  # four bullish headlines must not read as +100
    many = buzz.combine(None, [{"stance": 1.0}] * 40, [])
    assert many["sentiment"] > 85
    mixed = buzz.combine({"brokers": {"subscribe": 1, "avoid": 3}}, [], [])
    assert mixed["sentiment"] < 0 and mixed["parts"]["brokers"] == 4


def test_pasted_posts_count_and_attention_is_monotonic():
    c = buzz.combine(None, [], ["This IPO looks great, subscribe!", "avoid, overvalued junk", "just a random line"])
    assert c["parts"]["pasted"] == 2
    assert buzz.attention_index(0) == 0 and buzz.attention_index(10) < buzz.attention_index(40) < buzz.attention_index(500) <= 10


# ------------------------------------------------------------- scoring: confidence + buzz
def test_sparse_data_gives_provisional_verdict_pulled_toward_neutral():
    sparse = dict(roce=61.7, debt_equity=0.01, ebitda_margin=20.9, ipo_pe=39.9, pat_cagr_3y=29, rev_cagr_3y=4.8, nifty_30d_return=1.9, india_vix=14.5,
                  post_issue_promoter_holding=85, promoter_sell_pct=15, ofs_cr=3000, fresh_issue_cr=0, issue_size_cr=3672)
    h = score_ipo(sparse, CFG).horizons["long_term"]
    assert h.verdict != "INSUFFICIENT DATA" and h.confidence == "Low"
    assert abs(h.adj_score - 50) < abs(h.raw_score - 50)  # shrunk toward 50
    assert h.verdict in ("NEUTRAL", "LEAN APPLY")  # thin data can't justify a full APPLY


def test_full_data_is_not_shrunk_and_has_high_confidence():
    h = score_ipo(GOOD, CFG).horizons["long_term"]
    assert h.confidence == "High" and h.adj_score == pytest.approx(h.raw_score)


def test_confidence_labels_follow_coverage():
    partial = {k: v for k, v in GOOD.items() if k in ("roce", "debt_equity", "ebitda_margin", "ipo_pe", "peer_median_pe", "pat_cagr_3y", "rev_cagr_3y",
                                                      "industry_view", "moat_view", "mgmt_view", "post_issue_promoter_holding", "promoter_sell_pct",
                                                      "fresh_issue_cr", "ofs_cr", "cfo_to_pat")}
    assert score_ipo(partial, CFG).horizons["long_term"].confidence in ("Medium", "Low")


def test_buzz_feeds_listing_score_more_than_long_term():
    base = dict(GOOD)
    hot = dict(base, buzz_sentiment=60, buzz_volume=7)
    cold = dict(base, buzz_sentiment=-40, buzz_volume=1)
    l_gap = score_ipo(hot, CFG).horizons["listing"].score - score_ipo(cold, CFG).horizons["listing"].score
    t_gap = score_ipo(hot, CFG).horizons["long_term"].score - score_ipo(cold, CFG).horizons["long_term"].score
    assert l_gap > 0 and l_gap > t_gap >= 0


def test_hype_risk_flag_when_buzz_high_but_fundamentals_weak():
    res = score_ipo(dict(BAD, buzz_volume=9, buzz_sentiment=50), CFG)
    assert any("hype risk" in f["message"] for f in res.flags)
    assert not any("hype risk" in f["message"] for f in score_ipo(dict(GOOD, buzz_volume=9), CFG).flags)


# ------------------------------------------------------------- radar
D = dt.date


def test_radar_classification():
    c = radar.classify
    assert c(D(2026, 12, 17), D(2026, 12, 21), D(2026, 12, 24), D(2026, 12, 16))["status"] == "Upcoming"
    o = c(D(2026, 12, 16), D(2026, 12, 18), D(2026, 12, 23), D(2026, 12, 16))
    assert o["status"] == "Open" and o["day"] == 1 and not o["final"]
    assert "closes today" in c(D(2026, 12, 16), D(2026, 12, 18), None, D(2026, 12, 18))["text"]
    cl = c(D(2026, 12, 9), D(2026, 12, 11), D(2026, 12, 16), D(2026, 12, 14))
    assert cl["status"] == "Closed" and cl["final"]
    assert c(D(2026, 12, 9), D(2026, 12, 11), D(2026, 12, 16), D(2026, 12, 17)) is None  # already listed
    assert c(D(2027, 2, 1), D(2027, 2, 3), None, D(2026, 12, 16)) is None  # too far away
    assert c(None, None, None, D(2026, 12, 16)) is None  # undated


# ------------------------------------------------------------- pipeline (offline)
def test_pipeline_assembles_fields_and_fails_soft(monkeypatch):
    monkeypatch.setattr(sources, "fetch_issue_page", lambda url: {"fields": {"name": "Acme", "issue_day": 2, "subs_final": False, "roce": 20.0},
                        "extras": {"reviews": {"brokers": {"subscribe": 3}}, "documents": []}, "notes": []})
    monkeypatch.setattr(sources, "fetch_subscription", lambda url: {"fields": {"qib_x": 2.0, "anchor_marquee_share": 60.0}, "daywise": [], "total_x": 1.0})
    monkeypatch.setattr(pipeline.market, "fetch_market", lambda: {"fields": {"nifty_30d_return": 1.0, "india_vix": 14.0}, "notes": []})
    monkeypatch.setattr(pipeline.news, "scan_news", lambda name: (_ for _ in ()).throw(RuntimeError("news down")))
    monkeypatch.setattr(pipeline.buzz, "scan_buzz", lambda name, reviews=None: {"volume": 5.0, "sentiment": 20.0, "n_opinions": 5, "headlines": [], "parts": {}})
    out = pipeline.analyse("https://www.chittorgarh.com/ipo/acme-ipo/1/")
    f = out["fields"]
    assert f["roce"] == 20.0 and f["qib_x"] == 2.0 and f["anchor_marquee_share"] == 60.0 and f["buzz_volume"] == 5.0 and f["india_vix"] == 14.0
    assert f["total_x"] == 1.0  # overall subscription now flows through to the % forecast
    assert "news_gov_severity" not in f  # news failed: nothing invented
    assert any(not ok and "News failed" in m for ok, m in out["log"])


def test_pipeline_issue_page_failure_returns_empty(monkeypatch):
    monkeypatch.setattr(sources, "fetch_issue_page", lambda url: (_ for _ in ()).throw(ValueError("bad url")))
    out = pipeline.analyse("https://www.chittorgarh.com/ipo/x/1/")
    assert out["fields"] == {} and not out["log"][0][0]


def test_pipeline_skips_subscription_before_bidding_and_docs_need_key(monkeypatch):
    monkeypatch.setattr(sources, "fetch_issue_page", lambda url: {"fields": {"name": "Acme"}, "extras": {"documents": [{"label": "RHP", "url": "https://x/a.pdf", "host": "x"}]}, "notes": []})
    monkeypatch.setattr(pipeline.market, "fetch_market", lambda: {"fields": {}, "notes": ["down"]})
    monkeypatch.setattr(pipeline.news, "scan_news", lambda n: {"headlines": [], "suggested_severity": 0.0})
    monkeypatch.setattr(pipeline.buzz, "scan_buzz", lambda n, reviews=None: {"volume": 0.0, "sentiment": None, "n_opinions": 0})
    out = pipeline.analyse("https://www.chittorgarh.com/ipo/acme-ipo/1/", client=None, use_docs=True)
    assert any("not started" in m for _, m in out["log"]) and any(m.startswith("Offer document failed") for _, m in out["log"])  # the (fake) document host is refused, softly
    assert out["fields"]["news_gov_severity"] == 0.0 and "buzz_sentiment" not in out["fields"]


# ------------------------------------------------------------- chat tools
def test_chat_one_shot_tool_and_buzz_tool(monkeypatch):
    monkeypatch.setattr(pipeline, "analyse", lambda url, **k: {"fields": {"name": "Acme", "roce": 22.0}, "log": [(True, "Issue page ok")], "extras": {"reviews": {"brokers": {"subscribe": 1}}}})
    monkeypatch.setattr("ipo.chat.buzz.scan_buzz", lambda c, reviews=None, pasted_text="": {"volume": 4.0, "sentiment": 10.0, "n_opinions": 4, "parts": {}, "headlines": [], "caveat": "c"})
    state = {}

    class FC:
        def __init__(self): self.n = 0; self.messages = NS(create=self.create)
        def create(self, **kw):
            self.n += 1
            if self.n == 1:
                return NS(stop_reason="tool_use", content=[NS(type="tool_use", id="a", name="analyse_ipo_link", input={"url": "https://www.chittorgarh.com/ipo/acme-ipo/1/"}),
                                                           NS(type="tool_use", id="b", name="scan_buzz", input={"company": "Acme", "pasted_posts": "subscribe!!"})])
            return NS(stop_reason="end_turn", content=[NS(type="text", text="done")])

    turn = ChatAgent(lambda: state, state.update, client=FC()).send([], "analyse https://www.chittorgarh.com/ipo/acme-ipo/1/")
    assert state == {"name": "Acme", "roce": 22.0, "buzz_volume": 4.0, "buzz_sentiment": 10.0} and turn.reply == "done"
