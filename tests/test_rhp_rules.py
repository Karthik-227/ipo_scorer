import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from ipo import pipeline, prospectus, rhp_rules, sources
from ipo.prospectus import read_document, verify_extraction

# Real text from a published RHP (Carlsberg India, 2026): peer summary, KPI table and peer comparison table.
PAGES = json.loads((Path(__file__).parent / "fixtures" / "rhp_pages.json").read_text(encoding="utf-8"))


def test_kpi_and_peer_table_read_exactly_from_a_real_rhp():
    r = rhp_rules.extract(PAGES)
    assert r["fields"] == {"ebitda_margin": 20.9, "roce": 61.7, "pat_cagr_3y": 29.0, "rev_cagr_3y": 14.6, "peer_median_pe": 92.49}
    # the half-year columns (54.00, 134.51; 18.15, 22.11) must never be picked
    assert 54.0 not in r["fields"].values() and 18.15 not in r["fields"].values()
    assert r["selfchecked"] == set(r["fields"]) and r["notes"] == []
    assert [v for _, v in r["peers"]] == [83.31, 59.83, 103.72, 101.66]


def test_rule_evidence_is_really_on_the_cited_pages():
    r = rhp_rules.extract(PAGES)
    st = verify_extraction(PAGES, r["fields"], r["evidence"])
    assert all(x["status"] != "failed" for x in st.values()), st


def test_kpi_table_rejected_when_its_own_arithmetic_does_not_hold():
    bad = [PAGES[1].replace("20.90", "25.90")]
    r = rhp_rules.parse_kpi_table(bad)
    assert r["fields"] == {} and "rejected" in r["notes"][0]


def test_peer_median_not_used_when_rows_do_not_reproduce_the_stated_summary():
    tampered = [PAGES[0], PAGES[1], PAGES[2].replace("83.31", "70.00")]
    r = rhp_rules.parse_peer_pe(tampered)
    assert "peer_median_pe" not in r["fields"] and "do not reproduce" in r["notes"][0]


def test_kpi_table_with_only_three_fiscal_year_columns():
    page = ("Metric Unit Fiscal 2026 2025 2024 Restated profit for the year (1) ₹ millions 500.00 400.00 300.00 "
            "Net Revenue (2) ₹ millions 5,000.00 4,500.00 4,000.00 EBITDA (5) ₹ millions 1,000.00 900.00 800.00 "
            "EBITDA Margin (6) % 20.00 20.00 20.00 Return on Capital Employed (ROCE) (8) % 18.50 17.00 15.00")
    r = rhp_rules.parse_kpi_table([page])
    assert r["fields"]["roce"] == 18.5 and r["fields"]["ebitda_margin"] == 20.0 and r["fields"]["pat_cagr_3y"] == 29.1


def test_garbage_input_never_raises():
    assert rhp_rules.extract(["", "lorem ipsum " * 100, None])["fields"] == {}


# ---- verification against the PDF's real quirks
def test_quote_matching_survives_split_words_and_numbers_cannot_match_inside_longer_numbers():
    pages = ["Closing market price (Decembe\nr 10, 2026) was 1,302.10 and the median 142.00 times"]
    ok = verify_extraction(pages, {"roce": 1302.1}, {"roce": {"page": 1, "quote": "Closing market price (December 10, 2026) was 1,302.10"}})
    assert ok["roce"]["status"] == "verified"
    bad = verify_extraction(pages, {"peer_median_pe": 42.0}, {"peer_median_pe": {"page": 1, "quote": "the median 42.00 times"}})
    assert bad["peer_median_pe"]["status"] == "failed"  # 42.00 only appears inside 142.00


# ---- combined reader
def _ai(fields, evidence, unsure=()):
    return NS(messages=NS(create=lambda **kw: NS(stop_reason="tool_use", content=[NS(type="tool_use", id="1", name="record_extraction",
              input={"fields": fields, "evidence": evidence, "unsure": list(unsure)})])))


def test_read_document_without_key_uses_rules_only(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = read_document(PAGES)
    assert r["llm"] is False and r["verified"]["roce"] == 61.7 and r["verified"]["peer_median_pe"] == 92.49
    assert all(v["status"] == "verified" and v["source"] == "rules" for v in r["status"].values())


def test_ai_cannot_override_the_table_and_the_half_year_trap_is_reported():
    pages = PAGES + ["Basis for Offer Price " * 30]
    ai = _ai({"roce": 54.0, "fresh_issue_cr": 0.0},
             {"roce": {"page": 2, "quote": "Return on Capital Employed (Adjusted ROCE) (8) % 54.00* 134.51*"},
              "fresh_issue_cr": {"page": 1, "quote": "Offer for Sale 100% by Selling Shareholder"}})
    r = read_document(pages, client=ai)
    assert r["fields"]["roce"] == 61.7 and r["conflicts"]["roce"] == {"document": 54.0, "other_source": 61.7}
    assert r["llm"] is True and "fresh_issue_cr" in r["status"]  # AI still adds fields the rules don't cover (checked by verify)


def test_pipeline_works_without_ai_key_and_document_table_outranks_aggregator(monkeypatch):
    monkeypatch.setattr(sources, "fetch_issue_page", lambda url: {"fields": {"name": "Acme", "roce": 55.0}, "notes": [],
                        "extras": {"documents": [{"label": "RHP", "url": "https://x.example.com/a.pdf", "host": "x.example.com"}]}})
    monkeypatch.setattr(pipeline.market, "fetch_market", lambda: {"fields": {}, "notes": []})
    monkeypatch.setattr(pipeline.news, "scan_news", lambda n: {"headlines": [], "suggested_severity": 0.0})
    monkeypatch.setattr(pipeline.buzz, "scan_buzz", lambda n, reviews=None: {"volume": 0.0, "sentiment": None, "n_opinions": 0})
    monkeypatch.setattr(sources, "download_pdf", lambda u: b"%PDF")
    monkeypatch.setattr(pipeline.prospectus, "read_pdf_pages", lambda d: PAGES)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    out = pipeline.analyse("https://www.chittorgarh.com/ipo/acme-ipo/1/", client=None, use_docs=True)
    f = out["fields"]
    assert f["peer_median_pe"] == 92.49 and f["pat_cagr_3y"] == 29.0 and f["roce"] == 61.7  # the document's self-checked table replaces the aggregator's 55.0 ...
    assert any("disagree on roce" in m and "used the document's" in m for _, m in out["log"]) and any("rules only" in m for _, m in out["log"])  # ... and says so
