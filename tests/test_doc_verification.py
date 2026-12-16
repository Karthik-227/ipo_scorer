import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ipo import pipeline, prospectus, sources
from ipo.prospectus import verify_extraction, consistency_warnings, conflicts_with_known

PAGES = [
    "Basis for Offer Price\nPeer group      P/E (x)\nAlpha Ltd     41.2\nBeta Ltd      44.8\nMedian        42.00\nReturn on Capital Employed  61.7%",
    "THE OFFER\nFresh Issue  Rs. 1,200.50 crore\nOffer for Sale  Rs. 2,472.30 crore\nTotal  Rs. 3,672.80 crore",
    "Outstanding litigation: There are no criminal proceedings against our Promoters.",
]


def v(fields, evidence, **kw):
    return verify_extraction(PAGES, fields, evidence, **kw)


def test_correct_value_with_real_quote_is_verified_even_with_commas_and_spacing():
    r = v({"issue_size_cr": 3672.8, "peer_median_pe": 42.0},
          {"issue_size_cr": {"page": 2, "quote": "Total Rs. 3,672.80 crore"}, "peer_median_pe": {"page": 1, "quote": "Median 42.00"}})
    assert r["issue_size_cr"]["status"] == "verified" and r["peer_median_pe"]["status"] == "verified"


def test_wrong_number_not_in_quote_fails():
    r = v({"peer_median_pe": 44.0}, {"peer_median_pe": {"page": 1, "quote": "Median 42.00"}})
    assert r["peer_median_pe"]["status"] == "failed" and "not in the quote" in r["peer_median_pe"]["reason"]


def test_invented_quote_fails():
    r = v({"roce": 75.0}, {"roce": {"page": 1, "quote": "Return on Capital Employed 75.0%"}})
    assert r["roce"]["status"] == "failed" and "not found" in r["roce"]["reason"]


def test_missing_or_tiny_evidence_fails():
    r = v({"roce": 61.7, "debt_equity": 0.01}, {"roce": {"page": 1, "quote": "61.7"}})
    assert r["roce"]["status"] == "failed" and r["debt_equity"]["status"] == "failed"


def test_off_by_one_page_is_tolerated_but_far_page_is_not():
    q = {"page": 2, "quote": "Return on Capital Employed 61.7%"}  # actually on page 1
    assert v({"roce": 61.7}, {"roce": q})["roce"]["status"] == "verified"
    assert v({"roce": 61.7}, {"roce": {"page": 3, "quote": q["quote"]}})["roce"]["status"] == "failed"


def test_only_pages_that_were_sent_are_accepted():
    r = v({"roce": 61.7}, {"roce": {"page": 1, "quote": "Return on Capital Employed 61.7%"}}, allowed_pages=[3])
    assert r["roce"]["status"] == "failed" and "not one that was sent" in r["roce"]["reason"]


def test_derived_values_are_flagged_computed_and_unsure_is_respected():
    r = v({"fresh_issue_cr": 1200.5, "ofs_cr": 2472.3, "issue_size_cr": 3600.0},
          {"fresh_issue_cr": {"page": 2, "quote": "Fresh Issue Rs. 1,200.50 crore"},
           "ofs_cr": {"page": 2, "quote": "Offer for Sale Rs. 2,472.30 crore"},
           "issue_size_cr": {"page": 2, "quote": "Total Rs. 3,672.80 crore", "note": "rounded"}}, unsure=["ofs_cr"])
    assert r["fresh_issue_cr"]["status"] == "verified" and r["ofs_cr"]["status"] == "unsure" and r["issue_size_cr"]["status"] == "computed"


def test_rounding_to_the_stated_decimals_is_ok_and_booleans_and_zero_counts_work():
    r = v({"ipo_pe": 41.2, "promoter_criminal_cases": 0, "latest_year_loss": False},
          {"ipo_pe": {"page": 1, "quote": "Alpha Ltd 41.2"},
           "promoter_criminal_cases": {"page": 3, "quote": "no criminal proceedings against our Promoters"},
           "latest_year_loss": {"page": 1, "quote": "Return on Capital Employed 61.7%"}})
    assert r["ipo_pe"]["status"] == "verified" and r["promoter_criminal_cases"]["status"] == "verified"
    assert r["latest_year_loss"]["status"] == "computed"  # yes/no answers are never auto-applied
    # a positive count with no number in the quote is NOT accepted
    bad = v({"promoter_criminal_cases": 3}, {"promoter_criminal_cases": {"page": 3, "quote": "no criminal proceedings against our Promoters"}})
    assert bad["promoter_criminal_cases"]["status"] == "failed"


def test_consistency_and_conflicts():
    assert consistency_warnings({"fresh_issue_cr": 1000, "ofs_cr": 1000, "issue_size_cr": 3000})
    assert not consistency_warnings({"fresh_issue_cr": 1200.5, "ofs_cr": 2472.3, "issue_size_cr": 3672.8})
    assert consistency_warnings({"ipo_pe": 300, "peer_median_pe": 20})
    assert consistency_warnings({"latest_year_loss": True, "ipo_pe": 30})
    assert conflicts_with_known({"roce": 40.0, "debt_equity": 0.01, "x": True}, {"roce": 61.7, "debt_equity": 0.011}) == {"roce": {"document": 40.0, "other_source": 61.7}}


def test_extraction_end_to_end_blocks_hallucinated_values():
    pages = PAGES + ["filler " * 60] * 2
    fake = NS(messages=NS(create=lambda **kw: NS(stop_reason="tool_use", content=[NS(type="tool_use", id="1", name="record_extraction", input={
        "fields": {"peer_median_pe": 42.0, "roce": 75.0},
        "evidence": {"peer_median_pe": {"page": 1, "quote": "Median 42.00"}, "roce": {"page": 1, "quote": "Return on Capital Employed 75.0%"}}, "unsure": []})])))
    pages[0] = pages[0] + " " + "Basis for Offer Price " * 20
    r = prospectus.extract_with_claude(pages, client=fake)
    assert r["verified"] == {"peer_median_pe": 42.0} and r["status"]["roce"]["status"] == "failed"


def test_pipeline_applies_only_verified_and_refuses_inconsistent_readings(monkeypatch):
    base = {"fields": {"name": "Acme", "roce": 61.7}, "extras": {"documents": [{"label": "RHP", "url": "https://x.example.com/a.pdf", "host": "x.example.com"}]}, "notes": []}
    monkeypatch.setattr(sources, "fetch_issue_page", lambda url: base)
    monkeypatch.setattr(pipeline.market, "fetch_market", lambda: {"fields": {}, "notes": []})
    monkeypatch.setattr(pipeline.news, "scan_news", lambda n: {"headlines": [], "suggested_severity": 0.0})
    monkeypatch.setattr(pipeline.buzz, "scan_buzz", lambda n, reviews=None: {"volume": 0.0, "sentiment": None, "n_opinions": 0})
    monkeypatch.setattr(sources, "download_pdf", lambda u: b"%PDF")
    monkeypatch.setattr(pipeline.prospectus, "read_pdf_pages", lambda d: ["p"])
    res = {"fields": {"peer_median_pe": 42.0, "roce": 40.0, "ofs_cr": 5.0}, "verified": {"peer_median_pe": 42.0, "roce": 40.0}, "unsure": [],
           "warnings": [], "pages_used": [1], "total_pages": 1, "evidence": {}, "status": {}, "rejected": {}}
    monkeypatch.setattr(pipeline.prospectus, "read_document", lambda pages, client=None: {**res, "llm": True, "conflicts": {}, "notes": []})
    out = pipeline.analyse("https://www.chittorgarh.com/ipo/acme-ipo/1/", client=object(), use_docs=True)
    assert out["fields"]["peer_median_pe"] == 42.0 and out["fields"]["roce"] == 61.7 and "ofs_cr" not in out["fields"]  # AI-sourced 40.0 must NOT override Chittorgarh's 61.7
    assert any("disagree on roce" in m and "kept Chittorgarh" in m for _, m in out["log"])
    res["warnings"] = ["inconsistent"]
    out = pipeline.analyse("https://www.chittorgarh.com/ipo/acme-ipo/1/", client=object(), use_docs=True)
    assert "peer_median_pe" not in out["fields"] and any("Nothing from the document was applied" in m for _, m in out["log"])
