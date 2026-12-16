import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from ipo.market import return_over_days
from ipo.news import classify, severity_from
from ipo.sources import (_check_url, _parse_dates, analyze_anchor_list, num, parse_issue_page,
                         parse_subscription_html, parse_subscription_text)

FIX = (Path(__file__).parent / "fixtures" / "issue_page.html").read_text(encoding="utf-8")


def test_num():
    assert num("₹3,672.80 Cr") == 3672.8 and num("54%") == 54 and num("—") is None and num("-4.5x") == -4.5


def test_issue_page_real_fixture():
    r = parse_issue_page(FIX, dt.date(2026, 12, 16))
    f = r["fields"]
    assert f["price_band_high"] == 425
    assert f["issue_size_cr"] == pytest.approx(3672.8)
    assert f["ofs_cr"] == pytest.approx(3672.8) and f["fresh_issue_cr"] == 0  # "OFS only"
    assert f["roce"] == pytest.approx(61.7)  # March FY column, NOT the half-year 54%
    assert f["debt_equity"] == pytest.approx(0.01)
    assert f["ebitda_margin"] == pytest.approx(20.9)
    assert f["ipo_pe"] == pytest.approx(39.94)  # post-IPO
    assert f["post_issue_promoter_holding"] == 85
    assert f["promoter_sell_pct"] == pytest.approx(15, abs=0.5)
    assert f["latest_year_loss"] is False
    assert f["pat_cagr_3y"] == pytest.approx(29.0, abs=0.5)  # (534.51/321.03)^(1/2)-1
    assert "issue_day" not in f  # not open yet on 16 Dec


def test_bidding_state_from_dates():
    r = parse_issue_page(FIX, dt.date(2026, 12, 18))
    assert r["fields"]["issue_day"] == 2 and r["fields"]["subs_final"] is False
    r = parse_issue_page(FIX, dt.date(2026, 12, 21))
    assert r["fields"]["issue_day"] == 3 and r["fields"]["subs_final"] is False
    r = parse_issue_page(FIX, dt.date(2026, 12, 23))
    assert r["fields"]["subs_final"] is True


def test_empty_page_returns_nothing_and_does_not_crash():
    r = parse_issue_page("<html><body>nothing</body></html>")
    assert r["fields"] == {} and r["extras"]["not_found"]


def test_date_parsing_cross_month():
    assert _parse_dates("29 Dec to 02 Jan, 2027") == (dt.date(2026, 12, 29), dt.date(2027, 1, 2))
    assert _parse_dates("17 to 21 Dec, 2026") == (dt.date(2026, 12, 17), dt.date(2026, 12, 21))


def test_url_guard():
    _check_url("https://www.chittorgarh.com/ipo/x/1/")
    for bad in ("http://www.chittorgarh.com/x", "https://evil.com/?u=https://www.chittorgarh.com/", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            _check_url(bad)


def test_subscription_text_and_ex_anchor_label():
    r = parse_subscription_text("QIB (Ex Anchor)\t45.2x\nNII 30.1\nRetail Individual Investors: 12.34x\nTotal 28.0\nAnchor Investors 1.0")
    assert r == {"qib_x": 45.2, "nii_x": 30.1, "retail_x": 12.34, "total_x": 28.0}


def test_subscription_html_table():
    html = """<table><tr><th>Investor Category</th><th>Subscription (times)</th><th>Shares Offered</th></tr>
    <tr><td>Anchor Investors</td><td>1.00</td><td>10</td></tr>
    <tr><td>Qualified Institutions</td><td>52.40</td><td>100</td></tr>
    <tr><td>Non-Institutional Buyers</td><td>38.10</td><td>50</td></tr>
    <tr><td>bNII (bids above ₹10L)</td><td>41.0</td><td>30</td></tr>
    <tr><td>sNII (bids below ₹10L)</td><td>32.0</td><td>20</td></tr>
    <tr><td>Retail Individual Investors</td><td>9.9</td><td>120</td></tr>
    <tr><td>Total</td><td>27.5</td><td>300</td></tr></table>"""
    r = parse_subscription_html(html)
    assert r == {"qib_x": 52.4, "nii_x": 38.1, "retail_x": 9.9, "total_x": 27.5}


def test_anchor_by_amount():
    txt = """Name\tShares\tAmount
SBI Mutual Fund A/C XYZ\t100\t300.5
Government of Singapore\t50\t150
Random Proprietary Fund LP\t10\t49.5
HDFC Life Insurance\t20\t100"""
    r = analyze_anchor_list(txt)
    assert r["weighted_by"] == "amount" and r["n_investors"] == 4
    assert r["marquee_share"] == pytest.approx(100 * (300.5 + 150 + 100) / 600, abs=0.2)
    assert r["anchor_cr"] == pytest.approx(600)


def test_anchor_by_count_when_no_amounts():
    r = analyze_anchor_list("SBI Mutual Fund\nUnknown Capital LLP\nNippon India Mutual Fund\nTiny Family Office")
    assert r["weighted_by"] == "count" and r["marquee_share"] == 50.0


def test_marquee_word_boundaries():
    # "lic" must not match inside "Public" / "Alicorn"; "uti" not inside "Mutiny"
    r = analyze_anchor_list("Public Alicorn Mutiny Holdings\nLIC of India")
    assert r["n_marquee"] == 1


def test_extra_marquee_list():
    r = analyze_anchor_list("Zerodha Fund\nSomeone Else", extra_marquee=["Zerodha Fund"])
    assert r["n_marquee"] == 1


def test_return_over_days():
    s = [(dt.date(2026, 11, 1) + dt.timedelta(days=i), 100 + i) for i in range(0, 46)]
    assert return_over_days(s, 30) == pytest.approx(100 * (145 / 115 - 1), abs=0.01)
    assert return_over_days(s[:3], 30) is None


def test_news_classification():
    assert classify("SEBI order bars promoter over fraud")["points"] >= 6
    assert classify("Company announces new plant")["points"] == 0
    assert severity_from([{"points": 3}, {"points": 3}, {"points": 0}]) == 5.0
    assert severity_from([{"points": 4}] * 10) == 10.0
