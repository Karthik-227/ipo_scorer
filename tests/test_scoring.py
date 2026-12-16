import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from ipo.config import DEFAULT_CONFIG
from ipo.schema import clean, coerce, FIELDS
from ipo.scoring import lin, loglin, score_ipo

CFG = copy.deepcopy(DEFAULT_CONFIG)

GOOD = dict(
    industry_view=8, moat_view=8, mgmt_view=8, sector_sentiment=8, gut_conviction=8,
    rev_cagr_3y=28, pat_cagr_3y=32, ebitda_margin=24, roce=26, debt_equity=0.2, interest_coverage=8, cfo_to_pat=0.95,
    customer_conc_top5=12, ipo_pe=22, peer_median_pe=30, fresh_issue_cr=800, ofs_cr=100, promoter_sell_pct=3,
    post_issue_promoter_holding=70, weak_use_pct=10, preipo_stepup_x=1.2, pevc_share_of_ofs=10,
    promoter_criminal_cases=0, sebi_action_promoter=False, auditor_qualification=False, auditor_changes_3y=0,
    rpt_pct_revenue=1, promoter_pledge_pct=0, litigation_pct_networth=1, mgmt_exits_12m=0, news_gov_severity=0,
    anchor_marquee_share=60, qib_x=60, nii_x=70, retail_x=15, subs_final=True,
    nifty_30d_return=4, india_vix=13, recent_ipo_avg_listing_gain=18, gmp_pct=28, lockin_overhang_6m_pct=5,
    issue_size_cr=900,
)
BAD = dict(
    industry_view=2, moat_view=2, mgmt_view=3, sector_sentiment=3, gut_conviction=2,
    rev_cagr_3y=2, pat_cagr_3y=1, ebitda_margin=6, roce=7, debt_equity=2.5, interest_coverage=1.2, cfo_to_pat=0.2,
    customer_conc_top5=70, ipo_pe=90, peer_median_pe=30, fresh_issue_cr=50, ofs_cr=950, promoter_sell_pct=60,
    post_issue_promoter_holding=30, weak_use_pct=90, preipo_stepup_x=6, pevc_share_of_ofs=100,
    litigation_pct_networth=30, rpt_pct_revenue=25, promoter_pledge_pct=35, qib_x=0.8, nii_x=1.2, retail_x=3, subs_final=True,
    nifty_30d_return=-6, india_vix=25, recent_ipo_avg_listing_gain=-8, gmp_pct=-3, anchor_marquee_share=5,
    lockin_overhang_6m_pct=50, issue_size_cr=8000, news_gov_severity=2,
)


def hz(d, name="long_term"):
    return score_ipo(d, CFG).horizons[name]


def test_weights_sum_to_100():
    for h, w in CFG["category_weights"].items():
        assert sum(w.values()) == 100, h


def test_lin_directions():
    assert lin(5, 0, 10) == 50
    assert lin(20, 0, 10) == 100 and lin(-5, 0, 10) == 0
    assert lin(1, 2.0, 0.2) == pytest.approx(100 * (1 - 2) / (0.2 - 2.0))  # lower-is-better
    assert lin(None, 0, 1) is None


def test_loglin():
    assert loglin(1, 1, 50) == 0
    assert loglin(50, 1, 50) == pytest.approx(100)
    assert loglin(0, 1, 50) == 0


def test_good_beats_bad_both_horizons():
    for h in ("listing", "long_term"):
        assert hz(GOOD, h).score > hz(BAD, h).score + 30


def test_good_ipo_gets_apply():
    assert hz(GOOD, "long_term").verdict == "APPLY"
    assert hz(GOOD, "listing").verdict == "APPLY"


def test_bad_ipo_gets_avoid():
    assert hz(BAD, "long_term").verdict == "AVOID"


def test_empty_input_is_insufficient_data_not_a_guess():
    r = hz({})
    assert r.score is None and r.verdict == "INSUFFICIENT DATA"


def test_unknown_inputs_lower_coverage_not_score_validity():
    partial = {k: GOOD[k] for k in ("roce", "debt_equity", "ipo_pe", "peer_median_pe")}
    r = hz(partial)
    assert r.score is not None and r.coverage < 0.5 and r.verdict == "INSUFFICIENT DATA"
    assert r.missing, "should tell the user what to provide next"
    # most important missing field should come from a heavy category
    assert r.missing[0]["importance"] >= r.missing[-1]["importance"]


@pytest.mark.parametrize("field,value", [
    ("promoter_criminal_cases", 2), ("sebi_action_promoter", True),
    ("auditor_qualification", True), ("human_red_flag", True), ("news_gov_severity", 9),
])
def test_hard_flags_cap_a_great_ipo(field, value):
    d = dict(GOOD, **{field: value})
    r = hz(d)
    assert r.score <= CFG["caps"]["hard"] and r.verdict == "AVOID" and r.cap_applied == "hard"
    assert r.raw_score > r.score


def test_soft_flag_caps_below_apply():
    d = dict(GOOD, ofs_cr=9000, fresh_issue_cr=100, promoter_sell_pct=60)  # >80% OFS and promoters dumping
    r = hz(d)
    assert r.cap_applied == "soft" and r.score <= CFG["caps"]["soft"]
    assert r.verdict in ("NEUTRAL", "AVOID")


def test_ofs_only_issue_with_small_promoter_sale_is_not_capped():
    d = dict(GOOD, ofs_cr=9000, fresh_issue_cr=0, promoter_sell_pct=15, pevc_share_of_ofs=0)
    assert hz(d).cap_applied is None


def test_ofs_heavy_with_unknown_sellers_is_flagged_for_checking():
    d = {k: v for k, v in dict(GOOD, ofs_cr=9000, fresh_issue_cr=100).items() if k not in ("promoter_sell_pct", "pevc_share_of_ofs")}
    res = score_ipo(d, CFG)
    assert any("seller split is unknown" in f["message"] for f in res.flags)


def test_does_not_ask_for_ev_sales_when_pe_comparison_exists():
    d = {k: v for k, v in GOOD.items() if k not in ("ipo_ev_sales", "peer_ev_sales")}
    asked = {m["field"] for m in hz(d).missing}
    assert "ipo_ev_sales" not in asked
    loss = {k: v for k, v in d.items() if k not in ("ipo_pe", "peer_median_pe")}
    loss["latest_year_loss"] = True
    asked = {m["field"] for m in hz(loss).missing}
    assert "ipo_ev_sales" in asked and "ipo_pe" not in asked  # loss-maker: ask for EV/Sales, not P/E


def test_negative_cfo_with_profit_is_soft_flag():
    res = score_ipo(dict(GOOD, cfo_to_pat=-0.4), CFG)
    assert any("cash flow" in f["message"] for f in res.flags)


def test_live_subscription_is_discounted_before_close():
    base = dict(GOOD, subs_final=False)
    d1 = dict(base, issue_day=1)  # QIB ignored on day 1
    d3 = dict(base, issue_day=3)
    f = dict(GOOD, subs_final=True)
    c1 = score_ipo(d1, CFG).categories["demand"]
    c3 = score_ipo(d3, CFG).categories["demand"]
    cf = score_ipo(f, CFG).categories["demand"]
    qib1 = next(s for s in c1.subs if s["key"] == "qib")
    assert qib1["score"] is None  # not used on day 1
    assert c1.coverage < c3.coverage < cf.coverage


def test_early_qib_does_not_sway_score():
    a = hz(dict(GOOD, subs_final=False, issue_day=1, qib_x=0.0), "listing").score
    b = hz(dict(GOOD, subs_final=False, issue_day=1, qib_x=80.0), "listing").score
    assert a == pytest.approx(b)


def test_loss_making_caps_financial_health():
    cat = score_ipo(dict(GOOD, latest_year_loss=True), CFG).categories["financials"]
    assert cat.score <= 45


def test_human_inputs_move_the_score():
    low = hz(dict(GOOD, industry_view=1, moat_view=1, mgmt_view=1, gut_conviction=1, sector_sentiment=1)).score
    high = hz(GOOD).score
    assert high > low + 5


def test_explanations_present():
    r = hz(BAD)
    assert r.top_negatives and all(n["note"] for n in r.top_negatives)
    assert r.top_positives is not None


def test_gmp_ignored_in_long_term_weight():
    a = hz(dict(GOOD, gmp_pct=-5)).score
    b = hz(dict(GOOD, gmp_pct=50)).score
    assert a == pytest.approx(b)


def test_schema_validation():
    ok, err = clean({"roce": "18.5", "industry_view": 11, "board": "sme", "sebi_action_promoter": "no", "bogus": 1, "qib_x": ""})
    assert ok["roce"] == 18.5 and ok["board"] == "SME" and ok["sebi_action_promoter"] is False and ok["qib_x"] is None
    assert "industry_view" in err and "bogus" in err
    with pytest.raises(ValueError):
        coerce("roce", "abc")
    with pytest.raises(ValueError):
        coerce("roce", float("nan"))


def test_every_scored_field_exists_in_schema():
    from ipo.scoring import CATEGORY_SUBS
    keys = {f.key for f in FIELDS}
    for subs in CATEGORY_SUBS.values():
        for s in subs:
            for n in s.needs:
                assert n in keys, n
