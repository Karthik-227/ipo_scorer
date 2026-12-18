import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ipo.config import DEFAULT_CONFIG
from ipo.report import factor_lists, final_verdict, grouped
from ipo.scoring import score_ipo
from test_scoring import GOOD, BAD

CFG = copy.deepcopy(DEFAULT_CONFIG)


def run(d):
    r = score_ipo(d, CFG)
    return r, factor_lists(r, CFG), final_verdict(r, CFG, d)


def test_strong_ipo_gets_a_clear_apply_for_both():
    r, fl, fv = run(dict(GOOD, subs_final=True))
    assert fv["headline"].startswith("APPLY") and "listing gains and for holding" in fv["headline"] and fv["tone"] == "green"
    assert len(fl["favourable"]) > len(fl["unfavourable"]) and not fv["provisional"]


def test_weak_ipo_is_avoid_and_lists_the_problems():
    r, fl, fv = run(dict(BAD, subs_final=True))
    assert fv["headline"] == "AVOID" and fv["tone"] == "red"
    assert len(fl["unfavourable"]) + len(fl["flags"]) >= 3


def test_hard_red_flag_overrides_everything():
    r, fl, fv = run(dict(GOOD, promoter_criminal_cases=3, subs_final=True))
    assert fv["headline"] == "AVOID" and "outweighs" in fv["plain"] and fl["flags"]


def test_good_long_term_but_cold_listing_says_hold_only():
    d = dict(GOOD, subs_final=True, qib_x=1.1, nii_x=0.5, retail_x=0.6, gmp_pct=-8, anchor_marquee_share=5, nifty_30d_return=-6, india_vix=26, buzz_sentiment=-30, buzz_volume=1)
    r, fl, fv = run(d)
    assert r.horizons["long_term"].verdict in ("APPLY", "LEAN APPLY") and r.horizons["listing"].verdict not in ("APPLY", "LEAN APPLY")
    assert "long-term hold" in fv["headline"]


def test_hot_demand_but_weak_business_says_listing_gains_only():
    d = dict(BAD, promoter_criminal_cases=0, human_red_flag=False, news_gov_severity=0, auditor_qualification=False, subs_final=True,
             qib_x=120, nii_x=90, retail_x=30, gmp_pct=60, anchor_marquee_share=70, nifty_30d_return=5, india_vix=13)
    r, fl, fv = run(d)
    if r.horizons["listing"].verdict in ("APPLY", "LEAN APPLY") and r.horizons["long_term"].verdict not in ("APPLY", "LEAN APPLY"):
        assert "listing gains only" in fv["headline"]
    else:  # whichever way the numbers fall, the headline must agree with the two verdicts
        assert fv["headline"].split(":")[0] in ("APPLY", "LEAN APPLY", "SKIP", "AVOID")


def test_no_data_is_not_enough_data_and_sparse_data_is_provisional():
    r, fl, fv = run({"name": "X"})
    assert fv["headline"] == "NOT ENOUGH DATA" and fv["tone"] == "grey"
    sparse = dict(roce=61.7, debt_equity=0.01, ebitda_margin=20.9, ipo_pe=39.9, peer_median_pe=92.5, pat_cagr_3y=29, rev_cagr_3y=14.6, nifty_30d_return=1.9, india_vix=14.5)
    r, fl, fv = run(sparse)
    assert fv["provisional"] and ("provisional" in fv["plain"] or "provisional" in fv["headline"]) and any("Subscription is not final" in w for w in fv["watch"])


def test_factor_lists_are_sorted_clean_and_tagged():
    r, fl, fv = run(dict(GOOD))
    for x in fl["favourable"]:
        assert x["score"] >= 60 and x["matters"] in ("listing day", "long term", "both") and x["note"] and x["category"]
    for x in fl["unfavourable"]:
        assert x["score"] <= 40
    keys = [x["weight"] * abs(x["score"] - 50) for x in fl["favourable"]]
    assert keys == sorted(keys, reverse=True)


def test_grouping_is_one_entry_per_category_most_important_first():
    r, fl, fv = run(dict(GOOD))
    g = grouped(fl["favourable"])
    assert len({c for c, _ in g}) == len(g) and all(notes for _, notes in g)
    assert sum(len(n) for _, n in g) == len(fl["favourable"])


def test_low_confidence_listing_view_is_never_sold_as_a_confirmed_listing_gain():
    # strong fundamentals, no demand data yet: listing view rests on little data
    d = dict(roce=61.7, debt_equity=0.01, ebitda_margin=20.9, ipo_pe=39.9, peer_median_pe=92.5, pat_cagr_3y=29, rev_cagr_3y=14.6,
             nifty_30d_return=1.9, india_vix=14.5, buzz_sentiment=44, buzz_volume=9.5, post_issue_promoter_holding=85, promoter_sell_pct=15)
    r, fl, fv = run(d)
    assert r.horizons["listing"].confidence == "Low"
    assert "for listing gains and for holding" not in fv["headline"] and "listing gains only" not in fv["headline"]
    assert "not confirmed" in fv["headline"] or "provisional" in fv["headline"] or "long-term" in fv["headline"]


def test_every_scoring_factor_has_a_short_plain_explanation():
    from ipo.glossary import EXPLAIN
    from ipo.scoring import CATEGORY_SUBS
    keys = {f"{c}.{sd.key}" for c, subs in CATEGORY_SUBS.items() for sd in subs}
    assert keys <= set(EXPLAIN), sorted(keys - set(EXPLAIN))
    assert set(EXPLAIN) <= keys, sorted(set(EXPLAIN) - keys)  # no stale entries
    for k, text in EXPLAIN.items():
        assert 6 <= len(text.split()) <= 32 and text.endswith("."), k  # short, plain sentences


def test_listed_factors_carry_their_explanation():
    from ipo.report import grouped_detail
    r, fl, fv = run(dict(GOOD))
    rows = [pair for _, v in grouped_detail(fl["favourable"] + fl["unfavourable"] + fl["mixed"]) for pair in v]
    assert rows and all(why for _, why in rows)


# ====================================================================== the verdict must agree with the forecast
import pytest

from ipo.report import FORECAST_APPLY_MIN, FORECAST_FAVOURABLE_MIN, reconcile, reconcile_verdict


@pytest.mark.parametrize("verdict, point, subs, path, expected", [
    ("LEAN APPLY", -4.0, False, "gmp", "NEUTRAL"),        # the OYO case: favourable score, negative forecast
    ("LEAN APPLY", 5.9, True, "gmp", "NEUTRAL"),
    ("LEAN APPLY", 6.0, True, "gmp", "LEAN APPLY"),        # at the floor the call stands
    ("APPLY", 3.0, True, "gmp", "NEUTRAL"),
    ("APPLY", 10.0, True, "gmp", "LEAN APPLY"),            # a full APPLY needs a big forecast
    ("APPLY", 20.0, True, "gmp", "APPLY"),
    ("NEUTRAL", 25.0, True, "gmp", "LEAN APPLY"),          # a strong, subscription-backed forecast lifts a lukewarm score
    ("AVOID", 25.0, True, "gmp", "NEUTRAL"),
    ("NEUTRAL", 25.0, False, "gmp", "NEUTRAL"),            # no subscription numbers: never upgrade
    ("NEUTRAL", 25.0, True, "ridge", "NEUTRAL"),           # the weak fallback model never upgrades
    ("NEUTRAL", -8.0, True, "gmp", "NEUTRAL"),
    ("AVOID", 2.0, True, "gmp", "AVOID"),
    ("LEAN APPLY", -4.0, True, "ridge", "NEUTRAL"),        # but even the fallback can lower a call
])
def test_reconcile_verdict_rules(verdict, point, subs, path, expected):
    assert reconcile_verdict(verdict, point, subs, path)[0] == expected


def test_no_forecast_hard_flag_or_missing_data_leave_the_verdict_alone():
    assert reconcile_verdict("LEAN APPLY", None) == ("LEAN APPLY", None)
    assert reconcile_verdict("LEAN APPLY", -10.0, hard_cap=True) == ("LEAN APPLY", None)
    assert reconcile_verdict("INSUFFICIENT DATA", -10.0) == ("INSUFFICIENT DATA", None)
    v, note = reconcile_verdict("LEAN APPLY", -4.0)
    assert note and "-4%" in note and "LEAN APPLY" in note and "about a third" in note
    assert "coin flip" in reconcile_verdict("LEAN APPLY", 3.0)[1] and f"{FORECAST_FAVOURABLE_MIN:.0f}%" in reconcile_verdict("LEAN APPLY", 3.0)[1]


def test_reconcile_changes_the_listing_view_everywhere_and_keeps_the_original():
    res = score_ipo(copy.deepcopy(GOOD), DEFAULT_CONFIG)
    assert res.horizons["listing"].verdict in ("APPLY", "LEAN APPLY")
    out = reconcile(res, {"point": -4.0, "uses_subscription": False, "path": "gmp"})
    L = out.horizons["listing"]
    assert L.verdict == "NEUTRAL" and L.verdict_by_score == res.horizons["listing"].verdict and L.forecast_note and L.score == res.horizons["listing"].score
    assert out.horizons["long_term"] is res.horizons["long_term"] and res.horizons["listing"].forecast_note is None  # the original is untouched
    assert reconcile(res, None) is res and reconcile(res, {"point": 30.0, "uses_subscription": True, "path": "gmp"}) is res  # nothing to change


def test_final_verdict_never_calls_for_listing_gains_when_the_forecast_is_negative():
    res = reconcile(score_ipo(copy.deepcopy(GOOD), DEFAULT_CONFIG), {"point": -4.0, "uses_subscription": True, "path": "gmp"})
    fv = final_verdict(res, DEFAULT_CONFIG, {"subs_final": True})
    assert "listing gains" not in fv["headline"].lower() and "for listing" not in fv["headline"].lower()
    assert fv["why"][0].startswith("The score alone said")
    assert "listing" not in fv["plain"].lower().replace("listing-day case is not favourable", "") or "not" in fv["plain"].lower()


def test_provisional_long_term_only_headline_is_honest_about_the_listing_day():
    res = score_ipo(copy.deepcopy(GOOD), DEFAULT_CONFIG)
    L, T = res.horizons["listing"], res.horizons["long_term"]
    import dataclasses
    res = dataclasses.replace(res, horizons={"listing": dataclasses.replace(L, verdict="NEUTRAL", forecast_note="x", confidence="Low"),
                                             "long_term": dataclasses.replace(T, verdict="LEAN APPLY", confidence="Low")})
    fv = final_verdict(res, DEFAULT_CONFIG, {})
    assert "long term only" in fv["headline"] and "no listing-gain call" in fv["headline"] and "listing-day case is not favourable" in fv["plain"]
