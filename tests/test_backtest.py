import copy
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from ipo import backtest as bt
from ipo.config import DEFAULT_CONFIG
from ipo.scoring import score_ipo


def synth(n=150, signal=True, seed=1, noise=12.0):
    """Made-up IPOs. With signal=True the listing gain really does rise with QIB subscription (plus noise)."""
    rng = np.random.default_rng(seed)
    qib = np.exp(rng.normal(2.0, 1.2, n))
    gain = (7 * np.log(qib) - 10 + rng.normal(0, noise, n)) if signal else rng.normal(8, 20, n)
    issue = rng.uniform(80, 900, n)
    return pd.DataFrame({
        "Company": [f"Synthetic Co {i}" for i in range(n)],
        "Listing Date": pd.date_range("2022-01-03", periods=n, freq="5D").strftime("%d-%b-%Y"),
        "Issue Price (Rs.)": issue.round(1), "Listing Open": (issue * (1 + gain / 100)).round(2),
        "QIB (x)": qib.round(2), "NII": (qib * 0.7).round(2), "Retail": rng.uniform(1, 30, n).round(2),
        "Issue Size (Rs Cr)": rng.uniform(100, 5000, n).round(0), "ROCE %": rng.uniform(5, 40, n).round(1),
        "P/E": rng.uniform(10, 90, n).round(1), "Peer P/E": rng.uniform(25, 70, n).round(1),
        "Listing At": rng.choice(["BSE, NSE", "BSE, NSE", "NSE SME"], n),
    })


# ---------------------------------------------------------------- parsing and mapping
def test_number_and_date_parsing_handles_the_messy_formats():
    assert bt.to_num("₹1,234.50") == 1234.5 and bt.to_num("54%") == 54 and bt.to_num("3.2x") == 3.2
    assert bt.to_num("512.00 to 539.00") == 539.0 and bt.to_num("(12.5)") == -12.5
    assert all(np.isnan(bt.to_num(v)) for v in ("", "NA", "-", None, "[.]", "Not announced yet"))
    assert bt.to_date("18-Dec-2026T") == pd.Timestamp("2026-12-18") and bt.to_date("Wed, Dec 24, 2026 T") == pd.Timestamp("2026-12-24")
    assert pd.isna(bt.to_date("garbage"))


def test_column_detection_uses_aliases_and_ignores_punctuation():
    m = bt.detect_mapping(["Company", "Listing Date", "Issue Price (Rs.)", "Listing Open", "QIB (x)", "HNI", "RII", "ROCE %", "Peer P/E", "P/E", "Listing At"])
    assert m["name"] == "Company" and m["issue_price"] == "Issue Price (Rs.)" and m["listing_price"] == "Listing Open"
    assert m["qib_x"] == "QIB (x)" and m["nii_x"] == "HNI" and m["retail_x"] == "RII" and m["roce"] == "ROCE %"
    assert m["peer_median_pe"] == "Peer P/E" and m["ipo_pe"] == "P/E" and m["board"] == "Listing At"


def test_load_computes_gain_filters_sme_and_reports_what_it_dropped():
    raw = synth(60)
    df, rep = bt.load(raw)
    assert (df["board"] == "Mainboard").all() and rep.dropped_sme > 0 and rep.rows_kept == len(df)
    row = raw[raw["Listing At"] != "NSE SME"].iloc[0]
    assert df["listing_gain_pct"].iloc[0] == pytest.approx((row["Listing Open"] / row["Issue Price (Rs.)"] - 1) * 100, rel=1e-6)
    assert df["listing_date"].is_monotonic_increasing
    both, _ = bt.load(raw, include_sme=True)
    assert len(both) == 60 and set(both["board"]) == {"Mainboard", "SME"}


def test_load_needs_a_target_and_drops_rows_without_one():
    with pytest.raises(ValueError):
        bt.load(pd.DataFrame({"Company": ["a"], "QIB": [3]}))
    raw = pd.DataFrame({"Company": ["a", "b"], "Issue Price": [100, 100], "Listing Price": [120, "NA"]})
    df, rep = bt.load(raw)
    assert len(df) == 1 and rep.dropped_no_target == 1


def test_explicit_mapping_overrides_detection_and_a_given_gain_column_is_used():
    raw = pd.DataFrame({"Co": ["a", "b", "c"], "Pop": [10, -5, 30], "Subs": [5, 1, 40]})
    df, _ = bt.load(raw, mapping={"name": "Co", "listing_gain_pct": "Pop", "qib_x": "Subs"})
    assert list(df["listing_gain_pct"]) == [10, -5, 30] and list(df["qib_x"]) == [5, 1, 40]


# ---------------------------------------------------------------- no hindsight leakage
def test_answer_key_columns_never_reach_the_scorer():
    assert not set(bt.INPUT_COLUMNS) & set(bt.ANSWER_KEY)
    df, _ = bt.load(synth(40))
    r = df.iloc[0].copy()
    fields = bt.row_fields(r)
    assert not set(fields) & set(bt.ANSWER_KEY) and not any("listing" in k for k in fields)
    # changing what the IPO later did must not change its score
    a = bt.score_frame(df.head(10))
    df2 = df.head(10).copy()
    df2["listing_gain_pct"] = 999.0
    df2["listing_price"] = 1.0
    b = bt.score_frame(df2)
    pd.testing.assert_series_equal(a["score_raw"], b["score_raw"])


def test_category_recompute_matches_the_real_scorer():
    df, _ = bt.load(synth(30))
    sc = bt.score_frame(df)
    again = bt.listing_raw_from_categories(sc, DEFAULT_CONFIG["category_weights"]["listing"])
    pd.testing.assert_series_equal(sc["score_raw"].astype(float), again.astype(float), check_names=False, atol=1e-9)


# ---------------------------------------------------------------- statistics
def test_real_signal_is_detected():
    sig, _ = bt.load(synth(200, signal=True))
    r = bt.evaluate(bt.score_frame(sig), boot=300)
    assert r["rank_corr"] > 0.3 and r["rank_corr_ci"][0] > 0
    assert any("excludes zero" in t for t in r["verdict_text"])


def test_the_harness_says_so_when_a_simple_baseline_beats_the_scorer():
    # here gains are driven by QIB alone, so ranking by QIB must beat a scorer that dilutes it with unrelated inputs
    sc = bt.score_frame(bt.load(synth(200, signal=True))[0])
    r = bt.evaluate(sc, boot=300)
    assert r["vs_qib_ci"][1] < 0
    assert any("reliably worse" in t for t in r["verdict_text"])


def test_noise_rarely_looks_like_a_signal():
    """A 95% interval excludes zero by chance about 1 time in 20 on pure noise. Over many noise datasets the false-alarm
    rate must stay small, and it must never be flagged with the 'excludes zero' wording when the interval includes zero."""
    false_alarms = 0
    for seed in range(100, 125):
        noise, _ = bt.load(synth(120, signal=False, seed=seed))
        q = bt.evaluate(bt.score_frame(noise), boot=100)
        lo, hi = q["rank_corr_ci"]
        flagged = any("excludes zero" in t for t in q["verdict_text"])
        assert flagged == (lo > 0), (seed, lo, hi)  # the wording always matches the interval
        false_alarms += lo > 0
    assert false_alarms <= 5, false_alarms  # expected about 1 of 25


def test_small_samples_are_flagged_as_anecdotes():
    df, _ = bt.load(synth(24))
    r = bt.evaluate(bt.score_frame(df), boot=100)
    assert any("far too few" in t for t in r["verdict_text"])


def test_spearman_edge_cases():
    assert bt.spearman(pd.Series([1, 2, 3, 4]), pd.Series([1, 2, 3, 4])) == pytest.approx(1.0)
    assert bt.spearman(pd.Series([1, 1, 1]), pd.Series([1, 2, 3])) is None
    assert bt.spearman(pd.Series([1, 2]), pd.Series([1, 2])) is None
    assert bt.corr_ci(pd.Series([1, 2, 3]), pd.Series([1, 2, 3])) is None


def test_buckets_baselines_and_time_split():
    df, _ = bt.load(synth(120))
    sc = bt.score_frame(df)
    b = bt.bucket_table(sc)
    assert list(b["bucket"]) == ["Lowest", "Middle", "Highest"] and b["n"].sum() == sc["score_raw"].notna().sum()
    assert b["mean_gain"].iloc[-1] > b["mean_gain"].iloc[0]  # higher score bucket gained more (the synthetic signal)
    bl = bt.baselines(sc)
    assert {"This scorer (listing view, raw)", "QIB subscription alone"} <= set(bl["signal"])
    tr, te = bt.time_split(sc, 0.6)
    assert len(tr) + len(te) == len(sc) and tr["listing_date"].max() <= te["listing_date"].min()


# ---------------------------------------------------------------- tuning is a suggestion, validated out of sample
def test_tuning_never_mutates_config_and_reports_held_out_result():
    cfg_before = copy.deepcopy(DEFAULT_CONFIG)
    df, _ = bt.load(synth(220, signal=True, seed=3))
    r = bt.evaluate(bt.score_frame(df), tune=True, boot=300)
    t = r["tuning"]
    assert DEFAULT_CONFIG == cfg_before
    assert set(t["suggested"]) == set(t["defaults"]) and t["train_corr_after_search"] >= t["train_corr_before"] - 1e-9
    assert "test_corr_suggested" in t and isinstance(t["justified"], bool)
    assert any("Suggested weights" in x for x in r["verdict_text"])
    # only categories the data actually contains can move
    for c in set(t["defaults"]) - set(t["movable"]):
        assert t["suggested"][c] == pytest.approx(t["defaults"][c])


def test_tuning_on_pure_noise_is_not_declared_justified():
    df, _ = bt.load(synth(220, signal=False, seed=11))
    r = bt.evaluate(bt.score_frame(df), tune=True, boot=300)
    assert r["tuning"]["justified"] is False


def test_markdown_report_renders_everything():
    df, rep = bt.load(synth(150))
    r = bt.evaluate(bt.score_frame(df), tune=True, boot=200)
    md = bt.to_markdown(r, rep)
    for part in ("# Backtest report", "## Conclusions", "Listing gain by score bucket", "Versus simple baselines", "Held-out test", "never applied"):
        assert part in md


def test_csv_roundtrip_through_a_file_like_object():
    buf = io.StringIO(synth(40).to_csv(index=False))
    df, rep = bt.load(pd.read_csv(buf))
    assert rep.rows_kept == len(df) > 0


# ================================================================== percentage forecast
def scored(n=200, seed=5, **kw):
    return bt.score_frame(bt.load(synth(n, seed=seed, **kw), include_sme=True)[0])


def test_forecast_refuses_to_fit_on_too_little_data():
    with pytest.raises(ValueError, match="at least"):
        bt.fit_gain_model(scored(30))


def test_forecast_beats_predicting_the_average_when_there_is_signal_and_accuracy_is_ordered():
    m = bt.fit_gain_model(scored(220, noise=6))
    o, base = m["oof"], m["baseline_mean"]
    assert o["mae"] < base["mae"] * 0.8
    assert o["within3"] <= o["within5"] <= o["within10"]  # a wider band can only contain more
    assert m["n_train"] == 220 and set(m["features"]) <= set(bt.FORECAST_FEATURES)


def test_the_plus_minus_3_rate_depends_on_how_noisy_the_gains_are():
    """This is the honest core of the target: with little scatter ±3 is reachable, with realistic scatter it is not."""
    quiet = bt.fit_gain_model(scored(220, noise=2))["oof"]["within3"]
    loud = bt.fit_gain_model(scored(220, noise=20))["oof"]["within3"]
    assert quiet > loud + 15, (quiet, loud)


def test_on_pure_noise_the_forecast_does_not_pretend_to_know():
    m = bt.fit_gain_model(scored(220, signal=False, seed=9))
    assert m["oof"]["mae"] >= m["baseline_mean"]["mae"] * 0.9  # ridge shrinkage keeps it from beating the average by fitting noise


def test_prediction_has_a_range_reports_what_is_missing_and_never_uses_hindsight():
    m = bt.fit_gain_model(scored(220, noise=6))
    full = {"qib_x": 40.0, "nii_x": 25.0, "retail_x": 8.0, "issue_size_cr": 900.0, "nifty_30d_return": 1.0}
    p = bt.predict_gain(m, full, score_raw=60.0)
    assert p["low"] < p["point"] < p["high"] and p["uses_subscription"] and p["n_train"] == 220
    hi = bt.predict_gain(m, {**full, "qib_x": 200.0}, 60.0)["point"]
    lo = bt.predict_gain(m, {**full, "qib_x": 1.0}, 60.0)["point"]
    assert hi > lo  # more QIB demand -> a higher expected gain (the planted relationship)
    thin = bt.predict_gain(m, {}, None)
    assert thin["missing"] and not thin["uses_subscription"]
    # the forecast's inputs contain no listing-day information, and changing the outcome cannot change a prediction
    assert not any("listing" in c or "close" in c for c in bt.FORECAST_FEATURES)
    assert bt.predict_gain(m, {**full, "listing_gain_pct": 999.0, "listing_price": 1.0}, 60.0)["point"] == pytest.approx(p["point"])


def test_model_roundtrips_and_bad_files_are_ignored(tmp_path):
    m = bt.fit_gain_model(scored(120, noise=6))
    path = tmp_path / "gain_model.json"
    bt.save_model(m, path)
    back = bt.load_model(path)
    assert back["features"] == m["features"] and back["intercept"] == pytest.approx(m["intercept"])
    assert bt.predict_gain(back, {"qib_x": 10.0}, 55.0)["point"] == pytest.approx(bt.predict_gain(m, {"qib_x": 10.0}, 55.0)["point"])
    assert bt.load_model(tmp_path / "missing.json") is None
    path.write_text("{not json", encoding="utf-8")
    assert bt.load_model(path) is None
    path.write_text('{"version": 99, "features": ["x"]}', encoding="utf-8")
    assert bt.load_model(path) is None


def test_held_out_forecast_report_and_plain_words_conclusion():
    sc = scored(220, noise=8)
    r = bt.evaluate(sc, boot=100)
    fc = r["forecast"]
    assert fc and fc["train_n"] + fc["test_n"] == len(sc) and {"model", "mean_only"} <= set(fc)
    text = " ".join(r["verdict_text"])
    assert "within ±3" in text and "standard deviation" in text
    md = bt.to_markdown(r)
    assert "Forecast of the listing gain in %" in md and "within ±3" in md
    assert bt.forecast_report(scored(30)) is None  # too little data: no report rather than a fragile one


def test_gmp_baseline_is_reported_when_the_file_has_gmp():
    df = scored(200, noise=6)
    df["gmp_pct"] = df["listing_gain_pct"] * 0.4 + np.random.default_rng(0).normal(0, 6, len(df))  # a made-up, imperfect GMP
    m = bt.fit_gain_model(df)
    assert m["baseline_gmp"] and m["baseline_gmp"]["n"] >= 150 and "gmp_pct" in m["features"]


def test_iso_dates_are_read_year_first_without_warnings():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert bt.to_date("2026-12-11") == pd.Timestamp("2026-12-11")
        assert bt.to_date("2026-10-05T00:00:00") == pd.Timestamp("2026-10-05")
    assert bt.to_date("05-10-2026") == pd.Timestamp("2026-10-05")  # day-first still applies to other formats


def test_forecast_uses_total_subscription_when_that_is_all_there_is():
    df = scored(160, noise=5)
    df = df.drop(columns=["qib_x", "nii_x", "retail_x"])
    df["total_x"] = np.exp((df["listing_gain_pct"] + 10) / 7 + np.random.default_rng(2).normal(0, 0.3, len(df)))  # made-up overall subscription
    m = bt.fit_gain_model(df)
    assert "log_total" in m["features"] and not {"log_qib", "log_nii", "log_retail"} & set(m["features"])
    p = bt.predict_gain(m, {"total_x": 50.0}, None)
    assert p["uses_subscription"] and bt.predict_gain(m, {"total_x": 50.0}, None)["point"] > bt.predict_gain(m, {"total_x": 1.2}, None)["point"]


def test_several_csvs_are_combined_deduplicated_and_ordered_by_date():
    a, b = synth(60, seed=1), synth(60, seed=2)
    b["Listing Date"] = pd.date_range("2021-01-04", periods=60, freq="5D").strftime("%d-%b-%Y")  # an older period
    b["Extra Column"] = 1  # columns need not match between files
    both = bt.combine([a, b, a.head(10)])  # the last frame repeats ten rows already in `a`
    df, rep = bt.load(both, include_sme=True)
    assert rep.dropped_duplicate == 10 and len(df) == 120
    assert df["listing_date"].is_monotonic_increasing and df["listing_date"].iloc[0].year == 2021


def test_model_records_gmp_bias_and_flags_a_missing_gmp():
    df = scored(200, noise=6)
    df["gmp_pct"] = df["listing_gain_pct"] + 4.0 + np.random.default_rng(3).normal(0, 3, len(df))  # a made-up GMP that overstates by about 4 points
    m = bt.fit_gain_model(df)
    assert m["gmp_bias"]["n"] == 200 and 3.0 < m["gmp_bias"]["mean_overstatement_pts"] < 5.0
    with_gmp = bt.predict_gain(m, {"gmp_pct": 20.0, "total_x": 30.0}, 60.0)
    without = bt.predict_gain(m, {"total_x": 30.0}, 60.0)
    assert with_gmp["needs_gmp"] and not with_gmp["gmp_missing"] and without["gmp_missing"]
    assert with_gmp["point"] < 20.0 + 1  # the forecast allows for GMP overstating the gain
