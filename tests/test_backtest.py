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


# ================================================================== inputs are capped to the range the model learned from
def test_extreme_inputs_are_capped_and_reported_instead_of_extrapolated():
    m = bt.fit_gain_model(scored(220, noise=6))
    assert "log_size" in m["features"] and set(m["lo"]) == set(m["features"])
    base = {"qib_x": 20.0, "nii_x": 15.0, "retail_x": 5.0, "issue_size_cr": 800.0, "nifty_30d_return": 1.0}
    typical = bt.predict_gain(m, base, 60.0)
    giant = bt.predict_gain(m, {**base, "issue_size_cr": 5_000_000.0}, 60.0)  # an absurdly large issue
    at_cap = bt.predict_gain(m, {**base, "issue_size_cr": float(np.expm1(m["hi"]["log_size"]))}, 60.0)
    assert giant["point"] == pytest.approx(at_cap["point"])  # beyond the cap changes nothing: no wild extrapolation
    assert "issue size" in giant["capped"] and not typical["capped"]
    wild = bt.predict_gain(m, {**base, "qib_x": 1e9}, 60.0)
    assert "QIB subscription" in wild["capped"] and abs(wild["point"]) < 1000


def test_models_saved_before_capping_still_work_uncapped():
    m = bt.fit_gain_model(scored(160, noise=6))
    old = {k: v for k, v in m.items() if k not in ("lo", "hi")}
    p = bt.predict_gain(old, {"qib_x": 30.0, "issue_size_cr": 500.0}, 60.0)
    assert p["capped"] == [] and p["low"] < p["point"] < p["high"]


def test_accuracy_is_still_measured_out_of_fold_with_the_cap_applied():
    df = scored(220, noise=6)
    feats = bt.forecast_features(df)[["log_qib", "log_size"]].dropna()
    c = bt._fit_core(feats, df.loc[feats.index, "listing_gain_pct"], 10.0)
    assert c["lo"]["log_size"] < c["hi"]["log_size"]  # the size column really is mapped and capped
    m = bt.fit_gain_model(df)
    assert "log_size" in m["features"] and m["oof"]["n"] == 220 and m["oof"]["mae"] < m["baseline_mean"]["mae"]


def test_common_issue_size_headers_are_recognised():
    for h in ("Issue Size (Rs Cr)", "Issue Size (₹ Cr)", "Issue Size Cr", "Total Issue Amount"):
        assert bt.detect_mapping(["Company", h]).get("issue_size_cr") == h, h


def test_gmp_credit_and_the_held_out_report_still_work():
    df = scored(200, noise=6)
    df["gmp_pct"] = df["listing_gain_pct"] * 0.8 + np.random.default_rng(4).normal(0, 4, len(df))
    m = bt.fit_gain_model(df)
    p = bt.predict_gain(m, {"gmp_pct": 20.0, "qib_x": 30.0}, 60.0)
    assert 0 < p["gmp_credit"] < 2
    assert bt.forecast_report(df)["model"]["n"] > 0


# ================================================================== GMP-anchored model (the headline forecast)
def gmp_frame(n=240, seed=8, slope=0.9, offset=-4.0, hetero=True):
    """Made-up IPOs whose gain really is offset + slope*GMP + noise, with noise that grows with the GMP (as in real data)."""
    rng = np.random.default_rng(seed)
    gmp = np.abs(rng.lognormal(2.3, 1.0, n)) - 2
    noise = rng.normal(0, 1, n) * ((2 + 0.18 * np.abs(gmp)) if hetero else 5.0)
    df = pd.DataFrame({"listing_gain_pct": offset + slope * gmp + noise, "gmp_pct": gmp, "total_x": np.exp(rng.normal(2.6, 1.3, n)),
                       "listing_date": pd.date_range("2024-01-01", periods=n, freq="4D")})
    return df


def test_gmp_model_recovers_the_planted_correction_and_beats_the_baselines():
    m = bt.fit_gmp_model(gmp_frame())
    a, b = m["coef"][0], m["coef"][1]
    assert 0.75 < b < 1.05 and -8 < a < 0
    assert m["oof"]["mae"] < m["baseline_median"]["mae"] * 0.6
    assert m["oof"]["n"] == m["baseline_gmp"]["n"] == m["n_train"] == 240
    assert m["gmp_bias"]["mean_overstatement_pts"] > 0  # the planted GMP overstates by about 4 points at zero


def test_ranges_widen_with_the_size_of_the_gmp():
    m = bt.fit_gmp_model(gmp_frame(n=400))
    width = {k: v["p90"] - v["p10"] for k, v in m["resid"].items()}
    assert width["30%+"] > width["under 5%"] * 2, width


def test_prediction_uses_the_gmp_path_when_gmp_is_given_and_the_fallback_otherwise():
    df = gmp_frame(n=240)
    full = scored(200, noise=6)  # a frame without GMP, to build the ridge fallback
    ridge = bt.fit_gain_model(full)
    ridge["gmp_model"] = bt.fit_gmp_model(df)
    with_g = bt.predict_gain(ridge, {"gmp_pct": 12.0, "total_x": 8.0}, 60.0)
    without = bt.predict_gain(ridge, {"qib_x": 8.0, "total_x": 8.0}, 60.0)
    assert with_g["path"] == "gmp" and without["path"] == "ridge"
    assert with_g["low"] < with_g["point"] < with_g["high"] and with_g["range_bucket"] == "5-15%"
    assert with_g["gmp_credit"] == pytest.approx(ridge["gmp_model"]["coef"][1])
    small, big = bt.predict_gain(ridge, {"gmp_pct": 2.0}, None), bt.predict_gain(ridge, {"gmp_pct": 40.0}, None)
    assert (big["high"] - big["low"]) > (small["high"] - small["low"])  # a bigger GMP gets a wider range
    assert bt.predict_gain(ridge, {"gmp_pct": 60.0, "total_x": 8.0}, None)["point"] > bt.predict_gain(ridge, {"gmp_pct": 20.0, "total_x": 8.0}, None)["point"]


def test_extreme_gmp_and_subscription_are_capped_not_extrapolated():
    m = {"gmp_model": bt.fit_gmp_model(gmp_frame())}
    wild = bt.predict_gain(m, {"gmp_pct": 5000.0, "total_x": 1e9}, None)
    edge = bt.predict_gain(m, {"gmp_pct": m["gmp_model"]["hi_g"], "total_x": float(np.expm1(m["gmp_model"]["hi_t"]))}, None)
    assert wild["point"] == pytest.approx(edge["point"]) and set(wild["capped"]) == {"GMP", "total subscription"}


def test_missing_total_subscription_is_reported_and_handled():
    m = {"gmp_model": bt.fit_gmp_model(gmp_frame())}
    p = bt.predict_gain(m, {"gmp_pct": 10.0}, None)
    assert p["missing"] == ["total subscription"] and not p["uses_subscription"] and p["low"] < p["point"] < p["high"]


def test_models_are_refused_without_enough_gmp_data_and_fit_models_degrades_gracefully():
    with pytest.raises(ValueError, match="no GMP"):
        bt.fit_gmp_model(scored(120, noise=6))
    with pytest.raises(ValueError, match="at least"):
        bt.fit_gmp_model(gmp_frame(n=20))
    only_ridge = bt.fit_models(scored(160, noise=6))
    assert "gmp_model" not in only_ridge and only_ridge["features"]
    both = scored(200, noise=6)
    both["gmp_pct"] = both["listing_gain_pct"] + 4 + np.random.default_rng(6).normal(0, 4, len(both))
    assert "gmp_model" in bt.fit_models(both)


def test_gmp_model_is_in_the_held_out_report_and_survives_a_save_roundtrip(tmp_path):
    df = scored(240, noise=6)
    df["gmp_pct"] = df["listing_gain_pct"] + 4 + np.random.default_rng(9).normal(0, 5, len(df))
    rep = bt.forecast_report(df)
    assert rep["gmp_model"]["model"]["n"] >= 10 and rep["gmp_model"]["gmp_raw"]["n"] == rep["gmp_model"]["model"]["n"]
    path = tmp_path / "m.json"
    bt.save_model(bt.fit_models(df), path)
    back = bt.load_model(path)
    assert bt.predict_gain(back, {"gmp_pct": 15.0, "total_x": 5.0}, None)["path"] == "gmp"


def test_the_gmp_model_uses_no_listing_day_information():
    m = bt.fit_gmp_model(gmp_frame())
    p0 = bt.predict_gain({"gmp_model": m}, {"gmp_pct": 10.0, "total_x": 5.0}, None)["point"]
    p1 = bt.predict_gain({"gmp_model": m}, {"gmp_pct": 10.0, "total_x": 5.0, "listing_gain_pct": 999.0, "listing_price": 1.0}, None)["point"]
    assert p0 == pytest.approx(p1)


# ====================================================================== dates, and the verdict-vs-forecast check
def test_slash_dates_are_read_month_first_or_day_first_from_the_whole_column():
    us = ["10/5/2026", "10/6/2026", "12/15/2026", "11/3/2026"]  # 12/15 can only be month-first, so 10/5 is 5 October
    assert bt.date_order(us) == "mdy" and bt.to_date("10/5/2026", bt.date_order(us)) == pd.Timestamp("2026-10-05")
    indian = ["10/5/2026", "25/5/2026"]  # 25/5 can only be day-first
    assert bt.date_order(indian) == "dmy" and bt.to_date("10/5/2026", bt.date_order(indian)) == pd.Timestamp("2026-05-10")
    assert bt.date_order(["10/5/2026"]) == "dmy"  # no evidence: Indian day-first, as before
    assert bt.to_date("2026-10-05", "mdy") == pd.Timestamp("2026-10-05")  # ISO is never swapped


def test_load_reads_an_ambiguous_us_style_date_column_correctly():
    raw = synth(60)
    raw["Listing Date"] = pd.date_range("2026-10-05", periods=60, freq="2D").strftime("%m/%d/%Y").str.lstrip("0").str.replace("/0", "/")
    df, _ = bt.load(raw)
    # (SME rows are dropped, so the first row may be gone; a wrong day-first reading would put dates in May-June or scramble the order)
    assert df["listing_date"].min() >= pd.Timestamp("2026-10-05") and df["listing_date"].max() <= pd.Timestamp("2027-02-05") and df["listing_date"].is_monotonic_increasing


def test_reconciliation_check_removes_contradictions_and_reports_before_after():
    df, _ = bt.load(synth(200, noise=10))
    df["gmp_pct"] = df["listing_gain_pct"] * 0.8 + 3 + np.random.default_rng(2).normal(0, 6, len(df))
    df["total_x"] = np.exp(df["listing_gain_pct"].clip(-20, 80) / 25 + 1.5)
    r = bt.reconciliation_check(bt.score_frame(df))
    assert r and r["n"] >= 100 and r["contradictions_after"] == 0 and r["contradictions_before"] >= r["contradictions_after"]
    assert r["after"]["n"] > 0 and r["before"]["n"] > 0
    assert bt.reconciliation_check(bt.score_frame(df.drop(columns=["gmp_pct"]))) is None


def _gmp_frame(n=240, effect=0.0, seed=4):
    rng = np.random.default_rng(seed)
    gmp = rng.normal(12, 14, n).clip(-5, 70)
    total = np.exp(rng.normal(2.5, 1.0, n))
    extra = rng.normal(0, 1, n)
    gain = 1.0 * gmp + 2 * np.log1p(total) - 8 + effect * extra + rng.normal(0, 5, n)
    return pd.DataFrame({"gmp_pct": gmp, "total_x": total, "listing_gain_pct": gain, "listing_date": pd.date_range("2024-01-01", periods=n, freq="3D"),
                         "roce": extra + rng.normal(0, 0.1, n), "debt_equity": rng.normal(0, 1, n)})


def test_factor_test_finds_a_real_factor_and_does_not_invent_one():
    t = bt.factor_test(_gmp_frame(effect=8.0), ["roce", "debt_equity"], reps=5).set_index("factor")
    assert t.loc["roce", "verdict"] == "helps" and t.loc["roce", "d_forward"] < -1.0
    assert t.loc["debt_equity", "verdict"] != "helps"  # pure noise is never called helpful
    none = bt.factor_test(_gmp_frame(effect=0.0), ["roce", "debt_equity"], reps=5)
    assert (none["verdict"] != "helps").all()
    with pytest.raises(ValueError):
        bt.factor_test(_gmp_frame().drop(columns=["gmp_pct"]))


# ====================================================================== later prices, the long-term test and the hold forecast
def _hold_frame(n=200, signal=True, seed=5):
    """Made-up IPOs with later prices. With signal=True the 6-month return really does rise with the (hidden) quality that the long-term score sees via ROCE."""
    rng = np.random.default_rng(seed)
    roce = rng.uniform(5, 40, n)
    gain = rng.normal(10, 20, n)
    issue = rng.uniform(100, 600, n)
    opn = issue * (1 + gain / 100)
    drift = (0.8 * (roce - 22) if signal else 0.0) + rng.normal(0, 12, n)
    dates = pd.date_range("2024-01-01", periods=n, freq="3D")
    return pd.DataFrame({"name": [f"Co {i} Ltd" for i in range(n)], "listing_date": dates, "issue_price": issue, "listing_price": opn, "roce": roce,
                         "price_3m": opn * (1 + drift / 200), "price_6m": opn * (1 + drift / 100), "price_1y": opn * (1 + drift / 50)})


def test_hold_returns_are_computed_from_issue_and_from_listing_and_future_prices_are_blanked():
    df, _ = bt.load(_hold_frame(60))
    assert {"ret_6m_pct", "post_6m_pct", "ret_1y_pct", "ret_3m_pct"} <= set(df.columns)
    r = df.iloc[0]
    assert r["ret_6m_pct"] == pytest.approx((r["price_6m"] / r["issue_price"] - 1) * 100)
    assert (1 + r["ret_6m_pct"] / 100) == pytest.approx((1 + r["post_6m_pct"] / 100) * (1 + r["listing_gain_pct"] / 100))
    late = bt.add_hold_returns(df.copy(), today=df["listing_date"].min() + pd.Timedelta(days=200))  # only the first IPOs are 6 months old
    assert late["ret_6m_pct"].notna().sum() < len(df) and late["ret_3m_pct"].notna().sum() > late["ret_6m_pct"].notna().sum() > late["ret_1y_pct"].notna().sum()
    assert late.attrs["future_prices_blanked"] > 0


def test_prices_attach_by_name_ignoring_ltd_and_case_and_unmatched_are_reported():
    base, _ = bt.load(_hold_frame(60).drop(columns=["price_3m", "price_6m", "price_1y"]))
    px = pd.DataFrame({"Company": [n.replace(" Ltd", "").upper() for n in base["name"][:50]] + ["Unknown Co"], "Price after 6 months": np.linspace(100, 300, 51)})
    out, rep = bt.attach_prices(base, px, today="2030-01-01")
    assert rep["matched"] == 50 and rep["unmatched"] == ["Unknown Co"] and out["price_6m"].notna().sum() == 50 and out["ret_6m_pct"].notna().sum() == 50
    with pytest.raises(ValueError):
        bt.attach_prices(base, pd.DataFrame({"Company": ["x"], "Something": [1]}))


def test_a_prices_file_labelled_as_estimates_needs_an_explicit_override_and_is_flagged():
    base, _ = bt.load(_hold_frame(60).drop(columns=["price_3m", "price_6m", "price_1y"]))
    px = pd.DataFrame({"Company Name": base["name"], "Approx. 6M Price (₹)": 150.0, "Data Basis": ["Approx. Model Est."] * 30 + ["Actual close"] * 30})
    with pytest.raises(ValueError, match="estimates"):
        bt.attach_prices(base, px, today="2030-01-01")
    out, rep = bt.attach_prices(base, px, allow_estimates=True, today="2030-01-01")
    assert rep["estimated_rows"] == 30 and int(out["price_estimated"].sum()) == 30
    clean = px.assign(**{"Data Basis": "Exchange close"})
    assert bt.attach_prices(base, clean, today="2030-01-01")[1]["estimated_rows"] == 0  # real prices pass without any override


def test_later_prices_never_reach_the_scorer():
    assert {"price_3m", "price_6m", "price_1y", "ret_3m_pct", "ret_6m_pct", "ret_1y_pct"} <= set(bt.ANSWER_KEY)
    df, _ = bt.load(_hold_frame(40))
    assert not set(bt.row_fields(df.iloc[0])) & set(bt.ANSWER_KEY)


def test_long_term_test_finds_real_signal_and_does_not_invent_one():
    good = bt.long_term_report(bt.score_frame(bt.load(_hold_frame(220, signal=True))[0]), "6m")
    assert good["n"] >= 100 and good["rank_corr"] > 0.15 and good["rank_corr_ci"][0] > 0
    none = bt.long_term_report(bt.score_frame(bt.load(_hold_frame(220, signal=False, seed=9))[0]), "6m")
    assert none["rank_corr_ci"][0] <= 0 <= none["rank_corr_ci"][1] or abs(none["rank_corr"]) < 0.15
    text = " ".join(bt.interpret_long_term(none))
    assert "Tested on" in text and "Caveats" in text
    assert bt.long_term_report(bt.score_frame(bt.load(_hold_frame(20))[0]), "6m")["too_few"]
    assert bt.long_term_report(bt.score_frame(bt.load(_hold_frame(60).drop(columns=["price_3m", "price_6m", "price_1y"]))[0]), "6m") is None
    assert "no later prices" in bt.interpret_long_term(None)[0]
    assert "Long-term view test" in bt.long_term_markdown(good)


def test_hold_model_uses_the_plain_average_when_nothing_beats_it_and_a_model_when_something_does():
    rng = np.random.default_rng(3)
    n = 220
    df = pd.DataFrame({"listing_date": pd.date_range("2024-01-01", periods=n, freq="3D"), "gmp_pct": rng.normal(12, 14, n), "total_x": np.exp(rng.normal(2.5, 1, n)),
                       "long_raw": rng.uniform(30, 80, n)})
    df["listing_gain_pct"] = df["gmp_pct"] + 2 * np.log1p(df["total_x"]) - 8 + rng.normal(0, 5, n)
    df["ret_6m_pct"] = rng.normal(5, 25, n)  # unrelated to anything
    avg = bt.fit_hold_model(df, "6m")
    assert avg["basis"] == "average" and avg["median"] == pytest.approx(df["ret_6m_pct"].median())
    df["ret_6m_pct"] = 0.9 * df["listing_gain_pct"] + rng.normal(0, 6, n)  # holding return carries the listing gain
    mod = bt.fit_hold_model(df, "6m")
    assert mod["basis"] == "model" and mod["mae"] < mod["mae_average"] - 3 and mod["model_test"]["change_ci"][1] < 0
    hm = {"6m": mod}
    lo, hi = bt.predict_hold(hm, 0.0, 50.0)["6m"], bt.predict_hold(hm, 40.0, 50.0)["6m"]
    assert hi["point"] > lo["point"] + 15 and lo["low"] < lo["point"] < lo["high"] and lo["basis"] == "model"
    assert bt.predict_hold(hm, None, None)["6m"]["basis"] == "average"  # no listing forecast: the past average, not a guess
    assert bt.predict_hold(None) == {} and bt.fit_hold_model(df.head(20), "6m") is None


def test_models_saved_by_fit_models_carry_the_hold_forecasts(tmp_path):
    df, _ = bt.load(_hold_frame(200))
    df["gmp_pct"] = df["listing_gain_pct"] * 0.8 + 3
    df["total_x"] = np.exp(df["listing_gain_pct"].clip(-20, 80) / 25 + 1.5)
    m = bt.fit_models(bt.score_frame(df))
    assert set(m["hold_models"]) == {"3m", "6m", "1y"}
    path = bt.save_model(m, tmp_path / "m.json")
    assert set(bt.load_model(path)["hold_models"]) == {"3m", "6m", "1y"}  # survives saving and loading as plain JSON


def test_read_price_tables_finds_the_header_row_in_a_workbook(tmp_path):
    p = tmp_path / "prices.xlsx"
    body = pd.DataFrame({"Company Name": ["A Ltd", "B Ltd", None], "Approx. 6M Price (₹)": [10.0, 20.0, None]})
    with pd.ExcelWriter(p) as xw:
        pd.DataFrame([["Title row"], ["Note row"], [None]]).to_excel(xw, sheet_name="Data", header=False, index=False)
        body.to_excel(xw, sheet_name="Data", startrow=3, index=False)
        pd.DataFrame({"Metric": ["x"], "Value": [1]}).to_excel(xw, sheet_name="Summary", index=False)
    tabs = bt.read_price_tables(p)
    assert len(tabs) == 1 and list(tabs[0]["Company Name"]) == ["A Ltd", "B Ltd"]
