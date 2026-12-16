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


def synth(n=150, signal=True, seed=1):
    """Made-up IPOs. With signal=True the listing gain really does rise with QIB subscription (plus noise)."""
    rng = np.random.default_rng(seed)
    qib = np.exp(rng.normal(2.0, 1.2, n))
    gain = (7 * np.log(qib) - 10 + rng.normal(0, 12, n)) if signal else rng.normal(8, 20, n)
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
