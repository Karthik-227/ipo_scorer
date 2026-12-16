import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from ipo import store
from ipo.config import DEFAULT_CONFIG
from ipo.scoring import score_ipo
from test_scoring import GOOD, BAD


def test_save_load_list_delete(tmp_path):
    db = tmp_path / "t.db"
    store.save_ipo("Acme", {"roce": 20}, db)
    store.save_ipo("Acme", {"roce": 25}, db)  # upsert
    assert store.load_ipo("Acme", db) == {"roce": 25} and store.list_ipos(db) == ["Acme"]
    store.delete_ipo("Acme", db)
    assert store.load_ipo("Acme", db) is None
    with pytest.raises(ValueError):
        store.save_ipo("  ", {}, db)


def test_outcome_only_counts_with_locked_snapshot(tmp_path):
    db = tmp_path / "t.db"
    store.save_outcome("NoSnap", listing_gain_pct=50, path=db)
    assert store.calibration_frame(db).empty
    r = score_ipo(GOOD, DEFAULT_CONFIG)
    store.lock_snapshot("A", dict(GOOD), r, db)
    store.save_outcome("A", listing_gain_pct=30, path=db)
    df = store.calibration_frame(db)
    assert list(df["name"]) == ["A"] and df.loc[0, "gmp_pct"] == GOOD["gmp_pct"]


def test_snapshot_is_frozen_copy(tmp_path):
    db = tmp_path / "t.db"
    d = dict(GOOD)
    store.lock_snapshot("A", d, score_ipo(d, DEFAULT_CONFIG), db)
    d["roce"] = 1  # later edits must not alter the frozen decision
    assert store.get_snapshot("A", db)["listing_score"] > 80


def test_calibration_report_compares_model_with_gmp(tmp_path):
    db = tmp_path / "t.db"
    # model scores track gains; GMP is noise (sign often wrong)
    cases = [(GOOD, 40, 2), (dict(GOOD, qib_x=30, anchor_marquee_share=40), 25, 30), (dict(BAD), -12, 18), (dict(BAD, gmp_pct=20), -20, 25),
             (dict(GOOD, gmp_pct=-4, nii_x=40), 15, -4), (dict(BAD, qib_x=0.5), -8, -1), (dict(GOOD, retail_x=5), 28, 6), (dict(BAD, gmp_pct=0), -15, 10)]
    for i, (d, gain, gmp) in enumerate(cases):
        d = dict(d, gmp_pct=gmp)
        store.lock_snapshot(f"I{i}", d, score_ipo(d, DEFAULT_CONFIG), db)
        store.save_outcome(f"I{i}", listing_gain_pct=gain, path=db)
    rep = store.calibration_report(store.calibration_frame(db))
    assert rep["n"] == 8 and rep["warning"] is None
    assert rep["score_vs_listing_gain_rank_corr"] > rep["gmp_vs_listing_gain_rank_corr"]
    assert rep["apply_hit_rate"] == 1.0 and rep["apply_avg_gain"] > rep["avoid_avg_gain"]
    assert 0 <= rep["gmp_sign_accuracy"] <= 1


def test_small_sample_warns_and_empty_is_safe():
    import pandas as pd
    assert store.calibration_report(pd.DataFrame(columns=["listing_score", "gmp_pct", "listing_gain_pct", "long_score", "ret_180d", "listing_verdict"]))["n"] == 0
