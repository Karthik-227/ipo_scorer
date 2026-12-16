import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from ipo import ledger, sources, store

FIX = Path(__file__).parent / "fixtures"


def row(**kw):
    base = {"name": "Acme", "issue_price": 100.0, "lot_size": 50, "lots_applied": 1, "app_listing_verdict": "APPLY", "predicted_gain_pct": 20.0}
    base.update(kw)
    return base


def test_profit_maths_for_a_listed_and_allotted_ipo():
    d = ledger.derive(row(shares_allotted=50, listing_price=130.0, charges=40.0))
    assert d["listing_gain_pct"] == pytest.approx(30.0)
    assert d["net_profit"] == pytest.approx(50 * 30 - 40)  # 1,460
    assert d["money_used"] == 5000 and d["prediction_error_pct"] == pytest.approx(10.0) and d["call_right"] is True
    assert d["status"].startswith("Listed") and "assumed" in d["status"]


def test_selling_later_at_a_different_price_uses_the_sell_price():
    d = ledger.derive(row(shares_allotted=50, listing_price=130.0, sell_price=150.0, charges=0))
    assert d["net_profit"] == 2500 and d["listing_gain_pct"] == pytest.approx(30.0) and d["status"] == "Listed"


def test_loss_and_wrong_call():
    d = ledger.derive(row(shares_allotted=100, listing_price=90.0, charges=25.5))
    assert d["net_profit"] == pytest.approx(-1000 - 25.5) and d["call_right"] is False


def test_not_allotted_pending_and_awaiting_listing():
    assert ledger.derive(row(shares_allotted=0))["net_profit"] == 0.0 and ledger.derive(row(shares_allotted=0))["status"] == "Not allotted"
    p = ledger.derive(row())
    assert p["status"] == "Waiting for allotment" and p["net_profit"] is None and p["call_right"] is None
    a = ledger.derive(row(shares_allotted=50))
    assert a["status"] == "Allotted, awaiting listing" and a["net_profit"] is None
    n = ledger.derive(row(listing_price=120.0))  # listed, but allotment not entered
    assert n["status"] == "Listed, allotment not entered" and n["net_profit"] is None and n["listing_gain_pct"] == pytest.approx(20.0)


def test_non_favourable_call_is_right_when_it_did_not_gain():
    assert ledger.derive(row(app_listing_verdict="AVOID", shares_allotted=50, listing_price=95.0))["call_right"] is True
    assert ledger.derive(row(app_listing_verdict="NEUTRAL", shares_allotted=50, listing_price=110.0))["call_right"] is False
    assert ledger.derive(row(app_listing_verdict=None, shares_allotted=50, listing_price=110.0))["call_right"] is None


def test_summary_totals_rates_and_nothing_divides_by_zero():
    rows = [row(name="A", shares_allotted=50, listing_price=130.0, charges=40.0),
            row(name="B", shares_allotted=0),
            row(name="C", shares_allotted=100, listing_price=90.0, charges=25.5),
            row(name="D")]
    s = ledger.summary(rows)
    assert (s["applied"], s["allotted"], s["not_allotted"], s["pending_allotment"]) == (4, 2, 1, 1)
    assert s["allotment_rate"] == pytest.approx(2 / 3)
    assert s["total_net_profit"] == pytest.approx(1460 - 1025.5) and s["money_used"] == 15000
    assert s["calls_rated"] == 2 and s["calls_right"] == 1 and s["hit_rate"] == 0.5
    assert s["best"] == ("A", 1460) and s["worst"][0] == "C"
    empty = ledger.summary([])
    assert empty["applied"] == 0 and empty["total_net_profit"] is None and empty["hit_rate"] is None and empty["allotment_rate"] is None


def test_store_roundtrip_update_and_delete(tmp_path):
    db = tmp_path / "t.db"
    store.save_my_ipo(row(name="Acme", applied_on="2026-12-17", board="Mainboard", notes="first"), path=db)
    store.save_my_ipo(row(name="Acme", shares_allotted=50, listing_price=130.0), path=db)  # update the same IPO
    store.save_my_ipo(row(name="Beta"), path=db)
    got = store.get_my_ipo("Acme", path=db)
    assert got["shares_allotted"] == 50 and got["listing_price"] == 130.0 and got["applied_on"] is None  # a later save replaces the whole entry
    assert [r["name"] for r in store.list_my_ipos(path=db)] == sorted(r["name"] for r in store.list_my_ipos(path=db))
    store.delete_my_ipo("Beta", path=db)
    assert store.get_my_ipo("Beta", path=db) is None and len(store.list_my_ipos(path=db)) == 1
    with pytest.raises(ValueError):
        store.save_my_ipo({"name": "  "}, path=db)


def test_outcome_getter(tmp_path):
    db = tmp_path / "t.db"
    assert store.get_outcome("X", path=db) is None
    store.save_outcome("X", listing_gain_pct=12.0, ret_30d=5.0, path=db)
    assert store.get_outcome("X", path=db)["ret_30d"] == 5.0


# ---- the issue page tells us lot size and whether it is SME
def test_lot_size_and_board_from_the_real_mainboard_page():
    e = sources.parse_issue_page((FIX / "issue_page.html").read_text(encoding="utf-8"))["extras"]
    assert e["lot_size"] == 35 and e["board"] == "Mainboard" and e["listing_at"] == "BSE, NSE"


@pytest.mark.parametrize("listing_at, board", [("NSE SME", "SME"), ("BSE SME", "SME"), ("BSE, NSE", "Mainboard"), ("NSE", "Mainboard")])
def test_sme_pages_are_recognised(listing_at, board):
    html = f"<h1>Foo IPO</h1><table><tr><td>Lot Size</td><td>1,200 Shares</td></tr><tr><td>Listing At</td><td>{listing_at}</td></tr></table>"
    e = sources.parse_issue_page(html)["extras"]
    assert e["board"] == board and e["lot_size"] == 1200
