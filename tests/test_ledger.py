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


# ====================================================================== partial sales, money blocked
def test_partial_sale_counts_only_the_shares_sold_and_reports_what_is_held():
    d = ledger.derive(row(shares_allotted=100, shares_sold=60, listing_price=130.0, sell_price=150.0, charges=40.0, lots_applied=2))
    assert d["net_profit"] == pytest.approx(60 * 50 - 40) and d["shares_held"] == 40 and d["money_realised"] == 6000
    assert d["status"] == "Partly sold (40 shares still held)" and d["money_blocked"] == 2 * 50 * 100.0


def test_allotted_but_nothing_sold_has_no_realised_profit_yet():
    d = ledger.derive(row(shares_allotted=50, shares_sold=0, listing_price=130.0))
    assert d["net_profit"] is None and d["shares_held"] == 50 and d["status"].startswith("Allotted, holding")
    full = ledger.derive(row(shares_allotted=50, shares_sold=50, listing_price=130.0, sell_price=130.0))
    assert full["shares_held"] == 0 and full["status"] == "Listed"


def test_summary_return_uses_the_money_actually_sold():
    s = ledger.summary([row(name="A", shares_allotted=100, shares_sold=50, listing_price=120.0, sell_price=120.0)])
    assert s["total_net_profit"] == pytest.approx(50 * 20) and s["money_used"] == 5000 and s["return_on_money_pct"] == pytest.approx(20.0)


# ====================================================================== the database upgrade and rename
def test_an_older_database_is_upgraded_in_place_without_losing_data(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    c = sqlite3.connect(db)
    c.executescript("CREATE TABLE my_ipos (name TEXT PRIMARY KEY, applied_on TEXT, board TEXT, app_headline TEXT, app_listing_verdict TEXT, app_listing_score REAL, "
                    "app_long_verdict TEXT, app_long_score REAL, app_confidence TEXT, gmp_pct REAL, predicted_gain_pct REAL, issue_price REAL, lot_size INTEGER, "
                    "lots_applied INTEGER, shares_allotted INTEGER, listing_price REAL, sell_price REAL, charges REAL, notes TEXT, updated TEXT);"
                    "INSERT INTO my_ipos(name, applied_on, lots_applied, lot_size, charges, notes) VALUES ('Old Co', '2026-12-16', 1, 118, 100.0, 'estimate');")
    c.commit()
    c.close()
    got = store.get_my_ipo("Old Co", path=db)  # opening it upgrades the schema
    assert got["lot_size"] == 118 and got["charges"] == 100.0 and got["notes"] == "estimate" and got["shares_sold"] is None
    store.save_my_ipo({**got, "shares_allotted": 118, "shares_sold": 60}, path=db)
    assert store.get_my_ipo("Old Co", path=db)["shares_sold"] == 60


def test_rename_moves_the_ledger_snapshot_and_outcome_together(tmp_path):
    db = tmp_path / "r.db"
    store.save_my_ipo(row(name="Old Name"), path=db)
    store.save_ipo("Old Name", {"name": "Old Name"}, path=db)
    store.save_outcome("Old Name", listing_gain_pct=12.0, path=db)
    store.rename_my_ipo("Old Name", "New Name", path=db)
    assert store.get_my_ipo("New Name", path=db) and store.get_my_ipo("Old Name", path=db) is None
    assert store.load_ipo("New Name", path=db) and store.get_outcome("New Name", path=db)["listing_gain_pct"] == 12.0
    store.save_my_ipo(row(name="Other"), path=db)
    with pytest.raises(ValueError, match="already exists"):
        store.rename_my_ipo("New Name", "Other", path=db)
    with pytest.raises(ValueError):
        store.rename_my_ipo("New Name", "  ", path=db)


# ====================================================================== what the editable table can produce
def orig_rows():
    return [row(name="Alpha", applied_on="2026-12-01", lots_applied=1, lot_size=100, app_listing_verdict="APPLY", app_headline="APPLY: both", app_listing_score=70.0),
            row(name="Beta", applied_on="2026-12-02", lots_applied=2, lot_size=50)]


def cells(**kw):
    base = {f: None for f in ledger.EDIT_FIELDS}
    base.update(kw)
    return base


def edited_from(rows, **per_index):
    out = {i: cells(**{f: r.get(f) for f in ledger.EDIT_FIELDS}) for i, r in enumerate(rows)}
    for i, upd in per_index.items():
        out.setdefault(int(i.lstrip("r")), cells()).update(upd)
    return out


def test_nothing_edited_means_nothing_to_save():
    o = orig_rows()
    p = ledger.plan_changes(o, edited_from(o))
    assert p["save"] == [] and p["delete"] == [] and p["errors"] == [] and p["unchanged"] == 2


def test_editing_a_cell_saves_only_that_entry_and_keeps_the_rest_of_the_record():
    o = orig_rows()
    p = ledger.plan_changes(o, edited_from(o, r0={"shares_allotted": 100.0, "listing_price": 130.0}))
    assert [r["name"] for r in p["save"]] == ["Alpha"] and p["unchanged"] == 1 and p["errors"] == []
    saved = p["save"][0]
    assert saved["shares_allotted"] == 100 and isinstance(saved["shares_allotted"], int) and saved["listing_price"] == 130.0
    assert saved["app_headline"] == "APPLY: both" and saved["app_listing_score"] == 70.0 and saved["board"] == "Mainboard"  # untouched fields survive


def test_adding_deleting_and_renaming():
    o = orig_rows()
    ed = edited_from(o)
    del ed[1]  # Beta removed
    ed[0]["name"] = "Alpha Renamed"
    ed[2] = cells(name="Gamma", lots_applied=1, lot_size=10, issue_price=50.0)  # a new row
    ed[3] = cells()  # a completely blank new row is ignored
    p = ledger.plan_changes(o, ed)
    assert p["delete"] == ["Beta"] and p["renames"] == [("Alpha", "Alpha Renamed")] and p["errors"] == []
    names = sorted(r["name"] for r in p["save"])
    assert names == ["Alpha Renamed", "Gamma"]
    gamma = next(r for r in p["save"] if r["name"] == "Gamma")
    assert gamma["board"] == "Mainboard" and gamma["applied_on"]  # sensible defaults for a new row


def test_changing_what_the_app_said_replaces_the_stale_record():
    o = orig_rows()
    p = ledger.plan_changes(o, edited_from(o, r0={"app_listing_verdict": "avoid"}))
    r = p["save"][0]
    assert r["app_listing_verdict"] == "AVOID" and r["app_headline"] is None and r["app_listing_score"] is None
    p2 = ledger.plan_changes(o, edited_from(o, r1={"app_listing_verdict": "LEAN APPLY"}))  # setting it for an entry that had none
    assert p2["save"][0]["app_listing_verdict"] == "LEAN APPLY"


@pytest.mark.parametrize("update, fragment", [
    ({"name": None}, "needs an IPO name"),
    ({"lots_applied": 0}, "at least 1"),
    ({"lots_applied": 2.5}, "whole number"),
    ({"issue_price": -5.0}, "negative"),
    ({"shares_allotted": 500}, "you applied for only"),
    ({"shares_allotted": 100, "shares_sold": 150}, "only 100 were allotted"),
    ({"shares_sold": 10}, "enter the shares allotted"),
    ({"app_listing_verdict": "BUY"}, "must be one of"),
])
def test_mistakes_are_caught_with_a_plain_message_and_nothing_is_saved_for_them(update, fragment):
    o = orig_rows()
    p = ledger.plan_changes(o, edited_from(o, r0=update))
    assert any(fragment in e for e in p["errors"]), p["errors"]


def test_duplicate_names_are_refused():
    o = orig_rows()
    ed = edited_from(o)
    ed[2] = cells(name="alpha", lots_applied=1, lot_size=10)  # same as Alpha, different case
    assert any("only once" in e or "already exists" in e for e in ledger.plan_changes(o, ed)["errors"])
    ed2 = edited_from(o, r1={"name": "Alpha"})  # renaming Beta to Alpha
    assert any("only once" in e for e in ledger.plan_changes(o, ed2)["errors"])


def test_cells_from_the_table_are_cleaned_whatever_type_the_widget_gives():
    import datetime as dt
    import pandas as pd
    assert ledger.clean_cell("lots_applied", 3.0) == 3 and ledger.clean_cell("lots_applied", float("nan")) is None and ledger.clean_cell("notes", "  hi ") == "hi"
    assert ledger.clean_cell("applied_on", dt.date(2026, 12, 16)) == "2026-12-16" == ledger.clean_cell("applied_on", pd.Timestamp("2026-12-16")) == ledger.clean_cell("applied_on", "2026-12-16")
    assert ledger.clean_cell("applied_on", pd.NaT) is None and ledger.clean_cell("issue_price", "") is None and ledger.clean_cell("app_listing_verdict", None) is None
    with pytest.raises(ValueError):
        ledger.clean_cell("lots_applied", 2.5)


# ====================================================================== one-click helpers and reading the page
PAGE = ("<h1>Acme IPO</h1><table><tr><td>Listed On</td><td>Fri, Dec 11, 2026</td></tr><tr><td>Lot Size</td><td>23 Shares</td></tr><tr><td>Listing At</td><td>BSE, NSE</td></tr></table>"
        "<table><tr><th>Price Details</th><th>BSE</th><th>NSE</th></tr><tr><td>Final Issue Price</td><td>₹ 642.00</td><td>₹ 642.00</td></tr>"
        "<tr><td>Open</td><td>₹ 685.10</td><td>₹ 700.00</td></tr><tr><td>Last Trade</td><td>₹ 753.60</td><td>₹ 770.00</td></tr></table>")


def test_listing_prices_are_read_from_the_page_with_bse_first_nse_second():
    r = ledger.parse_listing_prices(PAGE)
    assert r["final_issue_price"] == 642.0 and r["nse_open"] == 700.0 and r["bse_open"] == 685.1 and r["nse_last"] == 770.0 and r["listing_date"] == "2026-12-11"
    before = ledger.parse_listing_prices("<h1>Acme IPO</h1><table><tr><td>Lot Size</td><td>23 Shares</td></tr></table>")
    assert before["nse_open"] is None and before["final_issue_price"] is None  # not listed yet: nothing invented


def test_lookup_reads_one_page_and_refuses_nothing_it_cannot_find(monkeypatch):
    from ipo import search
    monkeypatch.setattr(search, "find", lambda t: {"kind": "candidates", "candidates": [{"url": "https://www.chittorgarh.com/ipo/acme-ipo/1/"}], "query": t, "auto": True})
    monkeypatch.setattr(sources, "_get", lambda url: PAGE)
    info = ledger.lookup("acme")
    assert info["listing_price"] == 700.0 and info["issue_price"] == 642.0 and info["price_is_final"] and info["listed"] and info["lot_size"] == 23 and info["board"] == "Mainboard"
    monkeypatch.setattr(search, "find", lambda t: {"kind": "none", "candidates": [], "query": t, "auto": False})
    with pytest.raises(ValueError, match="No IPO found"):
        ledger.lookup("zzz")


def test_fill_from_listing_fills_blanks_and_only_overwrites_when_asked():
    info = {"issue_price": 642.0, "lot_size": 23, "listing_price": 700.0}
    new, ch = ledger.fill_from_listing({"name": "Acme", "issue_price": 650.0}, info)
    assert new["issue_price"] == 650.0 and new["lot_size"] == 23 and new["listing_price"] == 700.0 and len(ch) == 2  # existing price kept
    new2, ch2 = ledger.fill_from_listing({"name": "Acme", "issue_price": 650.0}, info, overwrite=True)
    assert new2["issue_price"] == 642.0 and len(ch2) == 3
    same, none = ledger.fill_from_listing({"name": "Acme", "issue_price": 642.0, "lot_size": 23, "listing_price": 700.0}, info)
    assert none == [] and same["issue_price"] == 642.0


def test_quick_action_helpers():
    assert ledger.mark_not_allotted({"name": "A"})["shares_allotted"] == 0
    assert ledger.mark_all_allotted({"name": "A", "lots_applied": 2, "lot_size": 50})["shares_allotted"] == 100
    with pytest.raises(ValueError):
        ledger.mark_all_allotted({"name": "A", "lots_applied": 2})
    s = ledger.sold_at_listing({"name": "A", "listing_price": 130.0, "sell_price": 150.0, "shares_sold": 10})
    assert s["sell_price"] == 130.0 and s["shares_sold"] is None
    with pytest.raises(ValueError):
        ledger.sold_at_listing({"name": "A"})
