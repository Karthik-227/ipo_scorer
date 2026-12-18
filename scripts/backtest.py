"""Backtest the scorer on a CSV of past IPOs that you supply.

    python scripts/backtest.py my_ipos.csv
    python scripts/backtest.py ipos_2026.csv ipos_2025.csv        (several files covering different periods are combined)
    python scripts/backtest.py my_ipos.csv --tune --out report.md
    python scripts/backtest.py my_ipos.csv --map qib_x="QIB Subs" --map listing_price="Day-1 Open" --include-sme

Nothing is fetched from the internet. See docs/BACKTEST.md for the file format.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from ipo import backtest


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252 and cannot print arrows or percent signs in tables
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="one or more CSVs of past IPOs (see docs/BACKTEST.md); several files are combined")
    ap.add_argument("--include-sme", action="store_true", help="keep SME IPOs (default: mainboard only)")
    ap.add_argument("--map", action="append", default=[], metavar="FIELD=COLUMN", help="override a column mapping, e.g. qib_x=\"QIB Subs\"")
    ap.add_argument("--train-frac", type=float, default=0.6, help="share of the OLDEST IPOs used for learning; the rest is the untouched test (default 0.6)")
    ap.add_argument("--tune", action="store_true", help="also suggest weight changes (learned on the older IPOs only)")
    ap.add_argument("--fit-model", action="store_true", help="fit the %% listing-gain forecast on the WHOLE file and save it to data/gain_model.json (the app then shows it in Quick check)")
    ap.add_argument("--prices", action="append", default=[], metavar="FILE", help="CSV/XLSX with each IPO's name and its price after 3 months, 6 months and/or 1 year (several allowed); "
                    "enables the long-term test and the 3M/6M/1Y hold forecast")
    ap.add_argument("--allow-estimated-prices", action="store_true", help="use a prices file even though it labels its prices as estimates or model output (results are labelled accordingly)")
    ap.add_argument("--factors", action="store_true", help="test, out of sample, whether extra factors (issue size, valuation, anchors, market mood, ...) improve the forecast")
    ap.add_argument("--out", help="also write the report to this .md file")
    a = ap.parse_args()

    raw = backtest.combine([pd.read_csv(f, sep=None, engine="python", encoding="utf-8-sig", encoding_errors="replace") for f in a.csv])
    print(f"Read {len(a.csv)} file(s), {len(raw)} rows in total.")
    mapping = dict(m.split("=", 1) for m in a.map if "=" in m)
    try:
        df, rep = backtest.load(raw, mapping, include_sme=a.include_sme)
    except ValueError as e:
        print(f"Cannot run: {e}", file=sys.stderr)
        return 2
    print("Column mapping used:")
    for k, v in rep.mapping.items():
        print(f"  {k:28s} <- {v}")
    for n in rep.notes:
        print("NOTE:", n)
    if len(df) < 8:
        print(f"Only {len(df)} usable IPOs; need at least 8.", file=sys.stderr)
        return 2
    prep = None
    if a.prices:
        try:
            tabs = [t for f in a.prices for t in backtest.read_price_tables(f)]
            df, prep = backtest.attach_prices(df, pd.concat(tabs, ignore_index=True, sort=False), allow_estimates=a.allow_estimated_prices)
        except ValueError as e:
            print(f"Prices file not used: {e}", file=sys.stderr)
            return 2
        print(f"Later prices: matched {prep['matched']} of {prep['rows']} IPOs by name ({len(prep['unmatched'])} names unmatched)"
              + (f"; {prep['future_blanked']} future-dated price(s) ignored" if prep["future_blanked"] else "")
              + (f"; WARNING {prep['estimated_rows']} matched rows carry ESTIMATED prices" if prep["estimated_rows"] else ""))
    res = backtest.evaluate(backtest.score_frame(df), train_frac=a.train_frac, tune=a.tune)
    md = backtest.to_markdown(res, rep)
    print("\n" + md)
    if a.fit_model:
        try:
            m = backtest.fit_models(backtest.score_frame(df))
            g = m.get("gmp_model")
            head = g or m
            print(f"\nForecast model saved to {backtest.save_model(m)}.")
            if g:
                print(f"  GMP-anchored model (used whenever a GMP is entered): fitted on {g['n_train']} IPOs with a GMP; typical miss {g['oof']['mae']:.1f} points, within +/-3 "
                      f"{g['oof']['within3']:.0f}%, +/-5 {g['oof']['within5']:.0f}%, +/-10 {g['oof']['within10']:.0f}% (out of fold). Raw GMP on the same rows: typical miss {g['baseline_gmp']['mae']:.1f}.")
            print(f"  Pooled fallback (no GMP): fitted on {m['n_train']} IPOs; typical miss {m['oof']['mae']:.1f} points, within +/-3 {m['oof']['within3']:.0f}% (out of fold).")
        except ValueError as e:
            print(f"\nForecast model NOT saved: {e}", file=sys.stderr)
    if prep:
        scored = backtest.score_frame(df)
        for h in backtest.HOLD_HORIZONS:
            if f"post_{h}_pct" in scored and scored[f"post_{h}_pct"].notna().sum():
                print("\n" + backtest.long_term_markdown(backtest.long_term_report(scored, h)).replace("## Long-term view test", f"## Long-term view test: {backtest.HOLD_LABELS[h]} after listing"))
                break
        hm = backtest.fit_hold_models(scored)
        for h, m in (hm or {}).items():
            print(f"Hold forecast {backtest.HOLD_LABELS[h]}: {m['n']} IPOs, basis {m['basis']}, past median {m['median']:+.1f}%, typical miss {m['mae']:.1f} (plain average {m['mae_average']:.1f}), 80% range {m['median'] + m['p10']:+.0f}% to {m['median'] + m['p90']:+.0f}%")
    if a.factors:
        try:
            t = backtest.factor_test(df)
            print(f"\nDoes any extra factor improve the forecast? ({t.attrs['n']} IPOs with a GMP; base typical miss {t.attrs['base_cv_mae']:.1f} random folds, "
                  f"{t.attrs['base_forward_mae']:.1f} forward over {t.attrs['n_forward']} newest IPOs. Negative = better.)")
            print(t.rename(columns={"d_random_cv": "change_random_cv", "d_forward": "change_forward"}).to_string(index=False))
            print("Only 'helps' (forward interval entirely below zero AND better under random folds) is worth adding to the model.")
        except ValueError as e:
            print(f"\nFactor test skipped: {e}", file=sys.stderr)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
        print(f"(report written to {a.out})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
