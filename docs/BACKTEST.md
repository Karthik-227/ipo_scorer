# Backtesting the scorer

The *Backtest* tab (and `scripts/backtest.py`) test the scorer against what actually happened to past IPOs. You supply the data
as a CSV; **nothing is fetched from the internet**.

> **Status.** The harness is tested on synthetic data. The tables in this document come from made-up data to show the output format, **except**
> the short section "A first real-data run" below, which is tiny (34 IPOs) and inconclusive. No conclusion should be drawn from either.

## What you need

A CSV with one row per past IPO. It must contain **what happened** and, ideally, **what was known before listing**.

| Needed | Columns (any one of the spellings in `ipo/backtest.py → ALIASES` is detected) |
|---|---|
| **What happened** (answer key): either of | a listing-gain column (`listing_gain_pct`, "Listing Gain", …) **or** both `issue_price` and `listing_price` (the listing-day open) |
| Helpful for the order | `listing_date` (so the newest IPOs can be held out), `name`, `board` or "Listing At" (to keep mainboard only) |
| **Known before listing** (inputs to the scorer) | `qib_x`, `nii_x`, `retail_x` (final subscription, times), `anchor_marquee_share`, `issue_size_cr`, `fresh_issue_cr`, `ofs_cr`, `ipo_pe`, `peer_median_pe`, `roce`, `ebitda_margin`, `debt_equity`, `pat_cagr_3y`, `rev_cagr_3y`, `gmp_pct`, `nifty_30d_return`, `india_vix`, `post_issue_promoter_holding`, `promoter_sell_pct` |
| Baseline only | `total_x` (overall subscription), `listing_day_close` |

Every input column is optional; the more you have, the more of the scorer is exercised. Numbers may carry `₹`, `,`, `%`, `x`; a range
like `512 to 539` is read as its upper end; `NA`, `-` and blanks are treated as missing. A ready-made header with three made-up rows is in
[`backtest_template.csv`](backtest_template.csv).

**Where to get the data** is up to you. Options include exchange downloads, your own records, or an export you have a right to use.
Check what columns your source provides and what its terms allow. Do **not** use a method that works around a site's login, paywall or
terms. (This project deliberately does not scrape historical data, for that reason.)

### Keep hindsight out of the inputs
The harness never gives the scorer the listing price, listing-day close or listing gain. But **you** must make sure every *input* column
was knowable before the stock listed. For example, use *final* subscription (known when bidding closes), not later restated figures, and
use GMP as it was before listing.

## Running it

**In the app:** open **🧪 Backtest**, upload the CSV, check the column mapping, press **▶ Run backtest**.

**From a terminal:**

```powershell
python scripts/backtest.py my_ipos.csv
python scripts/backtest.py my_ipos.csv --tune --out report.md
python scripts/backtest.py my_ipos.csv --map qib_x="QIB Subs" --map listing_price="Day-1 Open"
```

Options: `--include-sme` (default is mainboard only), `--train-frac 0.6`, `--tune`, `--fit-model` (fit and save the % forecast), `--out FILE.md`.

## What it does

1. **Maps** your columns to the scorer's fields.
2. **Scores each IPO at the decision point** "bidding closed, before listing" (subscription is treated as final), exactly as the live
   app would with the same inputs. Inputs missing from your file stay missing; they are never guessed. The headline predictor is the
   listing-view **raw score** built from the data present (before the confidence adjustment), so IPOs with more data are not mechanically
   pushed toward neutral.
3. **Compares the score with the actual listing gain** using rank (Spearman) correlation, with a 95% bootstrap interval.
4. **Compares against baselines**: QIB subscription alone, total/NII/retail alone, GMP alone, anchor share alone, and the "every IPO"
   base rate. A paired bootstrap says whether the scorer reliably beats or trails QIB alone.
5. **Holds out the newest IPOs** (default: the newest 40%). Nothing is tuned on them.
6. **Optionally suggests weight changes** (`--tune`): a coordinate search over the listing-view category weights on the **older** IPOs
   only, pulled halfway back toward the defaults to limit overfitting, then checked on the held-out IPOs. The suggestion is reported as
   *justified* only if it beats the defaults on the held-out IPOs with an interval that excludes zero. **It is never applied
   automatically.**

## Forecasting the listing gain in % (and the ±3-point question)

A score is not a percentage. Once you have a CSV with at least **40** IPOs, the tab (or `--fit-model`) can fit a **forecast of the listing
gain in %**, shown in Quick check as a point estimate, an 80% range, and the model's own track record.

- **How it works.** A plain ridge regression on a few robust inputs: log subscription (QIB, NII, retail), GMP, the listing-view score, the
  Nifty's 30-day trend and issue size. An input that is missing for an IPO counts as "average" and is reported as such. The range comes
  from the model's errors on IPOs it had **not** seen (out-of-fold), so the stated accuracy is not flattered by the fit.
- **It is only as good as your file.** It needs final subscription and ideally GMP as they stood before listing. A model fitted on
  the template or on synthetic rows is meaningless: delete `data/gain_model.json` to remove a model.
- **Before bidding closes** the forecast has little to go on, and the app says so.

**Can it be within ±3 points?** The report measures this directly (the share of IPOs forecast within ±3, ±5 and ±10 points, against
"predict the average" and "GMP as the forecast"). Whether ±3 is reachable depends on how much of the gain is knowable beforehand. Listing gains
scatter widely and GMP is itself often several points off. The illustration below uses **synthetic** data, where gains were built as
`7 × ln(QIB) + unexplained noise`, so it shows the mechanism, not a real result:

| unexplained scatter (sd, pts) | gains' own spread (sd) | model's typical miss | within ±3 | within ±5 | within ±10 | "predict the average": within ±3 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8.2 | 1.6 | 85% | 98% | 100% | 27% |
| 4 | 8.8 | 3.1 | 54% | 80% | 98% | 28% |
| 8 | 10.9 | 6.2 | 31% | 49% | 80% | 25% |
| 12 | 13.7 | 9.3 | 20% | 34% | 60% | 24% |
| 20 | 20.5 | 15.5 | 13% | 20% | 39% | 13% |

Reading it: a model can only be as tight as what the inputs can explain. If real listing gains in your data scatter like the lower rows, ±3 for
most IPOs is not realistic, and a tight claim would be false precision. The honest goal is a **well-calibrated range** and a typical miss
that beats the alternatives, not a promise of ±3. The only way to find out is to run it on real data.

## Reading the result

The report ends every section with plain-words conclusions, deliberately conservative:

- **Fewer than 30 IPOs** → "far too few to conclude anything".
- **Interval includes zero** → "no reliable evidence that the score predicts listing gains on this data".
- **Interval excludes zero (positive)** → "ranks listing gains better than chance", with the explicit note that this is *not* proof of
  profit.
- **Interval negative** → the scorer pointed the wrong way on this data.
- **QIB alone is as good** → the extra complexity is not earning its keep. (On the synthetic demo below, where gains are *built* to depend
  on QIB, the harness correctly reports that QIB alone beats the scorer.)

### Example output (SYNTHETIC data, not a real result)

```
Score vs listing gain: rank correlation +0.50 (95% interval +0.36 to +0.62). The interval excludes zero ...
Versus simply ranking by QIB subscription: the scorer is reliably worse.
On the newest 45 IPOs (held out, nothing tuned on them): rank correlation +0.44.
Suggested weights held up on the held-out IPOs and are reasonable to try.

| bucket  | score_range | n  | mean_gain | pct_positive |
| Lowest  | 12-47       | 38 | -6.26     | 28.9         |
| Middle  | 48-63       | 37 | 4.11      | 48.6         |
| Highest | 64-95       | 37 | 9.33      | 78.4         |
```

## A first real-data run (tiny, inconclusive)

34 mainboard IPOs that opened between 25 Sep and 15 Dec 2026 and had listed, read from the openly visible parts of their public pages (the
free list shows only the newest 50 rows, and category-wise subscription older than about three weeks is behind a paywall, so only total
subscription was available for 21 of the 34). Target: NSE listing-day open versus issue price. GMP was not available.

| result | value |
|---|---|
| Listing gains | mean +11.5%, median +4.7%, standard deviation 19.6 points, range −11.5% to +65.7%; 76% gained |
| Scorer's listing score vs gain (rank correlation) | +0.18, 95% interval −0.19 to +0.50: **no reliable evidence** |
| Total subscription alone (n=34) | +0.63 |
| QIB subscription alone (n=13) | +0.50 |
| Simple forecast on total subscription, leave-one-out | typical miss 10.4 points; within ±3: 35%, ±5: 50%, ±10: 68% |
| "Predict the median" | typical miss 12.2; within ±3: 15%, ±5: 44%, ±10: 76% |

What this suggests, tentatively: demand carries most of the signal, the scorer's other factors added nothing detectable here, and a few very large
listings (three at about +65%) dominate the spread, which is why ±3 points is hard. What it cannot tell you: 34 IPOs from one market regime is far too
few, and for 21 of them the scorer was missing its main input. Treat it as a first look, not a result.

## Limits you must keep in mind

- **Listing gain is not profit.** Allotment is uncertain, fees and tax apply, and you may not sell at the open. *My IPOs* measures your
  actual profit.
- **Historical files rarely have GMP, buzz or your own judgement,** so the scorer runs on much less than it has live. A weak backtest may
  say more about the missing data than about the scorer; a strong one says nothing about the parts it could not see.
- **Small samples and many comparisons.** With a few dozen IPOs the intervals are wide, and trying many settings will find "patterns" in
  noise. The held-out test and the "justified" rule exist for this reason, but they do not make a small sample large. Re-test any adopted
  weights on **new** IPOs.
- **Regime changes.** A hot or cold market shifts every listing gain; a model that learned one regime can fail in the next.
- **Survivorship and selection.** If your file leaves out withdrawn or unusual IPOs, or only covers some years, results are biased.
- **A backtest describes the past.** It cannot promise anything about the next IPO. This is a research aid, not investment advice
  (see [DISCLAIMER.md](../DISCLAIMER.md)).
