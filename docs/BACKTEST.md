# Backtesting the scorer

The *Backtest* tab (and `scripts/backtest.py`) test the scorer against what actually happened to past IPOs. You supply the data
as a CSV; **nothing is fetched from the internet**.

> **Status.** The harness is tested on synthetic data. The tables in this document come from made-up data to show the output format, **except**
> the section "A real-data run" below (201 IPOs, with caveats). Treat both as illustrations, not proof.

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

Given a CSV with at least **40** IPOs that have a GMP, the tab (or `--fit-model`) fits two models and saves them together:

- **GMP-anchored model: used whenever a GMP is entered.** `gain ≈ a + b × GMP + c × ln(total subscription)`, by least squares, with GMP and subscription capped to the range seen in
  the data. The 80% range comes from out-of-fold errors measured **separately for each GMP size** (under 5%, 5-15%, 15-30%, 30%+), because misses grow with the GMP.
- **Pooled ridge model: fallback, used only when no GMP is entered.** A regularised regression on subscription, the score, the Nifty trend and (when present) issue size. It is much less reliable,
  and the app says so.

**Why this design.** An earlier version used the pooled model for everything. With 124 IPOs it looked slightly better than the raw GMP; once a much hotter year (2024) was added it was *worse* (typical
miss 12.3 vs 10.8), because it carried the **average gain level** from one market regime to the next. What stayed stable across years was how much GMP *overstates* the gain (about 5 points), so the
headline model corrects GMP instead. The reasoning, and how it was tested, is in [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

- **Accuracy is always measured out of fold** (contiguous, time-ordered folds, plus a held-out newest period), against two baselines on the same rows: the raw GMP and "predict the median gain".
- **A model fitted on the template or on synthetic rows is meaningless.** Delete `data/gain_model.json` to remove a model.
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

## A real-data run (201 IPOs; with caveats)

**Data.** 201 mainboard IPOs: 77 that listed in 2024, 90 in 2025 and 34 between 25 Sep and 15 Dec 2026. The 2024 and 2025 names, issue prices and final-day GMP came from two spreadsheets the
project owner supplied (91 and 95 equity IPOs; 77 and 90 could be matched to Chittorgarh's own pages, 14 and 5 could not). Listing prices, issue size and total subscription were read from each IPO's
public page. Target: NSE listing-day **open** versus issue price. GMP is present for 181. Every match was verified: 2025 pages by listing date and issue price; 2024 pages carry no listing date, so
they were verified by issue price, the spreadsheet's listing open equalling the page's NSE or BSE open, and the anchor-bid date falling 3-16 days before listing.

| result | value |
|---|---|
| Listing gains | mean +16.8%, median +8.4%, standard deviation 28.8 points, range −39.6% to +181.5%; 74% gained. **By year, the mean was +28.6% (2024), +8.9% (2025), +11.5% (2026)** |
| Scorer's listing score vs gain (rank correlation) | **+0.17, 95% interval +0.02 to +0.30**: weakly positive, only barely distinguishable from zero |
| Total subscription alone (n=201) | +0.68 |
| QIB subscription alone (n=13) | +0.50 |
| **GMP alone (n=181)** | **+0.83** |
| Raw GMP used as the forecast (n=181) | typical miss 10.8 (median 7.4); within ±3: 25%, ±5: 39%, ±10: 61%. It overstated the real gain by +4.9 points on average (+5.1 in 2024, +5.0 in 2025, +2.8 in 2026) |
| **GMP-anchored forecast, out of fold (n=181)** | typical miss 10.0 (median 6.0); within ±3: 26%, ±5: 42%, ±10: 66% |
| "Predict the median gain" | typical miss 18.8; within ±3: 14% |
| **Held out: fit on the oldest, test on the newest 61 with a GMP** | forecast: miss 7.6, within ±3 38%, ±5 54%, ±10 79%. Raw GMP: 7.9, 33%, 51%, 72%. Median: 14.0 |
| Pooled fallback (no GMP needed) | out of fold: miss 12.3, within ±3 17%; held out: miss 10.7, within ±3 25% |
| How misses grow with GMP (typical &#124;GMP − actual&#124;) | 6.2 (GMP under 5%, n=53), 7.5 (5-15%, n=41), 8.6 (15-30%, n=39), **20.6 (30%+, n=48)** |

**What it suggests (tentatively).**
- **GMP is the signal.** Rank correlation with the gain is +0.83, and the scorer's other factors add little.
- **The forecast improves on raw GMP only slightly** (about 0.3 to 0.8 points of typical miss). That difference is small relative to the noise and was not shown to be reliable. What the model adds is a correction for GMP's stable
  overstatement, **ranges that widen for large GMPs**, and an honest track record.
- **More data overturned an earlier conclusion.** At 124 IPOs the pooled model looked marginally better than raw GMP; with 2024 added it was clearly worse. Conclusions drawn from small samples can reverse.
- **A fixed ±3-point accuracy is not reachable for most IPOs**: even the best forecast hits it about a quarter to a third of the time, and large-GMP IPOs miss by far more.

**What limits the trust you can put in it.**
- The GMP columns are from unverified compilations (the notes call every row "verified", which cannot be checked), and GMP is unofficial by nature.
- The spreadsheets' listing prices are right (the 2024 file matched the NSE open for 77 of 77, the 2025 file for 89 of 90, the rest the BSE open), but their total-subscription figures differ from Chittorgarh's (only 3 of 77 and 3 of 90 within 5%),
  probably a definitions difference. The project uses the page's figure throughout.
- Regimes differ sharply (2024 was far hotter than 2025), and the 2026 data covers only 25 Sep to 15 Dec with GMP for just 14 of 34. A model fitted on one regime can fail in the next.
- If a supplied list left IPOs out for reasons related to how they performed, results are biased, and nothing here can detect that. 19 names from the lists could not be matched and were left out.
- Heavy tails (one IPO gained +181%) dominate averages and are why medians are shown beside means.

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
