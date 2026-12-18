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

**Why this design.** An earlier version used the pooled model for everything. Compared on the *same* IPOs with a GMP, the ranking of the three approaches flipped when a hotter year was added:

| typical miss, same IPOs | 2025-26 only (104 with GMP) | 2024-26 (181 with GMP) |
|---|---|---|
| Raw GMP | 8.2 | 10.8 |
| GMP-anchored model | 8.5 | **10.0** |
| Pooled ridge model | **7.7** | 11.6 |

Every gap is under a point, so they are **not reliably different**. What tipped the choice is robustness: the pooled model carries an **average gain level** that differs a lot between regimes (it learned about +21% from data that included 2024, while the
newest IPOs averaged +8.5%), whereas what stayed stable across years was how much GMP *overstates* the gain (about 5 points). The reasoning and the tests are in [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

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
| Pooled fallback (no GMP needed) | out of fold over all 201 IPOs: miss 12.3, within ±3 17% (this includes 20 IPOs with no GMP, where it must guess; on the 181 that have one it is 11.6, ±3 19%); held out: miss 10.7, within ±3 25% |
| How misses grow with GMP (typical &#124;GMP − actual&#124;) | 6.2 (GMP under 5%, n=53), 7.5 (5-15%, n=41), 8.6 (15-30%, n=39), **20.6 (30%+, n=48)** |

**What it suggests (tentatively).**
- **GMP is the signal.** Rank correlation with the gain is +0.83, and the scorer's other factors add little.
- **The forecast improves on raw GMP only slightly** (about 0.3 to 0.8 points of typical miss). That difference is small relative to the noise and was not shown to be reliable. What the model adds is a correction for GMP's stable
  overstatement, **ranges that widen for large GMPs**, and an honest track record.
- **Rankings of close methods flip with the sample.** On 2025-26 alone the pooled model was best; with 2024 added the GMP-anchored one was. Gaps of under a point are noise, so "which model" is undecided and the regime-robust design was preferred.
- **Did the 2024 data help or hurt?** On the *same* newest IPOs (listed from 1 Oct 2025 with a GMP, n=53), adding 2024 to the training data improved both models a little (GMP-anchored typical miss 8.76 to 8.27; pooled 8.78 to 8.22) against 8.09 for raw GMP. The headline miss figures rose because the 2024 IPOs are simply harder to predict (their gains have a standard deviation of 38.5 points against 16.2 in 2025), not because the models got worse.
- **Demand did not rise over these years in this data.** The median total subscription was 28.9x in 2024, 19.7x in 2025 and 5.5x in the 2026 sample (Sep-Dec only), and median gains fell from +15.6% to +5.7% to +4.7%. At the *same* subscription level, though, gains differed by year: IPOs subscribed 20x or more had a median gain of +35.2% in 2024 against +13.8% in 2025 and in 2026. The GMP-to-gain relationship was steady (rank correlation 0.84, 0.80, 0.74). The data has no applicant counts, so a rise in the number of applicants cannot be tested; multiples can fall while applicants rise if issues get larger.
- **A fixed ±3-point accuracy is not reachable for most IPOs**: even the best forecast hits it about a quarter to a third of the time, and large-GMP IPOs miss by far more.

**What limits the trust you can put in it.**
- The GMP columns are from unverified compilations (the notes call every row "verified", which cannot be checked), and GMP is unofficial by nature.
- The spreadsheets' listing prices are right (the 2024 file matched the NSE open for 77 of 77, the 2025 file for 89 of 90, the rest the BSE open), but their total-subscription figures differ from Chittorgarh's (only 3 of 77 and 3 of 90 within 5%),
  probably a definitions difference. The project uses the page's figure throughout.
- Regimes differ sharply (2024 was far hotter than 2025), and the 2026 data covers only 25 Sep to 15 Dec with GMP for just 14 of 34. A model fitted on one regime can fail in the next.
- If a supplied list left IPOs out for reasons related to how they performed, results are biased, and nothing here can detect that. 19 names from the lists could not be matched and were left out.
- Heavy tails (one IPO gained +181%) dominate averages and are why medians are shown beside means.

## Later prices: the long-term test and the 3M / 6M / 1Y hold forecast
Everything above judges the **listing** view. The long-term view ("a good business at a fair price to hold") can be judged too, with a second file of **later prices**.

**What to supply.** A CSV or Excel file with each IPO's name and its price after about 3 months, 6 months and/or 1 year (or the returns). Pass it with `--prices FILE` on the command line, or the "Later prices" uploader in the 🧪 Backtest tab. IPOs are matched by name (ignoring "Ltd", case and punctuation) and the unmatched names are listed. A price dated after today cannot exist and is ignored. Prices are an answer key only: they never reach the scorer.

**Estimated prices.** If the file labels its prices as estimates or model output (a "Data Basis" style column), loading stops unless you confirm (`--allow-estimated-prices`, or the checkbox). Anything fitted on such prices is labelled as based on estimates, in the app too, because it then describes whoever made the estimates, not the market. Real prices (an exchange download, your broker's history) are what this was built for.

**The long-term test** (`backtest.long_term_report`): does a higher long-term score go with better returns *after listing* (measured from the listing open, so the listing pop is excluded), compared with IPOs listed in the same quarter so the market's mood does not decide the answer? It reports the rank correlation with a bootstrap interval, thirds of the score, single-input baselines, older versus newer halves, and states plainly when the answer is "cannot be told apart from chance". It tests only what a historical file contains: judgement inputs (management, moat, red flags read from the offer document) are absent, so it tests the fundamentals-only part.

**The hold forecast** (`backtest.fit_hold_models`, shown in Quick check as "Expected return if you hold"): the return from the issue price after 3 months, 6 months and 1 year, with an 80% range. The starting point is the plain median of past IPOs; a model (listing forecast plus long-term score) replaces it only if it beats that on IPOs it had not seen, with an interval that excludes zero. Without a GMP-based listing forecast the plain average is shown, and says so.

**Run on the supplied returns file (190 IPOs, 158 matched; ESTIMATED prices, so read as an illustration).** The file's own note calls its numbers "approximate post-listing estimates" and "modeled approximations" (156 of 190 rows "Approx. Model Est.", 34 "Anchored Est."), and three of its 1-year prices were dated in the future and were ignored.

| Horizon | Past median from issue | Up | Typical miss, model | Typical miss, plain average |
|---|---|---|---|---|
| 3 months | +7.4% | 65% | 10.6 | 17.9 |
| 6 months | -0.1% | 49% | 14.9 | 22.2 |
| 1 year | -5.2% | 39% | 21.3 | 27.1 |

The model beats the average at every horizon (intervals clearly below zero) mostly because a later price is anchored to the listing price: knowing the listing gain tells you much of the return from the issue price. The long-term *score* itself showed no reliable link to later returns on this data (3 months: +0.05, interval -0.12 to +0.21; 6 months: +0.09, interval -0.07 to +0.25); a single input (debt/equity, or IPO P/E) did better, and the halves disagreed in sign. With estimated prices none of this is evidence about the market.

## Do extra factors help? Fifteen were tested (`--factors`)
The forecast uses GMP and total subscription. Fifteen further factors were each added alone and judged on IPOs the fit had not seen (181 IPOs with a GMP): market mood (average gain of the IPOs listed in the previous 45 days), issue size, OFS share, marquee-anchor share, valuation (P/E), ROCE, revenue and profit growth, EBITDA margin, debt/equity, promoter holding and selling, Nifty 30-day return, India VIX, how many IPOs listed within 3 days, and weekday.
Run it yourself: `python scripts/backtest.py <files> --factors` (or `backtest.factor_test(df)`).

| Result | Factors |
|---|---|
| Helps (interval entirely on the good side, and better under random folds) | **none** |
| Closest | issue size (typical miss −0.5 points forward, interval −1.1 to +0.1), anchor share (−0.25), OFS share (−0.23), market mood (−0.05, interval −0.8 to +0.8) |
| Makes it worse | weekday, crowding (IPOs listing within 3 days) |
| No effect | valuation, ROCE, growth, margin, leverage, promoter holding, VIX, Nifty |

Why so little: by the last bidding day, GMP and total subscription already carry what the market thinks of the business, the price and the mood. Adding factors to 181 noisy rows mostly adds ways to fit noise. The model therefore stays as it is, and the tester stays in the project, so each new factor you collect (for example a proper intraday GMP) is judged the same way instead of being added on hope. The typical miss of about 10 points (7 to 8 on the newest IPOs) is mostly irreducible noise, not a missing column.

## Keeping the verdict and the forecast consistent
The listing-day verdict comes from a score, the forecast from a separate calibrated model, and they could disagree: a LEAN APPLY next to a forecast of −4%. That was a real defect. Out-of-fold forecasts on the 181 IPOs show what each forecast level has meant:

| Forecast | IPOs | Gained at all | Average gain | Lost more than 5% |
|---|---|---|---|---|
| 0% or below | 39 | 33% | −1.8% | 26% |
| 0 to 6% | 43 | 49% to 64% | about +1% | 14% to 19% |
| 6 to 10% | 17 | 88% | +8.9% | 0% |
| 10 to 15% | 18 | 89% | +16.8% | 0% |
| 15 to 25% | 18 | 94% | +23.2% | 0% |
| over 25% | 46 | 100% | +50.9% | 0% |

So `report.reconcile` enforces: a favourable listing-day call needs a forecast of at least +6%; a full APPLY needs +15%; and only when the forecast is the GMP-based one with subscription known, a lukewarm score is lifted one step at +15% or more. The screens, the final verdict and the saved decision all use the reconciled verdict, with the score-only verdict and the reason kept alongside. Check: `backtest.reconciliation_check`.
Before the rule, 90 favourable calls: 74% gained, 8% lost more than 5%, 38 of them (42%) beside a forecast under +6%. After the rule, 80 favourable calls: 96% gained, none lost more than 5%, no contradictions. (Out-of-fold, time-ordered folds, but the thresholds were read from the same 181 IPOs, so expect somewhat less on new ones.)

## The forecast is for the opening price
Everything here measures the **listing (opening) price** against the issue price. A stock that opens at +4% and touches +22% later in the day still counts as +4%. The data has no intraday highs, so none of this says anything about them.

## A date bug that was fixed
A CSV with dates like `10/5/2026` was read day-first (10 May) even when the same file held `12/15/2026`, which can only be month-first. 21 of the 34 newest IPOs had wrong dates, which scrambled the time order used for the held-out and forward tests. The loader now decides day-first or month-first from the whole column (`backtest.date_order`); with no evidence either way it still assumes Indian day-first. Headline accuracy figures did not change materially.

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
