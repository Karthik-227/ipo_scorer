# Changelog

## Unreleased

- **Expected return if you hold (3M / 6M / 1Y)** in Quick check, with 80% ranges: plain past average unless a model beats it out of sample; needs later prices (`--prices`, or "Later prices" in the Backtest tab). Nothing is shown until fitted. A prices file that labels itself as estimates is refused unless you confirm, and forecasts fitted on it carry a visible warning; future-dated prices are ignored.
- **Long-term view test** (`backtest.long_term_report`): rank correlation of the long-term score with returns after listing (same-quarter peers as the benchmark), thirds, single-input baselines, older vs newer halves, plain-words conclusions.
- **The verdict and the forecast can no longer contradict each other.** A LEAN APPLY listing-day call next to a negative forecast was a real defect. The listing-day verdict is now reconciled with the forecast (needs at least +6% to be favourable, +15% for APPLY; a strong, subscription-backed forecast lifts a lukewarm score one step), everywhere it is shown or saved, with the reason displayed. Measured on 181 IPOs (out-of-fold): favourable calls gained 96% of the time instead of 74%; contradictions 38 -> 0.
- **Factor tester** (`backtest.factor_test`, `scripts/backtest.py --factors`): judges any extra factor out of sample with a bootstrap interval. Fifteen candidates were tested (market mood, issue size, OFS, anchors, valuation, ROCE, growth, margins, leverage, promoter holding, Nifty, VIX, crowding, weekday): none helps reliably, so the forecast model is unchanged. Details in `docs/BACKTEST.md`.
- Fix: CSV dates such as `10/5/2026` are now read month-first or day-first from the whole column (21 of the 34 newest IPOs had wrong dates, which skewed time-ordered tests).
- The forecast card now says plainly that it forecasts the opening price, not the intraday high.
- **My IPOs is now fully editable**: the ledger is an editable table (change any value, rename, add, delete with confirmation) with a Save button, plain-language validation (e.g. allotted more than applied), partial sales (new *shares sold*; held shares are not counted as profit), *money blocked*, and one-click helpers (fill price, lot size and listing price from the IPO's public page, not allotted, all lots allotted, sold at listing price). Editing what the app said replaces the stale recorded scores. Existing databases are upgraded in place. Empty values no longer show as "None" text in the summary figures.
- **GMP-anchored forecast** (headline model, used whenever a GMP is entered): a straight-line correction of GMP plus total subscription, with 80% ranges measured separately for each GMP size. The pooled ridge model is now only a labelled fallback when no GMP is entered. Prompted by 201 real IPOs (2024-2026): on the same IPOs the ranking of the close methods flipped once a hotter regime was included (all gaps under a point), and the regime-robust design was preferred. Docs corrected to compare methods on identical IPOs.
- Inputs are capped to the range seen in training, and the app notes when it capped something; the Quick check card shows your GMP beside the forecast.
- Issue-size column headers such as "Issue Size (Rs Cr)" are now recognised by the importer.

- **Backtest** (`ipo/backtest.py`, `scripts/backtest.py`, 🧪 tab, `docs/BACKTEST.md`): test the scorer on a CSV of past IPOs you supply. Scores each IPO at
  "bidding closed, before listing" using only pre-listing columns; reports rank correlation with a bootstrap interval, baselines (QIB alone, GMP, base rate),
  a held-out newest-IPOs test, and optional weight suggestions that are only called justified if they hold up out of sample. Nothing is fetched.
- **Forecast of the listing gain in %** (fitted on your CSV, `--fit-model` or the Backtest tab): a point estimate with an 80% range in Quick check, and measured
  accuracy (typical miss; share within ±3 / ±5 / ±10 points) against "predict the average" and "GMP as the forecast". The My IPOs predicted % is pre-filled from it.
- `docs/HOW_IT_WORKS.md`: a detailed machine-learning guide to how the project scores, forecasts and is evaluated, with worked examples and exercises.
- Total subscription is now passed from the subscription page into the forecast (new `total_x` input); the forecast card warns when no GMP is entered and states how much GMP overstated gains on the fitted data.
- Backtest and CLI accept several CSV files at once.
- The 1-10 rating fields now say "10 = best", with a reminder under the inputs.
- Docs: separate PowerShell and bash install commands.
- Fix: CLI output no longer crashes on Windows consoles that cannot print arrows.

## 0.1.0: 2026-12-16

First public version.

- Quick check: name search or link → automatic data collection → two scored views with confidence → plain-words final verdict
- Clean favourable / unfavourable factor lists with a one-sentence explanation per factor
- IPO Radar with separate Mainboard and SME tabs and live subscription
- Name search over Chittorgarh's IPO index; Groww-style links read as text only
- Offer-document (RHP/DRHP) reading: self-checking rule-based reader (no key), plus an optional AI reader whose output is
  verified against the PDF text
- Confidence-aware scoring (thin data is pulled toward neutral; verdicts marked provisional)
- Market buzz (broker reviews, headline stance, pasted posts)
- My IPOs ledger (mainboard only) with predicted-vs-actual and net profit; Track record (score vs GMP)
- Offline test suite; CI workflow for Windows and Linux
