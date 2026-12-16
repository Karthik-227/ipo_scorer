# Methodology

How a score and a verdict are produced. Everything here is implemented in `ipo/scoring.py`, `ipo/report.py` and
`ipo/config.py`; the numbers below are the defaults and can be changed in the app's *Weights & thresholds* panel.

> **Status of the weights.** They are judgement, not the output of a backtest. Nothing in this project shows that the verdicts
> predict listing gains. The *Track record* and *My IPOs* tabs exist so you can measure that for yourself, against GMP,
> using decisions locked *before* listing.

## 1. Two horizons

The same facts are weighted differently for two questions:

- **Listing-day view**: will it list well? Dominated by demand (anchors and subscription), valuation, market mood and GMP.
- **Long-term view**: is it a good business at a fair price? Dominated by financial health, business quality, valuation and governance.

| Category | Listing weight | Long-term weight |
|---|---:|---:|
| Demand (anchors & subscription) | 28 | 3 |
| Valuation | 13 | 20 |
| Market mood | 12 | 2 |
| Offer structure | 9 | 10 |
| Business & your view | 8 | 22 |
| Grey market premium (GMP) | 7 | 0 |
| Market buzz | 7 | 1 |
| Financial health | 6 | 25 |
| Governance | 5 | 15 |
| Supply & overhang | 5 | 2 |

## 2. Factors inside each category

Each factor is mapped to a 0–100 score with a piecewise-linear (or log-linear) curve. Within a category the factors are
combined by the weights below. Plain-words explanations of every factor are in `ipo/glossary.py` and shown in the app.

| Category | Factors (weight within category) |
|---|---|
| Business & your view | industry view 25 · moat 20 · management 20 · gut conviction 20 · sector sentiment 15 |
| Financial health | ROCE 20 · revenue growth 15 · profit growth 15 · leverage 15 · cash conversion 15 · EBITDA margin 10 · interest cover 8 · customer concentration 7 |
| Valuation | P/E vs peers 45 · EV/Sales vs peers 30 · growth-adjusted P/E (PEG) 25 |
| Offer structure | OFS share 25 · promoter selling 20 · use of proceeds 20 · promoter stake after IPO 15 · pre-IPO step-up 10 · PE/VC exit 10 |
| Governance | clean record 30 · governance news 25 · litigation 15 · related-party dealings 10 · auditor changes 8 · promoter pledge 7 · management exits 5 |
| Demand | anchor quality 30 · QIB subscription 30 · NII subscription 15 · retail subscription 10 |
| Market mood | recent IPO listings 40 · Nifty trend 35 · volatility (VIX) 25 |
| GMP | GMP % of the upper band 100 |
| Market buzz | buzz sentiment 60 · buzz attention 40 |
| Supply & overhang | lock-in overhang 50 · issue size 50 |

Some factors are skipped when they would not change anything (for example EV/Sales when a P/E comparison exists, or P/E for a
loss-making company), so the app does not ask for them.

## 3. Unknown is never guessed

If an input is missing, its factor is simply left out and the remaining factors are re-weighted. The share of the model's total
weight that had data is the **coverage** (per horizon).

- **Live subscription is discounted while the issue is open**, because QIBs mostly bid on the last day: day 1 counts 0%,
  day 2 25%, day 3 60%, final 100% (unknown day 50%).
- **Confidence shrinkage.** The score is pulled toward neutral in proportion to missing data:

  `adjusted = 50 + (raw − 50) × min(1, coverage / 0.7)`

  Confidence is **High** at coverage ≥ 70%, **Medium** from 40%, otherwise **Low**. Thin data can therefore never produce a bold verdict.
- Below **20%** coverage there is no verdict at all (`INSUFFICIENT DATA`).

## 4. Verdict bands (per horizon)

| Adjusted score | Verdict |
|---|---|
| ≥ 72 | APPLY |
| ≥ 60 | LEAN APPLY |
| ≥ 45 | NEUTRAL |
| < 45 | AVOID |

## 5. Red flags cap the score

| Level | Effect | Examples |
|---|---|---|
| **Hard** | score capped at 39 | criminal cases against promoters/directors · SEBI/regulatory action · auditor qualification or adverse remark · a dealbreaker you flagged · severe governance news (severity ≥ 9/10) |
| **Soft** | score capped at 59 | notable governance news (≥ 6/10) · profits but negative operating cash flow · P/E more than 100% above peers without exceptional growth · mostly an exit (high OFS with large promoter/PE-VC selling, or an unknown seller split) · most fresh money going to debt repayment/general purposes · loss-making and highly leveraged · QIBs undersubscribed on a closed issue |
| **Info** | display only | retail-driven hype · issue still open (subscription discounted) · high GMP on an open issue · high buzz with weak fundamentals or valuation ("hype risk") |

## 6. The final verdict in plain words (`ipo/report.py`)

The two horizon verdicts are combined into one call:

- A hard red flag → **AVOID**, regardless of the rest.
- Both horizons favourable (APPLY/LEAN APPLY) → "for listing gains and for holding".
- Only listing favourable → "for listing gains only". Only long-term favourable → "only as a long-term hold".
- **A horizon with Low confidence counts as provisional, not confirmed.** So a strong long-term case with a listing view that
  rests on little data reads "good to hold long term; listing gain not confirmed yet", never a confident listing-gain call.
- Neither favourable → "SKIP: no clear edge" or "AVOID". No data at all → "NOT ENOUGH DATA".

The factor lists classify each factor on its own score: ≥ 60 favourable, ≤ 40 unfavourable, otherwise neutral/mixed, ordered by
importance (category weight × factor weight × distance from neutral).

## 7. Reading the offer document (RHP / DRHP)

Two layers, in this order (`ipo/rhp_rules.py`, `ipo/prospectus.py`):

1. **Rule-based reader (no API key).** Reads fixed tables: latest-full-fiscal-year ROCE and EBITDA margin, two-year profit and
   net-revenue growth, and the listed-peer P/Es. The latest *full* year is taken, never a half-year column. Each value is
   **self-checked against the document**:
   - EBITDA ÷ net revenue must reproduce the stated EBITDA margin (this also proves the column layout);
   - the parsed peer P/Es must reproduce the document's own stated highest, lowest and average. The document states no median, so
     the median is computed.
   If a check fails, nothing is returned for that item.
2. **AI reader (optional, needs an Anthropic key).** Fills fields the rules don't cover. It can never override a rule-read value.
   Every value must carry a page number and a short quote; the app verifies that the quote is on that page (tolerating the PDF's
   split words) and that a reported number appears in the quote.

   | Status | Meaning | Applied automatically? |
   |---|---|---|
   | ✅ verified | quote found on the page and the number is in it | yes |
   | 🧮 computed | derived, or a yes/no judgement | no, needs your tick |
   | ❓ unsure | the model was not sure | no |
   | ❌ failed | the document text does not back it up | never |

   Cross-checks also block auto-apply: fresh issue + OFS must equal the issue size, and an implausible IPO-vs-peer P/E pair is refused.

When the document and Chittorgarh disagree, a self-checked document table value wins and the log says so (example: revenue growth
14.6% in the document, which excludes excise duty, versus 4.8% on Chittorgarh, which includes it). Values only the AI produced never
override Chittorgarh.

## 8. Market buzz

Built from Chittorgarh broker/member reviews, the stance of recent news headlines, and optionally posts you paste. Reddit and
X/Twitter are **not** read automatically. Net sentiment is shrunk toward neutral with five pseudo-neutral opinions and needs at
least three real opinions; attention is a log-scaled count of recent headlines. Buzz carries little weight (7 of 100 for listing,
1 for long-term), the keyword stance is crude, and hype can be manufactured, hence the "hype risk" note.

## 9. Measuring whether it works

- **Track record**: compares the rank-correlation of the listing score with real listing gains against GMP's, hit rate of
  APPLY calls, and average gain of APPLY vs AVOID calls. Fewer than 8 results is flagged as anecdotal.
- **Forecast %** ([BACKTEST.md](BACKTEST.md#forecasting-the-listing-gain-in--and-the-3-point-question)): a ridge regression of listing gain on subscription, GMP, score, market and size, fitted on your CSV; accuracy measured on unseen IPOs.
- **Backtest** ([BACKTEST.md](BACKTEST.md)): the same scorer run on a CSV of past IPOs, scored as of "bidding closed, before listing", compared with
  baselines and validated on held-out newest IPOs. No real-data result is published yet.
- **My IPOs**: your own ledger (mainboard only). Listing gain % = (listing price ÷ issue price − 1) × 100; net profit =
  shares allotted × (sell price − issue price) − charges, before income tax. The app gives a verdict and score, not a percentage
  forecast, so "predicted %" in the ledger is your own forecast (pre-filled from GMP).

## 10. Known weaknesses

- Weights and thresholds are judgement and not backtested.
- Generic thresholds ignore sector differences (an EBITDA margin that is excellent for a brewer is poor for a software firm).
- The rule-based reader was built and tested on one real RHP; other layouts may not be recognised (the field then stays blank).
- Subscription data before the last bidding day is incomplete by nature.
