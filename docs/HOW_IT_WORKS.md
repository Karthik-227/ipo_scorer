# How this project works, and the machine-learning ideas behind it

A guide for someone learning machine learning who wants to **understand every moving part** of this project and be able to **explain
it**. It teaches the concepts *through* the project: each idea is introduced where the code uses it, with real numbers.

> **Honesty notes.** (1) The code, tests and this guide were produced with an AI coding assistant; read the code before you rely on or
> present any of it. (2) Numbers marked **[REAL]** come from 124 real IPOs (details in section 2.5 and `docs/BACKTEST.md`); numbers marked
> **[SYNTHETIC]** come from made-up data used to test the tools. (3) Part of the real data (the GMP column) comes from a spreadsheet whose origin
> could not be verified. (4) Nothing here is investment advice.

**How to read it.** Sections 1 to 4 explain the *models*. Section 5 explains *how we judge them*, which is the most valuable ML skill in
the project. Section 6 shows *what we actually found*. Sections 7 to 11 help you *explain and practise*.

---

## 0. The story in order (what was built, and why)

| Step | What | Why it matters for ML |
|---|---|---|
| 1 | A **rule-based scorer**: dozens of facts about an IPO become 0-100 scores, are weighted, and end in a verdict | A *knowledge-driven* model: no data needed, but its weights are guesses |
| 2 | **Confidence**: thin data is pulled toward neutral; verdicts are marked "provisional" | Don't claim more than the evidence supports (shrinkage) |
| 3 | **Automatic data collection** (issue pages, subscription, anchors, market, news) with validation and fail-soft behaviour | Real ML is mostly data work: schemas, ranges, missing values |
| 4 | **Verification layers** for the offer-document reader (quotes must exist on the cited page; tables must reproduce their own totals) | Treat model output (especially an LLM's) as *untrusted* until checked |
| 5 | A **ledger** (My IPOs) and a **track record** | Collect your own labelled outcomes over time |
| 6 | A **backtest harness**: score past IPOs and compare with what happened | *Evaluation*: do the guesses hold up? |
| 7 | A **learned forecast** (ridge regression) that outputs a percentage with a range | *Data-driven* model, fitted and validated honestly |
| 8 | A **first real-data run** on 124 IPOs | The verdict on the original hand-made weights (spoiler: weak) |

The arc is the usual one in applied ML: *start with a hypothesis → build it → measure it properly → be willing to find it was weaker
than you hoped → keep what the evidence supports.*

---

## 1. Framing the problem as machine learning

**Goal.** Before an IPO lists, estimate how it will trade on its first day.

**Target (label), `y`.** The *listing gain*: `(NSE listing-day open ÷ issue price − 1) × 100`, in percent. Example: issue price 642,
NSE open 700 gives `+9.03%`. Why the *open* and why NSE: it is the first traded price, the number people quote, and one consistent
definition across IPOs. (Using the BSE open instead would give +6.7% for the same IPO, a reminder that *the definition of y is a modelling decision*.)

**Decision point.** *After bidding closes and before listing.* This decides what may be used as an input. Anything not knowable at that
moment would be **leakage** (section 5.2).

**Inputs (features), `X`.** Subscription multiples (QIB, NII, retail, total), the grey-market premium (GMP), issue size, the Nifty's
30-day trend, valuation and quality ratios, anchor-investor mix, and so on.

**Type of problem.** *Supervised regression*: learn a function `f` with `f(X) ≈ y` from past examples. Vocabulary you will use constantly:

| Term | Meaning here |
|---|---|
| Training data | IPOs whose outcome we already know and fit on |
| Test / held-out data | IPOs the fit never saw, used only to judge it |
| Prediction `ŷ` ("y-hat") | The forecast % |
| Residual | `y − ŷ`: how far off a prediction was |
| Overfitting | Learning the quirks of the training set so well that new data does badly |

**Why this particular problem is hard** (it shapes every decision later):
- **Noisy.** Two similar IPOs can list very differently. Part of the gain is simply not knowable beforehand (*irreducible noise*).
- **Heavy-tailed.** [REAL] gains averaged +9.6% but the median was +5.4%; the range ran from −39.6% to +65.7% with three IPOs near +65%. A few extremes dominate averages.
- **Small data.** 124 rows (104 with a GMP). Small samples make everything wobbly.
- **Shifting regimes.** A hot market and a cold market behave differently; the past may not repeat.

**Two models live in this repo** and it is worth being able to say how they differ:

| | The **scorer** (`ipo/scoring.py`) | The **forecast** (`ipo/backtest.py`) |
|---|---|---|
| Output | A 0-100 score and a verdict | A percentage with a range |
| Where the numbers come from | Chosen by a human (judgement) | Learned from data (ridge regression) |
| Needs historical data? | No | Yes (at least 40 IPOs; more is better) |
| Transparent? | Fully: every score has a reason | Coefficients are inspectable, but it is a fitted model |
| Style | *Knowledge-driven* ("expert system") | *Data-driven* (statistical learning) |

---

## 2. The data

### 2.1 One schema as the single source of truth
Every input is declared once in `ipo/schema.py`: its name, type, **valid range**, and where it comes from. `clean()` rejects values outside
the range (a P/E of 50,000 or a negative subscription). This is the cheap, unglamorous step that prevents "garbage in, garbage out".

### 2.2 Missing values: two different policies
- **Scorer: never guess.** A missing input is *left out*; the remaining inputs are re-weighted, and a *coverage* number records how much was
  knowable. (Section 3.)
- **Forecast: impute with the average and warn.** A missing feature is replaced by the training mean (after standardising, that is `0`), so it
  contributes "an average amount". The app then warns, because the model's accuracy was measured *with* those inputs present.

Missing data is rarely random. IPOs without a GMP may be systematically the less-followed ones; filling them with an average quietly
assumes they are typical. Knowing *why* data is missing is part of the job.

### 2.3 Provenance and verification
Some data came from an AI-generated list. Rather than trust it, every IPO was matched to its own public page and **accepted only if the listing
date and issue price both agreed**. What this catches: wrong names, wrong prices, wrong dates. What it *cannot* catch: IPOs the list simply left out.

A second check compared the supplied spreadsheet with the pages: its listing prices matched the NSE open for 89 of 90 IPOs (the other matched BSE), but its
*total subscription* matched the page within 5% for only 3 of 90. The likely reason is a different *definition* (for example, whether the anchor portion is counted). The
project uses the page's number everywhere for consistency. **Lesson: two columns with the same name can measure different things. Check definitions before you pool data.**

### 2.4 What was *not* collected, on purpose
The full history of IPOs, and the QIB/NII/retail breakdown for older IPOs, sit behind a paid login on the source site. The project does not work around
that. That is why the data set is 124 rows and not thousands, and it is a real-world reminder that **data access shapes what you can conclude**.

### 2.5 The real data set [REAL]
124 mainboard IPOs: 90 listed in 2025 (from a supplied list of 95 equity IPOs; 5 could not be matched) and 34 listed 25 Sep to 15 Dec 2026. 104 have a GMP. Gains:
mean +9.6%, median +5.4%, standard deviation 17.2 points, 71% positive. March-April 2025 and most of Jan-Sep 2026 are absent.

---

## 3. The scorer, step by step

Think of it as a hand-built linear model. Four stages.

### 3.1 Turn each input into a 0-100 score (`lin`, `loglin`)
```python
def lin(x, bad, good):       # 0 at `bad`, 100 at `good`, straight line between, clipped to [0, 100]
    t = (x - bad) / (good - bad)
    return max(0.0, min(1.0, t)) * 100.0

def loglin(x, bad_x, good_x):  # the same, but on a log10 scale (for subscription multiples)
    return lin(math.log10(x), math.log10(bad_x), math.log10(good_x))
```
This is **min-max scaling with clipping**, where the human picks the endpoints. It is also a tiny hand-made *piecewise-linear activation*. Worked examples (computed by the code):

| Input | Rule | Score |
|---|---|---|
| ROCE 18% | `lin(18, bad=8, good=25)` | 58.8 |
| QIB 20× | `loglin(20, 1×, 50×)` | 76.6 |
| QIB 1.98× | same | 17.5 |
| QIB 0.8× (under-subscribed) | same | 0.0 (clipped) |
| IPO P/E 40 vs peers 90 (a 55.6% discount) | `lin(premium, bad=+60%, good=−25%)` | 100 (clipped) |

**Why a log scale for subscription?** Going from 1× to 2× is a much bigger change in demand than from 100× to 101×. Ratios are better compared by multiples than by differences, and `log` turns multiples into differences. Heavy-tailed positive inputs often want a log.

### 3.2 Combine inputs within a category
A *weighted average over the inputs that are known*:
```
category score = Σ (weight × score) / Σ (weight)        over known inputs only
```
Demand example: QIB 20× (weight 30), NII 40× (15), retail 8× (10), bidding closed: `(30×76.6 + 15×90.1 + 10×69.4) / 55 = 79.0`.
During an open issue each subscription weight is multiplied by a **confidence** (day 1: 0, day 2: 0.25, day 3: 0.6, final: 1.0), because most institutional bids arrive on the last day.

### 3.3 Combine categories into a view, and measure coverage
Two *horizons* use different category weights: **listing** (demand 28, valuation 13, market 12, GMP 7, buzz 7, offer 9, business 8, financials 6, governance 5, supply 5)
and **long-term** (financials 25, business 22, valuation 20, governance 15, offer 10, ...). The full tables are in `docs/METHODOLOGY.md`.
```
raw score = Σ (category weight × category score) / Σ (category weights that have data)
coverage  = Σ (category weight × share of that category's inputs known) / Σ (all category weights)
```
**Coverage is a measure of how much of the model could actually run.** It is not a probability, but it is the honest answer to "how much did this verdict rest on?".

### 3.4 Shrink toward neutral when evidence is thin
```
adjusted = 50 + (raw − 50) × min(1, coverage / 0.7)
```
Example: raw 75 with coverage 0.38 gives `50 + 25 × (0.38/0.7) = 63.6`. At coverage 0.70 or more nothing changes. Confidence is *High* at 0.70+, *Medium* from 0.40, otherwise *Low*;
below 0.20 coverage there is no verdict at all.

**ML connection: shrinkage / regularisation.** When you know little, you should lean on a prior (here, "average = 50"). This is the same instinct as ridge regression (section 4) and as Bayesian
estimates that blend a prior with data. It is *similar in spirit*, not mathematically identical.

### 3.5 Guardrails: red flags cap the score
Rules override the average. A **hard** flag (criminal cases, regulatory action, auditor qualification, severe governance news) caps the score at 39. A **soft** flag (negative cash flow with
reported profit, P/E far above peers without growth, QIBs under-subscribed on a closed issue) caps it at 59. These are *hard-coded constraints*, common in production systems because a high average
should not be allowed to hide a dealbreaker.

### 3.6 Bands and the plain-words verdict
`≥ 72` APPLY, `≥ 60` LEAN APPLY, `≥ 45` NEUTRAL, otherwise AVOID. Cutting a continuous score into labels throws information away (an IPO at 59.9 and 60.1 are almost the same, but get different words), which is why the app also shows the score and the confidence.
`ipo/report.py` then combines the two horizons into one sentence. A horizon with *Low* confidence counts as **provisional**, never "confirmed".

### 3.7 A complete example (computed by the real code)
Inputs: QIB 20×, NII 40×, retail 8× (final), ROCE 18%, IPO P/E 40 vs peers 90, Nifty +2%, VIX 15.

| Category | Score |
|---|---|
| Demand | 79.0 |
| Valuation | 100.0 |
| Financial health | 58.8 |
| Market mood | 70.0 |
| Everything else | unknown (left out) |

Listing view: raw 79.7, **coverage 0.32**, adjusted 63.7: **LEAN APPLY, Low confidence**. Long-term view: coverage 0.17, below the 0.20 floor: **INSUFFICIENT DATA**.
One set of facts, two honest answers.

### 3.8 What kind of model is this?
A **linear model with human-chosen coefficients and engineered, clipped features**. Compared with a learned model:

| | Hand-built scorer | Learned (e.g. regression, trees) |
|---|---|---|
| Weights come from | Judgement | Data |
| Works with no data | Yes | No |
| Explainable | Completely | Varies |
| Can be wrong in ways you can't see | **Yes: until you test it** | Yes, but you tested it as part of building it |

That last row is the point of sections 5 and 6.

---

## 4. The learned forecast: ridge regression, explained

### 4.1 Linear regression in one paragraph
Predict `ŷ = b0 + b1·x1 + b2·x2 + ...`. Choose the `b`'s that minimise the **sum of squared residuals** on the training data. Each `b` says "how many points of listing gain per unit of this input, holding the others fixed".

### 4.2 Feature engineering used here (`forecast_features`)
- `log1p` of total/QIB/NII/retail subscription and of issue size (heavy-tailed positives).
- GMP in percent, the scorer's raw score, and the Nifty's 30-day return as they are.
- **Standardisation**: subtract the mean and divide by the standard deviation (`z-scores`). Reason: the penalty in ridge treats all coefficients alike, so features must be on comparable scales.

### 4.3 Ridge: regression with a leash
Minimise `Σ (y − ŷ)² + λ Σ b²`. The second term **penalises large coefficients**. Closed form (this is literally what `_fit_core` solves):
```
β = (ZᵀZ + λI)⁻¹ Zᵀ (y − ȳ)         intercept = ȳ    (because the z-features are centred)
```
**Why ridge here?** With ~124 rows and inputs that are *correlated* (GMP, subscription and the score all tell similar stories), ordinary regression can produce wild, unstable
coefficients (*multicollinearity*). The penalty shrinks them toward zero and trades a little **bias** for a lot less **variance**.

**Choosing λ is a bias-variance trade-off.** Out-of-fold accuracy as λ changes [REAL] (this is exercise 2):

| λ | typical miss | within ±3 |
|---|---|---|
| 0.01 | 7.99 | 35% |
| 1 | 7.97 | 35% |
| **10** | **7.87** | **38%** |
| 100 | 8.53 | 30% |
| 1000 | 11.19 | 23% |

Too small a λ barely regularises; too large *underfits* (the model collapses toward predicting the average). λ = 10 is used. Note how flat the curve is between 0.01 and 10: the choice matters less than people fear.

### 4.4 What happens when an input is missing at prediction time
Its z-score is set to 0, i.e. "average". The forecast then reflects only the inputs you did supply, and the app warns (especially when **GMP** is missing, because the quoted accuracy was measured on IPOs that had one).

### 4.5 Reading the real fitted model [REAL]
Mean gain (intercept) = 9.58, fitted on 124 IPOs. Coefficients are "points of gain per +1 standard deviation of the input":

| Feature | Coefficient | Reading |
|---|---|---|
| GMP (sd = 15.3 points) | **+9.12** | About 0.60 points of gain per point of GMP *after* the other inputs: the market's number gets only partial credit |
| log total subscription | +4.75 | More demand, higher gain |
| scorer's raw score | +1.75 | Small: consistent with the scorer being a weak predictor (section 6) |
| Nifty 30-day return | −0.93 | Tiny and the "wrong" sign for the scorer's assumption: likely noise |
| log issue size | +4.03 | **Opposite** to the scorer's assumption that smaller issues pop more |

**Be careful interpreting coefficients.** With correlated inputs and 124 rows they are fragile. The size coefficient disagrees with the scorer's built-in assumption, which is interesting, but this data cannot tell you whether that is a real effect or
an artefact (big issues here may simply be the ones with institutional interest and high GMP). *Data can contradict a prior; it takes more data to overturn one.*

### 4.6 A range, not just a number
Point forecast + **empirical residual quantiles** from out-of-fold predictions: the 10th and 90th percentiles of `y − ŷ` are −12.6 and +14.7 [REAL], so the app shows
"forecast, likely range −13 to +15 around it (about 8 times in 10)". Why empirical quantiles? They make no assumption that errors are bell-shaped (they are not: the tails are heavy).

**Limitation worth naming: heteroskedasticity.** The errors are not the same size for everyone. When GMP was under 5% the typical miss was 6.7 points; when over 15% it was 10.1 [REAL]. A single fixed-width range is therefore too wide for some IPOs and too narrow for others. Fixes (future work): quantile regression, or conformal prediction with scaled residuals.

### 4.7 The TMC example (a miss, shown honestly)
TMC Transformers: total subscription 1.93×, GMP 2.2%, issue size ₹550 cr, Nifty +3.6%. The fitted model gives:

| Inputs supplied | Forecast | 80% range |
|---|---|---|
| Total subscription **and** GMP (all inputs) | **−6.4%** | −19.0% to +8.4% |
| GMP but no total subscription | −1.0% | −13.7% to +13.7% |
| Total subscription but no GMP | +0.8% | −11.8% to +15.5% |

The actual gain was **+9.0%**. With everything supplied, that is *just outside* the 80% range, a miss of about 15 points. Things worth taking from this:
- It is an ordinary kind of miss for this problem: a 20% chance of falling outside an 80% range is not a malfunction, and TMC's low demand (1.93×) with a low GMP gave no hint of a pop.
- TMC is **in the training data**, so even this is optimistic: a model usually does better on rows it has seen.
- Notice how much the answer moves when an input is missing (−6.4% vs −1.0% vs +0.8%). That is mean imputation at work: a missing input silently becomes "average", which is why the app warns about it.
- One IPO neither confirms nor refutes a model. What it shows is the scale of the noise.

---

## 5. Judging a model honestly (the most important section)

### 5.1 Training error lies
A model evaluated on the data it was fitted to looks better than it is, because it has partly memorised that data. Every accuracy figure that matters here is measured on rows the fit **did not see**.

### 5.2 Leakage: using information you would not have had
**Data leakage** is when a feature contains information from the future (or the answer itself). It produces spectacular, fake accuracy. Typical ways it happens here: using the listing price as an input; using last-day GMP for a decision "made on day 1"; using final subscription for an early decision.

Controls in the code:
- `ANSWER_KEY = ("issue_price", "listing_price", "close_price", "listing_gain_pct")` and `INPUT_COLUMNS` are **disjoint**, enforced by an `assert` at import time.
- A test changes every IPO's listing price and gain to nonsense and checks that the scores **do not change**.
- The forecast's feature list contains nothing from listing day; another test checks that supplying the outcome cannot change a prediction.

### 5.3 Splits: ordering matters for time-ordered data
A **time-based split** (`time_split`) trains on the oldest 60% and tests on the newest 40%, mimicking real use (you predict the *future* from the *past*). Random splits can leak: a random test IPO may have neighbours from the same week in training, sharing market mood.
(Exercise 3 shows that on this particular data the two give similar numbers: 7.87 vs 7.84. That is luck of the data, not a licence to shuffle.)

### 5.4 Cross-validation and out-of-fold predictions
When data is scarce you cannot afford a large test set, so rotate: split into `k` blocks, fit on `k−1` blocks, predict the remaining block, repeat. Every row ends up predicted by a model that **never saw it**: an *out-of-fold (OOF) prediction*. The reported accuracy is computed on those.
`fit_gain_model` uses 5 contiguous (time-ordered) folds; the exploratory checks used **leave-one-out** (k = n).

### 5.5 Metrics and what each one hides
| Metric | What it is | Watch out for |
|---|---|---|
| **MAE** ("typical miss") | Mean of `|y − ŷ|` | Pulled up by a few huge misses |
| **Median absolute error** | Middle miss | Robust: 4.6 vs MAE 7.9 [REAL] shows the heavy tail |
| **Within ±k points** | Share of predictions closer than k | Intuitive but threshold-dependent: depends on how you pick k |
| **Spearman rank correlation** | Do higher scores go with higher gains? (Pearson correlation of the *ranks*) | Ignores magnitude; good when the score is not in the target's units, as with the 0-100 scorer |
| RMSE (not used here) | Root of mean squared miss | Punishes outliers even harder |

Spearman vs Pearson, with one outlier (exercise 1): for `x = 1..6`, `y = 2,1,4,3,6,60` Pearson is 0.70 while Spearman is 0.89, because the ranks ignore how extreme the 60 is.

### 5.6 Baselines: the real competition
A model is only impressive relative to something simple. Here the baselines are:
- **Predict the average gain** (typical miss 12.3, within ±3 17% [REAL]).
- **Use the GMP directly** (miss 8.2, within ±3 31%).
- **Rank by QIB or by total subscription alone.**
If a fancy model cannot beat these, it is complexity without value.

### 5.7 Uncertainty in the evaluation itself: the bootstrap
A single number like "rank correlation +0.14" hides how much it would change with a different sample. The **bootstrap** estimates that:
1. Resample the rows *with replacement* to make a new data set of the same size.
2. Recompute the statistic.
3. Repeat ~1000 times.
4. Take the 2.5th and 97.5th percentiles: a **95% interval**.

For the scorer [REAL]: **+0.14, interval −0.05 to +0.31.** The interval includes 0, so the data cannot distinguish the scorer from no relationship. A **paired bootstrap** does the same for a *difference* between two methods (e.g. scorer versus QIB alone), resampling the same rows for both.
(Exercise 4 has you run it yourself.)

### 5.8 Sample size and "is this difference real?"
The gap between the scorer (+0.14) and GMP (+0.80) is enormous compared with the noise at n ≈ 100; that is a safe conclusion. The gap between the forecast's typical miss (7.9) and raw GMP's (8.2) is tiny; no interval was computed for it and, at this size, it should be treated as *not shown to be real*.
Always ask: "how big is this difference compared with how much it wobbles?"

### 5.9 Many tries make flukes: the "garden of forking paths"
Every extra model, feature or setting you try is another chance to find something that looks good by luck. Protections used here:
- Tune on the **older** IPOs only; judge on the **newer** ones.
- Pull any tuned weights **halfway back** toward the defaults (`shrink = 0.5`).
- Call a suggestion "justified" only if its improvement on the held-out IPOs has a bootstrap interval **excluding zero**.
- Be honest about your own tries: in the exploratory analysis several variants (raw GMP, GMP minus a fixed haircut, a fitted line, adding subscription, adding the Nifty, the shipped model) were compared on the *same* 97 rows. The differences among them were within noise, so the
  already-existing model was kept rather than whichever variant happened to look best.

### 5.10 Testing the tester
An evaluation tool can be wrong silently. So it was tested on data where the truth is known:
- **Planted signal [SYNTHETIC]:** gains built as `7·ln(QIB) + noise`. The harness must detect it. It also correctly reports that *QIB alone beats the scorer*, because the scorer dilutes the one feature that matters.
- **Pure noise:** the harness must not "find" a signal. A 95% interval excludes zero about 1 time in 20 by chance, so the test is a *false-alarm rate*: over 25 noise data sets at most 5 may look significant (expected about 1). (An earlier version asserted "never", and failed for a perfectly good reason: that is not how 95% intervals behave.)
- **Leakage test:** described in 5.2.
- **How achievable is ±3? [SYNTHETIC]** with gains `7·ln(QIB) + noise`, the share of IPOs forecast within ±3 points falls as unexplainable scatter grows:

| unexplained scatter (sd) | within ±3 | within ±5 | within ±10 |
|---|---|---|---|
| 2 | 85% | 98% | 100% |
| 4 | 54% | 80% | 98% |
| 8 | 31% | 49% | 80% |
| 12 | 20% | 34% | 60% |
| 20 | 13% | 20% | 39% |

### 5.11 Selection and survivorship bias
If the list of IPOs you test on leaves some out for reasons related to how they performed, every result is biased, and no amount of statistics fixes it. Verifying each listed IPO against its page protects against *wrong entries*. It does nothing about *omissions*: that needs a complete list. This is why the project asks for a complete list for a date window rather than a hand-picked one.

---

## 6. What the real data says [REAL]

| Result | Value |
|---|---|
| Scorer's listing score vs gain (rank correlation) | **+0.14** (95% interval −0.05 to +0.31) |
| Total subscription alone (n = 124) | +0.64 |
| QIB alone (n = 13) | +0.50 |
| **GMP alone (n = 104)** | **+0.80** |
| GMP used directly as the forecast | typical miss 8.2; within ±3: 31%, ±5: 47%, ±10: 71% |
| GMP's average error | overstated the real gain by **+4.7 points** |
| Forecast model, out of fold (n = 124) | typical miss 7.9; within ±3: 38%, ±5: 52%, ±10: 73% |
| "Predict the average" | typical miss 12.3; within ±3: 17% |
| Held out: fit on oldest 74, test on newest 50 | typical miss 8.5; within ±3: 34%, ±5: 42%, ±10: 74% |

### Six lessons
1. **Priors versus evidence.** The hand-built weights looked reasonable and the score *felt* informative, yet on this data it adds nothing detectable, while demand and GMP carry the signal. Likely contributors: for most of these IPOs the scorer was missing its main input (QIB/NII/retail are paywalled for older IPOs); fundamentals tend to matter more for long-run value than for a day-one pop; and the weights were never fitted. *Plausible expert-built models should be tested, not trusted.* This finding is a success of the process, not a failure of it.
2. **Systematic bias.** GMP overstated gains by ~4.7 points on average, in every GMP bucket. Correcting a known bias (calibration) is often worth more than a cleverer model. The fitted model implicitly does this (GMP gets a 0.6 pass-through).
3. **Irreducible noise.** The model's out-of-fold typical miss (7.9) is large compared with ±3. Even the market's own estimate misses by about 8. When the target is this noisy, *how close you can get is limited by the data, not the algorithm.* Promising ±3 would have been promising something the data cannot support.
4. **Heavy tails.** Median miss 4.6 against a mean miss of 7.9 means most IPOs are predicted better than the average error suggests, and a minority of big surprises dominate the average. Choosing the metric changes the story.
5. **Definitions matter** (section 2.3): same column name, different quantity.
6. **Small *n* humbles everything.** At 124 rows, many apparent differences are noise.

---

## 7. Engineering habits that make ML trustworthy

- **Tests as scientific controls** (5.10), not just "does it run".
- **Determinism:** bootstrap seeds are fixed so reports are reproducible.
- **Fail soft and say so:** every fetcher returns a note; blanks are shown, not hidden.
- **Provenance:** where each number came from is recorded; unverifiable sources are labelled unverifiable.
- **Versioned artefacts:** the saved model is a small JSON with a `version`; unknown versions are ignored rather than half-loaded.
- **Separation:** the scoring, reporting and backtesting code import no network code, so they can be tested offline (CI runs the suite with the network blocked).
- **Privacy and legality:** local-first; no scraped data is committed; paywalled data is not circumvented.

---

## 8. Map from concept to code

| Concept | Where |
|---|---|
| Valid ranges, field registry | `ipo/schema.py` (`FIELDS`, `clean`) |
| Min-max scaling, log scaling | `ipo/scoring.py` (`lin`, `loglin`) |
| Weighted aggregation, coverage, shrinkage, caps | `ipo/scoring.py` (`_score_categories`, `score_ipo`, `find_flags`) |
| Plain-words verdict | `ipo/report.py` (`final_verdict`, `factor_lists`) |
| Leakage guard | `ipo/backtest.py` (`ANSWER_KEY`, `INPUT_COLUMNS`, `row_fields`) |
| Time-based split | `ipo/backtest.py` (`time_split`) |
| Rank correlation, bootstrap, paired bootstrap | `spearman`, `corr_ci`, `corr_diff_ci` |
| Baselines and accuracy ("within ±k") | `baselines`, `accuracy` |
| Ridge, standardisation, mean imputation | `_fit_core`, `_predict_core` |
| Out-of-fold evaluation, intervals | `fit_gain_model` |
| Held-out test of the forecast | `forecast_report` |
| Constrained tuning with validation | `tune_listing_weights` |
| Plain-words conclusions | `interpret` |
| The tests of the tester | `tests/test_backtest.py` |

---

## 9. Explaining the project

**Two-minute version.** "I built a tool that gathers public data on an Indian IPO and gives a second opinion on it. The first version was a transparent rule-based score whose
weights were my judgement, with a confidence level that pulls the answer toward neutral when data is thin. Then I did the part that matters: I backtested it on 124 real IPOs with a held-out period, comparing
it to simple baselines, with bootstrap intervals and leakage tests. It showed my hand-made score was weak: grey-market premium and subscription predicted listing gains far better. So I added a
data-driven ridge-regression forecast that outputs a percentage with a range, and measured honestly how often it lands within ±3 points (about 38% of the time), because the target is
too noisy to promise more. I also tested the evaluation code itself on synthetic data."

**Likely questions, with answers**
1. *Why not a neural net or gradient boosting?* With ~124 rows and correlated inputs, a heavily regularised linear model is the sensible choice: low variance, inspectable, hard to overfit. More flexible models would need far more data.
2. *Why rank correlation for the scorer?* Its 0-100 scale is not in percent, and Spearman cares about ordering and resists outliers.
3. *How do you know you did not leak the answer?* The answer columns are disjoint from the inputs (asserted), and a test proves changing them cannot change a score or prediction.
4. *What is the baseline?* Predict the average, use GMP directly, rank by QIB or total subscription. Beating those is the bar.
5. *Why a time split?* Because in use you predict the future from the past; shuffled splits can leak market mood.
6. *Why did you use ridge?* Correlated inputs and a small sample: the penalty trades a little bias for much less variance.
7. *How do you get the range?* Empirical 10th/90th percentiles of out-of-fold residuals, which assume nothing about error shape.
8. *What would make you distrust the result?* A small, possibly selected sample; an unverified GMP source; one regime; uneven coverage of months; and untested differences between close methods.
9. *Why not promise ±3 points?* Because the measured noise floor makes it unreachable for most IPOs; the honest claim is a calibrated range and a typical miss better than the alternatives.
10. *What would you do next?* More complete data (verified, contiguous windows), quantile regression or scaled conformal intervals for heteroskedastic errors, and re-testing on IPOs listed after the model was fitted.

---

## 10. Glossary

**Baseline**: a simple method a model must beat. **Bias (statistical)**: systematic error; **variance**: sensitivity to the particular training sample. **Bootstrap**: resampling with replacement to estimate uncertainty.
**Calibration**: whether stated uncertainty matches reality (an "80% range" should contain the truth about 80% of the time). **Confidence interval**: a range for a statistic that reflects sampling noise.
**Cross-validation**: rotating which data is held out. **Feature**: an input. **Heavy tail**: occasional extreme values that dominate averages. **Heteroskedasticity**: error size depends on the input.
**Imputation**: filling a missing value. **Leakage**: using information unavailable at prediction time. **MAE**: mean absolute error. **Multicollinearity**: inputs that are strongly related to each other.
**Out-of-fold**: predicted by a model that did not see that row. **Overfitting**: fitting noise. **Regularisation / shrinkage**: constraining a model (or pulling an estimate toward a prior) to reduce variance.
**Residual**: actual minus predicted. **Ridge regression**: least squares with a penalty on coefficient size. **Spearman correlation**: correlation of ranks. **Standardisation**: rescale to mean 0, sd 1.
**Survivorship / selection bias**: the data you have is not representative of the cases you care about. **Underfitting**: too simple to capture the pattern.

---

## 11. Exercises (all runnable from the project folder)

First load the data (adapt the paths to your own CSV files):
```python
import pandas as pd, numpy as np
from ipo import backtest as bt
raw = bt.combine([pd.read_csv("data/backtest/mainboard_2025.csv"), pd.read_csv("data/backtest/recent_mainboard.csv")])
df, rep = bt.load(raw)
sc = bt.score_frame(df)
```
1. **Rank vs value.** On six made-up points, compute Pearson and Spearman by hand, then check with `x.corr(y)` and `bt.spearman(x, y)`. Add one huge outlier and watch which one moves.
2. **λ sweep.** `for lam in (0.01, 1, 10, 100, 1000): print(lam, bt.fit_gain_model(sc, ridge=lam)["oof"]["mae"])`. Explain the shape (under- vs over-regularised).
3. **Split design.** Compare `bt.fit_gain_model(sc)` with `bt.fit_gain_model(sc.sample(frac=1, random_state=0).reset_index(drop=True))`. Explain why a similar number does not make shuffling safe.
4. **Bootstrap by hand.** Resample rows with `rng.integers(0, n, n)`, recompute `spearman(score_raw, listing_gain_pct)` 1000 times, take the 2.5th and 97.5th percentiles. Compare with `bt.corr_ci`.
5. **Does the forecast really beat GMP?** Change `fit_gain_model` to also return its out-of-fold predictions, then write a paired bootstrap of the *difference in absolute error* against raw GMP on the rows that have GMP. Is the interval clear of zero? (Compare with section 5.8.)
6. **Count your tries.** Add a new feature (for example the anchor share) to `FORECAST_FEATURES`. Whether or not it "helps", write down how many things you have tried so far and discuss how that changes what you may claim.
7. **A leakage experiment.** Add a column that is the listing gain plus a little noise as a feature in a scratch copy and fit. The accuracy will look miraculous. Explain exactly why that is invalid and which line of the project prevents it.
8. **Heteroskedastic ranges.** Compute residual quantiles *separately* for GMP buckets (under 5%, 5-15%, over 15%) and see how much the 80% range should differ.

## 12. Where to read more
Names to search for: *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani) for ridge, cross-validation and the bias-variance trade-off; *The Elements of Statistical Learning* (Hastie, Tibshirani, Friedman)
for regularisation in depth; Efron and Tibshirani on the bootstrap; and, for the next step in uncertainty, "conformal prediction" and "quantile regression".
