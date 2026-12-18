# How this project works, and the machine-learning ideas behind it

A guide for someone learning machine learning who wants to **understand every moving part** of this project and be able to **explain
it**. It teaches the concepts *through* the project: each idea is introduced where the code uses it, with real numbers.

> **Honesty notes.** (1) The code, tests and this guide were produced with an AI coding assistant; read the code before you rely on or
> present any of it. (2) Numbers marked **[REAL]** come from 201 real IPOs (details in section 2.5 and `docs/BACKTEST.md`); numbers marked
> **[SYNTHETIC]** come from made-up data used to test the tools. (3) Part of the real data (the GMP column) comes from spreadsheets whose origin
> could not be verified. (4) Nothing here is investment advice.

**How to read it.** Sections 1 to 4 explain the *models*, including how the headline model changed when more data arrived. Section 5 explains *how we judge models*, which is
the most valuable ML skill in the project. Section 6 shows *what we found*. Sections 7 to 12 help you *explain and practise*.

---

## 0. The story in order (what was built, and why)

| Step | What | Why it matters for ML |
|---|---|---|
| 1 | A **rule-based scorer**: dozens of facts about an IPO become 0-100 scores, are weighted, and end in a verdict | A *knowledge-driven* model: no data needed, but its weights are guesses |
| 2 | **Confidence**: thin data is pulled toward neutral; verdicts are marked "provisional" | Don't claim more than the evidence supports (shrinkage) |
| 3 | **Automatic data collection** with validation and fail-soft behaviour | Real ML is mostly data work: schemas, ranges, missing values |
| 4 | **Verification layers** for the offer-document reader | Treat model output (especially an LLM's) as *untrusted* until checked |
| 5 | A **ledger** (My IPOs) and a **track record** | Collect your own labelled outcomes over time |
| 6 | A **backtest harness**: score past IPOs and compare with what happened | *Evaluation*: do the guesses hold up? |
| 7 | A **pooled regression forecast** (ridge) that outputs a percentage with a range | Data-driven model, fitted and validated honestly |
| 8 | A first run on **124 IPOs**: the scorer was weak; the pooled forecast was slightly the best of three | An encouraging but fragile result |
| 9 | **More data (2024) arrived**: on the same IPOs the ranking flipped (pooled last, GMP-anchored first), all within a point | **The most important lesson**: close methods' ranking flips with the sample; compare like with like; prefer the robust design |
| 10 | The headline model became a **GMP-anchored** correction with size-dependent ranges; the pooled model became a labelled fallback | Choosing a design because the evidence supports it, not because it is fancier |

The arc is the usual one in applied ML: *hypothesis, build, measure properly, find it weaker than hoped, find a better-supported design, measure again.*

---

## 1. Framing the problem as machine learning

**Goal.** Before an IPO lists, estimate how it will trade on its first day.

**Target (label), `y`.** The *listing gain*: `(NSE listing-day open ÷ issue price − 1) × 100`, in percent. Example: issue price 642, NSE open 700 gives `+9.03%`. Why the *open* and why NSE: it is the first
traded price, the number people quote, and one consistent definition across IPOs. (The BSE open would give +6.7% for the same IPO: *the definition of y is a modelling decision*.)

**Decision point.** *After bidding closes and before listing.* This decides what may be used as an input; anything not knowable then would be **leakage** (section 5.2).

**Inputs (features), `X`.** The grey-market premium (GMP), subscription multiples (QIB, NII, retail, total), issue size, the Nifty's 30-day trend, valuation and quality ratios, anchor-investor mix, and so on.

**Type of problem.** *Supervised regression*: learn a function `f` with `f(X) ≈ y` from past examples.

| Term | Meaning here |
|---|---|
| Training data | IPOs whose outcome we already know and fit on |
| Test / held-out data | IPOs the fit never saw, used only to judge it |
| Prediction `ŷ` ("y-hat") | The forecast % |
| Residual | `y − ŷ`: how far off a prediction was |
| Overfitting | Learning the quirks of the training set so well that new data does badly |

**Why this problem is hard** (it shapes every decision later):
- **Noisy.** Two similar IPOs can list very differently. Part of the gain is simply not knowable beforehand (*irreducible noise*).
- **Heavy-tailed.** [REAL] 201 IPOs: mean +16.8%, median +8.4%, standard deviation 28.8 points, range −39.6% to +181.5%. A few extremes dominate averages.
- **Regimes shift.** [REAL] The mean gain was **+28.6% in 2024, +8.9% in 2025, +11.5% in 2026** (the 2026 sample is partial). A model fitted to one regime can be wrong in the next. This turned out to matter a great deal (section 4.4).
- **Small data.** 201 rows (181 with a GMP) is small for machine learning.

**Two models live in this repo** and it is worth being able to say how they differ:

| | The **scorer** (`ipo/scoring.py`) | The **forecast** (`ipo/backtest.py`) |
|---|---|---|
| Output | A 0-100 score and a verdict | A percentage with a range |
| Where the numbers come from | Chosen by a human (judgement) | Learned from data (least squares / ridge) |
| Needs historical data? | No | Yes (at least 40 IPOs with a GMP; more is better) |
| Transparent? | Fully: every score has a reason | Coefficients are inspectable, but it is fitted |
| Style | *Knowledge-driven* ("expert system") | *Data-driven* (statistical learning) |

---

## 2. The data

### 2.1 One schema as the single source of truth
Every input is declared once in `ipo/schema.py`: its name, type, **valid range**, and source. `clean()` rejects values outside the range (a P/E of 50,000, a negative subscription): the cheap, unglamorous step that prevents "garbage in, garbage out".

### 2.2 Missing values: different policies for different jobs
- **Scorer: never guess.** A missing input is *left out*; the rest are re-weighted, and a *coverage* number records how much was knowable (section 3).
- **Forecast: say so loudly.** When a GMP is entered, the GMP-anchored model runs. When it is not, the app falls back to a pooled model that fills missing inputs with the training average, and **warns** that this is far less reliable.
- Missing data is rarely random: IPOs without a GMP may be systematically the less-followed ones, so filling them with an average quietly assumes they are typical.

### 2.3 Provenance and verification
Some data came from supplied spreadsheets. Rather than trust them, every IPO was matched to its own public page and **accepted only if independent facts agreed**. For 2025 that was the listing date and the issue price. The 2024 pages carry no listing date, so those IPOs were verified by the issue price, by the spreadsheet's
listing open equalling the page's NSE or BSE open, *and* by the anchor-bid date falling 3 to 16 days before listing. Verification catches wrong names, prices and dates. It **cannot** catch IPOs a list simply left out.

A second check compared the spreadsheets with the pages: their *listing prices* matched (77 of 77 in 2024; 89 of 90 in 2025, the rest the BSE open), but their *total subscription* matched the page within 5% for only 3 of 77 and 3 of 90. Likely a different *definition* (for example whether the anchor portion is counted); the project uses the page's number throughout.
**Lesson: two columns with the same name can measure different things. Check definitions before you pool data.**

### 2.4 What was *not* collected, on purpose
The full IPO history, and the QIB/NII/retail breakdown for older IPOs, sit behind a paid login on the source site. The project does not work around that. That is why the data set is 201 rows and not thousands, and it is a real-world reminder that **data access shapes what you can conclude**.

### 2.5 The real data set [REAL]
201 mainboard IPOs: 77 listed in 2024, 90 in 2025 (from supplied lists of 91 and 95 equity IPOs; 14 and 5 could not be matched) and 34 between 25 Sep and 15 Dec 2026. 181 have a GMP.

| Year | n | mean gain | median | sd | with GMP |
|---|---|---|---|---|---|
| 2024 | 77 | +28.6% | +15.6% | 38.5 | 77 |
| 2025 | 90 | +8.9% | +5.7% | 16.2 | 90 |
| 2026 (partial) | 34 | +11.5% | +4.7% | 19.6 | 14 |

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
This is **min-max scaling with clipping**, where a human picks the endpoints. It is also a tiny hand-made *piecewise-linear activation*. Worked examples (computed by the code):

| Input | Rule | Score |
|---|---|---|
| ROCE 18% | `lin(18, bad=8, good=25)` | 58.8 |
| QIB 20× | `loglin(20, 1×, 50×)` | 76.6 |
| QIB 1.98× | same | 17.5 |
| QIB 0.8× (under-subscribed) | same | 0.0 (clipped) |
| IPO P/E 40 vs peers 90 (a 55.6% discount) | `lin(premium, bad=+60%, good=−25%)` | 100 (clipped) |

**Why a log scale for subscription?** Going from 1× to 2× is a much bigger change in demand than from 100× to 101×. Ratios are better compared by multiples than by differences, and `log` turns multiples into differences. Heavy-tailed positive inputs often want a log.

### 3.2 Combine inputs within a category
A *weighted average over the inputs that are known*: `category score = Σ (weight × score) / Σ (weight)`. Demand example: QIB 20× (weight 30), NII 40× (15), retail 8× (10), bidding closed: `(30×76.6 + 15×90.1 + 10×69.4) / 55 = 79.0`.
During an open issue each subscription weight is multiplied by a **confidence** (day 1: 0, day 2: 0.25, day 3: 0.6, final: 1.0), because most institutional bids arrive on the last day.

### 3.3 Combine categories into a view, and measure coverage
Two *horizons* use different category weights: **listing** (demand 28, valuation 13, market 12, GMP 7, buzz 7, offer 9, business 8, financials 6, governance 5, supply 5) and **long-term** (financials 25, business 22, valuation 20, governance 15, offer 10, ...). Full tables: `docs/METHODOLOGY.md`.
```
raw score = Σ (category weight × category score) / Σ (category weights that have data)
coverage  = Σ (category weight × share of that category's inputs known) / Σ (all category weights)
```
**Coverage measures how much of the model could actually run.** It is not a probability, but it is the honest answer to "how much did this verdict rest on?".

### 3.4 Shrink toward neutral when evidence is thin
```
adjusted = 50 + (raw − 50) × min(1, coverage / 0.7)
```
Example: raw 75 with coverage 0.38 gives `50 + 25 × (0.38/0.7) = 63.6`. At coverage 0.70 or more nothing changes. Confidence is *High* at 0.70+, *Medium* from 0.40, otherwise *Low*; below 0.20 coverage there is no verdict.
**ML connection: shrinkage / regularisation.** When you know little, lean on a prior (here "average = 50"). Same instinct as ridge regression and Bayesian estimates; *similar in spirit*, not mathematically identical.

### 3.5 Guardrails: red flags cap the score
A **hard** flag (criminal cases, regulatory action, auditor qualification, severe governance news) caps the score at 39; a **soft** flag (negative cash flow with reported profit, P/E far above peers without growth, QIBs under-subscribed on a closed issue) caps it at 59. *Hard-coded constraints* are common in production systems because a high average should not hide a dealbreaker.

### 3.6 Bands and the plain-words verdict
`≥ 72` APPLY, `≥ 60` LEAN APPLY, `≥ 45` NEUTRAL, otherwise AVOID. Cutting a score into labels throws information away (59.9 and 60.1 are nearly the same but get different words), which is why the app also shows the score and confidence.
`ipo/report.py` combines the two horizons into one sentence; a horizon with *Low* confidence counts as **provisional**.

### 3.7 A complete example (computed by the real code)
Inputs: QIB 20×, NII 40×, retail 8× (final), ROCE 18%, IPO P/E 40 vs peers 90, Nifty +2%, VIX 15. Categories: Demand 79.0, Valuation 100.0, Financial health 58.8, Market mood 70.0, everything else unknown. Listing view: raw 79.7, **coverage 0.32**, adjusted 63.7: **LEAN APPLY, Low confidence**. Long-term view: coverage 0.17, below the 0.20 floor: **INSUFFICIENT DATA**. One set of facts, two honest answers.

### 3.8 What kind of model is this?
A **linear model with human-chosen coefficients and engineered, clipped features**. Its weakness is the last row of this table:

| | Hand-built scorer | Learned (regression, trees) |
|---|---|---|
| Weights come from | Judgement | Data |
| Works with no data | Yes | No |
| Explainable | Completely | Varies |
| Can be wrong in ways you can't see | **Yes, until you test it** | Yes, but testing was part of building it |

---

## 4. The learned forecast, and how it changed

### 4.1 Linear regression in one paragraph
Predict `ŷ = b0 + b1·x1 + b2·x2 + ...`. Choose the `b`'s that minimise the **sum of squared residuals** on the training data. Each `b` says "how many points of listing gain per unit of this input, holding the others fixed".

### 4.2 The first design: a pooled ridge model
The first forecast pooled several inputs: log total subscription, GMP, the scorer's raw score, the Nifty's 30-day return, and (when present) log issue size.
- **`log1p`** of heavy-tailed positives (subscription, size).
- **Standardisation** (z-scores): the ridge penalty treats all coefficients alike, so inputs must share a scale.
- **Capping (winsorising):** each input is capped to the 5th-95th percentile seen in training, so a giant or freak IPO cannot push the model far beyond anything it has seen.
- **Ridge:** minimise `Σ (y − ŷ)² + λ Σ b²`. Closed form (`_fit_core`): `β = (ZᵀZ + λI)⁻¹ Zᵀ (y − ȳ)`, intercept `= ȳ`. The penalty shrinks coefficients toward zero, trading a little **bias** for less **variance**, which helps when inputs are correlated (*multicollinearity*) and data is scarce.
- **Choosing λ is a bias-variance trade-off.** On the pooled model with time-blocked folds [REAL, n = 201]:

| λ | typical miss | within ±3 |
|---|---|---|
| 0.01 | 12.57 | 19% |
| 1 | 12.53 | 19% |
| **10** | **12.31** | **17%** |
| 100 | 12.49 | 21% |
| 1000 | 17.35 | 8% |

Too small barely regularises; too large *underfits* (collapses toward the average). The curve is flat across a wide range, so the choice matters less than people fear.

### 4.3 When it looked good
On the 124 IPOs from 2025-26, compared **on the 104 that have a GMP** (typical miss in points) [REAL]: **pooled ridge 7.7**, raw GMP 8.2, GMP-anchored 8.5. Encouraging for the pooled model, and exactly the kind of result a small sample can produce by luck: the gaps are well under a point.

### 4.4 When more data arrived: the ranking flipped
Adding 77 IPOs from 2024 (a much hotter year) and comparing on the **same 181 IPOs that have a GMP** [REAL]:

| | typical miss | within ±3 | ±5 | ±10 |
|---|---|---|---|---|
| **GMP-anchored model** | **10.0** | 26% | 42% | 66% |
| Raw GMP | 10.8 | 25% | 39% | 61% |
| Pooled ridge model | 11.6 | 19% | 32% | 64% |
| Predict the median gain | 18.8 | 14% | 24% | 49% |

The pooled model went from first to last, and the GMP-anchored model from last to first. Each gap is under about a point, so **none of these is reliably better than another**; the flip itself is the evidence that the differences are noise-level. What tips the design choice is robustness, for these reasons:
1. **The intercept carries the average gain level, and that level is regime-dependent.** Mean gains were +28.6% in 2024 and +8.9% in 2025. The pooled model trained on all years learns an average near +21%, while the newest IPOs averaged +8.5%.
2. **What was stable was GMP's overstatement:** about **+5.1, +5.0 and +2.8 points** in 2024, 2025 and 2026, even though average gains swung enormously. A *bias correction* transfers across regimes; a *level* does not.
3. **Extra inputs added noise** (the scorer's score, the Nifty trend), and some rows needed missing inputs filled with averages.
4. **Heavy tails** (one IPO gained +181%) magnify everything when errors are squared.

**A trap I fell into, worth learning from: comparing unlike sets.** An earlier version of these docs compared the pooled model's 12.3 (over all 201 IPOs) with raw GMP's 10.8 (over the 181 with a GMP). The 20 IPOs without a GMP are ones the pooled model must guess (miss 18.5 there), which inflated its number. **Always compare methods on exactly the same rows.** Like-for-like, the gap is 11.6 vs 10.8.

**Did the 2024 data make the models better or worse?** Judge on the *same test IPOs*, not on overall averages. Test: the 53 IPOs listed from 1 Oct 2025 with a GMP (average gain +8.5%). [REAL]

| Trained on | GMP-anchored | Pooled ridge |
|---|---|---|
| 2025 Jan-Sep only (51 IPOs) | 8.76 | 8.78 |
| 2024 + 2025 Jan-Sep (128 IPOs) | **8.27** | **8.22** |
| Raw GMP (no training) | 8.09 | 8.09 |

Adding 2024 helped both models a little, but neither beat raw GMP on these IPOs. Note the GMP slope fitted on 2025 Jan-Aug alone (38 IPOs) was 0.53, but about 1.04 with 2024 included: **with too little data a fit is unstable**, so more data steadied it. The overall typical-miss figures rose from about 8 to about 10 mainly because the 2024 IPOs are *harder to predict* (their gains have a standard deviation of 38.5 against 16.2 in 2025), not because the models got worse. Per year, in the headline model's out-of-fold run, the model beat raw GMP in 2024 (13.1 vs 14.4) and 2025 (7.6 vs 8.2) and trailed slightly in 2026 (8.3 vs 7.9, only 14 IPOs).

**The evaluation protocol mattered too.** The same candidate designs on 181 IPOs with a GMP, under three protocols [REAL] (typical miss in points, lower is better):

| Design | Leave-one-out | 5 time-blocked folds | Forward-chaining (past → next 20) |
|---|---|---|---|
| Raw GMP | 10.82 | 10.82 | 8.28 |
| GMP minus its median overstatement | 10.28 | 10.32 | 8.35 |
| `a + b·GMP` (least squares) | 10.37 | 10.34 | 8.26 |
| `a + b·GMP + c·ln(total subscription)` | 10.20 | 10.15 | 8.08 |
| Predict the median | 18.49 | 18.79 | 15.27 |

Leave-one-out and blocked folds let a model train on the *future*; **forward-chaining** trains only on the past and predicts the next block, which is how the model is used. The honest reading: **all the GMP-based designs are within about half a point of each other and of raw GMP**, inside the noise.
(A fair warning: five designs, three protocols and several splits were compared on the same rows, so picking whichever looks best would itself overfit. That is why the choice rests on *robustness reasons*, not on winning a close race.)

### 4.4b A hypothesis worth testing: "more people applying"
A natural explanation for the hotter 2024 is that participation grew. The data can speak to part of this [REAL]:

| | 2024 | 2025 | 2026 (Sep-Dec only) |
|---|---|---|---|
| Median total subscription | 28.9× | 19.7× | 5.5× |
| Median GMP | 25.0% | 10.9% | 5.9% |
| Median listing gain | +15.6% | +5.7% | +4.7% |
| Share of IPOs gaining over 20% | 44% | 20% | 18% |

Demand, as measured by subscription multiples, *fell* over these years, so a simple "more applicants, hotter listings" story is not what these numbers show. Two cautions: subscription multiples are not applicant counts (a larger issue can have more applicants *and* a lower multiple), and the data has no applicant counts at all, so that part is untestable here.
There is a more interesting pattern. At the **same** subscription level, gains differed by year: IPOs subscribed 20× or more had a median gain of **+35.2% in 2024 against +13.8% in 2025 and 2026**, while the relationships themselves were steady (rank correlation of GMP with the gain 0.84, 0.80, 0.74). So the *level* of listing gains changed between years in a way subscription alone does not explain (market sentiment, liquidity, issue sizes, rules and the mix of IPOs are all candidates this data cannot separate).
**Correlation is not cause**: ruling an explanation in or out needs data on that explanation.

### 4.5 The headline model: GMP-anchored
Because GMP carries the signal and its overstatement is stable, the headline model is deliberately simple (`fit_gmp_model`):
```
forecast = a + b × GMP + c × ln(1 + total subscription)        fitted by least squares on IPOs that have a GMP
```
Real fit [REAL, 181 IPOs]: `a = −0.13`, `b = 1.04`, `c = −1.89`. In words: start from the GMP (almost one-for-one, with the stable correction mostly absorbed in the data), and adjust slightly for total subscription.
Be cautious reading `c`: it is **negative**, meaning that at the *same* GMP, more subscription lowers the forecast a little. GMP already contains most of what subscription says, so with these two so correlated and 181 rows, `c` is fragile and probably not a real effect to interpret. (A good habit: be suspicious of a coefficient whose sign you cannot explain.)

Inputs are capped to what the data covers (GMP to 0-116, `ln(1+total)` to 0.83-4.69), so an extreme IPO cannot extrapolate the line wildly.

**Ranges that widen with the GMP.** Misses are not the same size for every IPO. [REAL]

| GMP size | n | typical \|GMP − actual\| | 80% range around the forecast (out of fold) |
|---|---|---|---|
| under 5% | 53 | 6.2 | −10.2 to +7.9 |
| 5-15% | 41 | 7.5 | −5.3 to +9.0 |
| 15-30% | 39 | 8.6 | −10.8 to +19.6 |
| 30%+ | 48 | **20.6** | **−32.3 to +22.0** |

This unequal spread is **heteroskedasticity**. A single fixed-width range would be too wide for small GMPs and badly too narrow for big ones. The model uses a separate range per bucket, taken from its *out-of-fold* errors (so it is not flattered by the fit).

### 4.6 The fallback, and why missing GMP is a big deal
When no GMP is entered, the app uses the pooled ridge model (out-of-fold typical miss 12.3 over all 201 IPOs, which includes 20 with no GMP where it must guess; on the newest 81 IPOs 10.7, within ±3 only 25%) and says plainly that this is a rough guide. Its missing inputs become "average", which is mean imputation: simple, and it hides how much it does not know. That is why the card warns.

### 4.7 Two worked cases (real IPOs; the model has seen both)
| IPO | Inputs | Forecast (80% range) | Raw GMP | Actual |
|---|---|---|---|---|
| Jio Platforms | GMP 22%, total subscription 16.36× | **+17.3%** (+6% to +37%) | +22% | **+21.4%** |
| Jio Platforms | GMP 25% | +20.4% (+10% to +40%) | +25% | +21.4% |
| TMC Transformers | GMP 2.2%, total subscription 1.93× | **+0.1%** (−10% to +8%) | +2.2% | **+9.0%** |

Read them honestly. With a GMP of 22 the model landed 4 points *below* the actual while the raw GMP was 0.6 away; with 25 the model was 1 point away. That swing from a 3-point change in one input is typical of how much an individual IPO depends on a single noisy number. TMC fell just outside its 80% range (a 1-in-5 event). Both IPOs are *in the training data*, so these are flattering,
and **two cases prove nothing**: they illustrate the noise.

---

## 5. Judging a model honestly (the most important section)

### 5.1 Training error lies
A model scored on the data it was fitted to looks better than it is, because it has partly memorised that data. Every accuracy figure that matters here is measured on rows the fit **did not see**.

### 5.2 Leakage: using information you would not have had
**Data leakage** is when a feature contains information from the future (or the answer itself). It produces spectacular, fake accuracy. Typical ways here: using the listing price as an input; using last-day GMP for a decision "made on day 1"; using final subscription for an early decision.
Controls in the code:
- `ANSWER_KEY = ("issue_price", "listing_price", "close_price", "listing_gain_pct")` and `INPUT_COLUMNS` are **disjoint**, enforced by an `assert` at import.
- A test sets every IPO's listing price and gain to nonsense and checks that **scores do not change**.
- Tests also check that supplying the outcome cannot change either forecast model's prediction.

### 5.3 Splits: ordering matters for time-ordered data
A **time-based split** (`time_split`) trains on the oldest 60% and tests on the newest 40%, mimicking real use. Random splits can leak: a random test IPO may have neighbours from the same week in training, sharing market mood.
Evidence [REAL]: the pooled model scores 11.58 under **shuffled** folds but 12.31 under **time-blocked** folds, so shuffling flattered it by about 0.7 points. The GMP-anchored model barely changes (9.94 vs 10.01) because it does not depend on the regime's average level, which is itself a point in its favour.

### 5.4 Cross-validation and out-of-fold predictions
When data is scarce you cannot afford a large test set, so rotate: split into `k` blocks, fit on `k−1`, predict the remaining block, repeat. Every row is predicted by a model that **never saw it**: an *out-of-fold (OOF) prediction*. Reported accuracy is computed on those. `fit_gain_model` and `fit_gmp_model` use 5 contiguous, time-ordered folds; the exploratory checks also used leave-one-out and forward-chaining (section 4.4).

### 5.5 Metrics and what each one hides
| Metric | What it is | Watch out for |
|---|---|---|
| **MAE** ("typical miss") | Mean of `|y − ŷ|` | Pulled up by a few huge misses |
| **Median absolute error** | The middle miss | Robust: for the GMP-anchored model it is **6.0 against a mean miss of 10.0** [REAL], which shows the heavy tail |
| **Within ±k points** | Share of predictions closer than k | Intuitive but threshold-dependent |
| **Spearman rank correlation** | Do higher scores go with higher gains? (Pearson correlation of the *ranks*) | Ignores magnitude; right when the score is not in the target's units, as with the 0-100 scorer |
| RMSE (not used) | Root of mean squared miss | Punishes outliers even harder |

Spearman vs Pearson, with one outlier (exercise 1): for `x = 1..6`, `y = 2,1,4,3,6,60` Pearson is 0.70 and Spearman 0.89, because ranks ignore how extreme the 60 is.

### 5.6 Baselines: the real competition
A model is only impressive relative to something simple. Here: **predict the median gain** (typical miss 18.8, within ±3 14% [REAL]); **use the GMP directly** (10.8, 25%); **rank by total subscription alone** (rank correlation +0.68). The last lesson of section 4.4 is exactly this: a model that cannot clearly beat its own strongest input is complexity without value.

### 5.7 Uncertainty in the evaluation itself: the bootstrap
A single number like "rank correlation +0.17" hides how much it would change with a different sample. The **bootstrap** estimates that: (1) resample the rows *with replacement*; (2) recompute the statistic; (3) repeat ~1000 times; (4) take the 2.5th and 97.5th percentiles: a **95% interval**.
For the scorer [REAL]: **+0.17, interval +0.02 to +0.30.** At 124 IPOs the interval was −0.05 to +0.31 and included zero; at 201 it just excludes zero. The effect did not grow; the *sample got big enough to detect a small one*. That is **statistical power** in action, and a reminder that "statistically detectable" is not the same as "useful" (+0.17 is weak compared with +0.83 for GMP).
A **paired bootstrap** does the same for a *difference* between two methods, resampling the same rows for both. (Exercise 4.)

### 5.8 Sample size and "is this difference real?"
The gap between the scorer (+0.17) and GMP (+0.83) is enormous compared with the noise at n ≈ 200: a safe conclusion. The gap between the GMP-anchored forecast's typical miss (10.0) and raw GMP's (10.8) is small; no interval was computed for it and it should be treated as **not shown to be real**. Always ask: *how big is this difference compared with how much it wobbles?*

### 5.9 Many tries make flukes: the "garden of forking paths"
Every extra model, feature or setting you try is another chance to find something that looks good by luck. Protections used here: tune on the **older** IPOs and judge on the **newer**; pull any tuned weights **halfway back** toward the defaults (`shrink = 0.5`);
call a suggestion "justified" only if its held-out improvement has a bootstrap interval **excluding zero**. And be honest about your own tries: the design comparison in 4.4 looked at five variants and three protocols on the same rows, which is exactly why its conclusion is "they are all about the same", not "this one wins".

### 5.10 Testing the tester
An evaluation tool can be wrong silently, so it is tested on data where the truth is known:
- **Planted signal [SYNTHETIC]:** gains built as `7·ln(QIB) + noise`; the harness must detect it, and it correctly reports that QIB alone beats a scorer that dilutes it.
- **Pure noise:** the harness must not "find" a signal. A 95% interval excludes zero about 1 time in 20 by chance, so the test is a *false-alarm rate*: over 25 noise data sets at most 5 may look significant (expected about 1). An earlier version asserted "never" and failed for a good reason: that is not how 95% intervals behave.
- **A planted correction [SYNTHETIC]:** gains built as `a + 0.9·GMP + noise`, with noise growing with GMP; the GMP-anchored model must recover the slope and produce wider ranges for bigger GMPs.
- **Leakage and capping tests** (5.2, 4.2, 4.5).
- **How achievable is ±3? [SYNTHETIC]** the share within ±3 points falls as unexplainable scatter grows:

| unexplained scatter (sd) | within ±3 | within ±5 | within ±10 |
|---|---|---|---|
| 2 | 85% | 98% | 100% |
| 4 | 54% | 80% | 98% |
| 8 | 31% | 49% | 80% |
| 12 | 20% | 34% | 60% |
| 20 | 13% | 20% | 39% |

### 5.11 Selection and survivorship bias
If the list of IPOs you test on leaves some out for reasons related to how they performed, every result is biased and no statistics fix it. Verifying each listed IPO against its page protects against *wrong entries*, not *omissions*. That is why the project asks for a complete list for a date window rather than a hand-picked one, and why the 19 names that could not be matched are reported rather than silently dropped.

---

## 6. What the real data says [REAL, 201 IPOs]

| Result | Value |
|---|---|
| Scorer's listing score vs gain (rank correlation) | **+0.17** (95% interval +0.02 to +0.30) |
| Total subscription alone (n = 201) | +0.68 |
| QIB alone (n = 13) | +0.50 |
| **GMP alone (n = 181)** | **+0.83** |
| Raw GMP as the forecast | typical miss 10.8; within ±3: 25%, ±5: 39%, ±10: 61%; overstated by **+4.9 points** on average |
| GMP-anchored forecast, out of fold (n = 181) | typical miss 10.0; within ±3: 26%, ±5: 42%, ±10: 66% |
| "Predict the median" | typical miss 18.8; within ±3: 14% |
| Held out (train oldest, test newest 61 with GMP) | forecast 7.6 (±3 38%, ±5 54%, ±10 79%); raw GMP 7.9 (33%, 51%, 72%); median 14.0 |
| Pooled fallback (no GMP) | out of fold 12.3 over all 201 (11.6 on the 181 with a GMP; ±3 17%); held out 10.7 (±3 25%) |

### Ten lessons
1. **Priors versus evidence.** The hand-built weights looked reasonable, yet the score is only weakly related to listing gains while GMP and demand carry the signal. *Plausible expert-built models should be tested, not trusted.* This is a success of the process, not a failure.
2. **Close methods trade places.** The pooled model was best on 124 IPOs and last on 201 (same-IPO comparisons, gaps under a point). Hold small differences loosely, and **compare methods on exactly the same rows**: an apparent gap of 1.5 shrank to 0.8 once I did.
3. **Regimes shift; stable quantities transfer.** The average gain level swung from +28.6% to +8.9% across years, but GMP's overstatement stayed near +5 points. Model the stable relationship, not the level.
4. **Evaluate the way you will use the model** (forward-chaining or time-blocked), not in ways that let it peek at the future.
5. **Uncertainty is part of the answer.** Ranges that widen with the GMP (±8 at small GMPs, −32 to +22 at 30%+) are more honest than one number. The headline accuracy is a quarter to a third of forecasts within ±3 points.
6. **Irreducible noise caps accuracy.** Even the best simple forecast misses by about 8 to 10 points typically; promising ±3 would be promising something the data cannot support.
7. **Definitions and provenance matter.** Same column name, different quantity (subscription); an unverifiable GMP source; omissions that verification cannot catch.
8. **More features is not better.** Fifteen more plausible factors were tested one at a time on unseen IPOs; none helped reliably (`--factors`). With a few hundred noisy rows, extra inputs mostly buy overfitting. A factor has to *earn* a place with an interval that excludes zero.
9. **Two outputs must not contradict each other.** A score-based verdict and a calibrated forecast disagreed (LEAN APPLY beside −4%). Reading outcomes by forecast level gave a measured rule; after it, favourable calls gained 96% of the time instead of 74%. Consistency checks are tests too.
10. **Check your parsing.** A silent day-first/month-first date mix-up corrupted the order of 21 rows, which the time-based tests depend on.

---

## 7. Engineering habits that make ML trustworthy

- **Tests as scientific controls** (5.10), not just "does it run".
- **Determinism:** bootstrap seeds are fixed so reports are reproducible.
- **Fail soft and say so:** every fetcher returns a note; blanks are shown, not hidden.
- **Provenance:** where each number came from is recorded; unverifiable sources are labelled.
- **Versioned artefacts:** the saved model is a small JSON with a `version`; unknown versions are ignored; older saved models without the newer parts still load.
- **Separation:** scoring, reporting and backtesting import no network code, so CI runs the suite with the network blocked.
- **Privacy and legality:** local-first; no scraped data is committed; paywalled data is not circumvented.

---

## 8. Map from concept to code

| Concept | Where |
|---|---|
| Valid ranges, field registry | `ipo/schema.py` (`FIELDS`, `clean`) |
| Min-max scaling, log scaling | `ipo/scoring.py` (`lin`, `loglin`) |
| Weighted aggregation, coverage, shrinkage, caps | `ipo/scoring.py` (`_score_categories`, `score_ipo`, `find_flags`) |
| Plain-words verdict | `ipo/report.py` |
| Leakage guard | `ipo/backtest.py` (`ANSWER_KEY`, `INPUT_COLUMNS`, `row_fields`) |
| Time-based split, rank correlation, bootstrap | `time_split`, `spearman`, `corr_ci`, `corr_diff_ci` |
| Baselines and "within ±k" accuracy | `baselines`, `accuracy` |
| Pooled ridge, standardisation, capping | `_fit_core`, `_predict_core`, `fit_gain_model` |
| **GMP-anchored model and bucketed ranges** | `fit_gmp_model`, `predict_gain` |
| Saved model with both parts | `fit_models`, `save_model`, `load_model` |
| Held-out test of the forecasts | `forecast_report` |
| Constrained tuning with validation | `tune_listing_weights` |
| Plain-words conclusions | `interpret` |
| The tests of the tester | `tests/test_backtest.py` |

---

## 9. Explaining the project

**Two-minute version.** "I built a tool that gathers public data on an Indian IPO and gives a second opinion. The first version was a transparent rule-based score whose weights were my judgement, with a confidence level that pulls
the answer toward neutral when data is thin. Then I did the part that matters: I backtested it on 201 real IPOs across three years, with a held-out period, simple baselines, bootstrap intervals and leakage tests. It showed my hand-made
score was only weakly related to listing gains; the grey-market premium and subscription predicted them far better. I'd also built a pooled regression forecast that was marginally the best of three on the first 124 IPOs; once a much hotter year was added the ranking flipped, with every gap inside the noise. Because the pooled model carries an average gain level that differs between market regimes, while GMP's overstatement stayed stable, I chose the model that corrects GMP directly, with ranges that widen for big GMPs, and reports honestly that it lands within ±3 points only about a quarter to a third of the time."

**Likely questions, with answers**
1. *Why not a neural net or boosting?* About 200 rows and correlated inputs: a simple, regularised linear model is the sensible choice. More flexible models need far more data.
2. *Why rank correlation for the scorer?* Its 0-100 scale is not in percent, and Spearman cares about ordering and resists outliers.
3. *How do you know you did not leak the answer?* The answer columns are disjoint from the inputs (asserted), and tests prove changing them cannot change a score or a forecast.
4. *What is the baseline?* Predict the median, use GMP directly, rank by total subscription. Beating those is the bar.
5. *Why did your forecast change?* More data flipped the ranking of close methods (all within a point), and the pooled model's regime-dependent average level was the weaker design. GMP's overstatement was stable, so the model now corrects GMP. I also found and fixed an unlike-for-unlike comparison in my own numbers.
6. *Why a time split / forward-chaining?* Because in use you predict the future from the past; shuffling can let a model peek at the future and flatter it (by about 0.7 points for the pooled model).
7. *Why ranges that depend on GMP?* Errors are heteroskedastic: typical miss was 6 points for GMPs under 5% and 21 for GMPs of 30%+.
8. *What would make you distrust the result?* An unverified GMP source, omissions in the supplied lists, one or two regimes, heavy tails, and differences between close methods that were never tested.
9. *Why not promise ±3 points?* Because the measured noise floor makes it unreachable for most IPOs; the honest claim is a calibrated range and a typical miss no worse than the market's own number.
10. *What next?* More complete, verified data; forward testing on IPOs listed after the model was fitted; quantile regression or conformal intervals for the unequal spread.

---

## 10. Glossary

**Baseline**: a simple method a model must beat. **Bias (statistical)**: systematic error; **variance**: sensitivity to the training sample. **Bootstrap**: resampling with replacement to estimate uncertainty.
**Calibration**: whether stated uncertainty matches reality (an "80% range" should contain the truth about 80% of the time). **Confidence interval**: a range for a statistic that reflects sampling noise.
**Cross-validation**: rotating which data is held out. **Feature**: an input. **Forward-chaining**: train on the past, predict the next block, repeat. **Heavy tail**: occasional extreme values that dominate averages.
**Heteroskedasticity**: error size depends on the input. **Imputation**: filling a missing value. **Leakage**: using information unavailable at prediction time. **MAE**: mean absolute error.
**Multicollinearity**: inputs strongly related to each other. **Out-of-fold**: predicted by a model that did not see that row. **Overfitting**: fitting noise. **Regime**: a period with different underlying behaviour.
**Regularisation / shrinkage**: constraining a model (or pulling an estimate toward a prior) to reduce variance. **Residual**: actual minus predicted. **Ridge regression**: least squares with a penalty on coefficient size.
**Spearman correlation**: correlation of ranks. **Standardisation**: rescale to mean 0, sd 1. **Statistical power**: the chance of detecting a real effect of a given size. **Survivorship / selection bias**: the data you have is not representative of the cases you care about.
**Underfitting**: too simple to capture the pattern. **Winsorising / capping**: limiting extreme values to a percentile.

---

## 11. Exercises (all runnable from the project folder)

First load the data (adapt the paths to your own CSV files):
```python
import pandas as pd, numpy as np
from ipo import backtest as bt
raw = bt.combine([pd.read_csv("data/backtest/mainboard_2024.csv"), pd.read_csv("data/backtest/mainboard_2025.csv"),
                  pd.read_csv("data/backtest/recent_mainboard.csv")])
df, rep = bt.load(raw)
sc = bt.score_frame(df)
```
1. **Rank vs value.** On six made-up points, compute Pearson and Spearman by hand, then check with `x.corr(y)` and `bt.spearman(x, y)`. Add one huge outlier and watch which one moves.
2. **λ sweep.** `for lam in (0.01, 1, 10, 100, 1000): print(lam, bt.fit_gain_model(sc, ridge=lam)["oof"]["mae"])`. Explain the shape (under- vs over-regularised).
3. **Split design.** Compare `bt.fit_gain_model(sc)["oof"]["mae"]` with the same on `sc.sample(frac=1, random_state=0).reset_index(drop=True)`. Then do it for `bt.fit_gmp_model`. Why does shuffling help one model more than the other?
4. **Bootstrap by hand.** Resample rows with `rng.integers(0, n, n)`, recompute `bt.spearman(score_raw, listing_gain_pct)` 1000 times, take the 2.5th and 97.5th percentiles. Compare with `bt.corr_ci`.
5. **Does the GMP-anchored forecast really beat raw GMP?** Change `fit_gmp_model` to also return its out-of-fold predictions, then write a paired bootstrap of the *difference in absolute error* against raw GMP. Is the interval clear of zero? (Compare with section 5.8.)
6. **Regimes.** Fit `fit_gmp_model` on 2024 only and test on 2025-2026, then the reverse. Which parts of the model transfer (the slope? the ranges?) and which do not?
7. **A leakage experiment.** In a scratch copy, add a column equal to the listing gain plus a little noise as an input and fit. The accuracy will look miraculous. Explain why that is invalid and which line of the project prevents it.
8. **Like for like.** Compute the pooled model's out-of-fold accuracy on all rows, then only on the rows that have a GMP, and compare each with raw GMP on the same rows. How much of the apparent gap was due to different row sets?
9. **Count your tries.** Add any new feature and test it. Write down how many things you have tried in total and discuss how that limits what you may claim.

## 12. Where to read more
Names to search for: *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani) for ridge, cross-validation and the bias-variance trade-off; *The Elements of Statistical Learning* (Hastie, Tibshirani, Friedman)
for regularisation in depth; Efron and Tibshirani on the bootstrap; and, for the next step in uncertainty, "quantile regression" and "conformal prediction". For time-ordered data, search "time series cross-validation" and "backtesting".
