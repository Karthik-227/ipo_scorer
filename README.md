# IPO Scorer

A transparent, automated second opinion on Indian mainboard and SME IPOs. Give it a company name (or an IPO link) and it
collects the public data, scores the issue on dozens of factors, lists what is **favourable** and **unfavourable** in plain
words, and ends with a one-line verdict such as *"APPLY: for listing gains and for holding"* or *"SKIP: no clear edge"*.
Everything runs **locally** on your machine.

[![CI](https://github.com/Karthik-227/ipo_scorer/actions/workflows/ci.yml/badge.svg)](https://github.com/Karthik-227/ipo_scorer/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> ### ⚠️ Not investment advice
> This is a personal research tool and a learning project. It is **not** investment advice, not a research report and not a
> prediction. Its weights are judgement, **not backtested**, and nothing here shows that its verdicts predict listing gains.
> IPO investing can lose money. Check the numbers against the offer document and decide for yourself. The author is not a
> SEBI-registered adviser or research analyst. See [DISCLAIMER.md](DISCLAIMER.md).

## Why this exists

Retail IPO decisions in India often lean on the grey-market premium (GMP), an unofficial number that has been wrong often enough
to be unreliable. This project tries a transparent alternative: score the business, price, demand and governance with explicit
rules, say how confident it is, and, importantly, **measure it against GMP over time** using decisions locked before listing.

## What it does

- **⚡ Quick check**: type a company name or paste a Chittorgarh/Groww link. Financials, offer structure, live subscription,
  anchor investors, market mood, news and buzz are fetched automatically. You add at most five optional judgement calls
  (industry, moat, management, peer P/E, GMP).
- **Two views, with honest confidence.** A *listing-day* score and a *long-term* score, each with a Low/Medium/High confidence.
  Missing data is never guessed: the score is pulled toward neutral instead, and the verdict says "provisional".
- **Clean factor lists.** ✅ Favourable and ❌ Unfavourable factors, grouped by topic, each with a one-sentence plain-words
  explanation.
- **A final verdict in simple words**, combining both views.
- **📄 Offer-document reading (RHP/DRHP) with no API key.** ROCE, EBITDA margin, profit and revenue growth and the listed-peer
  P/E are read from the document's own tables and **cross-checked against the document's own figures**. An optional AI reader
  can fill more fields, but nothing it says is applied unless the quote it cites really is on that page.
- **📡 IPO Radar.** Open, upcoming and awaiting-listing IPOs in separate **Mainboard** and **SME** tabs with live QIB / NII /
  Retail subscription, anchor quality and broker reviews.
- **🔎 Name search** over ~3,400 IPOs on Chittorgarh. Links from other sites are never opened, only the name in them is read.
- **💼 My IPOs**: a fully editable personal ledger (mainboard only) of IPOs you applied to: edit, add, rename or delete entries in the table, record partial sales,
  fill prices from the IPO's public page in one click; predicted vs actual listing gain, allotment, and net profit, with charts and CSV export.
- **Expected return if you hold** (3 months / 6 months / 1 year, with a range): fitted from later prices you supply in the 🧪 Backtest tab; shown only when fitted, and labelled if it was fitted on estimated prices.
- **🧪 Backtest**: upload a CSV of past IPOs that you supply and test the scorer against what really happened: rank correlation with a
  confidence interval, comparison with simple baselines (QIB alone, GMP), the newest IPOs held out, and optional weight suggestions that
  are only called justified if they hold up on those held-out IPOs. It can also fit a **GMP-anchored forecast of the listing gain in %** (with a range that widens for large GMPs) and
  reports how often it lands within ±3, ±5 and ±10 points versus the raw GMP. Nothing is fetched; see [docs/BACKTEST.md](docs/BACKTEST.md).
- **📈 Track record**: does the scorer beat GMP? Only decisions locked *before* listing count, so it can't be fitted to hindsight.
- Optional **💬 chatbot** (needs an Anthropic API key).

### What the result looks like

```
Example Ltd
Listing-day view   61 / 100  LEAN APPLY   Confidence Low    (based on 35% of the data; pulled toward neutral from 72)
Long-term view     70 / 100  APPLY        Confidence Medium

✅ Favourable                                  ❌ Unfavourable
Financial health                                Offer structure
 • ROCE 24.5%                                    • 80% of the issue is OFS
   Profit earned for every 100 rupees the        OFS means existing owners sell their shares, so the money
   business uses. Higher means the money is      goes to them, not the company...
   being used well.
 …

🏁 Final verdict
APPLY: good to hold long term; listing gain not confirmed yet
```

*(Illustrative layout with made-up figures; not a recommendation on any real IPO.)*

## Quick start

Python 3.11+ is required (Streamlit 1.68 needs it).

**Windows (PowerShell):**

```powershell
git clone https://github.com/Karthik-227/ipo_scorer.git
cd ipo_scorer
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

**macOS / Linux:**

```bash
git clone https://github.com/Karthik-227/ipo_scorer.git
cd ipo_scorer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

Run the commands **inside the folder that contains `app.py`**. The virtual environment is optional; skip the `venv` and `Activate` lines to install globally.

Open <http://localhost:8501>, type a company name, and press **Analyse**. Full walkthrough, the meaning of each verdict,
what is automatic vs manual, and troubleshooting: **[docs/USAGE.md](docs/USAGE.md)**.

No API key is needed for any of the above. Set `ANTHROPIC_API_KEY` only if you want the chatbot or the AI document reader.

## Documentation

| Document | What's in it |
|---|---|
| [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | **A machine-learning learning guide to the whole project**: scoring, ridge regression, leakage, cross-validation, bootstrap, baselines, with worked examples and exercises |
| [docs/USAGE.md](docs/USAGE.md) | Install, run, how to read the result, My IPOs, troubleshooting |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Exact weights, thresholds, red-flag rules, confidence shrinkage, how verdicts are combined |
| [docs/BACKTEST.md](docs/BACKTEST.md) | CSV format, how the backtest avoids hindsight, how to read it, its limits |
| [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) | Every site the app reads, how often, what it never touches, what leaves your machine |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Module map, data flow, design rules |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) | Contributing, reporting problems, history |

## Honest status

What has been verified, and what hasn't (December 2026):

| | Status |
|---|---|
| Scoring, verdict logic, ledger maths, parsers, search | Unit-tested offline (the suite passes with the network blocked) |
| Chittorgarh issue/subscription/anchor parsing, Radar, name search | Checked against live pages (mainboard and SME), including the bugs this found |
| Offer-document rule reader | Built and tested on **one** real RHP. Other companies' layouts may not be recognised; those fields then stay blank rather than wrong |
| AI document reader and chatbot | Tested only with a scripted fake client. **Never run against the live API** |
| Backtest harness and % forecast | Unit-tested on synthetic data (including tests that the scorer and the forecast cannot see the answer). A run on 201 real IPOs (2024-2026) found the scorer only weakly related to listing gains (rank correlation +0.17, interval +0.02 to +0.30), while GMP (+0.83) and total subscription (+0.68) did far better. The GMP-anchored % forecast edges out raw GMP by a small, not-shown-reliable margin (held-out typical miss 7.6 vs 7.9 points) and lands within ±3 points about a quarter to a third of the time. Unverified GMP source; regimes differ; see [docs/BACKTEST.md](docs/BACKTEST.md). A ±3-point forecast is **not** promised |
| Predictive value of the verdicts | **Unproven.** Weights are judgement. Use *Backtest* and *Track record* to find out |
| CI workflow | Written but runs for the first time when pushed |

Other limits: it depends on Chittorgarh's page layout and an unofficial Yahoo endpoint (parsers fail soft); GMP is entered by
hand; Reddit and X are not read; generic thresholds ignore sector differences; subscription data is incomplete before the last
bidding day.

## Responsible use

The app reads public pages on demand from your own machine at low volume. The sites' terms apply to you, so check them before
using it heavily or redistributing anything, and do not republish scraped data. Details and what the app deliberately does *not*
do are in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md). Your saved IPOs and ledger stay in the local `data/` folder, which is
git-ignored. If you share results publicly, remember that publishing buy/avoid calls can be treated as research recommendations
under SEBI rules.

## Built with AI assistance

This project was built with [Claude Code](https://claude.com/claude-code), an AI coding assistant, directed by the repository
owner, who set the goals and design choices (automate the judgement, show confidence, measure against GMP, keep it local,
mainboard-first). The code, tests and documents were AI-generated and then run, tested and corrected against live data. Read the
code and tests before relying on it, and treat the limits above as real.

## Project layout

```
app.py                 Streamlit UI
ipo/                   scoring, report, ledger, store, sources, search, radar, pipeline, rhp_rules, prospectus, ...
tests/                 offline test suite + small fixtures
docs/                  usage, methodology, data sources, architecture
data/                  your local data (git-ignored)
```

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # offline; no test touches the network
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE) © 2026 Karthik-227. Provided as is, without warranty.
