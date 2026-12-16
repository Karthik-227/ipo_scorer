# Contributing

Thanks for looking. This is a small personal project, so keep changes focused.

## Setup

```bash
git clone https://github.com/Karthik-227/ipo_scorer.git
cd ipo_scorer
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pytest -q
python -m streamlit run app.py
```

## Ground rules

1. **Tests must be offline.** No test may call a real website or the Anthropic API. Use the small fixtures in `tests/fixtures`
   and monkeypatching. (Run the suite with the network blocked to be sure.)
2. **Never guess a value.** If a parser can't read something with confidence, return nothing. A blank is better than a wrong number.
   Every fetcher fails soft and reports why in its log.
3. **Anything an AI produced must be verified against the source text** before it can reach the score (see `ipo/prospectus.py`).
4. **Keep scoring deterministic and offline** (`ipo/scoring.py`, `ipo/report.py`, `ipo/ledger.py` import no network code).
5. **No personal data in the repo**: no API keys, saved databases (`data/`), downloaded PDFs, or full copies of third-party pages.
   Fixtures should contain only the small factual tables a test needs.
6. **Document changes to scoring.** If you change a weight, threshold, flag or verdict wording, update `docs/METHODOLOGY.md`.
   Say *why*, and whether you have evidence, since the current weights are judgement.

## Updating a parser fixture

When Chittorgarh changes its layout, save the new page, keep only the `<h1>` and the `<table>` elements the parser reads (strip
scripts, styles, navigation and ads), replace the matching file in `tests/fixtures`, and fix the parser until the tests pass.

## Pull requests

Describe what changed and why, and tick the checklist in the PR template. Be kind to the data sources: don't add features that
increase the request volume without caching.
