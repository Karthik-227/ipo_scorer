# Architecture

A single Streamlit app (`app.py`) on top of a small, mostly pure Python package (`ipo/`). The scoring, reporting and ledger
code has no UI and no network access, so it is fully unit-tested offline.

```mermaid
flowchart LR
    U([You: name, link or Radar row]) --> S[search.py<br/>name → Chittorgarh page]
    S --> P[pipeline.py<br/>one-click analysis]
    P --> SRC[sources.py<br/>issue + subscription + anchors]
    P --> MK[market.py<br/>Nifty, VIX]
    P --> NW[news.py + buzz.py<br/>governance news, buzz]
    P --> DOC[rhp_rules.py → prospectus.py<br/>offer document]
    SRC & MK & NW & DOC --> F[(fields: schema.py)]
    YOU([Your inputs: industry, moat,<br/>management, peer P/E, GMP]) --> F
    F --> SC[scoring.py<br/>categories, flags, confidence]
    SC --> RP[report.py + glossary.py<br/>favourable / unfavourable,<br/>final verdict]
    RP --> UI[app.py: Quick check]
    UI -->|I applied| ST[(store.py: SQLite in data/)]
    ST --> LG[ledger.py<br/>profit, hit rate]
    ST --> TR[Track record:<br/>score vs GMP]
    RD[radar.py<br/>open / upcoming IPOs] --> UI
```

## Modules

| Module | Responsibility | Network? |
|---|---|---|
| `app.py` | Streamlit UI: Quick check, IPO Radar, Scorecard, Inputs, Chat, Auto-fetch, My IPOs, Track record | via the modules below |
| `ipo/schema.py` | Single source of truth for every input field: label, type, valid range, source, help text | no |
| `ipo/config.py` | Default weights and thresholds; load/save of your edited copy | no |
| `ipo/scoring.py` | 0–100 factor scores, category roll-up, red flags and caps, coverage, confidence shrinkage, per-horizon verdicts | no |
| `ipo/report.py` | Favourable/unfavourable lists and the plain-words final verdict | no |
| `ipo/glossary.py` | One plain sentence per factor | no |
| `ipo/ledger.py` | Profit, listing gain, hit-rate maths for *My IPOs* (`lookup()` is its one network helper) | only `lookup()` |
| `ipo/store.py` | SQLite persistence: saved IPOs, decision snapshots, outcomes, ledger, subscription history; calibration | no |
| `ipo/sources.py` | Chittorgarh issue / subscription / anchor parsers; safe PDF download | yes |
| `ipo/search.py` | Name search over Chittorgarh's sitemap index; Groww-style link → name | yes |
| `ipo/radar.py` | Open / upcoming / awaiting-listing IPOs, split Mainboard vs SME, with live subscription | yes |
| `ipo/pipeline.py` | Runs every fetcher concurrently, fails soft, returns fields plus a log | yes |
| `ipo/market.py`, `news.py`, `buzz.py` | Nifty/VIX, governance-news scan, headline and review "buzz" | yes |
| `ipo/rhp_rules.py` | Self-checking, rule-based reader for the RHP's KPI and peer tables (no key needed) | no |
| `ipo/prospectus.py` | PDF text extraction, page selection, AI extraction, and the verification layer for AI values | AI only |
| `ipo/llm.py`, `ipo/chat.py` | Optional Anthropic client and the tool-using chat agent (tools can set validated fields; they never compute scores) | AI only |

## Design rules

1. **Never guess.** A missing input lowers *coverage* and *confidence*; it is not filled with a default.
2. **Nothing the model says is trusted until the document backs it up.** AI output must cite a page and quote, which are checked
   against the PDF text; rule-based reads cross-check themselves.
3. **Fail soft.** Every fetcher returns a result plus a note; one failing source never blocks the rest.
4. **Scoring stays deterministic and offline.** The chat agent can set fields but cannot compute or alter scores.
5. **Decisions are frozen before outcomes exist.** Outcomes join only to locked snapshots, so the model can't be fitted to hindsight.
6. **Local first.** All user data lives in `data/` (ignored by git); the app has no server component.

## Tests

`tests/` runs offline (CI also runs it on Windows and Linux). Parsers are tested against small fixtures in `tests/fixtures`
(factual tables from real Chittorgarh pages and a short excerpt of a real RHP); LLM paths are tested with a scripted fake client,
so **no test calls the live Anthropic API**.
