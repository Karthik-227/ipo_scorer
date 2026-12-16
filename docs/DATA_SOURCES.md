# Data sources, and what the app does on the network

IPO Scorer is a **local, personal-use** tool. It reads public web pages **on demand, from your own machine**, with a descriptive
User-Agent (`Mozilla/5.0 (IPO-Scorer personal research tool)`). It runs no server of its own, collects no telemetry
(`.streamlit/config.toml` turns Streamlit's usage statistics off) and ships no scraped data in the repository.

## What it reads

| Source | What for | When | How much |
|---|---|---|---|
| **chittorgarh.com** IPO page (`/ipo/<name>/<id>/`) | price band, issue size, dates, lot size, listing venue (mainboard vs SME), financial ratios, broker/member reviews, offer-document link | each analysis | 1 page |
| chittorgarh.com subscription page (`/ipo_subscription/…`) | QIB / NII / Retail / total subscription, day-wise table, anchor investors | each analysis of an open or closed IPO | 1 page |
| chittorgarh.com list pages | the **IPO Radar** (open, upcoming, awaiting-listing IPOs) | when you open the Radar; cached 3 minutes in the app | 2 list pages + about 1–2 pages per listed IPO, 8 at a time |
| chittorgarh.com sitemap files (2) | the index (~3,400 IPO pages) behind **name search** | at most once a day (cached in `data/`) | 2 files, about 1 MB in total |
| chittorgarh.com `/ipo/<guessed-name>/` | resolves a very new IPO missing from the index, by following the site's own redirect (nothing is fetched from the target) | only if the index has no strong match | at most 2 requests |
| **Yahoo Finance** chart API (`^NSEI`, `^INDIAVIX`, last 3 months) | Nifty 30-day trend and India VIX | each analysis | 2 requests |
| **Google News** RSS search | governance news scan and headline "buzz" | each analysis | 4 requests (2 for governance news, 2 for buzz) |
| **Offer document (RHP/DRHP)** PDF on the merchant banker's website | ROCE, margins, growth, peer P/E (rule-based); more fields with an API key | only if the option is ticked / the button is pressed | 1 PDF (the Carlsberg RHP was 8 MB) |
| **Anthropic API** (optional) | chat, and AI reading of selected offer-document pages | only with your API key, and only when you use those features | selected pages / your messages |

All requests have timeouts, and failures are soft: a source that fails leaves its fields blank and says so in *What was fetched*.

## What it deliberately does **not** do

- **It never fetches Groww, Zerodha, NSE, Reddit, X/Twitter or any other site.** A Groww link is only read as text to extract the
  company name; the page is not opened.
- **Reddit and X are not scraped.** Reddit's keyless search is blocked (HTTP 403) and the app does not try to get around that; X has
  no free access. You can paste posts yourself and they are scored.
- **GMP is not fetched.** There is no reliable, permitted automatic source, so you type it in.
- It does not log in to anything, bypass paywalls or CAPTCHAs, or store credentials.

## Safety limits on the one download

The offer-document download (`ipo/sources.py: download_pdf`) is triggered only by you, and refuses anything that is not
`https`, does not resolve to a **public** address (no localhost or private networks), redirects anywhere, is larger than 80 MB,
or does not start with `%PDF`. The PDF is held in memory and never written to disk by the app. Text inside a document is treated
as data, never as instructions.

## What leaves your machine

- Requests to the sites above carry the company name or page address you asked about, nothing else about you.
- With an API key, the **selected offer-document pages** (not the whole PDF) or your **chat messages** go to Anthropic.
  Without a key nothing is sent to Anthropic.
- Your saved IPOs, decisions and ledger stay in `data/` on your computer and are ignored by git.

## Please be a good citizen if you fork this

- These sites' terms of use apply to you. The author has not reviewed them on your behalf; check them before using or
  redistributing anything, and do not republish scraped data.
- `robots.txt` on chittorgarh.com, when this was written (December 2026), allowed ordinary crawling except a discussion page and
  names a set of specific crawlers it disallows. This app is a user-driven client, not one of those crawlers, but that file can change.
- Keep the request volume low. The Radar is cached for 3 minutes for a reason; do not loop it.
- The Yahoo chart endpoint is unofficial and may change or disappear. If it does, the market-mood fields stay blank.
- Chittorgarh's page layout is not a stable API. Parsers fail soft, and tests use small fixtures in `tests/fixtures` to catch
  layout drift when you update them from a fresh page.
