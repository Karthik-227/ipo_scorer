# Security

## Reporting a problem

Please use **GitHub's private vulnerability reporting** (Security tab → "Report a vulnerability") for anything that could expose
a user's data or let a malicious page or document do harm. For ordinary bugs, open a normal issue. **Never paste an API key into
an issue.**

## What the app protects against by design

- **API keys** are read from the `ANTHROPIC_API_KEY` environment variable or typed into the sidebar (kept for that browser session
  only). They are never written to disk or logged by the app. Keep them out of the repo (`.env` and `.streamlit/secrets.toml` are git-ignored).
- **Untrusted web pages and documents are data, not instructions.** Fetched text and offer-document text are never executed;
  the chatbot's system prompt treats tool results as untrusted, and the chat tools can only set *validated* fields.
- **Network safety on the one download** (offer-document PDF): https only, public hosts only (no localhost / private networks),
  no redirects, 80 MB cap, `%PDF` magic-number check, held in memory.
- **URL allow-list**: automatic fetching of IPO pages is limited to chittorgarh.com. Links from other sites are parsed as text only.
- **No telemetry**, no server component, no accounts.

## Known limits

- The app runs a local web server (Streamlit) on your machine; it is intended for `localhost`, not for exposing to the internet.
  It has no authentication.
- Local data (`data/`) is stored unencrypted.
