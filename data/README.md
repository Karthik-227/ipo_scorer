# data/

Local, per-user data lives here and is **ignored by git** (see `.gitignore`):

| File | What it is |
|---|---|
| `ipo_scorer.db` | SQLite: saved IPOs, locked decision snapshots, outcomes, your ledger (My IPOs), subscription history |
| `config.json` | Your edited weights and thresholds (created when you press "Save weights") |
| `ipo_index.json` | Cached list of Chittorgarh IPO pages for name search (refreshed daily) |
| `marquee_extra.txt` | Optional: extra anchor-investor names to count as "marquee" (copy `marquee_extra.example.txt`) |

Nothing here is needed to run the app; it is created on demand.
