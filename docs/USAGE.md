# Using IPO Scorer

Step-by-step guide. Commands are shown for PowerShell (Windows); on macOS/Linux use the same commands in your terminal
(`python3` instead of `python` if needed).

---

## 1. Install and run

**Requirements:** Python 3.11 or newer (developed on 3.14) and an internet connection.

```powershell
git clone https://github.com/Karthik-227/ipo_scorer.git
cd ipo_scorer
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

Your browser opens at <http://localhost:8501>. Press `Ctrl+C` in the terminal to stop it.

If port 8501 is busy: `python -m streamlit run app.py --server.port 8502`.
If PowerShell refuses to activate the virtual environment ("running scripts is disabled"), run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Check the install (no network needed): `pip install -r requirements-dev.txt` then `python -m pytest -q`.

---

## 2. Analyse an IPO

There are three ways in. All end on the **⚡ Quick check** tab.

**A. Pick from the list (no typing).** Open **📡 IPO Radar**, choose **Mainboard** or **SME**, click a row, then press
**⚡ Analyse this IPO in Quick check**.

**B. Type a company name.** In Quick check, type `carlsberg` (or `Carlsberg India Ltd`) and press **🔎 Analyse**.
If the name could mean several IPOs (for example `tata`), you get a *"Did you mean…"* list: pick one and press
**⚡ Analyse selected IPO**. A slight misspelling is also confirmed with you before it runs.

**C. Paste a link.** A chittorgarh.com IPO link works directly. A **Groww** (or similar) link is never opened: the app only
reads the company name from the address and looks the IPO up on Chittorgarh.

The analysis takes about 25 seconds when the offer-document option is ticked (it downloads the RHP PDF from the IPO page).

### Reading the result, top to bottom
1. **Two score cards**: *Listing-day view* and *Long-term view*, each with a **Confidence** level (Low / Medium / High).
   Low confidence means the score rests on little data and has been pulled toward neutral.
2. **Factors**: ✅ Favourable and ❌ Unfavourable, grouped by topic, each with a one-sentence plain-words explanation.
   Untick *Explain each factor* for a shorter list. Red flags appear at the top of the Unfavourable list.
3. **🏁 Final verdict**: the call in plain words (below).

| Final verdict | Meaning |
|---|---|
| APPLY: for listing gains and for holding | Both the short-term and long-term picture look good |
| APPLY: for listing gains only | Good for a listing-day gain, not strong enough to plan on holding |
| APPLY: only as a long-term hold | Good business and price, but no strong listing pop expected |
| APPLY: good to hold long term; listing gain not confirmed yet | Long-term case is solid; the listing-day view rests on too little data (usually: subscription not in yet) |
| LEAN APPLY: provisional, wait for more data | Promising, but too little data to act on |
| SKIP: no clear edge | Neither horizon is clearly favourable |
| AVOID | The factors weigh against it, or a serious red flag was found |
| NOT ENOUGH DATA | Too little is known to say anything |

---

## 3. What is automatic, optional, and manual

**Automatic: just give the name or link**
- Issue details (price band, size, fresh issue vs offer for sale, promoter holding) and the financial ratios on the page
- Live subscription (QIB / NII / Retail) and anchor investors, once bidding opens
- The offer document (RHP/DRHP): ROCE, EBITDA margin, profit and revenue growth, and the listed-peer P/E are read from its tables
  by rule, with no API key needed
- Market mood (Nifty trend, India VIX), a news scan for governance problems, and "buzz" (broker reviews and headlines)

**Optional: add these if you have them (each one raises confidence)**
- Your view of the industry, moat and management (1 to 10 each)
- **GMP**, typed by hand as a % of the upper price band. It is **not** fetched automatically
- Posts or comments you want counted as buzz (Auto-fetch tab, "Market buzz"). Reddit and X are not read automatically

**Not automatic**
- GMP and other third-party app data; your personal judgement calls

---

## 4. Track what you actually did

### 💼 My IPOs: your personal ledger (mainboard only)
1. After a verdict you act on, press **📌 I applied to this IPO: record my decision** under it. This locks the scores as your
   decision snapshot and creates the entry, with the app's verdict, issue price, lot size and GMP filled in.
   (SME IPOs are refused: the ledger is for mainboard IPOs only.)
2. Everything in **💼 My IPOs** is **editable in the table**: double-click a cell, change it, press **💾 Save changes**.
   You can fix any value, rename an IPO, change what the app said (for IPOs you logged by hand), add a row with the **＋** row at the
   bottom, or delete rows (tick them and press Delete, then confirm). Mistakes (for example more shares allotted than you applied
   for) are flagged in plain words and nothing is saved until they are fixed.
3. After allotment and listing fill in **shares allotted** (0 if not allotted), **listing price**, optionally **shares sold** (blank = all
   of them; use it for a partial sale) and a different **sell price** (blank = the listing price), and **charges**.
   The **Quick actions** under the table do the common steps in one click: *Fill from Chittorgarh* (final issue price, lot size and, once
   listed, the NSE listing price, read from that IPO's public page), *Not allotted*, *All lots allotted*, *Sold at listing price*.
   **Add an IPO by name** looks the IPO up and creates the entry for you.
4. The tab shows **money blocked**, **listing gain %**, **net profit ₹**, **return on money used**, the allotment rate, and whether the
   app's call was right, with predicted-vs-actual and profit charts and a CSV download.

Definitions (all **before income tax**):
- listing gain % = (listing price ÷ issue price − 1) × 100
- net profit = shares sold × (sell price − issue price) − charges (sell price defaults to the listing price; shares sold defaults to all shares allotted; shares you still hold are not counted until sold)
- money blocked = lots applied × lot size × issue price
- the app's call is *right* when it was favourable (APPLY / LEAN APPLY) and the IPO gained, or not favourable and it did not
- **Predicted %** is *your* forecast, pre-filled from the GMP at the time. The app gives a verdict and score, not a percentage.

You can also add an entry by hand: type a name or link, press **Look up** to pre-fill price and lot size.

### 📈 Track record: does the scorer beat GMP?
- Press **🔒 Lock decision snapshot** (Scorecard tab) *before* listing, or use the "I applied" button, which does it for you.
- After listing, the result flows in from My IPOs, or record it in the Track record tab.
- Once you have enough closed IPOs, it compares the scorer's rank-correlation with listing gains against GMP's. Only locked
  snapshots count, so the model can't be fitted to hindsight. With fewer than 8 results everything is flagged as anecdotal.

Press **💾 Save** in the sidebar to keep an IPO's inputs. Everything is stored locally in the `data/` folder.

---

## 5. Optional: chatbot and AI document reading (needs an Anthropic API key)

Everything above works **without** a key. A key adds the **💬 Chat** tab and lets an AI fill extra fields from the offer
document (every value must carry a page and a quote that the app checks before applying it).

```powershell
$env:ANTHROPIC_API_KEY = "paste-your-key-here"     # macOS/Linux: export ANTHROPIC_API_KEY=...
python -m streamlit run app.py
```

Or paste it into the sidebar field *Anthropic API key*; it is kept for that browser session only. Never commit a key.
Set `IPO_SCORER_MODEL` to use a different model than the default.

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `python` / `pip` not recognised | Reinstall Python with "Add python.exe to PATH" ticked, then open a **new** terminal |
| "running scripts is disabled" | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Port already in use | `python -m streamlit run app.py --server.port 8502` |
| Radar is empty or errors | It needs internet. Press **🔄 Refresh now** |
| "No IPO found for …" | Try only the main name (fewer words), paste the chittorgarh.com link, or use the Radar tab |
| "Could not search Chittorgarh right now" | Check your connection, or paste the chittorgarh.com link directly |
| Analyse says no RHP/DRHP found | Some IPOs have no offer-document link yet; the score still works from the other data |
| Some fields stay blank | Normal. Missing data lowers confidence; it is never guessed |
| A number looks wrong | Open **What was fetched** and read the ⚠️ lines; compare with the offer document, then open an issue |

Optional: copy `data/marquee_extra.example.txt` to `data/marquee_extra.txt` to add extra institutions that should count as
"marquee" anchor investors.
