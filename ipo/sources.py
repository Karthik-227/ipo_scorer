"""Public-data pullers: IPO issue page (Chittorgarh), subscription, anchor lists.

Everything here is user-initiated (you paste a URL or text) and tolerant: if a
table is missing or its layout changes, the field is simply not returned, and
`notes` explains what was not found. Nothing is ever guessed.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

UA = {"User-Agent": "Mozilla/5.0 (IPO-Scorer personal research tool)"}
TIMEOUT = 20
ALLOWED_HOSTS = ("www.chittorgarh.com", "chittorgarh.com")

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


# ----------------------------------------------------------------------------- utils


def num(s) -> float | None:
    """'₹3,672.80 Cr' -> 3672.8 ; '54%' -> 54 ; '—' -> None"""
    if s is None:
        return None
    m = re.search(r"-?\d[\d,]*\.?\d*|-?\.\d+", str(s).replace("₹", ""))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _rows(table) -> list[list[str]]:
    return [[c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])] for tr in table.find_all("tr")]


def _check_url(url: str) -> str:
    if not re.match(r"^https://(www\.)?chittorgarh\.com/", url.strip()):
        raise ValueError("Only chittorgarh.com IPO page URLs are supported for auto-fetch (paste data in other cases).")
    return url.strip()


def _get(url: str) -> str:
    r = requests.get(url, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    return r.text


# ----------------------------------------------------------------------------- issue page


def _parse_dates(text: str):
    t = text.replace("\xa0", " ")
    m = re.search(r"(\d{1,2})\s*([A-Za-z]{3})[a-z]*\s*to\s*(\d{1,2})\s*([A-Za-z]{3})[a-z]*,?\s*(\d{4})", t)
    if m:
        d1, m1, d2, m2, y = int(m.group(1)), MONTHS.get(m.group(2).lower()), int(m.group(3)), MONTHS.get(m.group(4).lower()), int(m.group(5))
        if m1 and m2:
            y1 = y - 1 if m1 > m2 else y
            return dt.date(y1, m1, d1), dt.date(y, m2, d2)
    m = re.search(r"(\d{1,2})\s*to\s*(\d{1,2})\s*([A-Za-z]{3})[a-z]*,?\s*(\d{4})", t)
    if m:
        mo = MONTHS.get(m.group(3).lower())
        if mo:
            y = int(m.group(4))
            return dt.date(y, mo, int(m.group(1))), dt.date(y, mo, int(m.group(2)))
    return None


def _bidding_state(open_d: dt.date, close_d: dt.date, today: dt.date):
    """-> (issue_day|None, subs_final, note)"""
    if today < open_d:
        return None, None, f"Issue opens {open_d:%d %b %Y}: subscription data is not available yet."
    if today > close_d:
        return 3, True, f"Issue closed on {close_d:%d %b %Y}."
    day = sum(1 for i in range((today - open_d).days + 1) if (open_d + dt.timedelta(days=i)).weekday() < 5)
    day = max(1, min(3, day))
    return day, False, f"Issue is open (bidding day {day})."


def _cagr(first, last, years):
    if first is None or last is None or first <= 0 or last <= 0 or years <= 0:
        return None
    return ((last / first) ** (1.0 / years) - 1.0) * 100.0


def parse_issue_page(html: str, today: dt.date | None = None) -> dict:
    """Parse a chittorgarh.com IPO page -> {'fields':{}, 'notes':[], 'extras':{}}."""
    today = today or dt.date.today()
    soup = BeautifulSoup(html, "html.parser")
    f: dict = {}
    notes: list[str] = []
    extras: dict = {}

    h1 = soup.find("h1")
    if h1:
        f["name"] = re.sub(r"\s+IPO.*$", "", h1.get_text(strip=True)).strip()

    kv: dict[str, str] = {}
    tables = soup.find_all("table")
    for t in tables:
        for r in _rows(t):
            if len(r) >= 2 and r[0]:
                kv.setdefault(r[0].strip().lower(), " ".join(r[1:]))

    # --- price band, dates, sale type
    if "price band" in kv:
        nums = re.findall(r"[\d,]+\.?\d*", kv["price band"].replace("₹", " "))
        vals = [float(n.replace(",", "")) for n in nums if n.strip(",")]
        if vals:
            f["price_band_high"] = max(vals)
    if "issue date" in kv:
        dates = _parse_dates(kv["issue date"])
        if dates:
            extras["open_date"], extras["close_date"] = dates[0].isoformat(), dates[1].isoformat()
            day, final, note = _bidding_state(dates[0], dates[1], today)
            notes.append(note)
            if day is not None:
                f["issue_day"], f["subs_final"] = day, final
    st = kv.get("sale type", "")
    # --- sizes
    def agg(key):
        v = kv.get(key)
        if not v:
            return None
        m = re.search(r"agg\.?\s*up\s*to\s*₹?\s*([\d,\.]+)\s*Cr", v)
        return float(m.group(1).replace(",", "")) if m else None

    size, ofs, fresh = agg("total issue size"), agg("offer for sale"), agg("fresh issue")
    if size is not None:
        f["issue_size_cr"] = size
    if ofs is not None:
        f["ofs_cr"] = ofs
    if fresh is not None:
        f["fresh_issue_cr"] = fresh
    if "ofs only" in st.lower() and fresh is None:
        f["fresh_issue_cr"] = 0.0
    if "fresh" in st.lower() and "only" in st.lower() and ofs is None:
        f["ofs_cr"] = 0.0
    if f.get("fresh_issue_cr") is None and size is not None and ofs is not None:
        f["fresh_issue_cr"] = max(0.0, round(size - ofs, 2))
    if f.get("ofs_cr") is None and size is not None and fresh is not None:
        f["ofs_cr"] = max(0.0, round(size - fresh, 2))

    lot = re.search(r"\d[\d,]*", kv.get("lot size", ""))
    if lot:
        extras["lot_size"] = int(lot.group(0).replace(",", ""))
    listing_at = kv.get("listing at", "").strip()
    if listing_at:  # 'BSE, NSE' = mainboard; 'BSE SME' / 'NSE SME' = SME platform
        extras["listing_at"], extras["board"] = listing_at, ("SME" if "sme" in listing_at.lower() else "Mainboard")

    ld = re.search(r"([A-Za-z]{3})[a-z]*\s+(\d{1,2}),\s*(\d{4})", kv.get("listing date", ""))
    if ld and MONTHS.get(ld.group(1).lower()):
        extras["listing_date"] = dt.date(int(ld.group(3)), MONTHS[ld.group(1).lower()], int(ld.group(2))).isoformat()

    pre_sh = num(kv.get("share holding pre issue"))

    # --- financial & KPI tables
    for t in tables:
        rows = _rows(t)
        if not rows or not rows[0]:
            continue
        head = rows[0][0].strip().lower()
        if head.startswith("period ended"):
            fy_cols = [i for i, c in enumerate(rows[0]) if re.search(r"\bmar\b", c, re.I)]
            data = {r[0].strip().lower(): r for r in rows[1:] if r}

            def series(label):
                r = data.get(label)
                if not r:
                    return None
                out = []
                for i in fy_cols:
                    out.append(num(r[i]) if i < len(r) else None)
                return out

            rev, pat, ebitda = series("total income"), series("profit after tax"), series("ebitda")
            if rev and len(rev) >= 2:
                c = _cagr(rev[-1], rev[0], len(rev) - 1)
                if c is not None:
                    f["rev_cagr_3y"] = round(c, 1)
                    notes.append(f"Revenue CAGR computed over {len(rev)-1} year(s) of full-year data (page shows {len(rev)} FYs).")
            if pat and len(pat) >= 2:
                c = _cagr(pat[-1], pat[0], len(pat) - 1)
                if c is not None:
                    f["pat_cagr_3y"] = round(c, 1)
            if pat and pat[0] is not None:
                f["latest_year_loss"] = pat[0] < 0
            if rev and ebitda and rev[0] and ebitda[0] is not None and "ebitda_margin" not in f:
                f["ebitda_margin"] = round(100.0 * ebitda[0] / rev[0], 1)
        elif head == "kpi":
            hdr = rows[0]
            col = next((i for i, c in enumerate(hdr) if re.search(r"\bmar\b", c, re.I)), None)
            if col is None:
                notes.append("KPI table has no March (full-year) column; KPIs skipped to avoid using a half-year ROCE.")
                continue
            for r in rows[1:]:
                if len(r) <= col:
                    continue
                lab = r[0].strip().lower()
                v = num(r[col])
                if v is None:
                    continue
                if lab == "roce":
                    f["roce"] = v
                elif lab in ("debt/equity", "debt / equity", "debt equity ratio"):
                    f["debt_equity"] = v
                elif lab == "ebitda margin":
                    f["ebitda_margin"] = v
        elif head.startswith("valuation metric"):
            for r in rows[1:]:
                if r and r[0].strip().lower().startswith("p/e") and len(r) >= 3:
                    post = num(r[2])
                    if post and post > 0:
                        f["ipo_pe"] = post
        elif head == "category" and len(rows) > 1 and any("promoter" in x[0].lower() for x in rows[1:] if x):
            for r in rows[1:]:
                if r and r[0].lower().startswith("promoter") and len(r) >= 3:
                    pre, post = num(r[1]), num(r[2])
                    if post is not None:
                        f["post_issue_promoter_holding"] = post
                    extras["promoter_pre_pct"] = pre
        elif head == "name" and len(rows[0]) >= 4 and "shares" in rows[0][2].lower():
            sellers = []
            for r in rows[1:]:
                if len(r) >= 4 and r[0].lower() != "total":
                    sellers.append({"name": r[0], "category": r[1], "shares": num(r[2]), "amount_cr": num(r[3])})
            if sellers:
                extras["selling_shareholders"] = sellers

    sellers = extras.get("selling_shareholders") or []
    if sellers:
        prom_shares = sum((s["shares"] or 0) for s in sellers if "promoter" in s["category"].lower())
        pre_pct = extras.get("promoter_pre_pct")
        if pre_sh and pre_pct and prom_shares:
            f["promoter_sell_pct"] = round(100.0 * prom_shares / (pre_sh * pre_pct / 100.0), 1)
        total_amt = sum((s["amount_cr"] or 0) for s in sellers)
        pevc = sum((s["amount_cr"] or 0) for s in sellers if re.search(r"investor|fund|capital|venture|pe\b|vc\b", s["category"], re.I) and "promoter" not in s["category"].lower())
        if total_amt:
            f["pevc_share_of_ofs"] = round(100.0 * pevc / total_amt, 1)

    wanted = ["issue_size_cr", "ofs_cr", "fresh_issue_cr", "price_band_high", "rev_cagr_3y", "pat_cagr_3y", "ebitda_margin",
              "roce", "debt_equity", "ipo_pe", "post_issue_promoter_holding", "promoter_sell_pct"]
    extras["not_found"] = [w for w in wanted if w not in f]
    extras["reviews"] = parse_review_table(html)
    extras["documents"] = find_document_links(html)
    notes.append("Not on this page, enter yourself or use the prospectus tab: peer P/E, use of proceeds, cash conversion, governance items, anchors, subscription, GMP.")
    return {"fields": f, "notes": notes, "extras": extras}


def fetch_issue_page(url: str) -> dict:
    return parse_issue_page(_get(_check_url(url)))


# ----------------------------------------------------------------------------- subscription

_SUB_PATTERNS = [
    ("qib_x", re.compile(r"^(qualified institution|qib)", re.I)),
    ("retail_x", re.compile(r"^(retail|rii|individual investor)", re.I)),
    ("nii_x", re.compile(r"^(non[- ]?institutional|nii\b|hni\b)", re.I)),
]
_PLAIN_NUM = re.compile(r"^\s*\d[\d,]*\.?\d*\s*x?\s*$", re.I)


def _sub_from_label_values(pairs) -> dict:
    out: dict = {}
    for label, nums_ in pairs:
        lab = label.strip().lower()
        if lab.startswith(("bnii", "snii", "b-nii", "s-nii", "anchor", "employee", "market maker")):
            continue
        for key, pat in _SUB_PATTERNS:
            if pat.search(lab) and key not in out and nums_:
                out[key] = nums_[0]
        if lab.startswith("total") and nums_ and "total_x" not in out:
            out["total_x"] = nums_[0]
    return out


def parse_subscription_html(html: str) -> dict:
    """Read ONLY the 'Subscription (times)' summary table. Other tables on the page hold share counts and
    allocation percentages, which must never be mistaken for subscription multiples."""
    soup = BeautifulSoup(html, "html.parser")
    for t in soup.find_all("table"):
        rows = _rows(t)
        if not rows or "subscription" not in " ".join(rows[0]).lower():
            continue
        col = next((i for i, c in enumerate(rows[0]) if "subscription" in c.lower() or "times" in c.lower()), 1)
        pairs = []
        for r in rows[1:]:
            if len(r) > col and r[0] and _PLAIN_NUM.match(r[col]):
                pairs.append((r[0], [num(r[col])]))
        out = _sub_from_label_values(pairs)
        if out:
            return out
    return {}


def parse_daywise_html(html: str) -> list[dict]:
    """Day-by-day subscription table: [{'label': 'Dec 15 (Day 1)', 'qib_x':..., 'nii_x':..., 'retail_x':..., 'total_x':...}]"""
    soup = BeautifulSoup(html, "html.parser")
    for t in soup.find_all("table"):
        rows = _rows(t)
        if len(rows) < 2 or not rows[0] or rows[0][0].strip().lower() != "date":
            continue
        hdr = [c.lower() for c in rows[0]]
        cols = {}
        for i, h in enumerate(hdr):
            if "qib" in h:
                cols["qib_x"] = i
            elif h.startswith("nii") and "<" not in h and ">" not in h:
                cols["nii_x"] = i
            elif "individual" in h or "retail" in h:
                cols["retail_x"] = i
            elif h.startswith("total"):
                cols["total_x"] = i
        if not cols:
            continue
        out = []
        for r in rows[1:]:
            if r and len(r) == len(hdr):
                out.append({"label": r[0], **{k: num(r[i]) for k, i in cols.items()}})
        if out:
            return out
    return []


def parse_anchor_table_html(html: str) -> list[dict]:
    """The anchor allocation table: [{'name', 'group', 'amount' (₹ cr)}]. Empty if the page has none."""
    soup = BeautifulSoup(html, "html.parser")
    for t in soup.find_all("table"):
        rows = _rows(t)
        if len(rows) < 2:
            continue
        hdr = [c.lower() for c in rows[0]]
        if "anchor" not in hdr:
            continue
        i_name = hdr.index("anchor")
        i_grp = next((i for i, h in enumerate(hdr) if "group" in h), None)
        i_amt = next((i for i, h in enumerate(hdr) if h.startswith("amt")), None)
        if i_amt is None:
            continue
        out = []
        for r in rows[1:]:
            if (len(r) > max(i_name, i_amt) and re.search(r"[A-Za-z]{3}", r[i_name]) and not r[i_name].lower().startswith("total")
                    and num(r[i_amt]) is not None):
                out.append({"name": r[i_name], "group": r[i_grp] if i_grp is not None and len(r) > i_grp else "", "amount": num(r[i_amt])})
        if out:
            return out
    return []


def parse_subscription_text(text: str) -> dict:
    """Paste rows like 'QIB 45.2x', 'Retail 12.3' or a copied table (first number after the label = times subscribed)."""
    pairs = []
    for line in text.splitlines():
        m = re.match(r"\s*([A-Za-z][A-Za-z \-\(\)\.&/]*?)\s*[:\t|,-]?\s*(-?\d[\d,]*\.?\d*)", line)
        if m:
            v = num(m.group(2))
            if v is not None:
                pairs.append((m.group(1), [v]))
    return _sub_from_label_values(pairs)


def parse_subscription_page(html: str, extra_marquee: list[str] | None = None) -> dict:
    subs = parse_subscription_html(html)
    anchors = parse_anchor_table_html(html)
    anc = analyze_anchor_rows(anchors, extra_marquee) if anchors else None
    fields = {k: v for k, v in subs.items() if k != "total_x"}
    if anc and anc.get("marquee_share") is not None:
        fields["anchor_marquee_share"] = anc["marquee_share"]
        if anc.get("anchor_cr"):
            fields["anchor_cr"] = round(anc["anchor_cr"], 2)
    return {"fields": fields, "total_x": subs.get("total_x"), "daywise": parse_daywise_html(html), "anchors": anc}


def sub_url_from_issue_url(issue_url: str) -> str:
    m = re.search(r"/ipo/([^/]+)/(\d+)/?", _check_url(issue_url))
    if not m:
        raise ValueError("Could not find the IPO slug/id in the URL.")
    return f"https://www.chittorgarh.com/ipo_subscription/{m.group(1)}/{m.group(2)}/"


def fetch_subscription(issue_url: str) -> dict:
    """Derive the subscription page from the issue page URL; returns subscription, day-wise history and anchors."""
    sub_url = sub_url_from_issue_url(issue_url)
    res = parse_subscription_page(_get(sub_url), load_extra_marquee(Path(__file__).resolve().parent.parent / "data" / "marquee_extra.txt"))
    res["url"] = sub_url
    res["notes"] = [] if (res["fields"] or res["daywise"]) else ["No subscription figures on the page yet (bidding may not have started)."]
    return res


# ----------------------------------------------------------------------------- anchors

MARQUEE = [
    # global sovereign / long-only / banks
    "government of singapore", "gic", "abu dhabi investment authority", "adia", "norges bank", "kuwait investment authority",
    "monetary authority of singapore", "fidelity", "blackrock", "vanguard", "capital group", "t rowe price", "wellington",
    "invesco", "franklin templeton", "amundi", "nomura", "goldman sachs", "morgan stanley", "jp morgan", "citigroup",
    "societe generale", "bnp paribas", "ubs", "abrdn", "aberdeen", "baillie gifford", "schroder", "jupiter", "eastspring",
    "allianz", "axa", "hsbc", "ontario teachers", "cppib", "canada pension", "temasek", "pictet", "state street", "mackenzie",
    "nikko", "sumitomo", "mitsubishi ufj", "mizuho", "ashmore", "t. rowe",
    # indian institutions
    "sbi mutual", "sbi funds", "sbi life", "sbi general", "hdfc mutual", "hdfc asset", "hdfc life", "icici prudential",
    "icici lombard", "nippon india", "kotak mahindra", "kotak mutual", "aditya birla sun life", "axis mutual", "axis asset",
    "uti", "dsp", "mirae", "tata mutual", "tata asset", "tata aia", "bandhan", "canara robeco", "baroda bnp", "motilal oswal",
    "pgim india", "edelweiss mutual", "lic", "life insurance corporation", "new india assurance", "max life", "bajaj allianz",
    "360 one", "international finance corp", "sundaram mutual", "hsbc mutual", "invesco india", "franklin india", "whiteoak", "ppfas", "parag parikh",
]


def _norm(s: str) -> str:
    s = s.lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9 ]+", " ", s)


_MARQUEE_RE = [(m, re.compile(r"\b" + re.escape(_norm(m).strip()).replace(r"\ ", r"\s+") + r"\b")) for m in MARQUEE]


def load_extra_marquee(path: Path) -> list[str]:
    if path.exists():
        return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    return []


def _compile_marquee(extra_marquee):
    regs = list(_MARQUEE_RE)
    for m in extra_marquee or []:
        regs.append((m, re.compile(r"\b" + re.escape(_norm(m).strip()).replace(r"\ ", r"\s+") + r"\b")))
    return regs


def _summarise_anchor(rows: list[dict]) -> dict:
    if not rows:
        return {"n_investors": 0, "marquee_share": None, "anchor_cr": None, "weighted_by": None, "rows": []}
    with_amt = [r for r in rows if r["amount"] is not None]
    by_money = len(with_amt) >= 0.6 * len(rows)
    if by_money:
        tot = sum(r["amount"] for r in with_amt)
        share = 100.0 * sum(r["amount"] for r in with_amt if r["marquee"]) / tot if tot else None
        anchor_cr = tot
    else:
        share = 100.0 * sum(1 for r in rows if r["marquee"]) / len(rows)
        anchor_cr = None
    return {"n_investors": len(rows), "n_marquee": sum(r["marquee"] for r in rows), "marquee_share": None if share is None else round(share, 1),
            "anchor_cr": anchor_cr, "weighted_by": "amount" if by_money else "count", "rows": rows}


def analyze_anchor_rows(anchors: list[dict], extra_marquee: list[str] | None = None) -> dict:
    """Structured anchor rows ({'name','group','amount'}). Matches on name + group entity (e.g. the mutual-fund house)."""
    regs = _compile_marquee(extra_marquee)
    rows = []
    for a in anchors:
        key = _norm(f"{a['name']} {a.get('group', '')}")
        hit = next((m for m, rx in regs if rx.search(key)), None)
        rows.append({"name": a["name"], "group": a.get("group", ""), "amount": a.get("amount"), "marquee": bool(hit), "match": hit})
    return _summarise_anchor(rows)


def analyze_anchor_list(text: str, extra_marquee: list[str] | None = None) -> dict:
    """Paste the anchor table. If lines end with an amount (₹ cr) money-weights the share; otherwise counts names."""
    regs = _compile_marquee(extra_marquee)
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or re.match(r"^(name|investor|sr|s\.?no|total)\b", line, re.I):
            continue
        amt_m = re.search(r"(-?\d[\d,]*\.?\d*)\s*(?:cr\.?|crore)?\s*$", line, re.I)
        amount = float(amt_m.group(1).replace(",", "")) if amt_m else None
        name_part = line[: amt_m.start()] if amt_m else line
        name_part = re.sub(r"[\d,\.%]+\s*$", "", name_part).strip(" \t|-,")
        # strip trailing numeric cells that sit before the amount (shares, %)
        name_part = re.split(r"\t|\s{3,}|\|", name_part)[0].strip()
        if len(name_part) < 3:
            continue
        key = _norm(name_part)
        hit = next((m for m, rx in regs if rx.search(key)), None)
        rows.append({"name": name_part, "amount": amount, "marquee": bool(hit), "match": hit})
    # de-duplicate identical pasted lines (same fund listed twice)
    seen, uniq = set(), []
    for r in rows:
        k = (r["name"].lower(), r["amount"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return _summarise_anchor(uniq)



# ----------------------------------------------------------------------------- reviews & documents


def parse_review_table(html: str) -> dict:
    """Chittorgarh 'Review By' table -> {'brokers': {...}, 'members': {...}} with Subscribe / May Apply / Neutral / Avoid counts."""
    soup = BeautifulSoup(html, "html.parser")
    out: dict = {}
    for t in soup.find_all("table"):
        rows = _rows(t)
        if not rows or not rows[0] or rows[0][0].strip().lower() != "review by":
            continue
        hdr = [h.strip().lower().replace(" ", "_") for h in rows[0]]
        for r in rows[1:]:
            if len(r) == len(hdr) and r[0].strip().lower() in ("brokers", "members"):
                out[r[0].strip().lower()] = {hdr[i]: int(num(r[i]) or 0) for i in range(1, len(hdr))}
        break
    return out


def find_document_links(html: str, base: str = "https://www.chittorgarh.com") -> list[dict]:
    """Links to the offer document (RHP / DRHP / prospectus PDF) on an issue page."""
    soup = BeautifulSoup(html, "html.parser")
    out, seen = [], set()
    for a in soup.find_all("a", href=True):
        txt = a.get_text(" ", strip=True)
        href = a["href"]
        if not href.lower().split("?")[0].endswith(".pdf"):
            continue
        if not re.search(r"\b(d?rhp|prospectus|red herring)\b", txt + " " + href, re.I):
            continue
        url = requests.compat.urljoin(base, href)
        if url not in seen:
            seen.add(url)
            out.append({"label": txt or "document", "url": url, "host": requests.compat.urlparse(url).hostname})
    out.sort(key=lambda d: (0 if re.search(r"\brhp\b", d["label"], re.I) else 1))
    return out


def _is_public_host(host: str) -> bool:
    import ipaddress
    import socket

    try:
        infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except OSError:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    return True


def download_pdf(url: str, max_mb: int = 80) -> bytes:
    """Download an offer document. https only, public hosts only, must really be a PDF, size-capped."""
    u = requests.compat.urlparse(url)
    if u.scheme != "https" or not u.hostname:
        raise ValueError("Only https document links are allowed.")
    if not _is_public_host(u.hostname):
        raise ValueError("Refusing to fetch from a non-public address.")
    with requests.get(url, headers=UA, timeout=60, stream=True, allow_redirects=False) as r:
        if r.is_redirect:
            raise ValueError("The document link redirects elsewhere; open it manually and upload the PDF instead.")
        r.raise_for_status()
        buf, limit = bytearray(), max_mb * 1024 * 1024
        for chunk in r.iter_content(1 << 16):
            buf.extend(chunk)
            if len(buf) > limit:
                raise ValueError(f"Document is larger than {max_mb} MB; upload it manually.")
    if not buf.startswith(b"%PDF"):
        raise ValueError("That link did not return a PDF.")
    return bytes(buf)
