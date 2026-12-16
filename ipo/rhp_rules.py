"""Deterministic readers for the fixed tables in an Indian RHP/DRHP. No LLM, no API key.

Each reader returns only what it can CROSS-CHECK against the document itself:
  * KPI table: EBITDA / Net Revenue must reproduce the stated EBITDA margin.
  * Peer table: the peers' P/Es must reproduce the document's own Highest / Lowest / Average.
If a check fails, the reader returns nothing for that item (the LLM path / the user decides instead).

Result shape (same as the LLM path): {"fields": {...}, "evidence": {key: {page, quote, note}}, "notes": [...]}
"""
from __future__ import annotations

import re
import statistics

_FOOTNOTE = re.compile(r"\(\d{1,2}\)")
_TOKEN = re.compile(r"\(?-?[\d,]*\d(?:\.\d+)?\)?\*?|NA\*?|[A-Za-z%₹]+")


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _num(tok: str):
    t = tok.strip().rstrip("*")
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()").replace(",", "")
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def row_numbers(flat: str, label_pat: str, max_skip: int = 7):
    """Numbers following a row label, e.g. 'EBITDA Margin (6) % 18.15 22.11 20.90 19.85 16.94' -> [18.15, ...].
    Returns (numbers, None) or (None, None); the quote is built separately by _quote_of."""
    m = re.search(label_pat, flat, re.I)
    if not m:
        return None, None
    seg = _FOOTNOTE.sub(" ", flat[m.end(): m.end() + 220])
    nums, skipped, started = [], 0, False
    for tok in _TOKEN.findall(seg):
        if re.fullmatch(r"NA\*?", tok):
            if not started:
                break
            nums.append(None)
            continue
        v = _num(tok) if re.search(r"\d", tok) else None
        if v is not None:
            started = True
            nums.append(v)
        elif started:
            break
        else:
            skipped += 1
            if skipped > max_skip:
                return None, None
    if len(nums) < 3 or any(n is None for n in nums):
        return None, None
    return nums, None


def _quote_of(flat: str, label_pat: str, n_numbers: int) -> str:
    m = re.search(label_pat, flat, re.I)
    seg = flat[m.start(): m.end() + 190]
    # cut after the n-th number following the label
    cnt, end = 0, 0
    for mm in re.finditer(r"\d[\d,]*\.?\d*\*?", seg[m.end() - m.start():]):
        cnt += 1
        end = mm.end()
        if cnt >= n_numbers + 1:  # +1: footnote digit after the label is counted too
            break
    return seg[: (m.end() - m.start()) + end].strip()


def parse_kpi_table(pages: list[str]) -> dict:
    out = {"fields": {}, "evidence": {}, "notes": [], "selfchecked": set()}
    for pi, raw in enumerate(pages):
        flat = _flat(raw)
        if not re.search(r"EBITDA Margin", flat, re.I) or not re.search(r"Return on Capital Employed", flat, re.I):
            continue
        rows = {}
        for key, pat in (("pat", r"Restated profit for the (?:period|year)(?:/(?:year|period))?"), ("netrev", r"Net Revenue (?=\(\d)"),
                         ("ebitda", r"EBITDA (?=\(\d)"), ("margin", r"EBITDA Margin"), ("roce", r"Return on Capital Employed")):
            nums, _ = row_numbers(flat, pat)
            if nums:
                rows[key] = (nums, _quote_of(flat, pat, len(nums)))
        if "margin" not in rows or "roce" not in rows:
            continue
        # the last three numbers are the three full fiscal years, latest first (any leading numbers are half-year columns)
        margin, margin_q = rows["margin"][0][-3], rows["margin"][1]
        if "ebitda" in rows and "netrev" in rows:
            calc = 100 * rows["ebitda"][0][-3] / rows["netrev"][0][-3]
            if abs(calc - margin) > 0.15:
                out["notes"].append(f"p.{pi + 1}: KPI table rejected: EBITDA / Net Revenue = {calc:.2f}% but stated margin is {margin}%")
                continue
            checked = " (cross-checked: EBITDA / Net Revenue reproduces it)"
            layout_ok = True
        else:
            checked, layout_ok = "", False
        out["fields"]["ebitda_margin"] = margin
        out["evidence"]["ebitda_margin"] = {"page": pi + 1, "quote": margin_q, "note": "latest full fiscal year column" + checked}
        roce_nums, roce_q = rows["roce"]
        out["fields"]["roce"] = roce_nums[-3]
        out["evidence"]["roce"] = {"page": pi + 1, "quote": roce_q, "note": "latest full fiscal year column (the document's own ROCE definition, which can differ from other sources)"}
        for key, field, label in (("pat", "pat_cagr_3y", "restated profit"), ("netrev", "rev_cagr_3y", "net revenue (excl. excise)")):
            if key in rows:
                nums = rows[key][0]
                new, old = nums[-3], nums[-1]
                if new > 0 and old > 0:
                    out["fields"][field] = round(((new / old) ** 0.5 - 1) * 100, 1)
                    out["evidence"][field] = {"page": pi + 1, "quote": rows[key][1], "note": f"2-year CAGR of {label}: ({new:g} / {old:g})^(1/2) - 1"}
        if layout_ok:  # the margin cross-check proves the column layout, so the other rows read from the same table are trustworthy
            out["selfchecked"] |= set(out["fields"])
        return out
    out["notes"].append("KPI table not found")
    return out


def _peer_rows(flat: str):
    a = re.search(r"Peer Group\W*", flat)
    if not a:
        return []
    block = flat[a.end():]
    b = re.search(r"\* To be included|Notes?:", block)
    block = block[: b.start()] if b else block[:1500]
    parts = re.split(r"([A-Z][A-Za-z&.'\- ]*?\b(?:Limited|Ltd\.?)\b)", block)
    pes = []
    for i in range(1, len(parts) - 1, 2):
        toks = [t for t in _TOKEN.findall(_FOOTNOTE.sub(" ", parts[i + 1])) if re.search(r"\d", t) or t.startswith("NA")]
        if toks and not toks[-1].startswith("NA"):
            v = _num(toks[-1])
            if v is not None and v > 0:
                pes.append((parts[i].strip(), v))
    return pes


def parse_peer_pe(pages: list[str]) -> dict:
    """Peer P/Es from the 'Comparison with listed industry peers' table. The document states Highest / Lowest / Average
    (often several pages earlier) but not the median, so the median is computed, and only if the parsed rows reproduce
    those three stated figures."""
    out = {"fields": {}, "evidence": {}, "notes": [], "selfchecked": set()}
    summaries = []
    for pi, raw in enumerate(pages):
        m = re.search(r"Highest\s+(\d[\d.]*)\s+Lowest\s+(\d[\d.]*)\s+Average\s+(\d[\d.]*)", _flat(raw))
        if m:
            summaries.append((pi, tuple(float(x) for x in m.groups()), f"Highest {m.group(1)} Lowest {m.group(2)} Average {m.group(3)}"))
    tables = [(pi, _peer_rows(_flat(raw))) for pi, raw in enumerate(pages) if "Peer Group" in raw and "P/E" in raw]
    tables = [(pi, rows) for pi, rows in tables if len(rows) >= 3]
    if not summaries or not tables:
        out["notes"].append("Peer P/E table or its highest/lowest/average summary not found")
        return out
    for tpi, rows in tables:
        vals = [v for _, v in rows]
        for spi, (hi, lo, avg), quote in sorted(summaries, key=lambda x: abs(x[0] - tpi)):
            if abs(max(vals) - hi) < 0.02 and abs(min(vals) - lo) < 0.02 and abs(statistics.mean(vals) - avg) < 0.05:
                out["fields"]["peer_median_pe"] = round(statistics.median(vals) + 1e-9, 2)
                listed = ", ".join(f"{' '.join(n.split()[:2])} {v:g}" for n, v in rows)  # built first: no quote reuse inside an f-string (needs 3.12+)
                out["evidence"]["peer_median_pe"] = {
                    "page": spi + 1, "quote": quote,
                    "note": f"median of {len(vals)} peers on p.{tpi + 1} ({listed}); the document states no median. "
                            f"Cross-checked: these peers reproduce its stated highest, lowest and average."}
                out["selfchecked"].add("peer_median_pe")
                out["peers"] = rows
                return out
    out["notes"].append(f"Peer P/Es parsed from the table {[v for _, v in tables[0][1]]} do not reproduce the document's highest/lowest/average: not used")
    return out


def extract(pages: list[str]) -> dict:
    """Run every rule reader; merge. Never raises."""
    res = {"fields": {}, "evidence": {}, "notes": [], "selfchecked": set()}
    for fn in (parse_kpi_table, parse_peer_pe):
        try:
            r = fn(pages)
        except Exception as e:  # a layout we did not anticipate must not break the app
            r = {"fields": {}, "evidence": {}, "notes": [f"{fn.__name__} crashed: {type(e).__name__}: {e}"], "selfchecked": set()}
        res["fields"].update(r["fields"])
        res["evidence"].update(r["evidence"])
        res["notes"] += r["notes"]
        res["selfchecked"] |= r.get("selfchecked", set())
        if "peers" in r:
            res["peers"] = r["peers"]
    return res
