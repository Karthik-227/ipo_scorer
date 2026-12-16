"""One-click analysis: everything that can be fetched automatically, each step failing soft.

issue page -> (subscription + anchors) , market , news , buzz , optionally the offer document (needs an API client).
Returns the fields to apply plus a log and the raw extras for display. Nothing here guesses a value.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from . import buzz, market, news, prospectus, sources
from .schema import FIELD_BY_KEY


def analyse(url: str, client=None, use_docs: bool = False) -> dict:
    fields: dict = {}
    log: list[tuple[bool, str]] = []
    extras: dict = {}

    # 1) issue page: everything else depends on the name and dates
    try:
        r = sources.fetch_issue_page(url)
        fields.update(r["fields"])
        extras.update({k: r["extras"].get(k) for k in ("reviews", "documents", "selling_shareholders", "not_found", "open_date", "close_date", "listing_date", "lot_size", "listing_at", "board")})
        extras["notes"] = r["notes"]
        log.append((True, f"Issue page: {len(r['fields'])} fields ({fields.get('name', '?')})"))
    except Exception as e:
        return {"fields": {}, "log": [(False, f"Issue page failed: {e}")], "extras": {}}

    name = fields.get("name") or ""

    def do_sub():
        if fields.get("issue_day") is None:
            return ("sub", None, "Subscription: bidding has not started")
        res = sources.fetch_subscription(url)
        return ("sub", res, f"Subscription & anchors: {len(res['fields'])} fields")

    def do_market():
        res = market.fetch_market()
        if not res["fields"]:
            raise RuntimeError("; ".join(res["notes"]) or "no data")
        return ("market", res, f"Market: Nifty 30d {res['fields'].get('nifty_30d_return')}%, VIX {res['fields'].get('india_vix')}")

    def do_news():
        res = news.scan_news(name)
        return ("news", res, f"News: {len(res['headlines'])} headlines, suggested governance severity {res['suggested_severity']:.0f}/10")

    def do_buzz():
        res = buzz.scan_buzz(name, reviews=extras.get("reviews"))
        return ("buzz", res, f"Buzz: attention {res['volume']}/10, sentiment {res['sentiment'] if res['sentiment'] is not None else 'n/a'} ({res['n_opinions']} opinions)")

    jobs = [do_sub, do_market] + ([do_news, do_buzz] if name else [])
    with ThreadPoolExecutor(4) as ex:
        futs = [(f.__name__, ex.submit(f)) for f in jobs]
    for nm, fut in futs:
        try:
            kind, res, msg = fut.result()
            log.append((True, msg))
            if res is None:
                continue
            if kind == "sub":
                fields.update(res["fields"])
                if res.get("total_x") is not None:
                    fields["total_x"] = res["total_x"]  # overall subscription: an input of the % forecast
                extras["sub"] = res
            elif kind == "market":
                fields.update(res["fields"])
            elif kind == "news":
                fields["news_gov_severity"] = res["suggested_severity"]
                extras["news"] = res
            elif kind == "buzz":
                fields["buzz_volume"] = res["volume"]
                if res["sentiment"] is not None:
                    fields["buzz_sentiment"] = res["sentiment"]
                extras["buzz"] = res
        except Exception as e:
            log.append((False, f"{nm.replace('do_', '').title()} failed: {e}"))

    # 2) offer document (optional; downloads the PDF. The rule-based reader needs no key; the AI reader is added when a client exists)
    if use_docs:
        docs = extras.get("documents") or []
        if not docs:
            log.append((False, "Offer document skipped: no RHP/DRHP link found on the page"))
        else:
            try:
                pages = prospectus.read_pdf_pages(sources.download_pdf(docs[0]["url"]))
                ex_ = prospectus.read_document(pages, client=client)
                bad = prospectus.conflicts_with_known(ex_["verified"], fields, tol=0.05)
                keep = {k: v for k, v in ex_["verified"].items() if k not in fields and k in FIELD_BY_KEY}
                if ex_["warnings"]:  # internally inconsistent reading: apply nothing automatically
                    keep = {}
                # the document's own self-checked table values outrank an aggregator's looser figure; always disclosed
                if not ex_["warnings"]:
                    for k, c in bad.items():
                        if ex_["status"].get(k, {}).get("source") == "rules":
                            keep[k] = c["document"]
                fields.update(keep)
                extras["extraction"] = {**ex_, "applied": keep, "conflicts_other_source": bad}
                n_other = len(ex_["fields"]) - len(ex_["verified"])
                how = "rules + AI" if ex_["llm"] else "rules only, no AI key"
                log.append((True, f"Offer document ({how}): applied {len(keep)} verified fields; {n_other} more need your review in Auto-fetch"))
                for k, c in bad.items():
                    log.append((False, f"Document vs Chittorgarh disagree on {k}: {c['document']} (document table, self-checked) vs {c['other_source']} (Chittorgarh)"
                                 + ("; used the document's, which is the primary source" if k in keep else "; kept Chittorgarh's")))
                for k, c in ex_["conflicts"].items():
                    log.append((False, f"AI reading disagreed with the document table on {k}: {c['other_source']} (table) vs {c['document']} (AI); kept the table"))
                for m in ex_["warnings"]:
                    log.append((False, "Document check: " + m + ". Nothing from the document was applied automatically."))
                for m in ex_["notes"]:
                    log.append((False, "Document note: " + m))
            except Exception as e:
                log.append((False, f"Offer document failed: {e}"))
    return {"fields": {k: v for k, v in fields.items() if v is not None}, "log": log, "extras": extras}
