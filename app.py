"""IPO Scorer: your own transparent judge for IPOs.   Run:  streamlit run app.py"""
from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ipo import backtest, buzz, ledger, market, news, pipeline, prospectus, radar, report, search, sources, store
from ipo.chat import ChatAgent, next_questions
from ipo.config import DEFAULT_CONFIG, load_config, save_config, DATA_DIR
from ipo.llm import get_client, model_name
from ipo.schema import CATEGORIES, FIELDS, FIELD_BY_KEY, clean
from ipo.scoring import score_ipo

st.set_page_config(page_title="IPO Scorer", page_icon="📈", layout="wide")
ss = st.session_state

HORIZONS = {"listing": "Listing-day", "long_term": "Long-term"}
VERDICT_STYLE = {  # (background, text)  text label is always shown, colour is only a reinforcement
    "APPLY": ("#1b7f3b", "#ffffff"), "LEAN APPLY": ("#8bc34a", "#10200a"), "NEUTRAL": ("#f0b429", "#2b2100"),
    "AVOID": ("#c62828", "#ffffff"), "INSUFFICIENT DATA": ("#8a8f98", "#ffffff"),
}
BOOL_OPTS = ["Unknown", "No", "Yes"]

# ------------------------------------------------------------------ state plumbing
ss.setdefault("ipo", {})
ss.setdefault("pending", {})
ss.setdefault("chat", [])       # API-format history
ss.setdefault("chat_log", [])   # what we display
ss.setdefault("api_key", "")
ss.setdefault("horizon", "listing")
ss.setdefault("flash", [])


def wkey(k: str) -> str:
    return f"w_{k}"


def to_widget(f, v):
    if f.kind == "bool":
        return BOOL_OPTS[0] if v is None else ("Yes" if v else "No")
    if f.kind in ("choice", "text"):
        return v or ""
    if v is None:
        return None
    return int(v) if f.kind in ("int", "scale") else float(v)


def from_widget(f, w):
    if f.kind == "bool":
        return {"Unknown": None, "No": False, "Yes": True}[w]
    if f.kind in ("choice", "text"):
        return w or None
    return w


def on_change(k: str):
    f = FIELD_BY_KEY[k]
    v = from_widget(f, ss[wkey(k)])
    if v is None:
        ss.ipo.pop(k, None)
    else:
        ss.ipo[k] = v


def apply_updates(upd: dict):
    """Single entry point used by chat, fetchers and forms. Widgets are refreshed on the next run."""
    ok, _ = clean(upd)
    for k, v in ok.items():
        if v is None:
            ss.ipo.pop(k, None)
        else:
            ss.ipo[k] = v
    ss.pending.update(ok)


def load_ipo_into_state(data: dict):
    ss.ipo = dict(data)
    ss.pending = {f.key: data.get(f.key) for f in FIELDS}


def flush_pending():
    if ss.get("pending_url"):
        ss["quick_url"] = ss.pop("pending_url")
    for k, v in ss.pending.items():
        ss[wkey(k)] = to_widget(FIELD_BY_KEY[k], v)
    ss.pending = {}


flush_pending()
cfg = load_config()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📈 IPO Scorer")
    st.caption("A transparent, rules-based second opinion. You set the rules; it applies them consistently.")

    saved = store.list_ipos()
    c1, c2 = st.columns([3, 1])
    pick = c1.selectbox("Saved IPOs", ["—"] + saved, key="pick_saved", label_visibility="collapsed")
    if c2.button("Load", disabled=pick == "—"):
        d = store.load_ipo(pick)
        if d is not None:
            load_ipo_into_state(d)
            ss.chat, ss.chat_log = [], []
            st.rerun()
    if st.button("➕ New IPO"):
        load_ipo_into_state({})
        ss.chat, ss.chat_log = [], []
        st.rerun()

    ss.setdefault(wkey("name"), ss.ipo.get("name", ""))
    st.text_input("IPO / company name", key=wkey("name"), on_change=on_change, args=("name",))
    ss.horizon = st.radio("Decision horizon (drives the headline verdict)", list(HORIZONS), format_func=HORIZONS.get,
                          index=list(HORIZONS).index(ss.horizon), help="Listing-day weights demand and market mood. Long-term weights business quality, financials and valuation.")

    b1, b2 = st.columns(2)
    if b1.button("💾 Save", disabled=not ss.ipo.get("name")):
        store.save_ipo(ss.ipo["name"], ss.ipo)
        st.toast("Saved")
    if b2.button("🗑 Delete", disabled=not (ss.ipo.get("name") in saved)):
        store.delete_ipo(ss.ipo["name"])
        st.rerun()

    st.divider()
    env_client = get_client(None)
    ss.api_key = st.text_input("Anthropic API key (for chat & prospectus)", type="password", value=ss.api_key,
                               help="Kept in this browser session only. Or set the ANTHROPIC_API_KEY environment variable.")
    client = get_client(ss.api_key) if ss.api_key else env_client
    st.caption(f"{'✅ AI features on' if client else '⚪ AI features off (forms and auto-fetch still work)'} · model `{model_name()}`")

    with st.expander("⚙️ Weights & thresholds"):
        newcfg = {"category_weights": {}, "verdict": {}, "caps": cfg["caps"], "min_coverage": cfg["min_coverage"], "live_sub_confidence": cfg["live_sub_confidence"]}
        for hz, label in HORIZONS.items():
            st.markdown(f"**{label}**")
            newcfg["category_weights"][hz] = {}
            for cat, lab in CATEGORIES.items():
                newcfg["category_weights"][hz][cat] = st.slider(lab, 0, 50, int(cfg["category_weights"][hz].get(cat, 0)), key=f"cw_{hz}_{cat}")
            st.caption(f"Total: {sum(newcfg['category_weights'][hz].values())} (relative weights; only the ratios matter)")
        st.markdown("**Verdict thresholds (score)**")
        a = st.slider("APPLY at or above", 50, 95, int(cfg["verdict"]["apply"]))
        l = st.slider("LEAN APPLY at or above", 30, 90, int(cfg["verdict"]["lean_apply"]))
        n = st.slider("NEUTRAL at or above", 10, 80, int(cfg["verdict"]["neutral"]))
        newcfg["verdict"] = {"apply": a, "lean_apply": min(l, a), "neutral": min(n, l)}
        w1, w2 = st.columns(2)
        if w1.button("Save weights"):
            save_config(newcfg)
            st.toast("Weights saved")
            st.rerun()
        if w2.button("Reset"):
            save_config(DEFAULT_CONFIG)
            for hz in HORIZONS:
                for cat in CATEGORIES:
                    ss.pop(f"cw_{hz}_{cat}", None)
            st.rerun()
        cfg = newcfg if (newcfg != cfg) else cfg  # live preview of slider changes

    st.caption("⚠️ Output is your own rules applied to the inputs you give it. It is not personalised investment advice and cannot predict outcomes.")

result = score_ipo(ss.ipo, cfg)
GAIN_MODEL = backtest.load_model()


def forecast_now():
    """Percentage forecast for the IPO on screen, or None when no model has been fitted (or it cannot run)."""
    if not GAIN_MODEL or not ss.ipo.get("name"):
        return None
    try:
        return backtest.predict_gain(GAIN_MODEL, ss.ipo, result.horizons["listing"].raw_score)
    except Exception:
        return None


# the listing-day verdict is checked against the forecast so the two can never contradict each other (e.g. LEAN APPLY beside a negative forecast)
result = report.reconcile(result, forecast_now())
H = result.horizons[ss.horizon]

# ------------------------------------------------------------------ helpers


def badge(verdict: str) -> str:
    bg, fg = VERDICT_STYLE.get(verdict, ("#8a8f98", "#fff"))
    return f"<span style='background:{bg};color:{fg};padding:4px 12px;border-radius:14px;font-weight:700;font-size:0.95rem'>{verdict}</span>"


def field_widget(f):
    k, wk = f.key, wkey(f.key)
    label = f.label + (f" ({f.unit})" if f.unit and f.kind in ("num", "int") else "")
    if f.source == "human":
        label = "🧠 " + label
    if wk not in ss:
        ss[wk] = to_widget(f, ss.ipo.get(k))
    kw = dict(key=wk, on_change=on_change, args=(k,), help=f.help or None)
    if f.kind == "bool":
        st.selectbox(label, BOOL_OPTS, **kw)
    elif f.kind == "choice":
        st.selectbox(label, [""] + list(f.choices), **kw)
    elif f.kind == "text":
        st.text_area(label, **kw) if k == "human_notes" else st.text_input(label, **kw)
    elif f.kind in ("int", "scale"):
        st.number_input(label, value=None, min_value=int(f.lo) if f.lo is not None else None, max_value=int(f.hi) if f.hi is not None else None, step=1, **kw)
    else:
        st.number_input(label, value=None, min_value=float(f.lo) if f.lo is not None else None, max_value=float(f.hi) if f.hi is not None else None, step=0.1, format="%g", **kw)


def show_applied(upd: dict, notes=None):
    if upd:
        st.success(f"Applied {len(upd)} field(s)")
        st.dataframe(pd.DataFrame([{"Field": FIELD_BY_KEY[k].label, "Value": str(v)} for k, v in upd.items() if k in FIELD_BY_KEY]), hide_index=True, width="stretch")
    for n_ in notes or []:
        st.caption("ℹ️ " + n_)


# ------------------------------------------------------------------ tabs
QUICK_FIELDS = ["industry_view", "moat_view", "mgmt_view", "peer_median_pe", "gmp_pct"]
FLAG_ICON = {"hard": "⛔", "soft": "⚠️", "info": "ℹ️"}
t_quick, t_radar, t_score, t_inputs, t_chat, t_fetch, t_my, t_bt, t_track = st.tabs(
    ["⚡ Quick check", "📡 IPO Radar", "📊 Scorecard", "📝 Inputs", "💬 Chat", "🔌 Auto-fetch", "💼 My IPOs", "🧪 Backtest", "📈 Track record"])


def start_analysis(url: str, use_docs: bool = False):
    """Fetch everything automatically for an IPO link and apply it. Switching IPO starts from a clean slate."""
    new_ipo = ss.get("current_url") not in (None, url)
    keep = {} if new_ipo else {k: ss.ipo[k] for k in QUICK_FIELDS if k in ss.ipo}
    with st.status("Collecting public data…", expanded=True) as status:
        out = pipeline.analyse(url, client=client, use_docs=use_docs)
        for ok, msg in out["log"]:
            st.write(("✅ " if ok else "⚠️ ") + msg)
        status.update(label="Done", state="complete")
    if not out["fields"]:
        return
    if new_ipo:
        load_ipo_into_state({})
        ss.chat, ss.chat_log = [], []
    ss.current_url = url
    ss.last_analysis = {"log": out["log"], "extras": out["extras"]}
    ss.reviews, ss.documents = out["extras"].get("reviews"), out["extras"].get("documents")
    ss.news_result, ss.buzz_result = out["extras"].get("news"), out["extras"].get("buzz")
    apply_updates({**out["fields"], **keep})
    st.rerun()


def verdict_card(col, hz: str):
    h = result.horizons[hz]
    with col.container(border=True):
        st.markdown(f"**{HORIZONS[hz]} view**")
        if h.score is None:
            st.markdown(badge(h.verdict), unsafe_allow_html=True)
            st.caption("Nothing scoreable yet.")
        else:
            st.markdown(f"<span style='font-size:2.2rem;font-weight:700'>{h.score:.0f}</span><span style='opacity:.6'> / 100</span> &nbsp; {badge(h.verdict)}", unsafe_allow_html=True)
            st.progress(min(1.0, h.score / 100))
            note = f" · score pulled toward neutral from {h.raw_score:.0f}" if h.confidence != "High" and h.raw_score is not None else ""
            st.caption(f"Confidence **{h.confidence}** · based on {h.coverage:.0%} of the information the model can use{note}")
            if h.cap_applied:
                st.warning(f"Held down from {h.adj_score:.0f} by a {h.cap_applied} red flag.")
            if h.forecast_note:
                st.info("⚖️ " + h.forecast_note)


# ============================== Quick check
with t_quick:
    st.subheader("Quick check")
    st.caption("Type a company name, or paste an IPO link (Chittorgarh, Groww or similar). Everything else is fetched automatically: financials, subscription, anchors, market, news and buzz. Then add the few judgement calls only you can make.")
    qc1, qc2 = st.columns([4, 1])
    qurl = qc1.text_input("Company name or IPO link", key="quick_url", placeholder="e.g. Carlsberg India, or a chittorgarh.com / Groww link", label_visibility="collapsed")
    docs_opt = st.checkbox("Also read the offer document (downloads the RHP PDF from the page; ROCE, margins, growth and peer P/E are read by rule, with no AI key needed)", value=True, key="quick_docs")
    run = qc2.button("🔎 Analyse", type="primary", disabled=not qurl, width="stretch") or bool(ss.pop("auto_run", False))
    if run and qurl:
        ss.pop("search_cands", None)
        try:
            with st.spinner("Looking up the IPO…"):
                found = search.find(qurl)
        except Exception as e:
            found = {"kind": "error", "msg": f"{type(e).__name__}: {e}"}
        if found["kind"] == "error":
            st.error("Could not search Chittorgarh right now (" + found["msg"] + "). Paste the chittorgarh.com IPO link instead.")
        elif found["kind"] == "none":
            st.error(f"No IPO found for “{found['query'] or qurl}”. Try fewer words (just the main name), or paste the chittorgarh.com link.")
        elif found["kind"] == "url" or found["auto"]:
            target = found["url"] if found["kind"] == "url" else found["candidates"][0]["url"]
            if found["kind"] != "url":
                st.caption(f"Found **{found['candidates'][0]['name']}** on Chittorgarh.")
                ss.pending_url = target
            try:
                start_analysis(target.strip(), docs_opt)
            except ValueError as e:
                st.error(str(e))
        else:
            ss.search_cands = found["candidates"]
    if ss.get("search_cands"):
        cands = ss.search_cands
        st.info("Did you mean one of these? Pick the right one, then press the button.")
        labels = [f"{c['name']}  ·  Chittorgarh id {c['id']}" for c in cands]
        pick = st.selectbox("Matches", labels, key="search_pick", label_visibility="collapsed")
        if st.button("⚡ Analyse selected IPO", type="primary"):
            chosen = cands[labels.index(pick)]
            ss.pop("search_cands", None)
            ss.pending_url = chosen["url"]
            try:
                start_analysis(chosen["url"], docs_opt)
            except ValueError as e:
                st.error(str(e))
    la = ss.get("last_analysis")
    if la:
        with st.expander("What was fetched"):
            for ok, msg in la["log"]:
                st.write(("✅ " if ok else "⚠️ ") + msg)

    st.markdown("**Your inputs** (all optional; each one raises confidence)")
    for col, k in zip(st.columns(5), QUICK_FIELDS):
        with col:
            field_widget(FIELD_BY_KEY[k])
    st.caption("Ratings are **1 to 10**: 1 = very poor, 5 = average, 10 = excellent. (A 4 means *below average*, which lowers the score; leave blank if unsure.)")
    st.caption("🧠 = your judgement. Peer P/E is in the prospectus' “Basis for Offer Price” (the offer-document option can find it for you). GMP is optional and only a weak signal.")

    qh1, qh2 = st.columns(2)
    verdict_card(qh1, "listing")
    verdict_card(qh2, "long_term")
    if ss.ipo.get("name"):
        fcast = forecast_now()
        with st.container(border=True):
            st.markdown("**Forecast listing gain**")
            if fcast is None:
                st.caption("No calibrated forecast yet. A score is not a percentage. To get one, fit a forecast on your own historical IPO data in the 🧪 Backtest tab; "
                           "the forecast then appears here with its range and its track record.")
            else:
                st.markdown(f"<span style='font-size:2rem;font-weight:700'>{fcast['point']:+.0f}%</span> &nbsp; "
                            f"<span style='opacity:.75'>likely range {fcast['low']:+.0f}% to {fcast['high']:+.0f}% (about 8 times in 10)</span>", unsafe_allow_html=True)
                gmp_in = ss.ipo.get("gmp_pct")
                if gmp_in is not None and fcast["needs_gmp"]:
                    m1, m2 = st.columns(2)
                    m1.metric("GMP you entered", f"{gmp_in:+.0f}%")
                    m2.metric("Our forecast", f"{fcast['point']:+.0f}%", f"{fcast['point'] - gmp_in:+.0f} points vs GMP", delta_color="off")
                    gb_ = fcast.get("gmp_bias")
                    st.caption(f"The forecast gives GMP about {fcast['gmp_credit']:.1f} points of credit per point of GMP"
                               + (f", because on past IPOs the grey market overstated gains by {gb_['mean_overstatement_pts']:+.1f} points on average." if gb_ else ".")
                               + " A GMP taken closer to listing than the last bidding day can be more accurate than that allows for. Compare the two, and lean on the fresher GMP if you trust its source.")
                if fcast.get("capped"):
                    st.warning("This IPO is unusual compared with the ones the model learned from. Capped to the typical range: " + ", ".join(fcast["capped"]) + ". The forecast is less certain than usual.")
                a, b0, g0 = fcast["accuracy"], fcast["baseline_mean"], fcast.get("baseline_gmp")
                st.caption(f"Fitted on {fcast['n_train']} past IPOs. On those, its typical miss was {a['mae']:.1f} points; it landed within ±3 points {a['within3']:.0f}% of the time "
                           f"(±5: {a['within5']:.0f}%, ±10: {a['within10']:.0f}%). Just guessing the average would miss by {b0['mae']:.1f}"
                           + (f"; GMP alone by {g0['mae']:.1f}." if g0 else "."))
                if fcast.get("path") == "gmp":
                    st.caption(f"The range comes from past IPOs whose GMP was {fcast['range_bucket']}: bigger GMPs have bigger misses, so they get wider ranges.")
                elif fcast["needs_gmp"]:
                    st.caption("Fallback estimate (no GMP entered): much less reliable than the GMP-based forecast.")
                if fcast["needs_gmp"] and fcast["gmp_missing"]:
                    st.warning("No GMP entered, so this is the fallback estimate, which is much less reliable than the GMP-based forecast (GMP alone beat it on past IPOs). Enter the last-day GMP (as % of the issue price) in the GMP box.")
                if fcast.get("gmp_bias") and fcast["needs_gmp"] and not fcast["gmp_missing"]:
                    gb = fcast["gmp_bias"]
                    st.caption(f"On the {gb['n']} past IPOs with a GMP, the grey-market premium overstated the real listing gain by {gb['mean_overstatement_pts']:+.1f} points on average; the forecast already allows for that.")
                if not fcast["uses_subscription"]:
                    st.warning("No subscription numbers yet, so this leans on averages. Treat it as a very rough guide and re-run after the issue closes.")
                elif not ss.ipo.get("subs_final"):
                    st.warning("Subscription isn't final: it usually rises on the last day, so this forecast will move. Re-run after the issue closes.")
                if fcast["missing"]:
                    st.caption("Averages were used for inputs not known yet: " + ", ".join(fcast["missing"]) + ".")
                st.caption("This forecasts the **opening (listing) price** against the issue price, not the day's high or close: a stock can open at +4% and touch +22% later in the day, "
                           "and neither the forecast nor the listing gain in My IPOs covers that. A forecast, not a promise: the range is the honest part.")
    if ss.ipo.get("name"):
        fc_h = forecast_now()
        # the hold model learned from the GMP-based listing forecast, so it is only fed that one; the weaker no-GMP fallback would mislead it
        hold_ = backtest.predict_hold((GAIN_MODEL or {}).get("hold_models"), fc_h["point"] if fc_h and fc_h.get("path") == "gmp" else None, result.horizons["long_term"].raw_score)
        with st.container(border=True):
            st.markdown("**Expected return if you hold (from the issue price)**")
            if not hold_:
                st.caption("No hold forecast yet. It needs the later prices (after 3 months, 6 months and 1 year) of past IPOs: add them in the 🧪 Backtest tab (“Later prices”), "
                           "then fit the forecast. Until then nothing is shown rather than a made-up number.")
            else:
                hc = st.columns(len(hold_))
                for col_, (h_, r_) in zip(hc, hold_.items()):
                    col_.metric(f"After {backtest.HOLD_LABELS[h_]}", f"{r_['point']:+.0f}%", f"range {r_['low']:+.0f}% to {r_['high']:+.0f}%", delta_color="off")
                r0 = next(iter(hold_.values()))
                st.caption("Return from the issue price if you keep the shares, including the listing gain. The range is where 8 in 10 past IPOs fell around this figure. "
                           + ("Built from the listing forecast and the long-term score." if any(x["basis"] == "model" for x in hold_.values()) else "This is the plain average of past IPOs: no input beat it on IPOs the fit had not seen.")
                           + f" Fitted on {r0['n']} past IPOs.")
                if not (fc_h and fc_h.get("path") == "gmp") and (GAIN_MODEL or {}).get("hold_models"):
                    st.caption("No GMP-based listing forecast for this IPO yet (enter the GMP), so these figures are the plain average of past IPOs, not specific to this one.")
                if r0.get("estimated_rows"):
                    st.warning(f"⚠️ These figures were fitted on ESTIMATED later prices ({r0['estimated_rows']} of the past IPOs come from a modelled spreadsheet, not actual market prices). "
                               "Treat them as illustrative, and replace them with real prices when you have them.")
                st.caption("A forecast, not a promise: holding returns depend on the whole market over the next year, which nothing here can know.")
    if ss.ipo.get("name"):
        fl = report.factor_lists(result, cfg)
        st.markdown("#### Factors")
        explain_on = st.checkbox("Explain each factor in plain words", value=True, key="explain_factors")

        def show_groups(items):
            if not explain_on:
                for cat_, notes in report.grouped(items):
                    st.markdown(f"- **{cat_}**: " + " · ".join(notes))
                return
            for cat_, rows in report.grouped_detail(items):
                st.markdown(f"**{cat_}**")
                for note, why in rows:
                    st.markdown(f"- {note}" + (f"  \n  <small style='opacity:.7'>{why}</small>" if why else ""), unsafe_allow_html=True)

        fa, fb = st.columns(2)
        with fa.container(border=True):
            st.markdown(f"**✅ Favourable**")
            show_groups(fl["favourable"])
            if not fl["favourable"]:
                st.caption("Nothing clearly favourable yet.")
        with fb.container(border=True):
            st.markdown(f"**❌ Unfavourable**")
            for f_ in fl["flags"]:
                st.markdown(f"- {FLAG_ICON[f_['level']]} **Red flag**: {f_['message']}")
            show_groups(fl["unfavourable"])
            if not fl["unfavourable"] and not fl["flags"]:
                st.caption("Nothing clearly unfavourable.")
        for f_ in fl["info_flags"]:
            st.caption(f"ℹ️ {f_['message']}")
        if fl["mixed"]:
            with st.expander(f"Neutral / mixed ({len(fl['mixed'])})"):
                show_groups(fl["mixed"])
        if fl["unknown"]:
            st.caption("❔ Not known yet (could change the picture): " + ", ".join(m["label"] for m in fl["unknown"]))

        fv = report.final_verdict(result, cfg, ss.ipo)
        TONE = {"green": "#1b7f3b", "lime": "#5f9a2a", "amber": "#b27b10", "red": "#b3261e", "grey": "#5c5c5c"}
        st.markdown("#### 🏁 Final verdict")
        st.markdown(f"<div style='background:{TONE[fv['tone']]};color:#fff;padding:18px 22px;border-radius:12px'>"
                    f"<div style='font-size:1.6rem;font-weight:800;letter-spacing:.2px'>{fv['headline']}</div>"
                    f"<div style='font-size:1.02rem;margin-top:6px;opacity:.95'>{fv['plain']}</div></div>", unsafe_allow_html=True)
        for w in fv["watch"]:
            st.markdown(f"- 👀 {w}")
        st.caption("A rules-based decision aid built from public data and your inputs, not personal investment advice. Check the numbers against the offer document before you decide.")
        qx = (ss.get("last_analysis") or {}).get("extras", {})
        if qx.get("board") == "SME":
            st.info("This is an SME IPO. Your ledger is for mainboard IPOs only, so it can't be recorded in 💼 My IPOs.")
        elif st.button("📌 I applied to this IPO: record my decision", help="Locks today's scores as your decision snapshot and adds the IPO to 💼 My IPOs, where you add the result after listing."):
            nm = ss.ipo["name"]
            old = store.get_my_ipo(nm) or {}
            if old.get("listing_price") is not None:
                st.warning("This IPO already has a listing result in 💼 My IPOs, so its recorded decision is not overwritten.")
            else:
                Lh, Th = result.horizons["listing"], result.horizons["long_term"]
                gmp = ss.ipo.get("gmp_pct")
                fc_now = forecast_now()
                store.save_ipo(nm, ss.ipo)
                store.lock_snapshot(nm, ss.ipo, result)
                store.save_my_ipo({**old, "name": nm, "applied_on": old.get("applied_on") or dt.date.today().isoformat(), "board": qx.get("board") or "Unknown",
                                   "app_headline": fv["headline"], "app_listing_verdict": Lh.verdict, "app_listing_score": Lh.score,
                                   "app_long_verdict": Th.verdict, "app_long_score": Th.score, "app_confidence": f"{Lh.confidence}/{Th.confidence}",
                                   "gmp_pct": gmp, "predicted_gain_pct": old.get("predicted_gain_pct") if old.get("predicted_gain_pct") is not None else (round(fc_now["point"], 1) if fc_now else gmp),
                                   "issue_price": old.get("issue_price") or ss.ipo.get("price_band_high"), "lot_size": old.get("lot_size") or qx.get("lot_size"),
                                   "lots_applied": old.get("lots_applied") or 1})
                ss.my_editor_v = ss.get("my_editor_v", 0) + 1  # refresh the My IPOs table
                st.success("Recorded. After allotment and listing, add the result in the 💼 My IPOs tab.")
    else:
        st.caption("Type a company name or paste a link, then press Analyse to begin.")

# ============================== IPO Radar


@st.cache_data(ttl=180, show_spinner="Loading active IPOs and live subscription…")
def load_radar():
    rows = radar.snapshot()
    try:
        store.log_subscriptions(rows)
    except Exception:
        pass
    return rows, dt.datetime.now().strftime("%d %b %H:%M:%S")


def radar_df(rows):
    def rv(r):
        b = r["reviews"].get("brokers") or {}
        return f"{b.get('subscribe', 0)}/{b.get('may_apply', 0)}/{b.get('neutral', 0)}/{b.get('avoid', 0)}" if b else ""
    df = pd.DataFrame([{
        "IPO": r["name"], "Status": r["status_text"], "Opens": r["open_date"], "Closes": r["close_date"], "Price band ₹": r["price_band_high"],
        "Size ₹cr": r["issue_size_cr"], "QIB x": r["qib_x"], "NII x": r["nii_x"], "Retail x": r["retail_x"], "Total x": r["total_x"],
        "Marquee anchors %": r["anchor_marquee_share"], "Broker S/MA/N/A": rv(r)} for r in rows])
    for c in ("Price band ₹", "Size ₹cr", "QIB x", "NII x", "Retail x", "Total x", "Marquee anchors %"):
        df[c] = pd.to_numeric(df[c], errors="coerce")  # all-empty columns would otherwise show the text "None"
    return df


def radar_panel(rows, key):
    if not rows:
        st.info("None right now.")
        return
    show = st.multiselect("Show", ["Open", "Closed", "Upcoming"], default=["Open", "Closed", "Upcoming"], key=f"rf_{key}")
    rows = [r for r in rows if r["status"] in show]
    if not rows:
        return
    colcfg = {c: st.column_config.NumberColumn(c, format="%.2f×") for c in ("QIB x", "NII x", "Retail x", "Total x")}
    colcfg["Marquee anchors %"] = st.column_config.NumberColumn("Marquee anchors %", format="%.0f%%")
    ev = st.dataframe(radar_df(rows), hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", column_config=colcfg, key=f"rt_{key}")
    sel = ev.selection.rows if ev and ev.selection else []
    if not sel:
        st.caption("Select a row for day-by-day numbers or to analyse it. Broker S/MA/N/A = Subscribe / May apply / Neutral / Avoid counts. “×” = times subscribed.")
        return
    r = rows[sel[0]]
    st.markdown(f"##### {r['name']} · {r['status_text']}")
    d1, d2 = st.columns(2)
    if d1.button("⚡ Analyse this IPO in Quick check", key=f"an_{key}_{r['id']}", type="primary"):
        ss.pending_url, ss.auto_run = r["url"], True
        st.rerun()
    d2.link_button("Open on Chittorgarh", r["url"])
    if r["daywise"]:
        st.markdown("**Day-by-day subscription (from the site)**")
        st.dataframe(pd.DataFrame(r["daywise"]).rename(columns={"label": "Day", "qib_x": "QIB ×", "nii_x": "NII ×", "retail_x": "Retail ×", "total_x": "Total ×"}), hide_index=True, width="stretch")
    h = store.sub_history(r["id"])
    if len(h) >= 2:
        st.markdown("**Intraday readings captured by this app**")
        fig = go.Figure()
        for col_, nm in (("qib", "QIB"), ("nii", "NII"), ("retail", "Retail"), ("total", "Total")):
            fig.add_trace(go.Scatter(x=h["ts"], y=h[col_], mode="lines+markers", name=nm))
        fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="times subscribed", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    if r["sub_error"]:
        st.caption(f"Subscription fetch problem: {r['sub_error']}")


with t_radar:
    rc1, rc2 = st.columns([1, 4])
    if rc1.button("🔄 Refresh now"):
        load_radar.clear()
        st.rerun()
    try:
        radar_rows, radar_ts = load_radar()
        rc2.caption(f"As of {radar_ts} (cached up to 3 min). Subscription is read from chittorgarh.com; QIBs mostly bid on the last day.")
        mains = [r for r in radar_rows if r["board"] == "Mainboard"]
        smes = [r for r in radar_rows if r["board"] == "SME"]
        tm, tsme = st.tabs([f"🏛 Mainboard ({len(mains)})", f"🏪 SME ({len(smes)})"])
        with tm:
            radar_panel(mains, "main")
        with tsme:
            st.caption("SME IPOs are small, thinly traded and far more volatile; many have no QIB or anchor segment.")
            radar_panel(smes, "sme")
    except Exception as e:
        st.error(f"Could not load the IPO list: {type(e).__name__}: {e}")


# ============================== Scorecard
with t_score:
    st.subheader(ss.ipo.get("name") or "New IPO")
    cols = st.columns(2)
    for col, (hz, label) in zip(cols, HORIZONS.items()):
        h = result.horizons[hz]
        with col.container(border=True):
            st.markdown(f"**{label} view**{' · headline' if hz == ss.horizon else ''}")
            if h.score is None:
                st.markdown(badge(h.verdict), unsafe_allow_html=True)
                st.caption("Not enough inputs to score yet.")
            else:
                st.markdown(f"<span style='font-size:2.4rem;font-weight:700'>{h.score:.0f}</span><span style='opacity:.6'> / 100</span> &nbsp; {badge(h.verdict)}", unsafe_allow_html=True)
                st.progress(min(1.0, h.score / 100))
                if h.cap_applied:
                    st.warning(f"Capped from {h.adj_score:.0f} by a {h.cap_applied} red flag.")
                if h.forecast_note:
                    st.info("⚖️ " + h.forecast_note)
                if h.confidence != "High":
                    st.caption(f"Confidence {h.confidence}: score pulled toward neutral (from {h.raw_score:.0f}) because only part of the data is known.")
            st.caption(f"Data coverage {h.coverage:.0%} of the weight this view relies on")

    if H.verdict == "INSUFFICIENT DATA":
        st.info("Coverage is below the minimum, so no verdict is given. Provide the inputs listed under *Next best inputs* below, or use the Chat / Auto-fetch tabs.")

    gmp = ss.ipo.get("gmp_pct")
    if gmp is not None:
        lst = result.horizons["listing"]
        gmp_bull = gmp >= 10
        mod_bull = lst.verdict in ("APPLY", "LEAN APPLY")
        if lst.score is not None and lst.verdict != "INSUFFICIENT DATA":
            msg = "agree" if gmp_bull == mod_bull else "DISAGREE"
            st.markdown(f"**GMP check:** GMP is {gmp:+.0f}% of the price band; the model's listing view is **{lst.verdict}**: they {msg}. Lock a snapshot below so you can later see who was right.")
    left, right = st.columns([3, 2])
    with left:
        cw = cfg["category_weights"][ss.horizon]
        rows = [(CATEGORIES[c], result.categories[c].score, cw.get(c, 0), result.categories[c].coverage) for c in CATEGORIES if cw.get(c, 0) > 0]
        fig = go.Figure(go.Bar(
            y=[f"{r[0]} · w{r[2]:g}" for r in rows], x=[(r[1] if r[1] is not None else 0) for r in rows], orientation="h", marker_color="#3b6fb6",
            text=[(f"{r[1]:.0f}  ·  {r[3]:.0%} data" if r[1] is not None else "no data") for r in rows], textposition="outside",
            hovertemplate="%{y}: %{x:.0f}<extra></extra>"))
        fig.update_layout(height=60 + 38 * len(rows), margin=dict(l=0, r=10, t=10, b=10), xaxis=dict(range=[0, 160], title="Category score (0-100) · w = weight in this view", showgrid=False),
                          yaxis=dict(autorange="reversed"), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(size=13))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("**🚩 Red flags**")
        if not result.flags:
            st.caption("None triggered.")
        for fl in result.flags:
            icon = {"hard": "⛔ Hard cap", "soft": "⚠️ Soft cap", "info": "ℹ️ Note"}[fl["level"]]
            st.markdown(f"- **{icon}:** {fl['message']}")

    p, n_ = st.columns(2)
    with p:
        st.markdown("**✅ Helping the score**")
        for x in H.top_positives or []:
            st.markdown(f"- {x['note']}  \n  <span style='opacity:.6'>{x['label']} · {x['impact']:+.1f} pts</span>", unsafe_allow_html=True)
        if not H.top_positives:
            st.caption("Nothing above neutral yet.")
    with n_:
        st.markdown("**❌ Hurting the score**")
        for x in H.top_negatives or []:
            st.markdown(f"- {x['note']}  \n  <span style='opacity:.6'>{x['label']} · {x['impact']:+.1f} pts</span>", unsafe_allow_html=True)
        if not H.top_negatives:
            st.caption("Nothing below neutral.")

    st.markdown("**❓ Next best inputs to provide** (largest effect on confidence)")
    if H.missing:
        st.dataframe(pd.DataFrame([{"Input": m["label"], "Category": CATEGORIES[m["category"]], "Why it matters": m["reason"], "Importance": round(m["importance"], 1)} for m in H.missing[:8]]),
                     hide_index=True, width="stretch")
    else:
        st.caption("All scored inputs are provided.")

    with st.expander("Full breakdown (every factor)"):
        allrows = []
        for c, cat in result.categories.items():
            for s in cat.subs:
                allrows.append({"Category": cat.label, "Factor": s["label"], "Score": None if s["score"] is None else round(s["score"]), "Weight": s["weight"], "Detail": s["note"] or ("no data" if s["score"] is None else "")})
        st.dataframe(pd.DataFrame(allrows), hide_index=True, width="stretch")

    st.divider()
    lock_c1, lock_c2 = st.columns([1, 2])
    if lock_c1.button("🔒 Lock decision snapshot", disabled=not ss.ipo.get("name"),
                      help="Freezes today's inputs, scores and GMP so you can later compare with the real outcome."):
        store.save_ipo(ss.ipo["name"], ss.ipo)
        store.lock_snapshot(ss.ipo["name"], ss.ipo, result)
        st.toast("Snapshot locked")
    lock_c2.caption("Lock the snapshot BEFORE the listing. After listing, record the result in the Track record tab.")

# ============================== Inputs
with t_inputs:
    st.caption("Leave anything unknown blank: the scorer never guesses, it lowers its confidence instead. 🧠 marks inputs only you can judge.")
    order = ["identity"] + list(CATEGORIES)
    for cat in order:
        fs = [f for f in FIELDS if f.category == cat and f.key != "name" and f.key not in QUICK_FIELDS]
        if not fs:
            continue
        title = "Issue details" if cat == "identity" else CATEGORIES[cat]
        with st.expander(title, expanded=cat in ("identity", "business")):
            cols = st.columns(3)
            for i, f in enumerate(fs):
                with cols[i % 3]:
                    field_widget(f)

# ============================== Chat
with t_chat:
    if client is None:
        st.info("The AI chatbot needs an Anthropic API key (sidebar). Until then, here are the most valuable inputs to answer by hand:")
        qs = next_questions(ss.ipo, ss.horizon, 4)
        if not qs:
            st.success("Nothing important is missing.")
        for q in qs:
            fq = FIELD_BY_KEY[q["key"]]
            st.markdown(f"**{q['label']}**  \n<span style='opacity:.65'>{q['category']}{' · ' + q['help'] if q['help'] else ''}</span>", unsafe_allow_html=True)
            ans = st.text_input("Your answer", key=f"q_{q['key']}", label_visibility="collapsed", placeholder="number, yes/no, or leave blank")
            if ans.strip():
                ok, err = clean({q["key"]: ans})
                if err:
                    st.error(err[q["key"]])
        if qs and st.button("Save answers"):
            upd = {q["key"]: ss.get(f"q_{q['key']}", "") for q in qs}
            ok, err = clean({k: v for k, v in upd.items() if str(v).strip()})
            apply_updates(ok)
            for q in qs:
                ss.pop(f"q_{q['key']}", None)
            st.rerun()
    else:
        top = st.columns([5, 1])
        top[0].caption("Tell me which IPO you're looking at (paste a chittorgarh.com IPO link if you have one). I'll pull public data, ask for your judgement calls, and explain the verdict.")
        if top[1].button("Reset chat"):
            ss.chat, ss.chat_log = [], []
            st.rerun()
        for m in ss.chat_log:
            with st.chat_message(m["role"]):
                st.markdown(m["text"])
                for ev in m.get("events", []):
                    with st.expander(f"{'🔧' if ev['ok'] else '⚠️'} {ev['tool']}", expanded=False):
                        st.json(ev.get("output", {}), expanded=False)
        prompt = st.chat_input("e.g. “Let's look at Carlsberg India: https://www.chittorgarh.com/ipo/…”")
        if prompt:
            ss.chat_log.append({"role": "user", "text": prompt})
            agent = ChatAgent(lambda: ss.ipo, apply_updates, client=client)
            try:
                with st.spinner("Thinking…"):
                    turn = agent.send(ss.chat, prompt)
                ss.chat = turn.history
                ss.chat_log.append({"role": "assistant", "text": turn.reply or "(no reply)", "events": turn.events})
            except Exception as e:
                ss.chat_log.append({"role": "assistant", "text": f"⚠️ The assistant failed: {type(e).__name__}: {e}", "events": []})
            st.rerun()

# ============================== Auto-fetch
with t_fetch:
    st.caption("User-initiated pulls from public sources. Check what was applied; nothing is guessed, and anything not found stays blank.")
    st.markdown("#### 1 · IPO issue page")
    url = st.text_input("chittorgarh.com IPO URL", key="issue_url", placeholder="https://www.chittorgarh.com/ipo/<name>-ipo/<id>/")
    b1, b2 = st.columns(2)
    if b1.button("Fetch issue details", disabled=not url):
        try:
            with st.spinner("Fetching…"):
                r = sources.fetch_issue_page(url)
            apply_updates(r["fields"])
            ss.reviews, ss.documents = r["extras"].get("reviews"), r["extras"].get("documents")
            ss.flash = [("issue", r)]
            st.rerun()
        except Exception as e:
            st.error(f"Could not fetch: {e}")
    if b2.button("Fetch live subscription", disabled=not url):
        try:
            with st.spinner("Fetching…"):
                r = sources.fetch_subscription(url)
            apply_updates(r["fields"])
            ss.flash = [("sub", r)]
            st.rerun()
        except Exception as e:
            st.error(f"Could not fetch: {e}")
    for kind, r in ss.flash:
        if kind == "issue":
            show_applied(r["fields"], r["notes"])
            if r["extras"].get("not_found"):
                st.caption("Not found on page: " + ", ".join(FIELD_BY_KEY[k].label for k in r["extras"]["not_found"]))
            if r["extras"].get("selling_shareholders"):
                st.markdown("**Selling shareholders (OFS)**")
                st.dataframe(pd.DataFrame(r["extras"]["selling_shareholders"]), hide_index=True, width="stretch")
        else:
            show_applied(r["fields"], r["notes"])
    ss.flash = []

    st.markdown("**…or paste subscription numbers** (e.g. `QIB 45.2x`, `NII 30.1x`, `Retail 12.3x`, one per line)")
    sub_txt = st.text_area("Subscription text", key="sub_txt", height=90, label_visibility="collapsed")
    if st.button("Parse subscription text", disabled=not sub_txt.strip()):
        r = sources.parse_subscription_text(sub_txt)
        r.pop("total_x", None)
        if r:
            apply_updates(r)
            ss.flash = [("sub", {"fields": r, "notes": []})]
            st.rerun()
        else:
            st.warning("Could not find QIB / NII / Retail figures in that text.")
    st.caption("QIBs bid mostly on the **last day**, so before the issue closes the scorer discounts these numbers (day 1 is ignored).")

    st.divider()
    st.markdown("#### 2 · Market mood")
    if st.button("Fetch Nifty 30-day return & India VIX"):
        with st.spinner("Fetching…"):
            r = market.fetch_market()
        apply_updates(r["fields"])
        ss.flash = [("sub", {"fields": r["fields"], "notes": r["notes"]})]
        st.rerun()

    st.divider()
    st.markdown("#### 3 · Anchor investors")
    anc = st.text_area("Paste the anchor list (one investor per line; put the amount in ₹ cr at the end of the line for money-weighting)", key="anc_txt", height=130)
    if st.button("Analyse anchors", disabled=not anc.strip()):
        extra = sources.load_extra_marquee(DATA_DIR / "marquee_extra.txt")
        ss.anchor_result = sources.analyze_anchor_list(anc, extra)
    ar = ss.get("anchor_result")
    if ar and ar["n_investors"]:
        st.write(f"**{ar['n_investors']} investors, {ar.get('n_marquee', 0)} marquee**, weighted by {ar['weighted_by']}: marquee share = **{ar['marquee_share']}%**")
        st.dataframe(pd.DataFrame([{"Investor": r["name"], "Amount": r["amount"], "Marquee": "✔" if r["marquee"] else "", "Matched": r["match"] or ""} for r in ar["rows"]]), hide_index=True, width="stretch")
        st.caption("“Marquee” = a built-in list of large global / Indian institutions. Add your own names (one per line) to `data/marquee_extra.txt`.")
        if st.button("Apply anchor results"):
            upd = {"anchor_marquee_share": ar["marquee_share"]}
            if ar.get("anchor_cr"):
                upd["anchor_cr"] = ar["anchor_cr"]
            apply_updates(upd)
            ss.flash = [("sub", {"fields": upd, "notes": []})]
            st.rerun()
    elif ar:
        st.warning("No investor names found in that text.")

    st.divider()
    st.markdown("#### 4 · News & governance scan")
    comp = st.text_input("Company name", value=ss.ipo.get("name", ""), key=f"news_company_{ss.ipo.get('name', '')}")
    if st.button("Scan news", disabled=not comp.strip()):
        try:
            with st.spinner("Searching…"):
                ss.news_result = news.scan_news(comp)
        except Exception as e:
            st.error(f"News scan failed: {e}")
    nr = ss.get("news_result")
    if nr:
        hl = nr["headlines"]
        flagged = [h for h in hl if h["points"] > 0]
        st.write(f"{len(hl)} recent headlines, **{len(flagged)} with red-flag keywords**. Suggested severity **{nr['suggested_severity']:.0f}/10**. {nr['disclaimer']}")
        st.dataframe(pd.DataFrame([{"Date": h["date"], "Source": h["source"], "Headline": h["title"], "Flags": ", ".join(h["red"]), "Link": h["link"]} for h in hl]),
                     hide_index=True, width="stretch", column_config={"Link": st.column_config.LinkColumn("Link", display_text="open")})
        sev = st.slider("Governance news severity to use (after you read them)", 0, 10, int(nr["suggested_severity"]))
        if st.button("Apply severity"):
            apply_updates({"news_gov_severity": float(sev)})
            ss.flash = [("sub", {"fields": {"news_gov_severity": float(sev)}, "notes": []})]
            st.rerun()

    st.divider()
    st.markdown("#### 5 · Offer document (RHP / DRHP) → key facts")
    docs = ss.get("documents") or []
    if docs:
        pick_doc = st.selectbox("Offer document found on the IPO page", [f"{d['label']} · {d['host']}" for d in docs], key="doc_pick")
        if st.button("Download it and read key facts", help="Table values are read by rule. With an API key the AI also fills other fields."):
            try:
                with st.spinner("Downloading and reading the document (can take a minute)…"):
                    d = docs[[f"{x['label']} · {x['host']}" for x in docs].index(pick_doc)]
                    data = sources.download_pdf(d["url"])
                    ss.pdf_pages, ss.pdf_hash = prospectus.read_pdf_pages(data), hashlib.sha256(data).hexdigest()
                    ss.extraction = prospectus.read_document(ss.pdf_pages, client=client)
            except Exception as e:
                st.error(f"Could not get or read the document: {e}")
    up = st.file_uploader("…or upload the offer document PDF yourself", type=["pdf"])
    if up is not None:
        data = up.getvalue()
        h = hashlib.sha256(data).hexdigest()
        if ss.get("pdf_hash") != h:
            with st.spinner("Reading PDF (large documents can take a minute)…"):
                ss.pdf_pages, ss.pdf_hash, ss.extraction = prospectus.read_pdf_pages(data), h, None
        pages = ss.pdf_pages
        chars = sum(len(p) for p in pages)
        st.caption(f"{len(pages)} pages, {chars:,} characters of text" + ("" if chars > 2000 else " ⚠️ almost no text: this looks like a scanned PDF; extraction needs a text-based PDF."))
        if st.button("Read key facts", help="Table values are read by rule. With an API key the AI also fills other fields."):
            try:
                with st.spinner("Selecting relevant pages and extracting…"):
                    ss.extraction = prospectus.read_document(pages, client=client)
            except Exception as e:
                st.error(f"Extraction failed: {e}")
    ex = ss.get("extraction")
    if ex:
        st.write(f"{len(ex['fields'])} values found in {ex['total_pages']} pages" + (f" (AI read {len(ex['pages_used'])} selected pages)" if ex.get("llm") else " (rule-based only; add an API key to also fill other fields)") + ". **Check the quotes before applying.**")
        for m in ex.get("notes", []):
            st.caption("ℹ️ " + m)
        for k, c in ex.get("conflicts", {}).items():
            st.warning(f"The AI read {k} as {c['document']} but the document's own table gives {c['other_source']}. The table value was kept.")
        st.caption("✅ verified = the quote is on that page and the number is in it · 🧮 computed = derived, check the arithmetic · ❓ unsure · ❌ failed = the document text does not back it up (do not apply)")
        for m in ex.get("warnings", []):
            st.warning(m)
        ICON = {"verified": "✅ verified", "computed": "🧮 computed", "unsure": "❓ unsure", "failed": "❌ failed"}
        df = pd.DataFrame([{"Apply": ex["status"][k]["status"] == "verified", "Status": ICON[ex["status"][k]["status"]] + (f" · {ex['status'][k]['reason']}" if ex["status"][k]["status"] in ("failed", "computed") else ""), "Field": k, "Label": FIELD_BY_KEY[k].label, "Value": v,
                            "Page": (ex["evidence"].get(k) or {}).get("page"), "Quote": (ex["evidence"].get(k) or {}).get("quote", ""),
                            "Note": (ex["evidence"].get(k) or {}).get("note", "")} for k, v in ex["fields"].items()])
        edited = st.data_editor(df, hide_index=True, width="stretch", disabled=["Status", "Field", "Label", "Page", "Quote", "Note"], key="extract_editor")
        if ex["rejected"]:
            st.caption("Rejected as invalid: " + ", ".join(f"{k} ({v})" for k, v in ex["rejected"].items()))
        if st.button("Apply selected"):
            sel = {r["Field"]: r["Value"] for _, r in edited.iterrows() if r["Apply"]}
            apply_updates(sel)
            ss.flash = [("sub", {"fields": sel, "notes": []})]
            st.rerun()

    st.divider()
    st.markdown("#### 6 · Market buzz")
    st.caption("Automatic: broker & member reviews from the IPO page, plus stance and volume of news headlines. Reddit and X/Twitter can't be read without your own API access, so paste posts / tweets / comments below (one per line) and they are scored the same way.")
    pasted = st.text_area("Posts to include (optional)", key="buzz_paste", height=110)
    bc = st.text_input("Company name", value=ss.ipo.get("name", ""), key=f"buzz_company_{ss.ipo.get('name', '')}")
    if st.button("Scan buzz", disabled=not bc.strip()):
        try:
            with st.spinner("Scanning…"):
                ss.buzz_result = buzz.scan_buzz(bc, reviews=ss.get("reviews"), pasted_text=pasted)
        except Exception as e:
            st.error(f"Buzz scan failed: {e}")
    br = ss.get("buzz_result")
    if br:
        m1, m2, m3 = st.columns(3)
        m1.metric("Attention (0-10)", br["volume"])
        m2.metric("Net sentiment (-100..+100)", "n/a" if br["sentiment"] is None else br["sentiment"])
        m3.metric("Opinions used", br["n_opinions"])
        st.caption(f"From: brokers {br['parts']['brokers']}, members {br['parts']['members']}, headlines {br['parts']['headlines']}, pasted {br['parts']['pasted']}. {br['caveat']}")
        if br["headlines"]:
            st.dataframe(pd.DataFrame([{"Date": h["date"], "Source": h["source"], "Headline": h["title"], "Stance": {1.0: "bullish", 0.5: "mildly bullish", 0.0: "neutral", -1.0: "bearish"}.get(h["stance"], "")} for h in br["headlines"][:40]]),
                         hide_index=True, width="stretch")
        if st.button("Apply buzz to the score"):
            upd = {"buzz_volume": br["volume"]}
            if br["sentiment"] is not None:
                upd["buzz_sentiment"] = br["sentiment"]
            apply_updates(upd)
            ss.flash = [("sub", {"fields": upd, "notes": []})]
            st.rerun()


# ============================== My IPOs
def inr(x, signed=False):
    if x is None:
        return "—"
    sign = ("+" if x > 0 else "−" if x < 0 else "") if signed else ("−" if x < 0 else "")
    return f"{sign}₹{abs(x):,.0f}"


def pct_txt(x, signed=False):
    return "—" if x is None else (f"{x:+.1f}%" if signed else f"{x:.1f}%")


with t_my:
    st.subheader("My IPOs")
    st.caption("IPOs you applied to (mainboard only). Edit everything directly in the table below, then press **Save changes**. Add the allotment and listing result afterwards to see how the app's call "
               "and your forecast compared with reality. All money figures are before income tax.")
    if ss.get("my_msg"):
        st.success(ss.pop("my_msg"))
    ss.setdefault("my_editor_v", 0)
    if ss.get("my_orig_v") != ss.my_editor_v:  # a frozen copy of what the table shows, so "edit, then save" always lines up with what you saw
        ss.my_orig, ss.my_orig_v = store.list_my_ipos(), ss.my_editor_v
    orig = ss.my_orig
    my_rows = store.list_my_ipos()
    sm = ledger.summary(my_rows)
    c = st.columns(6)
    c[0].metric("IPOs applied", sm["applied"])
    c[1].metric("Allotted", sm["allotted"], f"{sm['allotment_rate']:.0%} of decided" if sm["allotment_rate"] is not None else None, delta_color="off")
    c[2].metric("Net profit", inr(sm["total_net_profit"], True))
    c[3].metric("Return on money used", pct_txt(sm["return_on_money_pct"], True))
    c[4].metric("Avg listing gain", pct_txt(sm["avg_listing_gain_pct"], True))
    c[5].metric("App's calls right", f"{sm['calls_right']} of {sm['calls_rated']}" if sm["calls_rated"] else "—")
    if sm["applied"] and sm["calls_rated"] < 8:
        st.caption("⚠️ Very few results so far: treat hit rate and averages as anecdotes, not proof.")

    # ---------------------------------------------------------------- the editable table
    st.markdown("#### Your applied IPOs")
    st.caption("Double-click a cell to edit. Add an IPO with the **＋** row at the bottom; remove one by ticking its row and pressing Delete. Grey columns are calculated. "
               "Leave **Shares sold** blank if you sold everything you were allotted; leave **Sell price** blank to assume the listing price.")

    def _d(v):
        try:
            return dt.date.fromisoformat(v) if v else None
        except ValueError:
            return None
    COMPUTED = ["Money blocked ₹", "Actual %", "Off by (pp)", "Net profit ₹", "Status", "App right?"]
    recs = []
    for r_ in orig:
        d_ = ledger.derive(r_)
        rec = {lbl: (_d(r_.get(f)) if f == "applied_on" else r_.get(f)) for lbl, f in ledger.EDIT_COLUMNS}
        rec.update({"Money blocked ₹": d_["money_blocked"], "Actual %": d_["listing_gain_pct"], "Off by (pp)": d_["prediction_error_pct"], "Net profit ₹": d_["net_profit"],
                    "Status": d_["status"], "App right?": "" if d_["call_right"] is None else ("✅" if d_["call_right"] else "❌")})
        recs.append(rec)
    cols_order = [lbl for lbl, _ in ledger.EDIT_COLUMNS] + COMPUTED
    ed_df = pd.DataFrame(recs, columns=cols_order)
    for col_ in ("Lots applied", "Lot size", "Issue price ₹", "Predicted %", "Shares allotted", "Listing price ₹", "Shares sold", "Sell price ₹", "Charges ₹", "Money blocked ₹", "Actual %", "Off by (pp)", "Net profit ₹"):
        ed_df[col_] = pd.to_numeric(ed_df[col_], errors="coerce")
    cfg_ = {
        "IPO": st.column_config.TextColumn("IPO", required=True, width="medium"),
        "Applied on": st.column_config.DateColumn("Applied on", format="YYYY-MM-DD"),
        "Lots applied": st.column_config.NumberColumn("Lots applied", min_value=1, step=1, format="%d"),
        "Lot size": st.column_config.NumberColumn("Lot size", min_value=1, step=1, format="%d", help="Shares per lot"),
        "Issue price ₹": st.column_config.NumberColumn("Issue price ₹", min_value=0.0, step=1.0, format="%.2f", help="The final price, once announced (the upper band until then)"),
        "Predicted %": st.column_config.NumberColumn("Predicted %", step=0.5, format="%.1f", help="Your forecast of the listing gain"),
        "App said": st.column_config.SelectboxColumn("App said", options=list(ledger.VERDICTS), help="The app's listing-day verdict when you decided. Changing it replaces what was recorded."),
        "Shares allotted": st.column_config.NumberColumn("Shares allotted", min_value=0, step=1, format="%d", help="Blank until you know; 0 if not allotted"),
        "Listing price ₹": st.column_config.NumberColumn("Listing price ₹", min_value=0.0, step=1.0, format="%.2f", help="The price it listed at (NSE open)"),
        "Shares sold": st.column_config.NumberColumn("Shares sold", min_value=0, step=1, format="%d", help="Blank = everything allotted"),
        "Sell price ₹": st.column_config.NumberColumn("Sell price ₹", min_value=0.0, step=1.0, format="%.2f", help="Blank = the listing price"),
        "Charges ₹": st.column_config.NumberColumn("Charges ₹", min_value=0.0, step=1.0, format="%.2f", help="Brokerage, DP charges, STT. Profit is before income tax."),
        "Notes": st.column_config.TextColumn("Notes", width="large"),
        "Money blocked ₹": st.column_config.NumberColumn("Money blocked ₹", format="₹%,.0f", help="Lots × lot size × issue price: what the application froze"),
        "Actual %": st.column_config.NumberColumn("Actual %", format="%+.1f%%"), "Off by (pp)": st.column_config.NumberColumn("Off by (pp)", format="%+.1f"),
        "Net profit ₹": st.column_config.NumberColumn("Net profit ₹", format="₹%+,.0f")}
    edited_df = st.data_editor(ed_df, key=f"my_editor_{ss.my_editor_v}", hide_index=True, num_rows="dynamic", width="stretch", column_config=cfg_, disabled=COMPUTED)
    label2field = {lbl: f for lbl, f in ledger.EDIT_COLUMNS}
    edited = {int(i): {label2field[lbl]: row[lbl] for lbl in label2field} for i, row in edited_df.iterrows()}
    plan = ledger.plan_changes(orig, edited)
    n_added = len([i for i in edited if i >= len(orig) and edited[i].get("name")])
    n_changed = len(plan["save"]) - n_added
    dirty = bool(plan["save"] or plan["delete"])
    if plan["errors"]:
        st.error("Fix these before saving:\n\n" + "\n".join(f"- {e}" for e in plan["errors"]))
    elif dirty:
        st.info(f"Unsaved changes: {max(n_changed, 0)} edited, {n_added} added, {len(plan['delete'])} removed" + (f", {len(plan['renames'])} renamed" if plan["renames"] else "") + ".")
    sv1, sv2, sv3 = st.columns([1, 1, 3])
    confirm_del = False
    if plan["delete"]:
        confirm_del = sv3.checkbox(f"Yes, delete {len(plan['delete'])} entr{'y' if len(plan['delete']) == 1 else 'ies'}: " + ", ".join(plan["delete"][:4]) + ("…" if len(plan["delete"]) > 4 else ""), key=f"my_confirm_del_{ss.my_editor_v}")
    if sv1.button("💾 Save changes", type="primary", disabled=(not dirty) or bool(plan["errors"]) or (bool(plan["delete"]) and not confirm_del)):
        try:
            for old, new in plan["renames"]:
                store.rename_my_ipo(old, new)
            for row_ in plan["save"]:
                store.save_my_ipo(row_)
                gain_ = ledger.derive(row_)["listing_gain_pct"]
                if gain_ is not None and store.get_snapshot(row_["name"]):  # feeds the Track record (score vs GMP) without erasing later returns
                    o_ = store.get_outcome(row_["name"]) or {}
                    store.save_outcome(row_["name"], listing_gain_pct=gain_, ret_30d=o_.get("ret_30d"), ret_180d=o_.get("ret_180d"), applied=True, notes=o_.get("notes") or "from My IPOs")
            for nm_ in plan["delete"]:
                store.delete_my_ipo(nm_)
            ss.my_msg = f"Saved: {len(plan['save'])} added or edited, {len(plan['delete'])} deleted."
            ss.my_editor_v += 1
            st.rerun()
        except ValueError as e:
            st.error(str(e))
    if sv2.button("↩ Discard edits / reload", disabled=False):
        ss.my_editor_v += 1
        st.rerun()

    # ---------------------------------------------------------------- one-click helpers (act on one saved entry)
    if orig:
        st.markdown("#### Quick actions")
        st.caption("These save straight away, so save any table edits first." if not dirty else "⚠️ You have unsaved table edits: save or discard them before using these.")
        qa1, qa2 = st.columns([2, 3])
        pick_ = qa1.selectbox("IPO", [r_["name"] for r_ in orig], key="my_qa_pick", disabled=dirty)
        cur_ = store.get_my_ipo(pick_) if pick_ else None
        bq = st.columns(4)
        over_ = qa2.checkbox("Overwrite values that are already filled in", value=False, key="my_qa_over", disabled=dirty)

        def _apply(row2, msg):
            store.save_my_ipo(row2)
            ss.my_msg, ss.my_editor_v = msg, ss.my_editor_v + 1
            st.rerun()
        if cur_ is not None:
            if bq[0].button("🔎 Fill from Chittorgarh", disabled=dirty, help="Reads this IPO's public page: final issue price, lot size and, once listed, the NSE listing price."):
                try:
                    with st.spinner("Reading the IPO's page…"):
                        info_ = ledger.lookup(pick_)
                    if info_.get("board") == "SME":
                        st.error("That is an SME IPO; this ledger is for mainboard IPOs only.")
                    else:
                        new_, ch_ = ledger.fill_from_listing(cur_, info_, overwrite=over_)
                        if not ch_:
                            st.info("Nothing to fill in: the values on the page match yours or yours are already set (tick “Overwrite” to replace them)." + ("" if info_["listed"] else " This IPO has not listed yet, so there is no listing price."))
                        else:
                            _apply(new_, "Filled from Chittorgarh: " + "; ".join(ch_) + ("" if info_["price_is_final"] or "issue price" not in "; ".join(ch_) else " (the issue price is the upper band until the final price is announced)."))
                except ValueError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Could not read the page: {type(e).__name__}: {e}")
            if bq[1].button("✖ Not allotted", disabled=dirty):
                _apply(ledger.mark_not_allotted(cur_), f"{pick_}: marked as not allotted.")
            if bq[2].button("✔ All lots allotted", disabled=dirty):
                try:
                    _apply(ledger.mark_all_allotted(cur_), f"{pick_}: all applied lots allotted.")
                except ValueError as e:
                    st.error(str(e))
            if bq[3].button("💰 Sold at listing price", disabled=dirty):
                try:
                    _apply(ledger.sold_at_listing(cur_), f"{pick_}: everything sold at the listing price.")
                except ValueError as e:
                    st.error(str(e))

    # ---------------------------------------------------------------- add by name (reads the IPO's page)
    st.markdown("#### Add an IPO by name")
    ad1, ad2 = st.columns([4, 1])
    look = ad1.text_input("Name or link: its price, lot size and (if listed) listing price are filled in for you", key="my_lookup", label_visibility="visible")
    if ad2.button("Look up and add", disabled=not look or dirty, width="stretch"):
        try:
            with st.spinner("Reading the IPO's page…"):
                info_ = ledger.lookup(look)
            nm_ = info_.get("name") or look.strip()
            if info_.get("board") == "SME":
                st.error(f"{nm_} is an SME IPO. This ledger is for mainboard IPOs only.")
            elif any(r_["name"].casefold() == nm_.casefold() for r_ in my_rows):
                st.warning(f"{nm_} is already in your list: edit it in the table.")
            else:
                store.save_my_ipo({"name": nm_, "applied_on": dt.date.today().isoformat(), "board": info_.get("board") or "Mainboard", "lots_applied": 1, "lot_size": info_.get("lot_size"),
                                   "issue_price": info_.get("issue_price"), "listing_price": info_.get("listing_price")})
                ss.my_msg, ss.my_editor_v = f"Added {nm_}. Adjust the lots, allotment and anything else in the table.", ss.my_editor_v + 1
                st.rerun()
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Could not read the page: {type(e).__name__}: {e}")

    # ---------------------------------------------------------------- results
    if my_rows:
        ds = [ledger.derive(r) for r in my_rows]
        g1, g2 = st.columns(2)
        pr = [d for d in ds if d["net_profit"] is not None]
        if pr:
            fig = go.Figure(go.Bar(x=[d["name"] for d in pr], y=[d["net_profit"] for d in pr],
                                   marker_color=["#2e8b57" if d["net_profit"] >= 0 else "#c0392b" for d in pr], hovertemplate="%{x}: ₹%{y:,.0f}<extra></extra>"))
            fig.update_layout(title="Net profit per IPO (₹)", height=300, margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="rgba(0,0,0,0)")
            g1.plotly_chart(fig, width="stretch")
        pa = [d for d in ds if d["listing_gain_pct"] is not None and d.get("predicted_gain_pct") is not None]
        if pa:
            fig = go.Figure([go.Bar(name="Predicted", x=[d["name"] for d in pa], y=[d["predicted_gain_pct"] for d in pa], marker_color="#4c78a8"),
                             go.Bar(name="Actual", x=[d["name"] for d in pa], y=[d["listing_gain_pct"] for d in pa], marker_color="#f58518")])
            fig.update_layout(title="Listing gain %: predicted vs actual", barmode="group", height=300, margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="rgba(0,0,0,0)")
            g2.plotly_chart(fig, width="stretch")
        if sm["best"]:
            st.caption(f"Best: {sm['best'][0]} ({inr(sm['best'][1], True)}) · Worst: {sm['worst'][0]} ({inr(sm['worst'][1], True)})")
        csv_ = pd.DataFrame([{**{lbl: r_.get(f) for lbl, f in ledger.EDIT_COLUMNS}, "Actual %": ledger.derive(r_)["listing_gain_pct"], "Net profit ₹": ledger.derive(r_)["net_profit"],
                              "Status": ledger.derive(r_)["status"]} for r_ in my_rows])
        st.download_button("Download my IPO ledger (CSV)", csv_.to_csv(index=False).encode("utf-8"), "my_ipos.csv", "text/csv")
        st.caption("Predicted % = pre-filled when you recorded the decision: the app's forecast if one is fitted (🧪 Backtest), otherwise the grey-market premium; edit it to your own view if you prefer. "
                   "The app gives a verdict and a score, not a percentage. “Off by” = actual minus predicted, in percentage points.")
    else:
        st.info("Nothing here yet. Press “📌 I applied to this IPO” under a verdict in Quick check, add one with the **＋** row above, or look one up by name below.")

# ============================== Backtest
with t_bt:
    st.subheader("Backtest on past IPOs")
    st.caption("Upload a CSV of past IPOs that you got from a source you are entitled to use. Nothing is fetched from the internet. "
               "Each IPO is scored as of “bidding closed, before listing” using only pre-listing columns; the listing price and gain are used only to check the score.")
    tpl = Path(__file__).parent / "docs" / "backtest_template.csv"
    if tpl.exists():
        st.download_button("Download the CSV template (3 made-up rows)", tpl.read_bytes(), "backtest_template.csv", "text/csv")
    up = st.file_uploader("CSV of past IPOs (you can select several files covering different periods)", type=["csv"], key="bt_csv", accept_multiple_files=True)
    if up:
        try:
            raw_bt = backtest.combine([pd.read_csv(f, sep=None, engine="python", encoding="utf-8-sig", encoding_errors="replace") for f in up])
        except Exception as e:
            raw_bt = None
            st.error(f"Could not read that file as a CSV: {e}")
        if raw_bt is not None:
            st.caption(f"{len(raw_bt):,} rows, {len(raw_bt.columns)} columns")
            auto = backtest.detect_mapping(raw_bt.columns)
            opts = ["— none —"] + list(raw_bt.columns)
            chosen = {}
            with st.expander("Column mapping: check it before running", expanded=not {"issue_price", "listing_price"} <= set(auto) and "listing_gain_pct" not in auto):
                st.caption("Detected automatically. Fix anything wrong. You need either a listing-gain column, or both issue price and listing price.")
                mc = st.columns(3)
                for i, canon in enumerate(backtest.ALIASES):
                    kind = "answer key" if canon in backtest.ANSWER_KEY else ("id" if canon in ("name", "listing_date", "board") else "input")
                    pick = mc[i % 3].selectbox(f"{canon} ({kind})", opts, index=opts.index(auto[canon]) if canon in auto else 0, key=f"bt_map_{canon}")
                    if pick != "— none —":
                        chosen[canon] = pick
            up_px = st.file_uploader("Later prices (optional): a file with each IPO's name and its price after 3 months, 6 months and/or 1 year. Enables the hold forecast and the long-term test",
                                     type=["csv", "xlsx"], key="bt_px", accept_multiple_files=True)
            allow_est = st.checkbox("The prices file is labelled as estimates or model output: use it anyway", value=False, key="bt_allow_est",
                                    help="Only needed if the file says its prices are approximate or modelled. Anything fitted on such prices is labelled as based on estimates.")
            o1, o2, o3 = st.columns(3)
            inc_sme = o1.checkbox("Include SME IPOs", value=False, help="Off by default: mainboard only.")
            tfrac = o2.slider("Share of the oldest IPOs used for learning", 0.4, 0.8, 0.6, 0.05, help="The rest (the newest) is held out and never used to tune anything.")
            do_tune = o3.checkbox("Also suggest weight changes", value=False, help="Learned on the older IPOs only, then checked on the newer ones. Never applied automatically.")
            if st.button("▶ Run backtest", type="primary"):
                try:
                    with st.spinner("Scoring every IPO…"):
                        df_bt, rep_bt = backtest.load(raw_bt, chosen, include_sme=inc_sme)
                        if len(df_bt) < 8:
                            raise ValueError(f"Only {len(df_bt)} usable IPOs after filtering; need at least 8.")
                        ss.bt_prices = None
                        if up_px:
                            frames_ = [t_ for f_ in up_px for t_ in backtest.read_price_tables(f_, f_.name)]
                            if not frames_:
                                raise ValueError("Could not find a table with a name column and later prices in the prices file(s).")
                            df_bt, ss.bt_prices = backtest.attach_prices(df_bt, pd.concat(frames_, ignore_index=True, sort=False), allow_estimates=allow_est)
                        sc_bt = backtest.score_frame(df_bt)
                        ss.bt_result = (backtest.evaluate(sc_bt, train_frac=tfrac, tune=do_tune), rep_bt, sc_bt)
                except ValueError as e:
                    ss.bt_result = None
                    st.error(str(e))
    if ss.get("bt_result"):
        res_bt, rep_bt, sc_bt = ss.bt_result
        st.markdown("#### Conclusions")
        for t_ in res_bt["verdict_text"]:
            st.markdown(f"- {t_}")
        for n_ in rep_bt.notes:
            st.warning(n_)
        m_ = st.columns(5)
        m_[0].metric("IPOs scored", res_bt["n"])
        m_[1].metric("Score vs gain (rank corr)", "—" if res_bt["rank_corr"] is None else f"{res_bt['rank_corr']:+.2f}",
                     None if not res_bt["rank_corr_ci"] else f"95%: {res_bt['rank_corr_ci'][0]:+.2f} to {res_bt['rank_corr_ci'][1]:+.2f}", delta_color="off")
        m_[2].metric("Newest, held out", "—" if res_bt["test"].get("rank_corr") is None else f"{res_bt['test']['rank_corr']:+.2f}", f"n={res_bt['test']['n']}", delta_color="off")
        m_[3].metric("Avg listing gain (all)", "—" if not res_bt["base_rate"]["n"] else f"{res_bt['base_rate']['mean_gain']:+.1f}%")
        m_[4].metric("Gained at all", "—" if not res_bt["base_rate"]["n"] else f"{res_bt['base_rate']['pct_positive']:.0f}%")
        if res_bt["avg_coverage"] is not None and res_bt["avg_coverage"] < 0.5:
            st.caption(f"Data coverage averages {res_bt['avg_coverage']:.0%}: historical files usually lack GMP, buzz and your own views, so the scorer runs on less than it has live.")
        b1, b2 = st.columns(2)
        with b1:
            st.markdown("**Listing gain by score bucket**")
            st.dataframe(res_bt["buckets"], hide_index=True, width="stretch") if not res_bt["buckets"].empty else st.caption("Not enough data.")
        with b2:
            st.markdown("**Versus simple baselines** (rank correlation with listing gain)")
            st.dataframe(res_bt["baselines"], hide_index=True, width="stretch") if not res_bt["baselines"].empty else st.caption("Not enough data.")
        if not res_bt["verdicts"].empty:
            st.markdown("**Listing gain by the app's verdict**")
            st.dataframe(res_bt["verdicts"], hide_index=True, width="stretch")
        pts = sc_bt.dropna(subset=["score_raw", "listing_gain_pct"])
        if len(pts):
            fig = go.Figure(go.Scatter(x=pts["score_raw"], y=pts["listing_gain_pct"], mode="markers", text=pts["name"], marker=dict(size=7, color="#4c78a8", opacity=0.7),
                                       hovertemplate="%{text}<br>score %{x:.0f} → %{y:+.1f}%<extra></extra>"))
            fig.add_hline(y=0, line_dash="dot", line_color="#888")
            fig.update_layout(title="Score vs actual listing gain", xaxis_title="Listing-view score (from the data in the file)", yaxis_title="Listing gain %", height=340,
                              margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")
        if "tuning" in res_bt:
            tu = res_bt["tuning"]
            st.markdown("#### Suggested weight changes (not applied)")
            st.markdown(f"Held-out rank correlation: defaults **{tu['test_corr_default']:+.2f}** → suggested **{tu['test_corr_suggested']:+.2f}**. "
                        + ("✅ This held up on the newest IPOs." if tu["justified"] else "❌ **Not clearly better on the newest IPOs: do not adopt.**"))
            st.dataframe(pd.DataFrame({"category": list(tu["defaults"]), "default": list(tu["defaults"].values()), "suggested": list(tu["suggested"].values())}), hide_index=True, width="stretch")
            st.caption("To try them, enter the suggested numbers in the sidebar's Weights & thresholds panel (listing view). Re-run later on new data before trusting them.")
        st.markdown("#### Forecast of the listing gain in %")
        fcr = res_bt.get("forecast")
        if fcr:
            gmf_ = fcr.get("gmp_model")
            rows_ = ([("GMP-anchored forecast", gmf_["model"]), ("Raw GMP (same IPOs)", gmf_["gmp_raw"])] if gmf_ else []) + [("Pooled fallback (no GMP)", fcr["model"]), ("Just predict the average gain", fcr["mean_only"])] + ([("GMP as the forecast (all IPOs with one)", fcr["gmp"])] if fcr.get("gmp") else [])
            st.dataframe(pd.DataFrame([{"method": n_, "IPOs": a_["n"], "typical miss (pts)": round(a_["mae"], 1), "within ±3": f"{a_['within3']:.0f}%",
                                        "within ±5": f"{a_['within5']:.0f}%", "within ±10": f"{a_['within10']:.0f}%"} for n_, a_ in rows_]), hide_index=True, width="stretch")
            st.caption(f"Fitted on the oldest {fcr['train_n']} IPOs and measured on the newest {fcr['test_n']}. Listing gains in this file vary with a standard deviation of "
                       f"{fcr['spread_sd']:.1f} points: how close any forecast can get is limited by that scatter.")
        else:
            st.caption(f"Needs at least {backtest.MIN_ROWS_TO_FIT} IPOs to fit a forecast (and some left over to test it).")
        pr_ = ss.get("bt_prices")
        if pr_:
            st.markdown("#### Later prices and the long-term view")
            st.caption(f"Matched {pr_['matched']} of {pr_['rows']} IPOs by name ({len(pr_['unmatched'])} names in the prices file had no match). "
                       + (f"{pr_['future_blanked']} price(s) dated in the future were ignored. " if pr_["future_blanked"] else "")
                       + (f"⚠️ {pr_['estimated_rows']} matched rows carry ESTIMATED prices, so what follows describes that estimate, not the market." if pr_["estimated_rows"] else ""))
            hz_ = st.radio("Horizon", [h for h in backtest.HOLD_HORIZONS if f"post_{h}_pct" in sc_bt], format_func=lambda h: backtest.HOLD_LABELS[h], horizontal=True, key="bt_lt_h") if any(f"post_{h}_pct" in sc_bt for h in backtest.HOLD_HORIZONS) else None
            if hz_:
                st.markdown(backtest.long_term_markdown(backtest.long_term_report(sc_bt, hz_)))
        if res_bt["n"] >= backtest.MIN_ROWS_TO_FIT and st.button("Fit the forecast on this whole file and use it in Quick check"):
            try:
                mdl = backtest.fit_models(sc_bt)
                backtest.save_model(mdl)
                gmod = mdl.get("gmp_model")
                st.success((f"Saved. GMP-anchored model (used whenever a GMP is entered): {gmod['n_train']} IPOs, typical miss {gmod['oof']['mae']:.1f} points, within ±3 {gmod['oof']['within3']:.0f}% "
                            f"(raw GMP: {gmod['baseline_gmp']['mae']:.1f}). " if gmod else "No GMP column with enough rows, so only the pooled fallback was fitted. ")
                           + f"Pooled fallback: {mdl['n_train']} IPOs, typical miss {mdl['oof']['mae']:.1f}. All measured on rows the fit had not seen. "
                           + (f"Hold forecasts fitted for {', '.join(backtest.HOLD_LABELS[h] for h in mdl['hold_models'])}. " if mdl.get("hold_models") else "")
                           + "Reload the page to see it in Quick check.")
            except ValueError as e:
                st.error(str(e))
        st.download_button("Download this report (.md)", backtest.to_markdown(res_bt, rep_bt).encode("utf-8"), "backtest_report.md", "text/markdown")

# ============================== Track record
with t_track:
    st.markdown("#### Is your scorer actually better than GMP?")
    st.caption("Lock a snapshot before each listing (Scorecard tab), then record what happened here. Only IPOs with a locked snapshot count, so you can't fit the model to hindsight.")
    snap_names = store.snapshot_names()
    if snap_names:
        with st.form("outcome"):
            nm = st.selectbox("IPO", snap_names)
            o1, o2, o3 = st.columns(3)
            g = o1.number_input("Listing-day gain (%)", value=None, step=0.5, format="%g", help="Listing price vs issue price")
            r30 = o2.number_input("Return after ~30 days (%)", value=None, step=0.5, format="%g")
            r180 = o3.number_input("Return after ~180 days (%)", value=None, step=0.5, format="%g")
            ap = st.checkbox("I applied")
            note = st.text_input("Notes")
            if st.form_submit_button("Save outcome"):
                store.save_outcome(nm, g, r30, r180, ap, note)
                st.toast("Outcome saved")
                st.rerun()
    else:
        st.info("No snapshots yet. Score an IPO, then press **Lock decision snapshot** on the Scorecard tab.")
    df = store.calibration_frame()
    rep = store.calibration_report(df)
    if rep["n"] == 0:
        st.caption("No closed IPOs with both a snapshot and an outcome yet.")
    else:
        if rep["warning"]:
            st.warning(rep["warning"])

        def fmt(x, pct=False):
            return "n/a" if x is None else (f"{x:.0%}" if pct else f"{x:+.2f}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Closed IPOs tracked", rep["n"])
        m2.metric("Model rank-corr with listing gain", fmt(rep["score_vs_listing_gain_rank_corr"]))
        m3.metric("GMP rank-corr with listing gain", fmt(rep["gmp_vs_listing_gain_rank_corr"]))
        m4.metric("APPLY/LEAN hit rate (gain > 0)", fmt(rep.get("apply_hit_rate"), True))
        st.caption(f"Avg listing gain when model said APPLY/LEAN: {rep.get('apply_avg_gain') if rep.get('apply_avg_gain') is not None else 'n/a'} · "
                   f"when NEUTRAL/AVOID: {rep.get('avoid_avg_gain') if rep.get('avoid_avg_gain') is not None else 'n/a'} · GMP sign accuracy: {fmt(rep.get('gmp_sign_accuracy'), True)}. "
                   "Rank-corr: +1 = perfect ordering, 0 = no signal.")
        sc = go.Figure()
        sc.add_trace(go.Scatter(x=df["listing_score"], y=df["listing_gain_pct"], mode="markers+text", text=df["name"], textposition="top center", name="Model listing score", marker=dict(size=10, color="#3b6fb6")))
        sc.update_layout(height=340, xaxis_title="Model listing score", yaxis_title="Actual listing gain (%)", margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(sc, width="stretch")
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), "ipo_track_record.csv", "text/csv")
