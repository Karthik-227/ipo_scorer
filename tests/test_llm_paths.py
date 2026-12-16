"""LLM code paths tested with a scripted fake client (no network, no API key)."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from ipo import prospectus
from ipo.chat import ChatAgent, TOOLS, SYSTEM, next_questions, scorecard_summary
from ipo.schema import FIELD_BY_KEY


class FakeClient:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        return self.script.pop(0)


def text(t):
    return NS(type="text", text=t)


def tool(id_, name, inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


def resp(blocks, stop):
    return NS(content=blocks, stop_reason=stop)


def make(script):
    state: dict = {}
    agent = ChatAgent(lambda: state, state.update, client=FakeClient(script))
    return agent, state


def test_tool_loop_sets_fields_then_replies():
    agent, state = make([
        resp([text("Recording."), tool("t1", "set_fields", {"fields": {"industry_view": 8, "roce": "22.5", "bogus": 1, "moat_view": 99}})], "tool_use"),
        resp([text("Got it. How strong is the moat?")], "end_turn"),
    ])
    turn = agent.send([], "I like the industry, 8/10. ROCE is 22.5")
    assert state == {"industry_view": 8, "roce": 22.5}  # invalid values never reach state
    out = turn.events[0]["output"]
    assert set(out["rejected"]) == {"bogus", "moat_view"}
    assert turn.reply == "Got it. How strong is the moat?"
    # history round-trips: user, assistant(tool_use), user(tool_result), assistant(text)
    roles = [m["role"] for m in turn.history]
    assert roles == ["user", "assistant", "user", "assistant"]
    assert turn.history[2]["content"][0]["type"] == "tool_result"
    assert turn.history[2]["content"][0]["tool_use_id"] == "t1"
    assert turn.changed == {"industry_view": 8, "roce": 22.5}


def test_scorecard_tool_reports_engine_output_not_model_opinion():
    agent, state = make([
        resp([tool("a", "get_scorecard", {})], "tool_use"),
        resp([text("done")], "end_turn"),
    ])
    state.update(roce=25, debt_equity=0.1, industry_view=9)
    turn = agent.send([], "score it")
    out = turn.events[0]["output"]
    assert "horizons" in out and "long_term" in out["horizons"]
    assert out["horizons"]["long_term"]["verdict"] == "INSUFFICIENT DATA"  # little data -> says so
    assert out["horizons"]["long_term"]["most_valuable_missing_inputs"]


def test_tool_errors_are_returned_to_model_not_raised():
    agent, _ = make([
        resp([tool("x", "fetch_issue_page", {"url": "https://evil.example.com/"})], "tool_use"),
        resp([text("That site is not supported.")], "end_turn"),
    ])
    turn = agent.send([], "fetch this")
    assert turn.events[0]["ok"] is False and "chittorgarh" in turn.events[0]["output"]["error"].lower()
    assert turn.reply.startswith("That site")


def test_step_limit_prevents_infinite_tool_loops():
    loop = [resp([tool(str(i), "get_scorecard", {})], "tool_use") for i in range(30)]
    agent, _ = make(loop)
    turn = agent.send([], "go")
    assert len(agent.client.calls) == 10 and turn.reply


def test_no_client_raises_clear_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    agent = ChatAgent(lambda: {}, lambda d: None)
    with pytest.raises(RuntimeError):
        agent.send([], "hi")


def test_system_prompt_forbids_inventing_human_inputs_and_lists_every_field():
    assert "NEVER invent" in SYSTEM and "untrusted" in SYSTEM.lower()
    for k in FIELD_BY_KEY:
        assert f"- {k} (" in SYSTEM
    assert {t["name"] for t in TOOLS} >= {"set_fields", "get_scorecard", "scan_news", "fetch_market"}


def test_next_questions_without_llm():
    q = next_questions({}, "long_term", 3)
    assert len(q) == 3 and all("key" in x and x["key"] in FIELD_BY_KEY for x in q)


# ------------------------------------------------------------- prospectus


def _page(body):
    return body + (" filler text" * 40)


def test_select_pages_prefers_relevant_and_skips_toc():
    toc = "\n".join(f"The Offer ........ {i}" for i in range(40)) + "\n".join(f"Objects of the Offer ........ {i}" for i in range(10))
    pages = [_page("cover page"), toc, _page("THE OFFER Fresh Issue Offer for Sale Selling Shareholder"),
             _page("irrelevant narrative"), _page("Outstanding Litigation Criminal Proceedings Actions by regulatory authorities")]
    idx = prospectus.select_pages(pages)
    assert 1 not in idx and 2 in idx and 4 in idx and 3 not in idx and 0 not in idx


def test_extract_uses_forced_tool_and_validates_output():
    pages = [_page("THE OFFER Fresh Issue Offer for Sale Selling Shareholder"), _page("Basis for Offer Price Return on capital employed")]
    fake = FakeClient([NS(content=[NS(type="tool_use", id="1", name="record_extraction", input={
        "fields": {"roce": 22.5, "debt_equity": 0.4, "promoter_criminal_cases": 0, "industry_view": 9, "ofs_cr": -5},
        "evidence": {"roce": {"page": 2, "quote": "ROCE 22.5%"}}, "unsure": ["debt_equity"]})], stop_reason="tool_use")])
    r = prospectus.extract_with_claude(pages, client=fake)
    call = fake.calls[0]
    assert call["tool_choice"] == {"type": "tool", "name": "record_extraction"}
    # human-judgement fields and invalid values must not come through
    assert r["fields"] == {"roce": 22.5, "debt_equity": 0.4, "promoter_criminal_cases": 0}
    assert "ofs_cr" in r["rejected"] and r["evidence"]["roce"]["page"] == 2 and r["unsure"] == ["debt_equity"]
    # the schema offered to the model contains only prospectus-sourced fields
    props = call["tools"][0]["input_schema"]["properties"]["fields"]["properties"]
    assert "roce" in props and "industry_view" not in props and "gmp_pct" not in props


def test_extract_without_key_or_text_fails_clearly(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        prospectus.extract_with_claude(["x"])
    with pytest.raises(ValueError):
        prospectus.extract_with_claude(["short"], client=FakeClient([]))
