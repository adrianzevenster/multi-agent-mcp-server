"""
Regression tests for the ToolCallingAgent guard paths.

Every exit path the event log names (final, final_fallback, final_forced,
final_typeless_json, final_empty_coerced, fastpaths) should stay pinned
here; these guards exist because each one fixed an observed failure.
"""
from __future__ import annotations

import json

import pytest

from app.agents.tool_calling_agent import ToolCallingAgent
from app.mcp.tool_registry import ToolRegistry
from app.mcp.tool_types import Tool


class FakeOllama:
    """Returns scripted responses; records every prompt it is given."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, prompt, system=None):
        self.calls.append({"prompt": prompt, "system": system})
        if not self.responses:
            raise AssertionError("LLM called more times than scripted")
        return self.responses.pop(0)


RAG_HITS = [
    {
        "doc_id": "fastfinance_product",
        "chunk_id": "ff_sme_001",
        "text": "Purpose: support working capital needs for SMEs.",
        "score": 0.9,
        "metadata": {"brand": "Fast Finance"},
    }
]


def default_tools(rag_hits=None):
    hits = RAG_HITS if rag_hits is None else rag_hits
    return [
        Tool(
            name="ping",
            description="health",
            schema={"type": "object", "properties": {}, "required": []},
            fn=lambda: {"ok": True, "ts": "2026-01-01T00:00:00+00:00"},
        ),
        Tool(
            name="add",
            description="add",
            schema={
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
            },
            fn=lambda a, b: {"a": a, "b": b, "sum": a + b},
        ),
        Tool(
            name="boom",
            description="always raises",
            schema={"type": "object", "properties": {}, "required": []},
            fn=lambda: (_ for _ in ()).throw(RuntimeError("kaput")),
        ),
        Tool(
            name="rag_search",
            description="search",
            schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            fn=lambda query, top_k=None, min_score=None, brand=None, country=None: hits,
        ),
    ]


def make_agent(responses, tools=None, max_steps=2):
    llm = FakeOllama(responses)
    agent = ToolCallingAgent(
        registry=ToolRegistry(tools or default_tools()),
        db=None,
        llm_provider="ollama",
        ollama=llm,
        max_steps=max_steps,
    )
    return agent, llm


# ---------------------------------------------------------------- final paths

def test_plain_final_returns_output():
    agent, llm = make_agent(['{"type":"final","output":"hello there"}'])
    _, out, tool_calls = agent.run("say hello", run_id=None, agent_name="default")
    assert out == "hello there"
    assert tool_calls == []
    assert len(llm.calls) == 1


def test_unparseable_response_falls_back_to_raw_text():
    agent, _ = make_agent(["plain prose with no braces"])
    _, out, tool_calls = agent.run("say hello", run_id=None, agent_name="default")
    assert out == "plain prose with no braces"
    assert tool_calls == []


def test_json_embedded_in_prose_is_extracted():
    agent, _ = make_agent(['Sure! {"type":"final","output":"extracted"} hope that helps'])
    _, out, _ = agent.run("say hello", run_id=None, agent_name="default")
    assert out == "extracted"


def test_empty_final_is_never_returned():
    agent, _ = make_agent(['{"type":"final","output":""}'])
    _, out, _ = agent.run("say hello", run_id=None, agent_name="default")
    assert out.strip() != ""


def test_typeless_sectioned_dict_is_coerced_to_final():
    sections = {"1) Reality Check": "Ship it.", "2) Principle Stack": "Done beats perfect."}
    agent, _ = make_agent([json.dumps(sections)])
    _, out, tool_calls = agent.run("coach me", run_id=None, agent_name="school_of_hard_knocks")
    assert json.loads(out) == sections
    assert tool_calls == []


def test_typeless_dict_with_output_key_is_coerced():
    agent, _ = make_agent(['{"output":"direct answer"}'])
    _, out, _ = agent.run("say hello", run_id=None, agent_name="default")
    assert out == "direct answer"


# ------------------------------------------------------------ tool-call loop

def test_tool_call_then_final():
    agent, llm = make_agent([
        '{"type":"tool_call","calls":[{"name":"add","args":{"a":1,"b":2}}]}',
        '{"type":"final","output":"the sum is 3"}',
    ])
    _, out, tool_calls = agent.run("add 1 and 2", run_id=None, agent_name="default")
    assert out == "the sum is 3"
    assert [t["name"] for t in tool_calls] == ["add"]
    assert tool_calls[0]["result"]["sum"] == 3
    assert "TOOL RESULTS" in llm.calls[1]["prompt"]


def test_multiple_calls_truncated_to_one():
    agent, _ = make_agent([
        '{"type":"tool_call","calls":[{"name":"add","args":{"a":1,"b":2}},{"name":"ping","args":{}}]}',
        '{"type":"final","output":"done"}',
    ])
    _, _, tool_calls = agent.run("add then ping", run_id=None, agent_name="default")
    assert [t["name"] for t in tool_calls] == ["add"]


def test_tool_call_after_results_is_force_finalized():
    agent, _ = make_agent([
        '{"type":"tool_call","calls":[{"name":"add","args":{"a":1,"b":2}}]}',
        '{"type":"tool_call","calls":[{"name":"add","args":{"a":3,"b":4}}]}',
    ])
    _, out, tool_calls = agent.run("keep adding", run_id=None, agent_name="default")
    # only the first call ran; the second was refused and finalized from its result
    assert [t["name"] for t in tool_calls] == ["add"]
    assert json.loads(out) == {"a": 1, "b": 2, "sum": 3}


def test_tool_error_is_reported_not_raised():
    agent, _ = make_agent([
        '{"type":"tool_call","calls":[{"name":"boom","args":{}}]}',
        '{"type":"final","output":"handled"}',
    ])
    _, out, tool_calls = agent.run("explode", run_id=None, agent_name="default")
    assert out == "handled"
    assert tool_calls[0]["error"] == "kaput"


def test_rag_search_query_is_overridden_with_user_message():
    agent, _ = make_agent([
        '{"type":"tool_call","calls":[{"name":"rag_search","args":{"query":"model reformulation"}}]}',
        '{"type":"final","output":"grounded answer"}',
    ])
    message = "what is the SME credit line for?"
    _, _, tool_calls = agent.run(message, run_id=None, agent_name="default")
    assert tool_calls[0]["args"]["query"] == message


# ------------------------------------------------------------ policy gating

def test_tools_disabled_agent_gets_reprompted_not_executed():
    agent, llm = make_agent([
        '{"type":"tool_call","calls":[{"name":"ping","args":{}}]}',
        '{"type":"final","output":"no tools used"}',
    ])
    _, out, tool_calls = agent.run("coach me", run_id=None, agent_name="school_of_hard_knocks")
    assert out == "no tools used"
    assert tool_calls == []
    assert "Tools are disabled" in llm.calls[1]["prompt"]


def test_tools_desc_excluded_for_disabled_agents():
    agent, llm = make_agent(['{"type":"final","output":"x"}'])
    agent.run("coach me", run_id=None, agent_name="school_of_hard_knocks")
    assert "TOOLS:" not in llm.calls[0]["prompt"]


# ---------------------------------------------------------------- fastpaths

def test_ping_fastpath_skips_llm():
    agent, llm = make_agent([])
    _, out, tool_calls = agent.run("ping", run_id=None, agent_name="default")
    assert tool_calls[0]["name"] == "ping"
    assert "2026-01-01" in out
    assert llm.calls == []


def test_fastfinance_ads_fastpath_valid_schema_passes():
    ad = {"headline": "Grow", "primary_text": "Funding options. T&Cs and eligibility apply.", "cta": "Learn More"}
    payload = {
        "brand": "Fast Finance",
        "product": "SME Credit Line",
        "channel": "META",
        "country": "NG",
        "audience": "SMEs",
        "objective": "leads",
        "ads": [ad, ad, ad],
        "compliance_notes": ["T&Cs and eligibility apply."],
    }
    final = json.dumps({"type": "final", "output": json.dumps(payload)})
    agent, _ = make_agent([final])
    _, out, tool_calls = agent.run("create ads for the SME credit line", run_id=None, agent_name="fastfinance")
    assert tool_calls[0]["name"] == "rag_search"
    assert json.loads(out)["ads"][0]["headline"] == "Grow"


def test_fastfinance_ads_fastpath_rejects_missing_disclaimer():
    ad = {"headline": "Grow", "primary_text": "no disclaimer here", "cta": "Go"}
    payload = {"brand": "Fast Finance", "ads": [ad, ad, ad]}
    final = json.dumps({"type": "final", "output": json.dumps(payload)})
    agent, _ = make_agent([final])
    _, out, _ = agent.run("create ads for the SME credit line", run_id=None, agent_name="fastfinance")
    assert out == "I couldn't complete the request."


# ------------------------------------------------------------------- helpers

def test_safe_parse_json_rejects_non_dicts():
    assert ToolCallingAgent._safe_parse_json("[1,2,3]") is None
    assert ToolCallingAgent._safe_parse_json("") is None
    assert ToolCallingAgent._safe_parse_json("no json at all") is None


def test_normalize_final_output_unwraps_ts():
    assert ToolCallingAgent._normalize_final_output({"ts": "T"}) == "T"
    assert ToolCallingAgent._normalize_final_output('{"ts": "T"}') == "T"


def test_typeless_final_detector():
    f = ToolCallingAgent._looks_like_type_less_final
    assert f({"1) A": "x", "2) B": "y"}) is True
    assert f({"output": "x"}) is True
    assert f({"type": "tool_call", "calls": []}) is False
    assert f({"calls": [1], "other": "x"}) is False
