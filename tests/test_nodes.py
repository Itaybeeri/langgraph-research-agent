"""Unit tests for the individual nodes, with the LLM and web search mocked.

These prove the node logic in isolation -- no network, no API keys, no cost --
and run in milliseconds.
"""

from __future__ import annotations

import pytest

from research_agent import nodes
from research_agent.nodes import Assessment, Plan


class FakeStructuredLLM:
    """Stands in for ``_llm().with_structured_output(Schema)``: its ``invoke``
    returns a preset schema instance."""

    def __init__(self, response):
        self._response = response

    def invoke(self, _messages):
        return self._response


class FakeLLM:
    """Stands in for ``_llm()``.

    ``with_structured_output`` returns a FakeStructuredLLM yielding the next
    queued structured response; a plain ``invoke`` returns the next queued
    text as a message-like object.
    """

    def __init__(self, structured=None, text=None):
        self._structured = list(structured or [])
        self._text = list(text or [])

    def with_structured_output(self, _schema):
        return FakeStructuredLLM(self._structured.pop(0))

    def invoke(self, _messages):
        class _Msg:
            content = self._text.pop(0) if self._text else ""

        return _Msg()


@pytest.fixture
def patch_search(monkeypatch):
    """Replace the real web search with a deterministic stub."""

    def fake_search(query, max_results=3):
        return [{"title": f"Result for {query}", "url": "http://ex/1", "content": "..."}]

    monkeypatch.setattr(nodes, "web_search", fake_search)
    return fake_search


def test_plan_node_produces_sub_queries(monkeypatch):
    monkeypatch.setattr(
        nodes, "_llm", lambda: FakeLLM(structured=[Plan(sub_queries=["a", "b", "c"])])
    )
    update = nodes.plan_node({"question": "why is the sky blue?"})
    assert update["sub_queries"] == ["a", "b", "c"]
    assert update["iterations"] == 1


def test_plan_node_caps_at_four_queries(monkeypatch):
    monkeypatch.setattr(
        nodes,
        "_llm",
        lambda: FakeLLM(structured=[Plan(sub_queries=["1", "2", "3", "4", "5"])]),
    )
    update = nodes.plan_node({"question": "q"})
    assert len(update["sub_queries"]) == 4


def test_search_node_tags_results_with_query(patch_search):
    update = nodes.search_node({"query": "photons"})
    assert update["search_results"][0]["query"] == "photons"
    assert "Result for photons" in update["search_results"][0]["title"]


def test_reason_node_increments_iterations(monkeypatch):
    monkeypatch.setattr(
        nodes,
        "_llm",
        lambda: FakeLLM(structured=[Assessment(have_enough=True, refined_queries=[])]),
    )
    update = nodes.reason_node(
        {"question": "q", "search_results": [], "iterations": 1}
    )
    assert update["have_enough"] is True
    assert update["iterations"] == 2


def test_write_node_returns_answer(monkeypatch):
    monkeypatch.setattr(nodes, "_llm", lambda: FakeLLM(text=["The final answer."]))
    update = nodes.write_node({"question": "q", "search_results": []})
    assert update["answer"] == "The final answer."


def test_fan_out_creates_one_send_per_query():
    sends = nodes.fan_out_searches({"sub_queries": ["x", "y"]})
    assert len(sends) == 2
    assert all(s.node == "search" for s in sends)
    assert [s.arg["query"] for s in sends] == ["x", "y"]


def test_route_after_reason_writes_when_enough():
    assert nodes.route_after_reason({"have_enough": True, "iterations": 2}) == "write"


def test_route_after_reason_loops_when_not_enough():
    result = nodes.route_after_reason(
        {"have_enough": False, "iterations": 2, "sub_queries": ["more"]}
    )
    assert isinstance(result, list)
    assert result[0].arg["query"] == "more"


def test_route_after_reason_stops_at_max_iterations(monkeypatch):
    monkeypatch.setattr(nodes, "MAX_ITERATIONS", 3)
    # iterations already past the cap -> must write even without enough info.
    assert (
        nodes.route_after_reason(
            {"have_enough": False, "iterations": 4, "sub_queries": ["x"]}
        )
        == "write"
    )
