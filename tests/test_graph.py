"""End-to-end test of the compiled graph with everything mocked.

Verifies the full path -- plan -> parallel search -> reason -> (loop) -> write --
including the reason->search loop firing once before the agent answers.
"""

from __future__ import annotations

import pytest

from research_agent import nodes
from research_agent.graph import build_graph
from research_agent.nodes import Assessment, Plan


class ScriptedLLM:
    """One shared fake LLM for a whole run. Structured calls pop from a queue
    (plan, then each reason step); plain invoke pops from the text queue (write)."""

    def __init__(self, structured, text):
        self._structured = list(structured)
        self._text = list(text)

    def with_structured_output(self, _schema):
        response = self._structured.pop(0)

        class _S:
            def invoke(_self, _messages):
                return response

        return _S()

    def invoke(self, _messages):
        text = self._text.pop(0)

        class _Msg:
            content = text

        return _Msg()


@pytest.fixture
def mock_backend(monkeypatch):
    # Scripted so the agent searches, decides it needs more, searches again,
    # then writes -- exercising the loop.
    llm = ScriptedLLM(
        structured=[
            Plan(sub_queries=["q1", "q2"]),
            Assessment(have_enough=False, refined_queries=["q3"]),
            Assessment(have_enough=True, refined_queries=[]),
        ],
        text=["Synthesized answer [1].\n\nSources:\n[1] http://ex/1"],
    )
    monkeypatch.setattr(nodes, "_llm", lambda: llm)
    monkeypatch.setattr(
        nodes,
        "web_search",
        lambda query, max_results=3: [
            {"title": f"T:{query}", "url": "http://ex/1", "content": "c"}
        ],
    )


def test_full_run_reaches_an_answer(mock_backend):
    graph = build_graph()
    final = graph.invoke({"question": "how do solar panels work?"})
    assert final["answer"].startswith("Synthesized answer")
    # 2 first-round + 1 refined-round searches, each contributing one result.
    assert len(final["search_results"]) == 3
    # plan set it to 1; two reason steps each +1.
    assert final["iterations"] == 3


def test_loop_respects_max_iterations(monkeypatch):
    # Reason never has enough; the iteration guard must force a write anyway.
    llm = ScriptedLLM(
        structured=[Plan(sub_queries=["q1"])]
        + [Assessment(have_enough=False, refined_queries=["again"]) for _ in range(10)],
        text=["forced answer"],
    )
    monkeypatch.setattr(nodes, "_llm", lambda: llm)
    monkeypatch.setattr(
        nodes,
        "web_search",
        lambda query, max_results=3: [{"title": "t", "url": "u", "content": "c"}],
    )
    monkeypatch.setattr(nodes, "MAX_ITERATIONS", 3)

    final = build_graph().invoke({"question": "unanswerable?"})
    assert final["answer"] == "forced answer"
    # Guard trips once iterations exceeds MAX_ITERATIONS (3): stops at 4.
    assert final["iterations"] == 4
