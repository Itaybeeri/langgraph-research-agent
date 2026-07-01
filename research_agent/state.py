"""The state object that flows through the graph.

In LangGraph, every node receives the current state and returns a partial
update. Fields with an `Annotated[..., reducer]` type are *merged* using that
reducer instead of overwritten -- this is what lets many parallel `search`
nodes each contribute results into one shared list.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class ResearchState(TypedDict, total=False):
    """Shared state for the research graph.

    Attributes:
        question: The user's original question. Set once, read everywhere.
        sub_queries: Focused web-search queries produced by ``plan`` (and
            refined by ``reason`` when it decides to search again).
        query: Per-branch payload used only during the parallel fan-out -- each
            ``search`` node instance receives exactly one query here via a
            LangGraph ``Send``.
        search_results: All results gathered so far. The ``operator.add``
            reducer concatenates the lists returned by every parallel ``search``
            node, and accumulates across loop iterations.
        iterations: How many search rounds have run. Guards against an
            infinite reason -> search loop.
        have_enough: Set by ``reason`` -- True once the results are sufficient
            to answer, which routes the graph to ``write``.
        answer: The final synthesized answer with sources. Set by ``write``.
        messages: Chat-style transcript, mirrored so the LangGraph Studio chat
            panel can render the conversation. The ``add_messages`` reducer
            appends rather than overwrites. Not used by the CLI, which reads
            ``answer`` directly.
    """

    question: str
    sub_queries: list[str]
    query: str
    search_results: Annotated[list[dict], operator.add]
    iterations: int
    have_enough: bool
    answer: str
    messages: Annotated[list[AnyMessage], add_messages]
