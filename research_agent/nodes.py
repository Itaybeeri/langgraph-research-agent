"""The four node functions and the routing logic that wire them together.

Each node is a pure ``state -> partial-state-update`` function. The LLM lives
here; the graph structure lives in ``graph.py``. Keeping them separate means
you can unit-test a node with a mocked LLM without touching the graph, and
change the graph shape without touching node logic.
"""

from __future__ import annotations

import os

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage
from langgraph.types import Send
from pydantic import BaseModel, Field

from research_agent.state import ResearchState
from research_agent.tools import web_search

# claude-opus-4-8 is Anthropic's most capable model. Override with the env var
# (e.g. claude-sonnet-5) for cheaper/faster runs.
MODEL = os.environ.get("RESEARCH_AGENT_MODEL", "claude-opus-4-8")

# Hard cap on reason -> search loops, so the agent can never spin forever.
MAX_ITERATIONS = int(os.environ.get("RESEARCH_AGENT_MAX_ITERATIONS", "3"))


def _llm() -> ChatAnthropic:
    """Build the chat model. Called lazily so importing this module (and the
    compiled graph) never requires an API key -- only *running* a node does."""
    return ChatAnthropic(model=MODEL, max_tokens=2048)


# --- Structured outputs -----------------------------------------------------
# Asking the model for a typed object (rather than free text we parse) makes the
# plan/assess steps reliable. langchain turns these into a tool schema for us.


class Plan(BaseModel):
    """A decomposition of the question into focused search queries."""

    sub_queries: list[str] = Field(
        description="1-4 focused, self-contained web search queries that together "
        "cover what's needed to answer the question."
    )


class Assessment(BaseModel):
    """The agent's judgment after reading the search results so far."""

    have_enough: bool = Field(
        description="True if the gathered results are sufficient to write a "
        "complete, accurate answer."
    )
    refined_queries: list[str] = Field(
        default_factory=list,
        description="If more research is needed, 1-4 NEW queries targeting the "
        "specific gaps. Empty when have_enough is true.",
    )


# --- Nodes ------------------------------------------------------------------


def plan_node(state: ResearchState) -> dict:
    """Decompose the question into parallel sub-queries.

    Accepts the question either from the ``question`` field (CLI / input form)
    or, when driven from the Studio chat panel, from the latest chat message.
    Returns ``question`` so the downstream nodes always have it set."""
    question = _resolve_question(state)
    llm = _llm().with_structured_output(Plan)
    plan: Plan = llm.invoke(
        [
            (
                "system",
                "You are a research planner. Break the user's question into a few "
                "focused web-search queries that can be run independently and in "
                "parallel. Prefer 2-3 queries; use 1 only for very simple questions.",
            ),
            ("human", question),
        ]
    )
    return {"question": question, "sub_queries": plan.sub_queries[:4], "iterations": 1}


def search_node(state: ResearchState) -> dict:
    """Run a single web search. Many copies of this node run concurrently --
    one per sub-query -- each receiving its query via the fan-out below."""
    query = state["query"]
    results = web_search(query)
    # Tag each result with the query that produced it, and rely on the
    # ``operator.add`` reducer on ``search_results`` to merge across branches.
    return {"search_results": [{"query": query, **r} for r in results]}


def reason_node(state: ResearchState) -> dict:
    """Read everything gathered so far and decide: answer now, or search more?

    This is the heart of the agent -- the LLM, not our code, drives whether the
    graph loops. The ``iterations`` guard is the only hard limit."""
    llm = _llm().with_structured_output(Assessment)
    assessment: Assessment = llm.invoke(
        [
            (
                "system",
                "You are a research analyst. Given a question and search results, "
                "decide whether you have enough to write a complete, accurate answer. "
                "If not, propose NEW queries that target the specific gaps.",
            ),
            (
                "human",
                f"Question: {state['question']}\n\n"
                f"Results so far:\n{_format_results(state['search_results'])}",
            ),
        ]
    )
    return {
        "have_enough": assessment.have_enough,
        "sub_queries": assessment.refined_queries[:4],
        "iterations": state["iterations"] + 1,
    }


def write_node(state: ResearchState) -> dict:
    """Synthesize the final answer with inline sources."""
    llm = _llm()
    message = llm.invoke(
        [
            (
                "system",
                "You are a research writer. Using only the provided results, write a "
                "clear, well-organized answer to the question. Cite sources inline as "
                "[n] and list the numbered URLs under a 'Sources:' section at the end.",
            ),
            (
                "human",
                f"Question: {state['question']}\n\n"
                f"Results:\n{_format_results(state['search_results'])}",
            ),
        ]
    )
    answer = _text_of(message)
    # Return both: `answer` for the CLI, and a chat message so the answer shows
    # up in the LangGraph Studio chat panel.
    return {"answer": answer, "messages": [AIMessage(content=answer)]}


# --- Routing (conditional edges) --------------------------------------------


def fan_out_searches(state: ResearchState) -> list[Send]:
    """Map each sub-query to its own concurrent ``search`` node instance.

    Returning a list of ``Send`` objects is LangGraph's way to spin up dynamic
    parallelism: N sub-queries -> N search nodes running at once, all feeding
    back into ``search_results``."""
    return [Send("search", {"query": q}) for q in state["sub_queries"]]


def route_after_reason(state: ResearchState):
    """Loop back to searching, or move on to writing.

    Returns either the string ``"write"`` (go straight to the write node) or a
    list of ``Send`` objects (fan out another round of searches)."""
    if state.get("have_enough") or state["iterations"] > MAX_ITERATIONS:
        return "write"
    return [Send("search", {"query": q}) for q in state["sub_queries"]]


# --- Helpers ----------------------------------------------------------------


def _resolve_question(state: ResearchState) -> str:
    """Get the question from the ``question`` field, or fall back to the most
    recent human chat message (how the Studio chat panel supplies input)."""
    question = state.get("question")
    if question:
        return question
    for message in reversed(state.get("messages", []) or []):
        # BaseMessage objects expose `.type` ("human"/"ai"); dicts use "role".
        role = getattr(message, "type", None) or (
            message.get("role") if isinstance(message, dict) else None
        )
        if role in ("human", "user"):
            content = getattr(message, "content", None)
            if content is None and isinstance(message, dict):
                content = message.get("content", "")
            return content if isinstance(content, str) else str(content)
    return ""


def _format_results(results: list[dict]) -> str:
    if not results:
        return "(none yet)"
    return "\n".join(
        f"[{i}] {r.get('title', '')} ({r.get('url', '')})\n    {r.get('content', '')}"
        for i, r in enumerate(results, 1)
    )


def _text_of(message) -> str:
    """Extract plain text from a chat message whose content may be a string or
    a list of content blocks."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)
