"""Wire the nodes and edges into a compiled LangGraph graph.

This is the whole agent, in one picture:

        START
          |
          v
       [plan]                       decompose question -> sub_queries
          |  (fan out: one Send per sub_query)
          v
      [search] x N                  concurrent web searches
          |  (all branches join here)
          v
      [reason]                      "do I have enough to answer?"
        /      \\
   have_enough?  no  -> fan back out to [search]  (up to MAX_ITERATIONS)
        |
       yes
        v
      [write]                       synthesize answer + sources
          |
          v
         END

``graph`` is exported at module scope so the CLI (``python -m research_agent``)
and the LangGraph dev studio (``langgraph dev``) drive the exact same object.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from research_agent.nodes import (
    fan_out_searches,
    plan_node,
    reason_node,
    route_after_reason,
    search_node,
    write_node,
)
from research_agent.state import ResearchState


def build_graph():
    """Build and compile the research graph."""
    builder = StateGraph(ResearchState)

    builder.add_node("plan", plan_node)
    builder.add_node("search", search_node)
    builder.add_node("reason", reason_node)
    builder.add_node("write", write_node)

    builder.add_edge(START, "plan")
    # plan fans out to parallel searches...
    builder.add_conditional_edges("plan", fan_out_searches, ["search"])
    # ...every search feeds a single reason step (LangGraph waits for all
    # parallel branches to finish before running the shared downstream node)...
    builder.add_edge("search", "reason")
    # ...reason either loops back to search or proceeds to write.
    builder.add_conditional_edges("reason", route_after_reason, ["search", "write"])
    builder.add_edge("write", END)

    return builder.compile()


# Exported for both the CLI and `langgraph dev` (see langgraph.json).
graph = build_graph()
