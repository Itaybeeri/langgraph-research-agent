"""A LangGraph research assistant.

Plans a question into sub-queries, searches the web in parallel, reasons over
the results in a loop, and writes a synthesized answer with sources.
"""

from research_agent.graph import graph

__all__ = ["graph"]
