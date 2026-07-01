"""The agent's tools.

Right now that's a single web-search tool backed by Tavily, a search API built
for LLM agents. Keeping tools in their own module means the graph logic never
has to know *how* a search happens -- only that it returns a list of results.
"""

from __future__ import annotations

import os


def web_search(query: str, max_results: int = 3) -> list[dict]:
    """Search the web for ``query`` and return normalized results.

    Args:
        query: The search query.
        max_results: How many results to return.

    Returns:
        A list of ``{"title", "url", "content"}`` dicts. On an API error the
        list contains a single entry describing the failure, so the agent can
        reason about it rather than crashing the whole run.

    Raises:
        RuntimeError: If ``TAVILY_API_KEY`` is not set. This is a setup problem,
            not a per-query failure, so we surface it loudly.
    """
    if not os.environ.get("TAVILY_API_KEY"):
        raise RuntimeError(
            "TAVILY_API_KEY is not set. Get a free key at https://tavily.com "
            "and put it in your environment or .env file."
        )

    # Imported lazily so the module (and the graph) can be imported without the
    # dependency installed -- useful for tests that mock this function.
    from langchain_tavily import TavilySearch

    tool = TavilySearch(max_results=max_results)
    try:
        raw = tool.invoke({"query": query})
    except Exception as exc:  # noqa: BLE001 - surface any provider error to the agent
        return [{"title": "search error", "url": "", "content": f"{query!r} failed: {exc}"}]

    # langchain-tavily returns {"results": [{"title", "url", "content", ...}, ...]}
    results = raw.get("results", []) if isinstance(raw, dict) else raw
    return [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "content": r.get("content", ""),
        }
        for r in results
    ]
