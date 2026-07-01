"""FastAPI app: serves the portal page and streams a research run over SSE."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse

load_dotenv()

app = FastAPI(title="Research Agent Portal")

_STATIC = Path(__file__).parent / "static"


def _sse(event: str, data: dict) -> str:
    """Format one Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _missing_keys() -> list[str]:
    return [k for k in ("ANTHROPIC_API_KEY", "TAVILY_API_KEY") if not os.environ.get(k)]


def _run_stream(question: str):
    """Generator yielding SSE frames as the graph executes."""
    yield _sse("start", {"question": question})

    missing = _missing_keys()
    if missing:
        yield _sse("error", {"message": f"Missing API key(s): {', '.join(missing)}"})
        return

    # Imported here so a missing key produces a clean SSE error, not an
    # import-time crash.
    from research_agent.graph import graph

    try:
        for chunk in graph.stream({"question": question}, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "plan":
                    yield _sse("plan", {"sub_queries": update.get("sub_queries", [])})
                elif node == "search":
                    yield _sse(
                        "search",
                        {
                            "results": [
                                {
                                    "query": r.get("query", ""),
                                    "title": r.get("title", ""),
                                    "url": r.get("url", ""),
                                }
                                for r in update.get("search_results", [])
                            ]
                        },
                    )
                elif node == "reason":
                    yield _sse(
                        "reason",
                        {
                            "have_enough": bool(update.get("have_enough")),
                            "next_queries": update.get("sub_queries", []),
                        },
                    )
                elif node == "write":
                    yield _sse("answer", {"answer": update.get("answer", "")})
        yield _sse("done", {})
    except Exception as exc:  # noqa: BLE001 - surface any failure to the browser
        yield _sse("error", {"message": str(exc)})


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_STATIC / "index.html")


@app.get("/api/research")
def research(q: str) -> StreamingResponse:
    return StreamingResponse(_run_stream(q), media_type="text/event-stream")


def run() -> None:
    """Entry point: launch the portal (used by the `research-portal` script)."""
    import uvicorn

    host = os.environ.get("PORTAL_HOST", "127.0.0.1")
    port = int(os.environ.get("PORTAL_PORT", "8000"))
    print(f"Research Agent portal running at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)
