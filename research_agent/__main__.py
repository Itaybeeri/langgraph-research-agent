"""CLI entrypoint: ``python -m research_agent "your question"``.

Streams each node as it runs so you can *watch* the agent think -- which
queries it planned, each search as it comes back, whether it looped, and the
final answer. That live trace is the best way to explain the reasoning loop.
"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv


def _check_keys() -> str | None:
    """Return an error message if required API keys are missing, else None."""
    missing = [k for k in ("ANTHROPIC_API_KEY", "TAVILY_API_KEY") if not os.environ.get(k)]
    if not missing:
        return None
    lines = [f"Missing required environment variable(s): {', '.join(missing)}", ""]
    if "ANTHROPIC_API_KEY" in missing:
        lines.append("  ANTHROPIC_API_KEY - get one at https://console.anthropic.com")
    if "TAVILY_API_KEY" in missing:
        lines.append("  TAVILY_API_KEY    - get a free key at https://tavily.com")
    lines += ["", "Set them in your shell or copy .env.example to .env and fill it in."]
    return "\n".join(lines)


def _print_update(node: str, update: dict) -> None:
    """Render one node's contribution to the shared state."""
    if node == "plan":
        print("\n[plan] sub-queries:")
        for q in update.get("sub_queries", []):
            print(f"   - {q}")
    elif node == "search":
        for r in update.get("search_results", []):
            print(f"[search] {r.get('query', '')!r} -> {r.get('title', '') or r.get('url', '')}")
    elif node == "reason":
        if update.get("have_enough"):
            print("[reason] enough information gathered -> writing answer")
        else:
            print(f"[reason] gaps remain -> searching again: {update.get('sub_queries', [])}")
    elif node == "write":
        print("\n" + "=" * 70 + "\nANSWER\n" + "=" * 70)
        print(update.get("answer", ""))


def main(argv: list[str] | None = None) -> int:
    # Answers can contain characters (arrows, em-dashes, accents) that a legacy
    # Windows console codepage can't encode. Force UTF-8 so printing never
    # crashes; fall back gracefully on very old interpreters.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    load_dotenv()

    parser = argparse.ArgumentParser(
        prog="research-agent",
        description="Ask a question; the agent plans, searches, reasons, and answers.",
    )
    parser.add_argument("question", nargs="+", help="the question to research")
    args = parser.parse_args(argv)
    question = " ".join(args.question)

    error = _check_keys()
    if error:
        print(error, file=sys.stderr)
        return 1

    # Imported after the key check so a missing key gives a clean message
    # rather than an import-time failure.
    from research_agent.graph import graph

    print(f"Researching: {question}")
    for chunk in graph.stream({"question": question}, stream_mode="updates"):
        for node, update in chunk.items():
            _print_update(node, update)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
