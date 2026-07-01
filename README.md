# Research Agent — an agentic app built on LangGraph

A small, complete **AI agent** that answers a research question by *planning*,
*searching the web in parallel*, *reasoning over what it found in a loop*, and
*writing a synthesized answer with sources*.

It's a proof of concept for the "agentic" pattern: **the LLM drives the control
flow** — deciding what to search for and when it has enough to answer — rather
than following a hardcoded script.

- **Framework:** [LangGraph](https://langchain-ai.github.io/langgraph/) (the LangChain team's graph-based agent framework)
- **Model:** Claude (`claude-opus-4-8`) via `langchain-anthropic`
- **Search:** [Tavily](https://tavily.com) (a web-search API built for LLM agents)
- **Interfaces:** a CLI, a self-hosted web portal, *and* the LangGraph dev studio — all over the same graph

---

## The core idea: a reasoning loop

A plain LLM call is one request, one response. An **agent** runs a loop and
*decides for itself* what to do next. This project implements the classic
**ReAct** pattern (Reason → Act → Observe → repeat) as an explicit graph:

```
        START
          │
          ▼
       [plan]                 LLM decomposes the question into 1–4 sub-queries
          │  fan out: one concurrent search per sub-query
          ▼
     [search] × N             parallel web searches (Tavily)
          │  all branches join here
          ▼
      [reason]                LLM reads results → "do I have enough to answer?"
        ╱      ╲
   enough?  no  ──► loop back to [search] with refined queries
        │             (capped by MAX_ITERATIONS so it can't spin forever)
       yes
        ▼
      [write]                 LLM synthesizes the answer + sources
          │
          ▼
         END
```

Two things here are the whole point of "agentic":

1. **The conditional edge out of `reason`.** Whether the graph loops back to
   search or moves on to write is decided by the *model's* judgment, not by our
   code. We only impose a safety cap (`MAX_ITERATIONS`).
2. **The parallel fan-out.** The agent decomposes one question into several
   independent sub-queries and searches them *concurrently*, then merges the
   results. That's LangGraph's `Send` API doing dynamic map-reduce.

---

## Project layout

Each module has one job and can be understood (and tested) on its own:

| File | Responsibility |
|------|----------------|
| `research_agent/state.py` | The typed `ResearchState` that flows through the graph. |
| `research_agent/tools.py` | The Tavily web-search tool, normalized to plain dicts. |
| `research_agent/nodes.py` | The four node functions (`plan`, `search`, `reason`, `write`) + routing. This is where the LLM lives. |
| `research_agent/graph.py` | Wires nodes + edges into the compiled `graph`. |
| `research_agent/__main__.py` | The CLI; streams each node so you can watch the agent think. |
| `langgraph.json` | Points `langgraph dev` at the same `graph`. |
| `tests/` | Fast, fully-mocked unit + end-to-end tests (no network, no keys, no cost). |

---

## Setup

Requires Python 3.10+.

```bash
# 1. Create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 2. Install (editable, with dev/test extras)
pip install -e ".[dev]"

# 3. Configure API keys
copy .env.example .env        # Windows  (macOS/Linux: cp .env.example .env)
#   then edit .env and fill in:
#     ANTHROPIC_API_KEY  -> https://console.anthropic.com
#     TAVILY_API_KEY     -> https://tavily.com   (free tier)
```

---

## Run it

### CLI — see the reasoning loop in text

```bash
python -m research_agent "What are the trade-offs between LangGraph and CrewAI?"
```

You'll see the plan, each search as it returns, whether the agent decided to
loop, and the final sourced answer:

```
Researching: What are the trade-offs between LangGraph and CrewAI?

[plan] sub-queries:
   - LangGraph agent framework features and design
   - CrewAI multi-agent framework features and design
   - LangGraph vs CrewAI comparison

[search] 'LangGraph agent framework features and design' -> Introduction to LangGraph
[search] 'CrewAI multi-agent framework features and design' -> CrewAI documentation
[search] 'LangGraph vs CrewAI comparison' -> Comparing agent frameworks
[reason] enough information gathered -> writing answer

======================================================================
ANSWER
======================================================================
LangGraph models an agent as an explicit state graph ... [1] ...

Sources:
[1] https://...
```

### Visual studio — watch the graph execute node by node

```bash
langgraph dev
```

This opens LangGraph Studio in your browser, where you can run the *same* graph
and watch each node light up, inspect the state at every step, and trace the
reason→search loop visually. The final answer appears in the chat panel (the
graph mirrors it into a `messages` field for exactly this), and the full state —
including every search result — is available in the run's state view.

### Web portal — a self-hosted UI, no login required

A small FastAPI portal that streams the agent's steps live and renders the
answer as Markdown. Unlike LangGraph Studio it needs no LangSmith account —
it's served entirely from your machine.

```bash
pip install -e ".[web]"     # one-time: install FastAPI + uvicorn
python -m web               # or: research-portal
```

Then open **http://127.0.0.1:8000**, type a question, and watch the plan →
search → reason → write steps appear as they happen, followed by the rendered
answer with clickable sources. Configure with `PORTAL_HOST` / `PORTAL_PORT`.

---

## Test

Tests mock the LLM and the search tool, so they're deterministic and run
without any API keys or network calls:

```bash
pytest
```

- `tests/test_nodes.py` — each node and each routing decision in isolation
  (including the `MAX_ITERATIONS` guard).
- `tests/test_graph.py` — the full compiled graph end to end, including the
  reason→search **loop** firing before the agent answers.

---

## Configuration

All optional; set in `.env` or the environment:

| Variable | Default | Purpose |
|----------|---------|---------|
| `ANTHROPIC_API_KEY` | *(required)* | Claude API key. |
| `TAVILY_API_KEY` | *(required)* | Tavily search key. |
| `RESEARCH_AGENT_MODEL` | `claude-opus-4-8` | Any Claude model id. Use `claude-sonnet-5` for cheaper/faster runs. |
| `RESEARCH_AGENT_MAX_ITERATIONS` | `3` | Max reason→search loops before the agent must answer. |
| `LANGSMITH_API_KEY` | *(optional)* | Enables [LangSmith](https://smith.langchain.com) tracing in `langgraph dev` / Studio. Not required to run the agent. |
| `LANGSMITH_TRACING` | *(optional)* | Set to `true` alongside `LANGSMITH_API_KEY` to turn tracing on. |

---

## Concepts demonstrated

Where each agentic building block lives in the code:

- **Agent vs. single LLM call** — the loop, and the model driving control flow.
- **ReAct pattern** — `reason` → `search` → observe → repeat.
- **Graph-based orchestration** — nodes, edges, conditional edges, and a typed
  shared `State` with reducers (`state.py`, `graph.py`).
- **Tool use** — the model decides what to search for; the harness runs the tool
  and feeds results back (`tools.py`, `search` node).
- **Parallelism** — dynamic fan-out with `Send`, results merged via a reducer.
- **Guardrails** — `MAX_ITERATIONS` bounds the loop; missing keys and search
  errors are handled gracefully instead of crashing.
- **Testability** — pure `state -> update` nodes make the whole agent unit-testable
  with a mocked model.

## Possible extensions

- **Multi-agent.** Add specialized sub-agents (e.g. a dedicated `writer`) as
  their own subgraphs and have an orchestrator node delegate to them; the `Send`
  fan-out already provides the delegation primitive.
- **Memory / multi-turn.** Compile the graph with a LangGraph checkpointer and
  thread the conversation through state to support follow-up questions.
- **More tools.** Add a URL-fetch tool or a document retriever alongside search;
  the `reason` node can then choose between them.
- **Streaming output.** Stream the `write` node's tokens to the terminal or a UI
  instead of printing the answer once it's complete.
