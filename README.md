# LangGraph Research Assistant

An AI agent that researches a topic, remembers the conversation and cites its sources. It's built with Python and LangGraph, and runs on free Groq and Gemini models.

```mermaid
flowchart TD
    S([Question]) --> P[planner]
    P -- research needed --> R[researcher]
    P -- already answerable --> A[responder]
    R -- tool calls requested --> T[tools]
    T --> R
    R -- finished or round limit --> A
    A --> E([Answer + sources])
```

The design and its trade-offs are explained in [WRITEUP.md](WRITEUP.md).

## Setup

You need Python 3.11 or later (tested on 3.11).

1. Create a virtual environment and install the packages.

   Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   copy .env.example .env
   ```

   macOS or Linux:
   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   cp .env.example .env
   ```

2. Add at least one free API key to `.env`: [Groq](https://console.groq.com/keys) or [Gemini](https://aistudio.google.com/apikey). Using both is more reliable, because each covers for the other's limits.

## Run

On macOS or Linux, replace `.venv\Scripts\python` with `.venv/bin/python`.

| What | Command |
|---|---|
| Web UI | `.venv\Scripts\python -m streamlit run app.py` |
| Terminal chat | `.venv\Scripts\python main.py --thread demo` |
| Tests (no API key needed) | `.venv\Scripts\python -m pytest` |

Conversations are saved automatically. In the web UI, reopen one from the **History** list or start another with **New chat**. In the terminal, reuse the same `--thread` name.

## Try it

1. `What is a LangGraph checkpointer and what are the latest LangGraph features?` uses several steps and both tools.
2. `Which of those features matters most for saving state?` relies on the earlier turn.
3. Restart the app, which reopens your latest chat, and ask `What was my first question?` to see the saved state.

To search your own notes, add `.md` files to `docs/`.

## Where things are

| File | Purpose |
|---|---|
| `agent/graph.py` | Connects the nodes and conditional edges |
| `agent/nodes.py` | Planner, researcher, tools and responder |
| `agent/state.py` | The shared state |
| `agent/tools.py` | Web search and document search |
| `agent/llm.py` | Groq and Gemini, with automatic fallback |
| `app.py`, `main.py` | Web UI and terminal chat |
| `tests/` | Offline tests with a fake LLM |

## Known limits

- The free models have per-minute limits. If every model is busy, wait a minute and try again.
- Web search uses free engines that sometimes fail. The agent retries, then carries on with what it has.
