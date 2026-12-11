"""Offline tests: the LLM is faked, so no API key or network is needed."""
import pytest
from ddgs.exceptions import DDGSException
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from agent import nodes, tools
from agent.graph import build_graph
from agent.tools import search_documents

CONFIG = {"configurable": {"thread_id": "t"}}
DOC_CALL = {"name": "search_documents", "args": {"query": "checkpointer thread"}, "id": "1"}


class FakeTool:
    def invoke(self, args):
        raise ConnectionError("network down")


def fake_llm(monkeypatch, calls=(DOC_CALL,), research=True, answer="Answer 【1†source】[99].", forever=False):
    """Replace the LLM; the researcher asks for `calls` once, or forever."""

    def ask(messages, tools=None, schema=None):
        if schema:
            return nodes.Plan(needs_research=research, steps=["step"])
        if tools:
            first = "Calls already made: []" in messages[0].content
            return AIMessage("", tool_calls=list(calls) if first or forever else [])
        return AIMessage(answer)

    monkeypatch.setattr(nodes, "ask", ask)


def run(graph, text="question"):
    return graph.invoke({"messages": [("user", text)]}, CONFIG)


def test_research_cites_only_real_sources(monkeypatch):
    fake_llm(monkeypatch)
    answer = run(build_graph())["messages"][-1].text
    assert "docs/langgraph.md" in answer and "[99]" not in answer


def test_memory_survives_restart_and_followup_skips_research(monkeypatch, tmp_path):
    db = str(tmp_path / "m.sqlite")
    fake_llm(monkeypatch)
    with SqliteSaver.from_conn_string(db) as memory:
        run(build_graph(memory))
    fake_llm(monkeypatch, research=False)
    with SqliteSaver.from_conn_string(db) as memory:
        state = run(build_graph(memory), "follow-up")
    assert len(state["messages"]) == 4 and state["rounds"] == 0
    assert "docs/langgraph.md" in state["messages"][-1].text  # earlier sources still usable


def test_tool_failure_and_bad_calls_are_handled(monkeypatch):
    web = {"name": "web_search", "args": {"query": "x"}, "id": "2"}
    unknown = {"name": "no_such_tool", "args": {}, "id": "3"}
    fake_llm(monkeypatch, calls=(web, unknown, DOC_CALL))
    monkeypatch.setitem(nodes.TOOLS, "web_search", FakeTool())
    state = run(build_graph())
    assert len(state["errors"]) == 2 and "docs/" in state["messages"][-1].text


def test_research_loop_is_capped(monkeypatch):
    fake_llm(monkeypatch, forever=True)
    state = run(build_graph())
    assert state["rounds"] == nodes.MAX_ROUNDS
    assert sum("SKIPPED" in t for t in state["tried"]) == nodes.MAX_ROUNDS - 1  # repeats don't run


def test_llm_outage_gives_a_readable_answer(monkeypatch):
    def down(*args, **kwargs):
        raise RuntimeError("rate limit")

    monkeypatch.setattr(nodes, "ask", down)
    state = run(build_graph())
    assert "couldn't reach" in state["messages"][-1].text and len(state["errors"]) == 3


@pytest.mark.parametrize("query, expected", [("vector embeddings", "rag"), ("zzzzqqq", None), ("", None)])
def test_document_search(query, expected):
    hits = search_documents.invoke({"query": query})
    assert (hits[0]["title"] if hits else None) == expected


def test_web_search_drops_broken_links(monkeypatch):
    class FakeDDGS:
        def __init__(self, **kwargs): ...

        def text(self, *args, **kwargs):
            return [{"title": "a", "href": url, "body": "b"} for url in ("/go/v1/x", "https://ok.com")]

    monkeypatch.setattr(tools, "DDGS", FakeDDGS)
    assert [s["url"] for s in tools.web_search.invoke({"query": "q"})] == ["https://ok.com"]


def test_web_search_retries(monkeypatch):
    tries = []

    class FlakyDDGS:
        def __init__(self, **kwargs): ...

        def text(self, *args, **kwargs):
            tries.append(1)
            if len(tries) < 3:
                raise DDGSException("No results found.")
            return [{"title": "a", "href": "https://ok.com", "body": "b"}]

    monkeypatch.setattr(tools, "DDGS", FlakyDDGS)
    monkeypatch.setattr(tools.time, "sleep", lambda seconds: None)
    assert len(tools.web_search.invoke({"query": "q"})) == 1 and len(tries) == 3


def test_web_ui_answers_and_remembers(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    fake_llm(monkeypatch)
    monkeypatch.setattr("agent.graph.DB", tmp_path / "m.sqlite")
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.chat_input[0].set_value("question").run()
    assert not app.exception and any("calling search_documents" in t.value for t in app.text)

    reopened = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not reopened.exception and len(reopened.chat_message) == 2
    assert [b.label for b in reopened.sidebar.button] == ["New chat", "question"]

    reopened.sidebar.button[0].click().run()  # new chat
    assert len(reopened.chat_message) == 0
    reopened.chat_input[0].set_value("another").run()
    assert [b.label for b in reopened.sidebar.button] == ["New chat", "another", "question"]
    reopened.sidebar.button[2].click().run()  # back to the first chat
    assert not reopened.exception and reopened.chat_message[0].markdown[0].value == "question"
