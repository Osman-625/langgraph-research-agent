"""Wires the nodes together. The conditional edges follow the agent's decisions."""
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from agent.llm import ROOT
from agent.nodes import planner, researcher, responder, run_tools
from agent.state import ResearchState

DB = ROOT / "data" / "memory.sqlite"


def after_planner(state: ResearchState) -> str:
    return "researcher" if state["needs_research"] else "responder"


def after_researcher(state: ResearchState) -> str:
    return "tools" if state["pending_calls"] else "responder"


def build_graph(checkpointer=None):
    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner)
    graph.add_node("researcher", researcher)
    graph.add_node("tools", run_tools)
    graph.add_node("responder", responder)

    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", after_planner, ["researcher", "responder"])
    graph.add_conditional_edges("researcher", after_researcher, ["tools", "responder"])
    graph.add_edge("tools", "researcher")
    graph.add_edge("responder", END)
    return graph.compile(checkpointer=checkpointer)


def open_memory():
    """Open the SQLite database that stores conversations (use in a `with` block)."""
    DB.parent.mkdir(exist_ok=True)
    return SqliteSaver.from_conn_string(str(DB))


def list_chats(graph, memory, limit: int = 20) -> list[tuple[str, str]]:
    """Return (thread ID, first question) for saved chats, most recent first."""
    memory.setup()  # creates the tables on the very first run
    rows = memory.conn.execute(
        # Checkpoint IDs sort by time, so the highest one is the latest activity.
        "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC LIMIT ?",
        (limit,),
    ).fetchall()
    chats = []
    for (thread,) in rows:
        messages = graph.get_state({"configurable": {"thread_id": thread}}).values.get("messages")
        if messages:
            chats.append((thread, messages[0].text))
    return chats
