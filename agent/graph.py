"""Wires the nodes together. The conditional edges follow the agent's decisions.

    planner ----> researcher <---> tools
       |              |
       +----------> responder
"""
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from agent.llm import ROOT
from agent.nodes import planner, researcher, responder, run_tools
from agent.state import ResearchState

DB = ROOT / "data" / "memory.sqlite"


def after_planner(state: ResearchState) -> str:
    """Skip research when the planner says the question is already answerable."""
    return "researcher" if state["needs_research"] else "responder"


def after_researcher(state: ResearchState) -> str:
    """Run the tools if the researcher asked for any, otherwise write the answer."""
    return "tools" if state["pending_calls"] else "responder"


def build_graph(checkpointer=None):
    """Build the agent. With a checkpointer, its state is saved after every step."""
    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner)
    graph.add_node("researcher", researcher)
    graph.add_node("tools", run_tools)
    graph.add_node("responder", responder)

    # Every question starts at the planner.
    graph.add_edge(START, "planner")
    # Conditional edges: a function reads the state and names the next node.
    graph.add_conditional_edges("planner", after_planner, ["researcher", "responder"])
    graph.add_conditional_edges("researcher", after_researcher, ["tools", "responder"])
    # The loop: after the tools run, the researcher decides what to do next.
    graph.add_edge("tools", "researcher")
    graph.add_edge("responder", END)
    return graph.compile(checkpointer=checkpointer)


def open_memory():
    """Open the SQLite database that stores conversations (use in a `with` block)."""
    DB.parent.mkdir(exist_ok=True)
    return SqliteSaver.from_conn_string(str(DB))
