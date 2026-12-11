"""The shared state that flows through every node of the graph.

By default, a node's update replaces the old value. Fields with a reducer, such as
messages, merge the update into the old value instead.
"""
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class Source(TypedDict):
    """One search result or document paragraph that an answer can cite."""
    title: str
    url: str  # a web address, or a local one such as docs/rag.md#2
    text: str  # the search snippet or paragraph


class ResearchState(TypedDict, total=False):
    """Everything the agent knows during a conversation."""
    # Kept across turns (saved to SQLite by the checkpointer).
    messages: Annotated[list, add_messages]  # reducer: new messages are appended
    sources: list[Source]  # a source's position + 1 is its citation number

    # Reset by the planner at the start of every turn.
    needs_research: bool  # decides the edge out of the planner
    plan: list[str]  # the research steps
    pending_calls: list[dict]  # tool calls the researcher has asked for
    tried: list[str]  # tool calls already made, so they are not repeated
    rounds: int  # research rounds used, capped to prevent endless loops
    errors: list[str]  # problems that were handled, shown to the user
