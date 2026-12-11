"""The shared state that flows through every node of the graph."""
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class Source(TypedDict):
    title: str
    url: str
    text: str


class ResearchState(TypedDict, total=False):
    # Kept across turns (saved to SQLite by the checkpointer).
    messages: Annotated[list, add_messages]  # reducer: new messages are appended
    sources: list[Source]  # a source's position + 1 is its citation number

    # Reset by the planner at the start of every turn.
    needs_research: bool
    plan: list[str]
    pending_calls: list[dict]  # tool calls the researcher has asked for
    tried: list[str]  # tool calls already made, so they are not repeated
    rounds: int  # research rounds used, capped to prevent endless loops
    errors: list[str]
