"""Turns graph updates into readable lines, shared by the terminal and the web UI."""

GREETING = "Hi! I'm your research assistant. What would you like to research?"


def describe(node: str, update: dict) -> list[str]:
    """Say what a node just did, so the workflow is visible.

    node: the name of the node that ran.
    update: the state fields that node returned.
    """
    if node == "planner":
        lines = [f"[planner] research needed: {update['needs_research']}"]
        if update["needs_research"]:
            lines += [f"[planner] step: {step}" for step in update["plan"]]
    elif node == "researcher":
        calls = update["pending_calls"]
        lines = [f"[researcher] calling {c['name']} {c['args']}" for c in calls] or ["[researcher] finished"]
    elif node == "tools":
        lines = [f"[tools] round {update['rounds']}, {len(update['sources'])} sources in total"]
    else:  # errors accumulate during the turn, so they are listed once, at the end
        lines = [f"[handled error] {error[:200]}" for error in update["errors"]]
        lines.append("[responder] answer written")
    return lines
