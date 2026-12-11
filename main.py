"""Terminal chat for the research assistant. Run: python main.py"""
import sys
from uuid import uuid4

from agent.display import GREETING, describe
from agent.graph import build_graph, open_memory


def main() -> None:
    """Chat in a loop until the user exits."""
    # Windows terminals may not be UTF-8, and answers can contain any character.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    # The thread ID tells SQLite which conversation to save to. A new random one means
    # every start is a blank chat.
    config = {"configurable": {"thread_id": uuid4().hex}}

    with open_memory() as memory:
        graph = build_graph(memory)
        print(f"Assistant: {GREETING} (Type 'exit' to quit.)\n")
        while True:
            try:
                question = input("You: ").strip()
            # Ctrl+C or end of input exits cleanly.
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                print("Please enter a research topic.")
                continue
            # Run the agent, printing each node's work as it finishes.
            for step in graph.stream({"messages": [("user", question)]}, config, stream_mode="updates"):
                for node, update in step.items():
                    print(*describe(node, update), sep="\n")
            print(f"\nAssistant: {graph.get_state(config).values['messages'][-1].text}\n")


if __name__ == "__main__":
    main()
