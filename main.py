"""Terminal chat for the research assistant. Run: python main.py"""
import sys
from uuid import uuid4

from agent.display import GREETING, describe
from agent.graph import build_graph, open_memory


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    config = {"configurable": {"thread_id": uuid4().hex}}  # every start is a blank chat

    with open_memory() as memory:
        graph = build_graph(memory)
        print(f"Assistant: {GREETING} (Type 'exit' to quit.)\n")
        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                print("Please enter a research topic.")
                continue
            for step in graph.stream({"messages": [("user", question)]}, config, stream_mode="updates"):
                for node, update in step.items():
                    print(*describe(node, update), sep="\n")
            print(f"\nAssistant: {graph.get_state(config).values['messages'][-1].text}\n")


if __name__ == "__main__":
    main()
