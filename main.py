"""Terminal chat for the research assistant. Run: python main.py --thread demo"""
import argparse
import sys

from agent.display import describe
from agent.graph import build_graph, open_memory


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--thread", default="default", help="conversation name; reuse it to resume")
    thread = parser.parse_args().thread
    config = {"configurable": {"thread_id": thread}}

    with open_memory() as memory:
        graph = build_graph(memory)
        saved = len(graph.get_state(config).values.get("messages", []))
        print(f"Research assistant, thread '{thread}' ({saved} saved messages). Type 'exit' to quit.\n")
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
