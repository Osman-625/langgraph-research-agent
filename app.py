"""Web UI for the research assistant. Run: streamlit run app.py"""
import streamlit as st

from agent.display import describe
from agent.graph import build_graph, open_memory


def show_message(role: str, text: str) -> None:
    """Draw one chat message, with its sources in a fold-out list."""
    answer, _, sources = text.partition("\n\nSources:\n")
    with st.chat_message(role):
        st.markdown(answer.replace("$", "\\$"))  # Streamlit would read $...$ as maths
        if sources:
            with st.expander(f"Sources ({len(sources.splitlines())})"):
                for line in sources.splitlines():
                    st.markdown(line.replace("$", "\\$"))


st.set_page_config(page_title="Research Assistant", page_icon="🔎")
st.title("Research Assistant")

with st.sidebar:
    thread = st.text_input("Conversation", "demo", help="Use the same name later to resume.").strip() or "demo"
    st.caption("Saved automatically. Type a new name to start a new conversation.")

config = {"configurable": {"thread_id": thread}}
with open_memory() as memory:
    graph = build_graph(memory)
    history = graph.get_state(config).values.get("messages", [])
    if not history:
        st.caption("Ask about any topic. I'll search the web and the local documents, and cite my sources.")
    for message in history:
        show_message("user" if message.type == "human" else "assistant", message.text)

    question = st.chat_input("Enter a research topic")
    if question and question.strip():
        show_message("user", question)
        with st.status("Working...", expanded=True) as status:
            for step in graph.stream({"messages": [("user", question)]}, config, stream_mode="updates"):
                for node, update in step.items():
                    for line in describe(node, update):
                        st.text(line)
            status.update(label="Agent steps", state="complete")
        show_message("assistant", graph.get_state(config).values["messages"][-1].text)
