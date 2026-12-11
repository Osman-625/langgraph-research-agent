"""Web UI for the research assistant. Run: streamlit run app.py"""
from uuid import uuid4

import streamlit as st

from agent.display import GREETING, describe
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

with open_memory() as memory:
    graph = build_graph(memory)
    # Opening or refreshing the page starts a blank chat.
    config = {"configurable": {"thread_id": st.session_state.setdefault("chat", uuid4().hex)}}
    history = graph.get_state(config).values.get("messages", [])
    show_message("assistant", GREETING)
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
