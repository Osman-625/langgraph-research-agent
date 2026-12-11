"""Web UI for the research assistant. Run: streamlit run app.py"""
from uuid import uuid4

import streamlit as st

from agent.display import describe
from agent.graph import build_graph, list_chats, open_memory


def open_chat(thread: str) -> None:
    st.session_state.chat = thread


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
    if "chat" not in st.session_state:  # on startup, reopen the latest chat
        chats = list_chats(graph, memory)
        st.session_state.chat = chats[0][0] if chats else uuid4().hex
    config = {"configurable": {"thread_id": st.session_state.chat}}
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

    # Drawn last so that a chat started in this run is already in the list.
    with st.sidebar:
        st.button("New chat", icon=":material/add:", width="stretch", on_click=open_chat, args=(uuid4().hex,))
        st.subheader("History")
        for thread, title in list_chats(graph, memory):
            st.button(
                (title if len(title) <= 45 else title[:45] + "...").replace("$", "\\$"),
                key=thread,
                width="stretch",
                type="primary" if thread == st.session_state.chat else "secondary",
                on_click=open_chat,
                args=(thread,),
            )
