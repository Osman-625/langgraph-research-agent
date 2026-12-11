# LangGraph notes

LangGraph models an agent as a graph. Nodes are functions that read the shared state and return updates to it, and edges decide which node runs next. Unlike a plain chain, the graph can contain cycles, so an agent can loop between reasoning and calling tools.

Conditional edges pick the next node at run time. A routing function looks at the state and returns the name of the next node, which lets the agent's own decisions control the workflow.

State channels can have reducers. Without a reducer, a node's update overwrites the old value. With one, such as add_messages, the update is merged into the old value, which is how a conversation history grows.

A checkpointer saves the state after every step under a thread ID. Calling the graph again with the same thread ID resumes the conversation. The in-memory saver is lost when the program exits, while the SQLite saver survives restarts.
