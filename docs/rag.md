# Retrieval-augmented generation notes

Retrieval-augmented generation (RAG) fetches relevant passages and gives them to a language model along with the question. This grounds the answer in known sources, which reduces hallucination and allows citations, without retraining the model.

BM25 is a keyword ranking method. It needs no embedding model and is strong on exact terms and names, but it misses synonyms and paraphrases.

Vector search compares embeddings, so it finds passages with similar meaning even when the words differ. It needs an embedding model and an index. Hybrid search combines it with BM25.

RAG quality depends heavily on chunking. Chunks that are too large bury the relevant fact, and chunks that are too small lose the context needed to understand it.
