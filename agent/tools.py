"""The tools the researcher can call. Each returns a list of sources.

The LLM reads each @tool function's docstring to decide when to call it, so those
docstrings are part of the agent's behaviour.
"""
import re
import time

from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.tools import tool
from rank_bm25 import BM25Plus

from agent.llm import ROOT
from agent.state import Source

# Folder of notes that search_documents looks through.
DOCS_DIR = ROOT / "docs"
SEARCH_ENGINES = "yahoo,duckduckgo,wikipedia"
SEARCH_TRIES = 3


@tool
def web_search(query: str) -> list[Source]:
    """Search the public web. Use for current or general information. Keep queries under 8 words."""
    # shortcut: free search with no key, but engines can break; switch to a paid API if it must be reliable.
    for attempt in range(SEARCH_TRIES):
        try:
            hits = DDGS(timeout=15).text(query, max_results=5, backend=SEARCH_ENGINES)
            break
        except DDGSException:  # the free engines often fail once, then work
            if attempt == SEARCH_TRIES - 1:
                raise
            time.sleep(1)
    # Brave returns unusable relative links, so keep only real URLs.
    return [{"title": h["title"], "url": h["href"], "text": h["body"]}
            for h in hits if h["href"].startswith("http")]


def _words(text: str) -> list[str]:
    """Split text into lowercase words for keyword matching."""
    # Dropping words under 4 letters is a cheap stop-word filter.
    return re.findall(r"\w{4,}", text.lower())


@tool
def search_documents(query: str) -> list[Source]:
    """Search local notes on the basics of AI agents, LangGraph and RAG. Has no news or releases."""
    # Split every note into paragraphs, skipping headings. Each paragraph becomes
    # a source with its own address, such as docs/rag.md#2.
    chunks = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        paragraphs = [p.strip() for p in path.read_text("utf-8").split("\n\n")]
        for i, text in enumerate((p for p in paragraphs if not p.startswith("#")), 1):
            chunks.append({"title": path.stem, "url": f"docs/{path.name}#{i}", "text": text})
    words = _words(query)
    if not words or not chunks:
        return []
    # BM25 scores a paragraph higher when it contains more of the query's rarer words.
    scores = BM25Plus([_words(c["text"]) for c in chunks]).get_scores(words)
    ranked = sorted(zip(scores, chunks), key=lambda pair: -pair[0])
    # Return the best three, leaving out any that share no words with the query.
    return [c for _, c in ranked if set(words) & set(_words(c["text"]))][:3]


# Looks up a tool by the name the LLM asks for.
TOOLS = {t.name: t for t in (web_search, search_documents)}
