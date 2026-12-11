# Write-up: LangGraph Research Assistant

## Architecture

```mermaid
flowchart TD
    S([Question]) --> P[planner]
    P -- research needed --> R[researcher]
    P -- already answerable --> A[responder]
    R -- tool calls requested --> T[tools]
    T --> R
    R -- finished or round limit --> A
    A --> E([Answer + sources])
```

- **Planner:** decides whether the question needs research and splits it into up to three steps.
- **Researcher:** chooses which tools to call, or decides it has enough.
- **Tools:** runs web search or document search and records the sources found.
- **Responder:** writes the answer from those sources, with numbered citations.

The two conditional edges follow the agent's own decisions. A SQLite checkpointer saves the conversation and sources under a thread ID, so each turn continues from the last. The apps start a new thread each time they open. The plan, tool calls and errors are reset on every turn.

## Design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Custom graph instead of LangGraph's ready-made agent | Every node and edge is visible and testable | More code |
| SQLite for state | Stored on disk with no server to set up | Suits one user, not many at once |
| BM25 keyword search for documents | No embedding model or vector database needed | Misses synonyms |
| Free web search | Reviewers don't need another API key | Less reliable, and only returns short snippets |
| Four models tried in turn | One model's rate limit doesn't stop the agent | Answer style varies between models |
| Four research rounds at most | Prevents endless loops and saves tokens | Broad topics may be covered less deeply |

**Error handling:** a failed search is retried, then recorded so the agent can carry on. Invalid tool calls, missing API keys and model outages also produce a readable message instead of a crash. Citations to sources that don't exist are removed.

## A challenge and how it was solved

**The agent got stuck repeating a search that found nothing new.** Asked about the latest LangGraph features, it searched the local notes for "LangGraph release notes" three times, used up its rounds and never tried the web. It then presented basic LangGraph concepts as new features.

The prompt already said never to repeat a call, but the model ignored it. The fix was to enforce the rule in code: the tools node now skips any repeated call and tells the researcher to use the other tool. It also reports how many *new* sources each call found, and the document search description now says it has no news. With the same question, the agent then used both tools and cited real release notes.

The lesson was that prompts guide a model, but rules that matter belong in code.

## Improvements with more time

1. **Check each claim against its source.** The agent confirms that a cited source exists, but not that it supports the claim.
2. **Read full web pages** instead of search snippets, for deeper answers.
3. **Use a dependable search API** in place of the free engines.
4. **Add hybrid document search**, combining BM25 with embeddings.
5. **Measure quality** with a fixed set of questions, because results vary between runs.
