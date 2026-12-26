# Assumptions, trade-offs, production improvements
## Assumptions
- The documents are self-created samples and are the only source of truth.
## Trade-offs
- Local MiniLM and ChromaDB: free and simple, not built for large scale.
- Plain Python instead of LangChain: fewer dependencies, each step is visible.
- Grounding relies on the prompt, which does not guarantee it.
## Production improvements
- Add a distance cut-off, reranking, an evaluation set and document versioning.
