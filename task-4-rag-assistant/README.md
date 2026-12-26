# Task 4: Maintenance RAG Assistant

1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and add a Groq API key.
3. `python rag.py` (the first run downloads the embedding model).

## Code blocks
- `chunk_text`: ~300 characters with up to 60 overlap, sized for short procedures.
- `build_index`: all-MiniLM-L6-v2 embeddings stored in ChromaDB (cosine).
- `retrieve`: top 3 chunks with source and distance.
- `generate`: gpt-oss-120b on Groq, told to answer only from the context or refuse.
- `log`: appends question, chunks and answer to logs/retrieval_log.jsonl.

## Test questions
Real questions, retrieved chunks and answers are in [logs/retrieval_log.jsonl](logs/retrieval_log.jsonl).

Assumptions, trade-offs and improvements: [NOTES.md](NOTES.md)

