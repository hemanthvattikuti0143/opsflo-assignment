"""Maintenance RAG assistant: chunk -> embed -> ChromaDB -> retrieve -> grounded LLM answer."""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from groq import Groq

BASE = Path(__file__).parent
MODEL = "openai/gpt-oss-120b"
REFUSAL = "The documents do not contain enough information to answer this."


def chunk_text(text, size=300, overlap=60):
    """Split on word boundaries into pieces of about `size` characters, with overlap."""
    words, chunks, current = text.split(), [], []
    for word in words:
        current.append(word)
        if len(" ".join(current)) >= size:
            chunks.append(" ".join(current))
            tail = []
            while current and len(" ".join([current[-1]] + tail)) <= overlap:
                tail.insert(0, current.pop())
            current = tail
            fresh = False
        else:
            fresh = True
    if current and (not chunks or fresh):
        chunks.append(" ".join(current))
    return chunks


def build_index():
    """Embed every document. Chroma's default embedder is all-MiniLM-L6-v2 (runs locally)."""
    client = chromadb.PersistentClient(path=str(BASE / "vector_db"))
    collection = client.get_or_create_collection("maintenance", metadata={"hnsw:space": "cosine"})
    for path in sorted((BASE / "documents").glob("*.txt")):
        chunks = chunk_text(path.read_text(encoding="utf-8"))
        collection.delete(where={"source": path.name})
        collection.add(documents=chunks,
                       ids=[f"{path.name}-{i}" for i in range(len(chunks))],
                       metadatas=[{"source": path.name}] * len(chunks))
    return collection


def retrieve(collection, question, k=3):
    res = collection.query(query_texts=[question], n_results=k)
    return [{"source": m["source"], "text": d, "distance": round(dist, 3)}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


def generate(question, chunks):
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in chunks)
    system = ("You are an industrial maintenance assistant. Answer only from the context and "
              f"name the source file. If the context does not answer it, reply exactly: {REFUSAL}")
    reply = Groq(api_key=os.environ["GROQ_API_KEY"]).chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}])
    return reply.choices[0].message.content


def log(entry):
    (BASE / "logs").mkdir(exist_ok=True)
    with open(BASE / "logs" / "retrieval_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def main():
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("Set GROQ_API_KEY in a .env file.")
    collection = build_index()
    while question := input("\nQuestion (blank to quit): ").strip():
        chunks = retrieve(collection, question)
        for c in chunks:
            print(f"  [{c['source']} | distance {c['distance']}] {c['text'][:100]}...")
        answer = generate(question, chunks)
        print("\n" + answer)
        log({"time": datetime.now(timezone.utc).isoformat(), "question": question,
             "chunks": chunks, "answer": answer})


if __name__ == "__main__":
    main()
