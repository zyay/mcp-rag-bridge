"""
MCP RAG Bridge — Exposes a RAG knowledge base as MCP tools.
Connects any MCP client (Claude, Qwen Code, etc.) to your document store.
"""

import os
import re
import sys
import json
import logging
import time
from pathlib import Path
from datetime import datetime, timezone

import chromadb
import requests
from sentence_transformers import SentenceTransformer
from mcp.server import MCPServer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

mcp = MCPServer("rag-bridge")

# ---------------------------------------------------------------------------
# RAG Core (self-contained — no dependency on rag-docs-assistant)
# ---------------------------------------------------------------------------

CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "120"))
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHROMA_DIR = os.getenv("RAG_CHROMA_DIR", ".chroma")
COLLECTION_NAME = os.getenv("RAG_COLLECTION", "docs")
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", "data"))
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".rst", ".log", ".csv", ".json"}

# LLM settings
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_or_create_collection(COLLECTION_NAME)
model = SentenceTransformer(EMBEDDING_MODEL)


def chunk_text(text: str):
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def keyword_score(query: str, doc: str) -> float:
    qt = set(query.lower().split())
    dt = set(doc.lower().split())
    return len(qt & dt) / len(qt) if qt else 0.0


def hybrid_search(query: str, k: int = 5):
    count = collection.count()
    if count == 0:
        return []
    res = collection.query(
        query_embeddings=model.encode([query]).tolist(), n_results=min(k, count)
    )
    scored = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        vec_score = 1 / (1 + dist)
        kw_score = keyword_score(query, doc)
        combined = 0.7 * vec_score + 0.3 * kw_score
        scored.append((combined, doc, meta))
    return sorted(scored, key=lambda x: -x[0])


def generate_with_ollama(prompt: str) -> str:
    resp = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


def generate_with_openai(prompt: str) -> str:
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
        json={"model": OPENAI_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.3},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def generate(prompt: str) -> str:
    """Generate with fallback: try primary, then fallback."""
    primary = (generate_with_ollama, "Ollama") if LLM_PROVIDER == "ollama" else (generate_with_openai, "OpenAI")
    fallback = (generate_with_openai, "OpenAI") if LLM_PROVIDER == "ollama" else (generate_with_ollama, "Ollama")
    for fn, name in [primary, fallback]:
        try:
            return fn(prompt)
        except Exception as e:
            logger.warning(f"{name} failed: {e}")
    return "Error: No LLM provider available."


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------

@mcp.tool()
def query_knowledge_base(question: str, k: int = 3, use_llm: bool = False, filter_source: str = "") -> str:
    """Query the indexed knowledge base. Returns relevant passages with citations.
    If use_llm=True, generates an answer grounded in the retrieved context.
    Use filter_source to limit results to a specific document (e.g., 'report.pdf')."""
    hits = hybrid_search(question, k=k)
    if filter_source:
        hits = [(s, d, m) for s, d, m in hits if filter_source.lower() in m.get("source", "").lower()]
    if not hits:
        return "No documents in the knowledge base. Index documents first with add_document."

    sources = "\n\n".join(
        f"[{meta['source']} | chunk {meta['chunk']} | score {score:.2f}]\n{doc[:300]}"
        for score, doc, meta in hits
    )

    if not use_llm:
        return f"Retrieved {len(hits)} passage(s):\n\n{sources}"

    # LLM generation
    context = "\n\n---\n\n".join(doc for _, doc, _ in hits)
    prompt = f"""Based on the following document excerpts, answer the question.
If the answer cannot be determined from the context, say "I don't have enough information."

Context:
{context}

Question: {question}

Answer:"""
    answer = generate(prompt)
    return f"Answer:\n{answer}\n\nSources:\n{sources}"


@mcp.tool()
def list_sources() -> str:
    """List all indexed documents in the knowledge base with chunk counts."""
    count = collection.count()
    if count == 0:
        return "Knowledge base is empty."
    sample = collection.get(limit=min(count, 1000))
    source_chunks = {}
    for meta in sample["metadatas"]:
        src = meta["source"]
        source_chunks[src] = source_chunks.get(src, 0) + 1
    lines = [f"Knowledge base: {count} chunks from {len(source_chunks)} document(s):\n"]
    for src, chunks in sorted(source_chunks.items()):
        lines.append(f"  📄 {src} — {chunks} chunk(s)")
    return "\n".join(lines)


@mcp.tool()
def add_document(path: str) -> str:
    """Index a document into the knowledge base. Supports txt, md, pdf, csv, json, rst, log.
    The file is chunked, embedded, and stored for future queries."""
    p = Path(path)
    if not p.exists():
        return f"Error: file not found: {p}"
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return f"Error: unsupported format '{p.suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
    text = read_file(p)
    chunks = chunk_text(text)
    if not chunks:
        return f"Error: no content extracted from {p.name}"
    collection.upsert(
        ids=[f"{p.name}-{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[{"source": p.name, "chunk": i, "path": str(p)} for i in range(len(chunks))],
        embeddings=model.encode(chunks).tolist(),
    )
    return f"Indexed {p.name}: {len(chunks)} chunks added to knowledge base."


@mcp.tool()
def add_text(name: str, text: str) -> str:
    """Index raw text into the knowledge base. Useful for adding notes, snippets, or API responses.
    The text is chunked, embedded, and stored."""
    chunks = chunk_text(text)
    if not chunks:
        return "Error: empty text."
    collection.upsert(
        ids=[f"{name}-{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[{"source": name, "chunk": i} for i in range(len(chunks))],
        embeddings=model.encode(chunks).tolist(),
    )
    return f"Indexed '{name}': {len(chunks)} chunks added to knowledge base."


@mcp.tool()
def delete_document(source_name: str) -> str:
    """Remove a document from the knowledge base by source name."""
    count = collection.count()
    if count == 0:
        return "Knowledge base is empty."
    sample = collection.get(limit=min(count, 10000))
    ids_to_delete = [
        sid for sid, meta in zip(sample["ids"], sample["metadatas"])
        if meta["source"] == source_name
    ]
    if not ids_to_delete:
        return f"No document found with source name: {source_name}"
    collection.delete(ids=ids_to_delete)
    return f"Deleted {source_name}: {len(ids_to_delete)} chunks removed."


@mcp.tool()
def update_document(path: str) -> str:
    """Re-index a document (delete old version + add new). Use after editing a file.
    The file is re-read, re-chunked, and re-embedded."""
    p = Path(path)
    if not p.exists():
        return f"Error: file not found: {p}"
    # Delete old version
    source_name = p.name
    count = collection.count()
    if count > 0:
        sample = collection.get(limit=min(count, 10000))
        old_ids = [sid for sid, meta in zip(sample["ids"], sample["metadatas"]) if meta["source"] == source_name]
        if old_ids:
            collection.delete(ids=old_ids)
    # Add new version
    text = read_file(p)
    chunks = chunk_text(text)
    if not chunks:
        return f"Error: no content extracted from {p.name}"
    collection.upsert(
        ids=[f"{p.name}-{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[{"source": p.name, "chunk": i, "path": str(p)} for i in range(len(chunks))],
        embeddings=model.encode(chunks).tolist(),
    )
    return f"Updated {p.name}: {len(chunks)} chunks re-indexed."


@mcp.tool()
def search_similar(text: str, k: int = 5) -> str:
    """Find documents similar to a given text (semantic similarity search).
    Useful for finding related content, deduplication, or content discovery."""
    hits = hybrid_search(text, k=k)
    if not hits:
        return "No similar documents found."
    return "\n\n".join(
        f"[{meta['source']} | chunk {meta['chunk']} | similarity {score:.2f}]\n{doc[:200]}"
        for score, doc, meta in hits
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    count = collection.count()
    logger.info(f"MCP RAG Bridge starting — {count} chunks in knowledge base")
    mcp.run()
