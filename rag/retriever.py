import os
from pathlib import Path
from typing import Optional

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "adigrid_policies"

# Embedding config (defaults to Google AI Studio's free-tier OpenAI-compatible endpoint)
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_API_KEY = os.getenv("EMBED_API_KEY") or os.getenv("OPENAI_API_KEY")
EMBED_BASE_URL = os.getenv(
    "EMBED_BASE_URL",
    "https://generativelanguage.googleapis.com/v1beta/openai/",
)

_client = None
_collection = None
_embed_client = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        if not CHROMA_DIR.exists():
            raise FileNotFoundError(
                f"ChromaDB folder not found at {CHROMA_DIR.resolve()}. "
                "Run `python -m rag.ingest` first."
            )
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _client.get_collection(name=COLLECTION_NAME)
    return _collection


def _get_embed_client() -> OpenAI:
    global _embed_client
    if _embed_client is None:
        if not EMBED_API_KEY:
            raise ValueError(
                "Missing EMBED_API_KEY (or OPENAI_API_KEY) in environment variables."
            )
        _embed_client = (
            OpenAI(api_key=EMBED_API_KEY, base_url=EMBED_BASE_URL)
            if EMBED_BASE_URL
            else OpenAI(api_key=EMBED_API_KEY)
        )
    return _embed_client


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings via the configured OpenAI-compatible embeddings API."""
    client = _get_embed_client()
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


def search_policy_documents(
    query: str,
    top_k: int = 4,
    jurisdiction: Optional[str] = None,
    include_global: bool = True,
) -> list[dict]:
    """
    Retrieve the top-k most relevant policy chunks for a query.
    If jurisdiction is given (e.g., 'AU-NSW'), optionally includes 'global' policies too.
    """
    collection = _get_collection()
    query_embedding = embed_texts([query])

    where_filter = None
    if jurisdiction:
        if include_global and jurisdiction != "global":
            where_filter = {"jurisdiction": {"$in": [jurisdiction, "global"]}}
        else:
            where_filter = {"jurisdiction": jurisdiction}

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for doc_text, meta, dist in zip(docs, metas, dists):
        similarity = round(1.0 - float(dist), 4)
        chunks.append({
            "doc_id": meta.get("doc_id", "UNKNOWN"),
            "title": meta.get("title", ""),
            "section": meta.get("section", ""),
            "jurisdiction": meta.get("jurisdiction", "global"),
            "source_file": meta.get("source_file", ""),
            "similarity": similarity,
            "snippet": doc_text[:400] + ("..." if len(doc_text) > 400 else ""),
            "content": doc_text,
        })

    return chunks


def get_policy_section(doc_id: str, section_keyword: Optional[str] = None) -> list[dict]:
    """
    Fetch chunks belonging to a specific policy document ID (e.g., 'POL-008'),
    optionally narrowed by a section title keyword.
    """
    collection = _get_collection()
    results = collection.get(
        where={"doc_id": doc_id.upper()},
        include=["documents", "metadatas"],
    )

    matches = []
    for doc_text, meta in zip(results.get("documents", []), results.get("metadatas", [])):
        section_name = meta.get("section", "")
        if section_keyword and section_keyword.lower() not in section_name.lower():
            continue
        matches.append({
            "doc_id": meta.get("doc_id", doc_id.upper()),
            "title": meta.get("title", ""),
            "section": section_name,
            "jurisdiction": meta.get("jurisdiction", "global"),
            "source_file": meta.get("source_file", ""),
            "content": doc_text,
        })

    return matches


if __name__ == "__main__":
    sample_query = "How much annual leave do NSW employees get and does it expire?"
    print(f"Query: {sample_query}\n")
    hits = search_policy_documents(
        sample_query, top_k=3, jurisdiction="AU-NSW")
    for i, h in enumerate(hits, start=1):
        print(
            f"[{i}] {h['doc_id']} | {h['section']} | score={h['similarity']} | {h['jurisdiction']}")
        print(f"    {h['snippet'][:200]}...\n")
