from rag.retriever import CHROMA_DIR, COLLECTION_NAME, embed_texts
import re
import sys
from pathlib import Path
from typing import List, Dict

import chromadb
from pypdf import PdfReader

# Ensure project root is on sys.path so `rag.retriever` imports cleanly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


POLICIES_DIR = ROOT_DIR / "policies"
MAX_CHUNK_CHARS = 1500
CHUNK_OVERLAP_CHARS = 200
BATCH_SIZE = 50


def read_file_text(path: Path) -> str:
    """Read text from .md, .txt, or .pdf policy documents."""
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                pages.append(text.strip())
        return "\n\n".join(pages)
    return ""


def infer_doc_id(filename: str) -> str:
    """Extract policy ID like POL-001 from filename."""
    match = re.search(r"(POL-\d{3})", filename, flags=re.IGNORECASE)
    return match.group(1).upper() if match else Path(filename).stem.upper()


def infer_title(text: str, filename: str) -> str:
    """Use the first heading or non-empty line as the document title."""
    for line in text.splitlines():
        cleaned = line.strip().lstrip("#").strip()
        if cleaned:
            return cleaned[:160]
    return Path(filename).stem.replace("_", " ")


def infer_jurisdiction(filename: str, text: str) -> str:
    """Detect regional addenda so jurisdiction filtering works cleanly."""
    lower_name = filename.lower()
    if "nsw" in lower_name or "australia" in lower_name:
        return "AU-NSW"
    if "tx" in lower_name or "texas" in lower_name:
        return "US-TX"
    if "ca_on" in lower_name or "ontario" in lower_name:
        return "CA-ON"
    return "global"


def split_long_text(text: str, max_chars: int = MAX_CHUNK_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> List[str]:
    """Split an oversized section into overlapping windows."""
    if len(text) <= max_chars:
        return [text.strip()] if text.strip() else []

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = start + max_chars
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_by_headings(text: str, default_section: str) -> List[Dict[str, str]]:
    """Split policy text by Markdown headings or SECTION lines to keep rules intact."""
    heading_pattern = re.compile(
        r"^(#{1,3}\s+.+|SECTION\s+\d+[^\n]*)", flags=re.MULTILINE | re.IGNORECASE)
    matches = list(heading_pattern.finditer(text))

    if not matches:
        return [
            {"section": f"{default_section} (part {i})" if i >
             1 else default_section, "content": c}
            for i, c in enumerate(split_long_text(text), start=1)
        ]

    sections: List[Dict[str, str]] = []
    # Include any preamble before the first heading
    preamble = text[: matches[0].start()].strip()
    if preamble:
        for i, c in enumerate(split_long_text(preamble), start=1):
            sections.append({"section": f"{default_section} (intro {i})" if i >
                            1 else default_section, "content": c})

    for idx, match in enumerate(matches):
        section_title = match.group(1).lstrip("#").strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if not body:
            continue
        parts = split_long_text(body)
        for p_idx, part in enumerate(parts, start=1):
            label = f"{section_title} (part {p_idx})" if len(
                parts) > 1 else section_title
            sections.append({"section": label, "content": part})

    return sections


def build_index() -> None:
    if not POLICIES_DIR.exists():
        raise FileNotFoundError(f"Policies folder not found: {POLICIES_DIR}")

    files = sorted(
        p for p in POLICIES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
    )
    if not files:
        raise RuntimeError(
            f"No .md, .txt, or .pdf files found in {POLICIES_DIR}")

    all_ids: List[str] = []
    all_docs: List[str] = []
    all_metas: List[Dict[str, str]] = []

    for path in files:
        raw_text = read_file_text(path)
        if not raw_text.strip():
            print(f"[SKIP] Empty file: {path.name}")
            continue

        doc_id = infer_doc_id(path.name)
        title = infer_title(raw_text, path.name)
        jurisdiction = infer_jurisdiction(path.name, raw_text)
        chunks = chunk_by_headings(raw_text, title)
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", path.name)

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{safe_name}_{idx:03d}"
            all_ids.append(chunk_id)
            all_docs.append(chunk["content"])
            all_metas.append({
                "doc_id": doc_id,
                "title": title,
                "section": chunk["section"],
                "jurisdiction": jurisdiction,
                "source_file": path.name,
            })

        print(
            f"[OK] {path.name} -> {doc_id} ({jurisdiction}), {len(chunks)} chunks")

    # Recreate Chroma collection cleanly so vector dimensions match the embedding API
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    print(f"\nEmbedding {len(all_docs)} chunks in batches of {BATCH_SIZE}...")
    for start in range(0, len(all_docs), BATCH_SIZE):
        end = start + BATCH_SIZE
        batch_ids = all_ids[start:end]
        batch_docs = all_docs[start:end]
        batch_metas = all_metas[start:end]
        batch_embeddings = embed_texts(batch_docs)
        collection.add(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_metas,
            embeddings=batch_embeddings,
        )
        print(
            f"  Indexed chunks {start + 1}–{min(end, len(all_docs))} / {len(all_docs)}")

    print(f"\nDone! Saved {len(all_docs)} chunks to {CHROMA_DIR.resolve()}")


if __name__ == "__main__":
    build_index()
