import os
import re
from pathlib import Path
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

POLICIES_DIR = Path("policies")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "adigrid_policies"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def infer_doc_id(filename: str) -> str:
    match = re.match(r"(POL-\d+)", filename, re.IGNORECASE)
    return match.group(1).upper() if match else Path(filename).stem.upper()


def infer_jurisdiction(filename: str, text: str) -> str:
    name_lower = filename.lower()
    if "nsw" in name_lower or "australia" in name_lower:
        return "AU-NSW"
    if "texas" in name_lower or "us-tx" in name_lower:
        return "US-TX"
    if "ontario" in name_lower or "ca-on" in name_lower:
        return "CA-ON"
    return "global"


def extract_title(filename: str, text: str) -> str:
    for line in text.splitlines():
        clean = line.strip().lstrip("#").strip()
        if clean:
            return clean[:120]
    return Path(filename).stem.replace("_", " ")


def read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return ""


def chunk_by_headings(text: str, max_chars: int = 1200, overlap: int = 150) -> list[dict]:
    # Split on Markdown headers (## ) or TXT section headers (SECTION 1.)
    pattern = re.compile(r"(?=^#{1,3}\s+|^SECTION\s+\d+\.)", re.MULTILINE | re.IGNORECASE)
    raw_sections = [s.strip() for s in pattern.split(text) if s.strip()]

    chunks = []
    for raw in raw_sections:
        lines = raw.splitlines()
        header = lines[0].lstrip("#").strip()[:100] if lines else "General"

        if len(raw) <= max_chars:
            chunks.append({"section": header, "content": raw})
        else:
            # Fallback sliding window for long sections
            start = 0
            part = 1
            while start < len(raw):
                end = start + max_chars
                piece = raw[start:end].strip()
                if piece:
                    chunks.append({
                        "section": f"{header} (part {part})",
                        "content": piece,
                    })
                    part += 1
                start += max_chars - overlap
    return chunks


def build_index() -> None:
    if not POLICIES_DIR.exists():
        raise FileNotFoundError(f"Policies folder not found: {POLICIES_DIR.resolve()}")

    files = sorted(
        p for p in POLICIES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
    )
    if not files:
        raise ValueError(f"No .md, .txt, or .pdf files found in {POLICIES_DIR}")

    print(f"Found {len(files)} policy file(s). Loading embedding model '{EMBED_MODEL_NAME}'...")
    model = SentenceTransformer(EMBED_MODEL_NAME)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Rebuild deterministically from scratch
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    ids, documents, metadatas = [], [], []

    for path in files:
        text = read_file(path)
        if not text.strip():
            print(f"  [SKIP] Empty text: {path.name}")
            continue

        doc_id = infer_doc_id(path.name)
        title = extract_title(path.name, text)
        jurisdiction = infer_jurisdiction(path.name, text)
        chunks = chunk_by_headings(text)

        for idx, chunk in enumerate(chunks):
            safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", path.name)
            chunk_id = f"{safe_name}_{idx:03d}"
            ids.append(chunk_id)
            documents.append(chunk["content"])
            metadatas.append({
                "doc_id": doc_id,
                "title": title,
                "section": chunk["section"],
                "jurisdiction": jurisdiction,
                "source_file": path.name,
            })

        print(f"  [OK] {path.name} -> {len(chunks)} chunks (doc_id={doc_id}, jurisdiction={jurisdiction})")

    print(f"Embedding {len(documents)} chunks...")
    embeddings = model.encode(documents, show_progress_bar=True).tolist()

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"\nDone! Saved {collection.count()} chunks to {CHROMA_DIR.resolve()}")


if __name__ == "__main__":
    build_index()