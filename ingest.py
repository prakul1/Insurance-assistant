"""Read the documents, split them into overlapping chunks, embed, store in ChromaDB."""
import logging
import pathlib

import chromadb
from chromadb.config import Settings

import llm

ROOT = pathlib.Path(__file__).parent
DOCS_DIR = ROOT / "docs"
DB_DIR = str(ROOT / "chroma_db")
COLLECTION = "insurance_docs"
log = logging.getLogger("ingest")


def chunk_text(text, size=60, overlap=15):
    """Split text into chunks of `size` words; neighbours share `overlap` words."""
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):  # this chunk reached the end
            break
    return chunks


def _client():
    return chromadb.PersistentClient(path=DB_DIR, settings=Settings(anonymized_telemetry=False))


def get_collection():
    # cosine distance suits OpenAI embeddings
    return _client().get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def ingest():
    client = _client()
    client.get_or_create_collection(COLLECTION)
    client.delete_collection(COLLECTION)  # start fresh so re-running never duplicates
    collection = get_collection()
    for path in sorted(DOCS_DIR.glob("*.md")):
        chunks = chunk_text(path.read_text())
        collection.add(
            ids=[f"{path.name}-{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=llm.embed(chunks),
            metadatas=[{"source": path.name} for _ in chunks])
        log.info("ingested %s: %d chunks", path.name, len(chunks))
    return collection.count()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
    print(f"Stored {ingest()} chunks in {DB_DIR}")
