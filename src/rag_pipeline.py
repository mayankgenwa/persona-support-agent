"""
rag_pipeline.py
───────────────
Full Retrieval-Augmented Generation (RAG) pipeline covering:

  1. Document Ingestion  — parse .txt, .md, and .pdf files from /data
  2. Chunking           — RecursiveCharacterTextSplitter with overlap
  3. Embedding          — HuggingFace all-MiniLM-L6-v2 (384-dim, runs locally)
  4. Vector Store       — ChromaDB persistent collection (cosine space)
  5. Retrieval          — Top-K cosine similarity search

This module is designed to ingest once and query many times.
The persistent ChromaDB directory prevents costly re-indexing on every startup.
"""

from __future__ import annotations

from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHROMA_DB_DIR,
    DATA_DIR,
    EMBEDDING_MODEL,
    TOP_K_RESULTS,
)


class LocalRAGPipeline:
    """
    Manages the full RAG lifecycle for the Persona-Adaptive Support Agent.

    Usage
    -----
    >>> pipeline = LocalRAGPipeline()
    >>> pipeline.ingest_all_documents()          # run once
    >>> chunks = pipeline.retrieve_context("How do I reset my password?")
    """

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

    def __init__(self, db_dir: str = CHROMA_DB_DIR) -> None:
        # Load HuggingFace model locally (downloads once ~80MB, cached after)
        print(f"[RAG] Loading embedding model '{EMBEDDING_MODEL}' ...")
        self.embed_model = SentenceTransformer(EMBEDDING_MODEL)

        # Persistent ChromaDB client — survives server restarts
        self.chroma_client = chromadb.PersistentClient(path=db_dir)

        # Use cosine distance so 1 - distance maps cleanly to cosine similarity
        self.collection = self.chroma_client.get_or_create_collection(
            name="support_kb",
            metadata={"hnsw:space": "cosine"},
        )

    # ── Embedding ─────────────────────────────────────────────────────────────

    def get_embedding(self, text: str) -> list[float]:
        """Convert a text string into a 384-dim float vector via all-MiniLM-L6-v2."""
        return self.embed_model.encode(text, convert_to_numpy=True).tolist()

    # ── Document Loading ──────────────────────────────────────────────────────

    def load_document(self, file_path: str) -> str:
        """
        Parse a document into a plain-text string based on its file extension.

        Supports
        --------
        .txt / .md  — native Python file read
        .pdf        — page-by-page extraction via pypdf
        """
        path = Path(file_path)

        if path.suffix in {".txt", ".md"}:
            with open(file_path, "r", encoding="utf-8") as fh:
                return fh.read()

        if path.suffix == ".pdf":
            reader = PdfReader(file_path)
            pages = []
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    pages.append(extracted.strip())
            return "\n\n".join(pages)

        raise ValueError(
            f"Unsupported file type '{path.suffix}'. "
            f"Supported: {self.SUPPORTED_EXTENSIONS}"
        )

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def ingest_document(self, doc_name: str, content: str) -> int:
        """
        Chunk a document and upsert its embeddings into the vector store.

        Skips chunks that already have an ID in the collection to prevent
        duplicate indexing across server restarts.

        Returns
        -------
        int  — number of new chunks actually added
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_text(content)
        added = 0

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{doc_name}_chunk_{idx}"

            # Idempotency check — skip if already indexed
            existing = self.collection.get(ids=[chunk_id])
            if existing["ids"]:
                continue

            embedding = self.get_embedding(chunk)
            self.collection.add(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{"source": doc_name, "chunk_index": idx}],
            )
            added += 1

        print(
            f"  [RAG] '{doc_name}' → {len(chunks)} chunks "
            f"({added} new, {len(chunks) - added} already indexed)"
        )
        return added

    def ingest_all_documents(self, data_dir: str = DATA_DIR) -> None:
        """
        Walk the data directory and ingest every supported file.
        Safe to call on every startup — duplicate chunks are skipped.
        """
        data_path = Path(data_dir)
        if not data_path.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        files = [
            f for f in data_path.iterdir()
            if f.is_file() and f.suffix in self.SUPPORTED_EXTENSIONS
        ]

        if not files:
            print("[RAG] WARNING: No supported documents found in data directory.")
            return

        print(f"\n[RAG] Ingesting {len(files)} document(s) from '{data_dir}' ...")
        for file_path in sorted(files):
            content = self.load_document(str(file_path))
            self.ingest_document(file_path.name, content)

        total = self.collection.count()
        print(f"[RAG] Knowledge base ready — {total} total chunks indexed.\n")

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve_context(self, query: str, top_k: int = TOP_K_RESULTS) -> list[dict]:
        """
        Perform a cosine-similarity search against the vector store.

        Parameters
        ----------
        query  : str  — the customer's support query
        top_k  : int  — number of most-relevant chunks to return

        Returns
        -------
        list[dict]  — each dict has keys: text, source, score (0–1)
                      higher score = more semantically similar
        """
        if self.collection.count() == 0:
            print("[RAG] WARNING: Collection is empty. Run ingest_all_documents() first.")
            return []

        effective_k = min(top_k, self.collection.count())
        query_vector = self.get_embedding(query)

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=effective_k,
            include=["documents", "metadatas", "distances"],
        )

        retrieved: list[dict] = []
        if results and results.get("documents"):
            docs      = results["documents"][0]
            metas     = results["metadatas"][0]
            distances = results.get("distances", [[0.0] * len(docs)])[0]

            for doc, meta, dist in zip(docs, metas, distances):
                # ChromaDB cosine distance ∈ [0, 1]; convert to similarity
                score = round(1.0 - dist, 4)
                retrieved.append({
                    "text":   doc,
                    "source": meta["source"],
                    "score":  score,
                })

        return retrieved


# ─── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = LocalRAGPipeline()
    pipeline.ingest_all_documents()

    query = "How do I fix a 401 Unauthorized error with my API key?"
    chunks = pipeline.retrieve_context(query)
    print(f"\nQuery: {query}")
    for i, chunk in enumerate(chunks, 1):
        print(f"\n--- Chunk {i} (score={chunk['score']}, source={chunk['source']}) ---")
        print(chunk["text"][:200])