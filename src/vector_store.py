"""
vector_store.py
----------------
A lightweight RAG (Retrieval-Augmented Generation) vector store.

Design notes for reviewers:
- Uses TF-IDF + cosine similarity out of the box so the project runs with
  zero external API keys and zero network calls (good for demos, CI, and
  interviews where you need to show it working live).
- The `EmbeddingBackend` interface is swappable: drop in a real embedding
  model (Azure OpenAI embeddings, Bedrock Titan Embeddings, sentence-transformers,
  etc.) by implementing `embed(texts: list[str]) -> np.ndarray` and passing it
  to VectorStore(backend=...). This mirrors how a "shared RAG service" in an
  enterprise platform decouples retrieval logic from the embedding provider.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional, Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


class EmbeddingBackend(Protocol):
    def embed(self, texts: List[str]) -> np.ndarray:
        ...


class TfidfBackend:
    """Default zero-dependency embedding backend."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self._fitted = False

    def fit(self, corpus: List[str]) -> None:
        self.vectorizer.fit(corpus)
        self._fitted = True

    def embed(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfBackend must be fit() before embed()")
        return self.vectorizer.transform(texts).toarray()


class VectorStore:
    """
    Minimal in-memory vector store supporting:
      - document ingestion with chunking
      - similarity search (top-k retrieval)
      - metadata filtering (e.g. by region/business unit, echoing
        "coordinate with data owners and regions for knowledge onboarding")
    """

    def __init__(self, backend: Optional[EmbeddingBackend] = None):
        self.backend = backend or TfidfBackend()
        self.documents: List[Document] = []
        self._matrix: Optional[np.ndarray] = None

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> List[str]:
        """Simple sliding-window chunker by word count."""
        words = text.split()
        if len(words) <= chunk_size:
            return [text]
        chunks = []
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunks.append(" ".join(words[start:end]))
            if end == len(words):
                break
            start = end - overlap
        return chunks

    def ingest_directory(self, directory: str, region: str = "global") -> int:
        """Load all .md/.txt files from a directory as knowledge base documents."""
        count = 0
        for fname in sorted(os.listdir(directory)):
            if not fname.endswith((".md", ".txt")):
                continue
            path = os.path.join(directory, fname)
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
            for i, chunk in enumerate(self.chunk_text(raw)):
                self.documents.append(
                    Document(
                        doc_id=f"{fname}::chunk{i}",
                        text=chunk,
                        metadata={"source": fname, "region": region},
                    )
                )
                count += 1
        self._reindex()
        return count

    def add_document(self, doc_id: str, text: str, metadata: Optional[dict] = None) -> None:
        self.documents.append(Document(doc_id=doc_id, text=text, metadata=metadata or {}))
        self._reindex()

    def _reindex(self) -> None:
        corpus = [d.text for d in self.documents]
        if isinstance(self.backend, TfidfBackend):
            self.backend.fit(corpus)
        self._matrix = self.backend.embed(corpus)

    def search(
        self,
        query: str,
        top_k: int = 3,
        region_filter: Optional[str] = None,
    ) -> List[dict]:
        if not self.documents:
            return []
        query_vec = self.backend.embed([query])
        sims = cosine_similarity(query_vec, self._matrix)[0]

        ranked = sorted(
            zip(self.documents, sims), key=lambda x: x[1], reverse=True
        )

        results = []
        for doc, score in ranked:
            if region_filter and doc.metadata.get("region") not in (region_filter, "global"):
                continue
            if score <= 0:
                continue
            results.append(
                {
                    "doc_id": doc.doc_id,
                    "text": doc.text,
                    "score": round(float(score), 4),
                    "metadata": doc.metadata,
                }
            )
            if len(results) >= top_k:
                break
        return results

    def stats(self) -> dict:
        return {
            "total_chunks": len(self.documents),
            "sources": sorted({d.metadata.get("source", "unknown") for d in self.documents}),
            "regions": sorted({d.metadata.get("region", "global") for d in self.documents}),
        }
