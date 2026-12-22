"""FAISS vector retriever with source attribution."""

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import faiss

from app.config.settings import get_settings
from app.core.logging import get_logger
from app.rag.document_loader import DocumentChunk, load_knowledge_base
from app.rag.embeddings import get_embedding_model

logger = get_logger("rag.retriever")


@dataclass
class RetrievedDocument:
    """A retrieved knowledge base chunk with similarity score."""

    doc_id: str
    category: str
    title: str
    content: str
    score: float


class KnowledgeRetriever:
    """FAISS-backed semantic retriever for customer support knowledge."""

    def __init__(self, kb_path: Optional[Path] = None) -> None:
        self._kb_path = kb_path
        self._chunks: List[DocumentChunk] = []
        self._index: Optional[faiss.IndexFlatIP] = None

    def build_index(self) -> None:
        """Load documents, compute embeddings, and build FAISS IndexFlatIP."""
        start = time.perf_counter()
        self._chunks = load_knowledge_base(self._kb_path)
        if not self._chunks:
            self._index = None
            return

        texts = [f"{c.title}. {c.content}" for c in self._chunks]
        embeddings = get_embedding_model().encode(texts)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        self._index = index
        elapsed = time.perf_counter() - start
        logger.info(f"Built FAISS index with {len(self._chunks)} chunks in {elapsed:.2f}s")

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedDocument]:
        """Retrieve top-k relevant knowledge base chunks for a query."""
        if not query or not query.strip():
            return []

        if self._index is None:
            self.build_index()

        if self._index is None or not self._chunks:
            return []

        settings = get_settings()
        k = min(top_k or settings.RAG_TOP_K, len(self._chunks))
        query_vec = get_embedding_model().encode([query])
        scores, indices = self._index.search(query_vec, k)

        threshold = (
            0.01
            if os.getenv("USE_LIGHTWEIGHT_MODE", "false").lower() == "true"
            else settings.RAG_SCORE_THRESHOLD
        )
        results: List[RetrievedDocument] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            if float(score) < threshold:
                continue
            chunk = self._chunks[idx]
            results.append(
                RetrievedDocument(
                    doc_id=chunk.doc_id,
                    category=chunk.category,
                    title=chunk.title,
                    content=chunk.content,
                    score=round(float(score), 4),
                )
            )
        return results


_retriever_instance: Optional[KnowledgeRetriever] = None


def get_retriever() -> KnowledgeRetriever:
    """Return singleton KnowledgeRetriever instance."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = KnowledgeRetriever()
    return _retriever_instance
