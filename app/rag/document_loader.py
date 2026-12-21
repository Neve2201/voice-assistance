"""Knowledge base document loader and text chunker."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

from app.config.settings import get_settings
from app.core.exceptions import RAGError
from app.core.logging import get_logger

logger = get_logger("rag.document_loader")


@dataclass
class DocumentChunk:
    """A single indexed chunk from the knowledge base."""

    doc_id: str
    category: str
    title: str
    content: str


def load_knowledge_base(kb_path: Path | None = None) -> List[DocumentChunk]:
    """Load and parse knowledge base JSON documents into chunks."""
    settings = get_settings()
    target_path = kb_path or (settings.KNOWLEDGE_BASE_DIR / "support_kb.json")

    if not target_path.exists():
        raise RAGError(f"Knowledge base file not found: {target_path}")

    try:
        raw = json.loads(target_path.read_text(encoding="utf-8"))
        chunks: List[DocumentChunk] = []
        seen_ids = set()
        for item in raw:
            doc_id = str(item["id"])
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    category=str(item.get("category", "general")),
                    title=str(item.get("title", "")),
                    content=str(item.get("content", "")),
                )
            )
        logger.info(f"Loaded {len(chunks)} knowledge base chunks from {target_path.name}")
        return chunks
    except Exception as exc:
        logger.error(f"Failed to load knowledge base: {exc}")
        raise RAGError(f"Knowledge base loading failed: {exc}") from exc
