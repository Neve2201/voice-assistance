"""Multilingual embedding generation using SentenceTransformers on centralized DEVICE."""

import os
import time
from typing import Any, List, Optional

import numpy as np

from app.config.settings import get_settings
from app.core.device import DEVICE_INFO
from app.core.exceptions import RAGError
from app.core.logging import get_logger

logger = get_logger("rag.embeddings")


class EmbeddingModel:
    """Lazy-loaded, cached multilingual embedding model with TF-IDF offline fallback."""

    def __init__(self) -> None:
        self._model: Any = None
        self._use_tfidf: bool = False
        self._tfidf: Any = None

    def _load_model(self):
        if self._model is not None or self._use_tfidf:
            return self._model

        if os.getenv("USE_LIGHTWEIGHT_MODE", "false").lower() == "true":
            from sklearn.feature_extraction.text import TfidfVectorizer

            logger.info("USE_LIGHTWEIGHT_MODE=true; using TF-IDF embeddings.")
            self._tfidf = TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2), stop_words="english", max_features=384
            )
            self._use_tfidf = True
            return None

        settings = get_settings()
        start = time.perf_counter()
        logger.info(
            f"Loading embedding model '{settings.EMBEDDING_MODEL_NAME}' on device='{DEVICE_INFO.device_str}'"
        )
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                settings.EMBEDDING_MODEL_NAME,
                device=DEVICE_INFO.device_str,
                local_files_only=True,
            )
            elapsed = time.perf_counter() - start
            logger.info(f"Embedding model loaded in {elapsed:.2f}s")
            return self._model
        except Exception as exc:
            logger.warning(
                f"SentenceTransformer unavailable locally ({exc}); falling back to TF-IDF embeddings."
            )
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2), stop_words="english", max_features=384
            )
            self._use_tfidf = True
            return None

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode a list of texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        model = self._load_model()
        if self._use_tfidf and self._tfidf is not None:
            if not hasattr(self._tfidf, "vocabulary_"):
                mat = self._tfidf.fit_transform(texts).toarray()
            else:
                mat = self._tfidf.transform(texts).toarray()
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return (mat / norms).astype(np.float32)

        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)


_embedding_instance: Optional[EmbeddingModel] = None


def get_embedding_model() -> EmbeddingModel:
    """Return singleton EmbeddingModel instance."""
    global _embedding_instance
    if _embedding_instance is None:
        _embedding_instance = EmbeddingModel()
    return _embedding_instance
