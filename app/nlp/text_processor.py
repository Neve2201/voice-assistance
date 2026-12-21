"""Text normalization and preprocessing for English and Hindi queries."""

import re
import unicodedata


def normalize_text(text: str) -> str:
    """Normalize unicode, collapse whitespace, and strip leading/trailing spaces."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized
