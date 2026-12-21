"""Language detection and validation for English and Hindi."""

import re
from typing import Tuple

from app.config.settings import get_settings
from app.core.exceptions import UnsupportedLanguageError
from app.core.logging import get_logger

logger = get_logger("speech.language_detection")

DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")


def detect_text_language(text: str) -> Tuple[str, float]:
    """Detect whether text is English ('en') or Hindi ('hi') using script heuristics.

    Returns:
        Tuple of (language_code, confidence).
    """
    if not text or not text.strip():
        return get_settings().DEFAULT_LANGUAGE, 0.0

    devanagari_count = len(DEVANAGARI_PATTERN.findall(text))
    latin_count = len(LATIN_PATTERN.findall(text))
    total = devanagari_count + latin_count

    if total == 0:
        return get_settings().DEFAULT_LANGUAGE, 0.5

    if devanagari_count > latin_count:
        return "hi", round(devanagari_count / total, 3)
    return "en", round(latin_count / total, 3)


def validate_supported_language(language: str) -> str:
    """Validate that a language code is in SUPPORTED_LANGUAGES."""
    settings = get_settings()
    lang = language.lower().strip()
    if lang not in settings.SUPPORTED_LANGUAGES:
        logger.warning(f"Unsupported language requested or detected: {lang}")
        raise UnsupportedLanguageError(lang)
    return lang
