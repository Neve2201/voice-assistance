"""Security utilities: input validation, rate limiting, and sanitization."""

import re
import time
from collections import defaultdict
from typing import Dict, List

from app.config.settings import get_settings
from app.core.exceptions import AudioValidationError

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm"}


def validate_audio_upload(filename: str, content: bytes) -> None:
    """Validate uploaded audio filename, extension, and size."""
    settings = get_settings()
    if not content:
        raise AudioValidationError("Uploaded audio file is empty.")

    max_bytes = settings.MAX_AUDIO_SIZE_MB * 1024 * 1024
    if len(content) > max_bytes:
        raise AudioValidationError(
            f"Audio file exceeds maximum allowed size of {settings.MAX_AUDIO_SIZE_MB} MB."
        )

    ext = ""
    if "." in filename:
        ext = "." + filename.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise AudioValidationError(
            f"Unsupported audio format '{ext}'. Allowed: {sorted(ALLOWED_AUDIO_EXTENSIONS)}"
        )


def sanitize_text_input(text: str, max_length: int = 2000) -> str:
    """Strip control characters and enforce length limits on user text."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text).strip()
    return cleaned[:max_length]


class InMemoryRateLimiter:
    """Simple sliding-window rate limiter per client key."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: Dict[str, List[float]] = defaultdict(list)

    def is_allowed(self, client_key: str) -> bool:
        """Return True if client is within rate limit, False otherwise."""
        now = time.time()
        cutoff = now - self.window_seconds
        timestamps = [t for t in self._requests[client_key] if t > cutoff]
        if len(timestamps) >= self.max_requests:
            self._requests[client_key] = timestamps
            return False
        timestamps.append(now)
        self._requests[client_key] = timestamps
        return True
