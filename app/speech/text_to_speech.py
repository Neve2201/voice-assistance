"""Multilingual Text-to-Speech (TTS) using edge-tts for English and Hindi."""

import io
import time
from typing import Dict

import edge_tts

from app.core.exceptions import TTSError
from app.core.logging import get_logger
from app.speech.language_detection import validate_supported_language

logger = get_logger("speech.tts")

VOICE_MAP: Dict[str, str] = {
    "en": "en-US-AriaNeural",
    "hi": "hi-IN-SwaraNeural",
}


async def synthesize_speech(text: str, language: str = "en") -> bytes:
    """Convert text into MP3 audio bytes using edge-tts.

    Args:
        text: The text to synthesize.
        language: Supported language code ('en' or 'hi').

    Returns:
        MP3 audio bytes.
    """
    if not text or not text.strip():
        raise TTSError("Cannot synthesize empty text.")

    lang = validate_supported_language(language)
    voice = VOICE_MAP[lang]
    start = time.perf_counter()

    try:
        communicate = edge_tts.Communicate(text=text.strip(), voice=voice)
        audio_buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_buffer.write(chunk["data"])

        audio_bytes = audio_buffer.getvalue()
        if not audio_bytes:
            raise TTSError("TTS engine returned empty audio.")

        elapsed = time.perf_counter() - start
        logger.info(f"TTS completed in {elapsed:.2f}s | lang={lang} | voice={voice} | bytes={len(audio_bytes)}")
        return audio_bytes
    except TTSError:
        raise
    except Exception as exc:
        logger.error(f"TTS synthesis failed for lang={lang}: {exc}")
        raise TTSError(f"Speech synthesis failed: {exc}") from exc
