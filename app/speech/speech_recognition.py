"""Multilingual Automatic Speech Recognition (ASR) using faster-whisper."""

import io
import os
import time
from dataclasses import dataclass
from typing import Optional

import httpx
import numpy as np
import soundfile as sf

from app.config.settings import get_settings
from app.core.device import DEVICE_INFO
from app.core.exceptions import SpeechRecognitionError
from app.core.logging import get_logger
from app.speech.language_detection import validate_supported_language

logger = get_logger("speech.asr")


@dataclass
class TranscriptionResult:
    """Result from ASR transcription."""

    text: str
    language: str
    language_probability: float
    duration_seconds: float
    inference_time_seconds: float


class SpeechRecognizer:
    """Lazy-loaded, cached faster-whisper ASR engine with CPU/CUDA support."""

    def __init__(self) -> None:
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model

        settings = get_settings()
        device = "cuda" if DEVICE_INFO.cuda_available else "cpu"
        compute_type = settings.WHISPER_COMPUTE_TYPE
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        start = time.perf_counter()
        logger.info(
            f"Loading faster-whisper model='{settings.WHISPER_MODEL_SIZE}' on device='{device}' compute_type='{compute_type}'"
        )
        try:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                settings.WHISPER_MODEL_SIZE,
                device=device,
                compute_type=compute_type,
            )
            elapsed = time.perf_counter() - start
            logger.info(f"faster-whisper model loaded in {elapsed:.2f}s")
            return self._model
        except Exception as exc:
            logger.error(f"Failed to load faster-whisper model: {exc}")
            raise SpeechRecognitionError(f"ASR model initialization failed: {exc}") from exc

    def transcribe(
        self,
        audio_array: np.ndarray,
        duration_seconds: float,
        language_hint: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe 16kHz mono float32 audio into text and detect language."""
        if language_hint is not None:
            language_hint = validate_supported_language(language_hint)

        groq_api_key = os.getenv("GROQ_API_KEY")
        if groq_api_key:
            return self._transcribe_groq(
                audio_array=audio_array,
                duration_seconds=duration_seconds,
                language_hint=language_hint,
                api_key=groq_api_key,
            )

        model = self._load_model()
        start = time.perf_counter()
        try:
            segments, info = model.transcribe(
                audio_array,
                language=language_hint,
                beam_size=5,
                vad_filter=True,
            )
            text_parts = [seg.text.strip() for seg in segments if seg.text.strip()]
            transcript = " ".join(text_parts).strip()
            detected_lang = language_hint or getattr(info, "language", "en")
            lang_prob = float(getattr(info, "language_probability", 1.0))
            elapsed = time.perf_counter() - start

            logger.info(
                f"ASR completed in {elapsed:.2f}s | lang={detected_lang} ({lang_prob:.2f}) | chars={len(transcript)}"
            )
            return TranscriptionResult(
                text=transcript,
                language=detected_lang,
                language_probability=round(lang_prob, 3),
                duration_seconds=round(duration_seconds, 3),
                inference_time_seconds=round(elapsed, 3),
            )
        except Exception as exc:
            logger.error(f"ASR transcription failed: {exc}")
            raise SpeechRecognitionError(f"ASR transcription failed: {exc}") from exc

    def _transcribe_groq(
        self,
        audio_array: np.ndarray,
        duration_seconds: float,
        language_hint: Optional[str],
        api_key: str,
    ) -> TranscriptionResult:
        """Transcribe audio via Groq's Whisper API to avoid local model RAM usage."""
        start = time.perf_counter()
        buf = io.BytesIO()
        sf.write(buf, audio_array, 16000, format="WAV")
        buf.seek(0)

        data = {"model": "whisper-large-v3-turbo", "response_format": "verbose_json"}
        if language_hint:
            data["language"] = language_hint

        try:
            resp = httpx.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                data=data,
                files={"file": ("audio.wav", buf, "audio/wav")},
                timeout=30.0,
            )
            resp.raise_for_status()
            payload = resp.json()
            transcript = (payload.get("text") or "").strip()
            detected_lang = language_hint or payload.get("language", "en")
            if detected_lang not in ("en", "hi"):
                detected_lang = "en"
            elapsed = time.perf_counter() - start
            logger.info(
                f"Groq ASR completed in {elapsed:.2f}s | lang={detected_lang} | chars={len(transcript)}"
            )
            return TranscriptionResult(
                text=transcript,
                language=detected_lang,
                language_probability=1.0,
                duration_seconds=round(duration_seconds, 3),
                inference_time_seconds=round(elapsed, 3),
            )
        except Exception as exc:
            logger.error(f"Groq ASR transcription failed: {exc}")
            raise SpeechRecognitionError(f"Groq ASR transcription failed: {exc}") from exc
            raise SpeechRecognitionError(f"Transcription failed: {exc}") from exc


_asr_instance: Optional[SpeechRecognizer] = None


def get_speech_recognizer() -> SpeechRecognizer:
    """Return singleton SpeechRecognizer instance."""
    global _asr_instance
    if _asr_instance is None:
        _asr_instance = SpeechRecognizer()
    return _asr_instance
