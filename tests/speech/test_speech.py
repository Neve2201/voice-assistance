"""Tests for audio preprocessing, language detection, and TTS."""

import asyncio
import io

import numpy as np
import pytest
import soundfile as sf

from app.core.exceptions import AudioValidationError, TTSError, UnsupportedLanguageError
from app.speech.audio_processor import load_and_preprocess_audio
from app.speech.language_detection import detect_text_language, validate_supported_language
from app.speech.text_to_speech import synthesize_speech


def _make_wav_bytes(duration_sec: float = 0.5, sample_rate: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    wave = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, sample_rate, format="WAV")
    return buf.getvalue()


def test_audio_preprocessing_valid():
    wav_bytes = _make_wav_bytes(0.5, 22050)
    data, sr, dur = load_and_preprocess_audio(wav_bytes)
    assert sr == 16000
    assert 0.45 <= dur <= 0.55
    assert data.ndim == 1


def test_audio_preprocessing_invalid():
    with pytest.raises(AudioValidationError):
        load_and_preprocess_audio(b"")
    with pytest.raises(AudioValidationError):
        load_and_preprocess_audio(b"not a valid wav file")


def test_language_detection():
    lang_en, _ = detect_text_language("Where is my order?")
    assert lang_en == "en"
    lang_hi, _ = detect_text_language("मेरा ऑर्डर कहाँ है?")
    assert lang_hi == "hi"
    with pytest.raises(UnsupportedLanguageError):
        validate_supported_language("fr")


def test_tts_empty_and_unsupported():
    with pytest.raises(TTSError):
        asyncio.run(synthesize_speech("", "en"))
    with pytest.raises(UnsupportedLanguageError):
        asyncio.run(synthesize_speech("Bonjour", "fr"))


def test_tts_english_and_hindi():
    en_audio = asyncio.run(synthesize_speech("Hello, how can I help you?", "en"))
    assert len(en_audio) > 100
    hi_audio = asyncio.run(synthesize_speech("नमस्ते, मैं आपकी क्या मदद कर सकता हूँ?", "hi"))
    assert len(hi_audio) > 100
