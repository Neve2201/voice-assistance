"""Audio preprocessing, validation, normalization, and resampling."""

import io
from typing import Tuple

import numpy as np
import soundfile as sf

from app.config.settings import get_settings
from app.core.exceptions import AudioValidationError
from app.core.logging import get_logger

logger = get_logger("speech.audio_processor")

TARGET_SAMPLE_RATE = 16000


def load_and_preprocess_audio(audio_bytes: bytes) -> Tuple[np.ndarray, int, float]:
    """Load audio bytes, validate duration/non-emptiness, convert to mono 16kHz float32.

    Returns:
        Tuple of (waveform_16k_mono, sample_rate, duration_seconds).
    """
    if not audio_bytes:
        raise AudioValidationError("Audio payload is empty.")

    settings = get_settings()
    try:
        data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    except Exception as exc:
        logger.warning(f"Failed to decode audio bytes: {exc}")
        raise AudioValidationError(f"Invalid or corrupted audio file: {exc}") from exc

    if data.size == 0:
        raise AudioValidationError("Decoded audio has zero samples.")

    # Convert stereo/multi-channel to mono
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    duration_sec = float(len(data) / sample_rate)
    if duration_sec <= 0.05:
        raise AudioValidationError("Audio duration is too short (< 0.05s).")
    if duration_sec > settings.MAX_AUDIO_DURATION_SEC:
        raise AudioValidationError(
            f"Audio duration ({duration_sec:.1f}s) exceeds limit of {settings.MAX_AUDIO_DURATION_SEC}s."
        )

    # Resample to 16kHz if needed using linear interpolation
    if sample_rate != TARGET_SAMPLE_RATE:
        num_samples = int(round(len(data) * TARGET_SAMPLE_RATE / sample_rate))
        old_indices = np.linspace(0, len(data) - 1, num=len(data))
        new_indices = np.linspace(0, len(data) - 1, num=num_samples)
        data = np.interp(new_indices, old_indices, data).astype(np.float32)
        sample_rate = TARGET_SAMPLE_RATE

    # Peak normalize to [-1.0, 1.0] if non-silent
    peak = float(np.max(np.abs(data)))
    if peak > 1e-6:
        data = (data / peak).astype(np.float32)

    return data, sample_rate, duration_sec
