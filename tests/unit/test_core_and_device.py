"""Unit tests for configuration, logging, hardware device detection, and security."""

import pytest
import torch

from app.config.settings import get_settings
from app.core.device import DEVICE, DEVICE_INFO, get_gpu_memory_stats
from app.core.exceptions import AudioValidationError
from app.core.logging import get_logger
from app.core.security import InMemoryRateLimiter, sanitize_text_input, validate_audio_upload


def test_settings_loaded():
    settings = get_settings()
    assert "en" in settings.SUPPORTED_LANGUAGES
    assert "hi" in settings.SUPPORTED_LANGUAGES
    assert settings.DEFAULT_LANGUAGE == "en"


def test_logging_creates_root_log():
    logger = get_logger("test")
    logger.info("Test log entry")
    assert get_settings().ROOT_LOG_FILE.exists()


def test_device_detection_consistent():
    assert isinstance(DEVICE, torch.device)
    assert DEVICE_INFO.device == DEVICE
    stats = get_gpu_memory_stats()
    assert "cuda_available" in stats


@pytest.mark.gpu
def test_cuda_tensor_execution():
    if not DEVICE_INFO.cuda_available:
        pytest.skip("No compatible CUDA GPU available on this machine.")
    t = torch.ones((2, 2), device=DEVICE)
    assert t.device.type == "cuda"


def test_audio_upload_validation():
    with pytest.raises(AudioValidationError):
        validate_audio_upload("test.wav", b"")
    with pytest.raises(AudioValidationError):
        validate_audio_upload("malware.exe", b"1234")
    validate_audio_upload("valid.wav", b"RIFF1234")


def test_sanitize_text_input():
    dirty = "Hello\x00World\x07!"
    assert sanitize_text_input(dirty) == "HelloWorld!"


def test_rate_limiter():
    limiter = InMemoryRateLimiter(max_requests=2, window_seconds=60)
    assert limiter.is_allowed("client1") is True
    assert limiter.is_allowed("client1") is True
    assert limiter.is_allowed("client1") is False
