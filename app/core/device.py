"""Centralized hardware and CUDA device detection."""

from dataclasses import dataclass
from typing import Optional

import torch

from app.core.logging import get_logger

logger = get_logger("device")


@dataclass(frozen=True)
class DeviceInfo:
    """Hardware and PyTorch device capabilities."""

    device: torch.device
    device_str: str
    cuda_available: bool
    gpu_name: Optional[str]
    cuda_version: Optional[str]
    pytorch_version: str
    total_vram_mb: Optional[float]


def detect_device() -> DeviceInfo:
    """Detect CUDA GPU if available and compatible; otherwise fall back to CPU."""
    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")
    gpu_name: Optional[str] = None
    cuda_version: Optional[str] = None
    total_vram_mb: Optional[float] = None

    if cuda_available:
        try:
            gpu_name = torch.cuda.get_device_name(0)
            cuda_version = torch.version.cuda
            props = torch.cuda.get_device_properties(0)
            total_vram_mb = round(props.total_memory / (1024 * 1024), 2)
            logger.info(
                f"CUDA GPU detected: {gpu_name} | CUDA {cuda_version} | VRAM {total_vram_mb} MB"
            )
        except Exception as exc:
            logger.warning(f"CUDA reported available but initialization failed: {exc}. Falling back to CPU.")
            cuda_available = False
            device = torch.device("cpu")
            gpu_name = None
            cuda_version = None
            total_vram_mb = None
    else:
        logger.info(
            f"No compatible CUDA GPU detected. Selected device: cpu | PyTorch {torch.__version__}"
        )

    return DeviceInfo(
        device=device,
        device_str=str(device),
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        cuda_version=cuda_version,
        pytorch_version=torch.__version__,
        total_vram_mb=total_vram_mb,
    )


DEVICE_INFO: DeviceInfo = detect_device()
DEVICE: torch.device = DEVICE_INFO.device


def get_gpu_memory_stats() -> dict:
    """Return current GPU memory usage in MB if CUDA is active, else empty stats."""
    if not DEVICE_INFO.cuda_available:
        return {"cuda_available": False, "allocated_mb": 0.0, "reserved_mb": 0.0}
    return {
        "cuda_available": True,
        "allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2),
        "reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 2),
    }
