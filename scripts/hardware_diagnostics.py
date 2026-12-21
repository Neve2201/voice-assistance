"""Hardware and CUDA diagnostics script."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.device import DEVICE_INFO, get_gpu_memory_stats  # noqa: E402


def main() -> None:
    report = {
        "device": DEVICE_INFO.device_str,
        "cuda_available": DEVICE_INFO.cuda_available,
        "gpu_name": DEVICE_INFO.gpu_name,
        "cuda_version": DEVICE_INFO.cuda_version,
        "pytorch_version": DEVICE_INFO.pytorch_version,
        "total_vram_mb": DEVICE_INFO.total_vram_mb,
        "gpu_memory": get_gpu_memory_stats(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
