"""Reproducibility, device, hardware and JSON utilities."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""

    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch random number generators."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_device(override: str = "auto") -> torch.device:
    """Select CUDA, then MPS, then CPU unless explicitly overridden."""

    if override != "auto":
        device = torch.device(override)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sysctl_value(key: str) -> str | None:
    """Read a small hardware value from macOS sysctl, returning None on failure."""

    try:
        completed = subprocess.run(
            ["sysctl", "-n", key],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value or None


def hardware_info(device: torch.device) -> dict[str, Any]:
    """Collect hardware metadata relevant to reproducing the measurements."""

    chip = _sysctl_value("machdep.cpu.brand_string") or platform.processor() or platform.machine()
    memory_text = _sysctl_value("hw.memsize")
    memory_bytes = int(memory_text) if memory_text and memory_text.isdigit() else None
    accelerator_name = None
    if device.type == "cuda" and torch.cuda.is_available():
        accelerator_name = torch.cuda.get_device_name(device)
    elif device.type == "mps":
        accelerator_name = chip
    return {
        "system": platform.system(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": chip,
        "model": _sysctl_value("hw.model"),
        "cpu_count_logical": os.cpu_count(),
        "memory_bytes": memory_bytes,
        "selected_device": device.type,
        "accelerator_name": accelerator_name,
    }


def package_versions() -> dict[str, str]:
    """Return versions of packages that affect numerical results."""

    import datasets
    import matplotlib
    import transformers

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON object with stable formatting."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False, allow_nan=False)
        handle.write("\n")


def finite_or_none(value: float) -> float | None:
    """Return a finite float or None so metrics stay valid JSON."""

    return float(value) if np.isfinite(value) else None
