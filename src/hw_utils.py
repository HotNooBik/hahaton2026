"""Hardware telemetry and standardized train_meta.json writer."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import socket

import numpy as np


def _get_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, val = line.split(":", 1)
                if val.strip():
                    return val.strip()
    proc = platform.processor() or platform.machine()
    return proc or "unknown"


def _get_ram_gb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024.0 * 1024.0), 2)
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024.0**3), 2)
    except Exception:
        return None


def collect_hardware_info() -> dict:
    """Collect CPU, RAM, OS, Python, PyTorch, and CUDA GPU metadata."""
    torch_version = None
    cuda_version = None
    gpu_name = "CPU only"
    gpu_vram_gb = None

    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            gpu_vram_gb = round(props.total_memory / (1024.0**3), 2)
    except ImportError:
        pass

    return {
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "cpu_model": _get_cpu_model(),
        "cpu_cores": os.cpu_count(),
        "ram_gb": _get_ram_gb(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
    }


def save_train_meta(
    model_dir: Path | str,
    *,
    model_id: str,
    display_name: str,
    author: str,
    model_type: str,
    architecture: str,
    description: str,
    fold: str = "fold_0",
    seed: int = 42,
    train_time_sec: float | None = None,
    n_params: int | None = None,
    extra: dict | None = None,
) -> Path:
    """Write standardized train_meta.json into model_dir with auto-detected hardware."""
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_id": model_id,
        "display_name": display_name,
        "author": author,
        "model_type": model_type,
        "architecture": architecture,
        "description": description,
        "fold": fold,
        "seed": int(seed),
        "train_time_sec": None if train_time_sec is None else round(float(train_time_sec), 3),
        "n_params": None if n_params is None else int(n_params),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": collect_hardware_info(),
        "extra": extra or {},
    }
    meta_path = out_dir / "train_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path
