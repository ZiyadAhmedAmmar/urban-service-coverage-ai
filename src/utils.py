"""Shared utilities for configuration, logging, reproducibility, device selection, and I/O."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def get_project_root() -> Path:
    """Return the project root directory resolved from this module's location."""
    return Path(__file__).resolve().parent.parent


def resolve_path(path_like: str | Path, project_root: Path | None = None) -> Path:
    """Resolve relative paths against the project root."""
    root = project_root or get_project_root()
    p = Path(path_like)
    return p if p.is_absolute() else (root / p).resolve()


def load_config(config_path: str | Path = "config/config.yaml") -> dict[str, Any]:
    """Load YAML configuration and attach resolved root directory."""
    resolved = resolve_path(config_path)
    with resolved.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_project_root"] = str(resolved.parent.parent)
    return cfg


def setup_logging(level: str = "INFO", log_file: str | Path | None = None) -> logging.Logger:
    """Configure standardized console and optional file logging."""
    logger = logging.getLogger("urban_service_coverage")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        logger.addHandler(stream_handler)
        if log_file is not None:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(fmt)
            logger.addHandler(file_handler)
    return logger


def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Detect compute device and verify CUDA kernel execution before committing to GPU."""
    if prefer_cuda and torch.cuda.is_available():
        try:
            probe = torch.zeros(1, device="cuda") + 1
            _ = probe.item()
            return torch.device("cuda")
        except Exception as exc:
            logging.getLogger("urban_service_coverage").warning(
                "CUDA reported available but kernel probe failed (%s); falling back to CPU.",
                exc,
            )
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_hardware_summary() -> dict[str, Any]:
    """Collect factual hardware and PyTorch environment metadata."""
    device = get_device()
    info: dict[str, Any] = {
        "selected_device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_count": os.cpu_count(),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["gpu_capability"] = f"{props.major}.{props.minor}"
    return info


def read_json(path: str | Path) -> Any:
    """Read JSON from disk."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(data: Any, path: str | Path) -> Path:
    """Write JSON atomically-friendly with parent directory creation."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    return out


def directory_size_bytes(directory: str | Path) -> int:
    """Recursively compute total file size in bytes inside a directory."""
    root = Path(directory)
    if not root.exists():
        return 0
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
