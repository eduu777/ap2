"""TP2 Medical Deep Learning package and shared reproducibility utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

__version__ = "1.0.0"


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not exist and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load YAML experiment configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML configuration in {config_path}")
    return cfg


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Fix all relevant random number generators for full reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_gpu_info() -> dict[str, Any]:
    """Return hardware summary for logging compute budget."""
    if not torch.cuda.is_available():
        return {"device": "cpu", "gpu_name": "CPU", "vram_gb": 0.0, "cuda_version": None}
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    return {
        "device": f"cuda:{idx}",
        "gpu_name": props.name,
        "vram_gb": round(props.total_memory / (1024 ** 3), 2),
        "cuda_version": torch.version.cuda,
    }
