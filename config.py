"""Global configuration for FloraDensity.

Centralizes filesystem paths, compute device detection, deterministic random
seeding, and the mock-model toggle used across the interactive UI (`app.py`)
and benchmark scripts (`scripts/run_benchmark.py`).
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
WEIGHTS_DIR: Path = PROJECT_ROOT / "weights"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
ERROR_ANALYSIS_DIR: Path = OUTPUTS_DIR / "error_analysis"

DEFAULT_ANNOTATIONS_PATH: Path = DATA_DIR / "tpc268_annotations.json"
DEFAULT_MANIFEST_PATH: Path = DATA_DIR / "subset_manifest.json"
DEFAULT_IMAGES_DIR: Path = DATA_DIR / "subset"
DEFAULT_LOCA_WEIGHTS_PATH: Path = WEIGHTS_DIR / "loca_few_shot.pt"
DEFAULT_BENCHMARK_CSV_PATH: Path = OUTPUTS_DIR / "benchmark_results.csv"
DEFAULT_BENCHMARK_SUMMARY_PATH: Path = OUTPUTS_DIR / "benchmark_summary.json"

# ---------------------------------------------------------------------------
# Model & Reproducibility Settings
# ---------------------------------------------------------------------------
SEED: int = 42
USE_MOCK_MODEL: bool = os.getenv("FLORADENSITY_USE_MOCK", "false").lower() in {
    "1",
    "true",
    "yes",
}
INPUT_IMAGE_SIZE: tuple[int, int] = (512, 512)  # (width, height) for LOCA
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_device() -> str:
    """Detect the best available PyTorch compute device (`cuda` or `cpu`)."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


DEVICE: str = get_device()


def set_seed(seed: int = SEED) -> None:
    """Set deterministic random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
