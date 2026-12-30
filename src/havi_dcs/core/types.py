from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

ColorSpace = Literal["rgb", "lab", "ycbcr"]
StatsMode = Literal["covariance", "correlation"]
DeviceMode = Literal["cpu", "cuda", "auto"]
SolverMode = Literal["svd", "qr_svd"]
ROI = tuple[int, int, int, int]  # (y_min, y_max, x_min, x_max)


@dataclass(frozen=True)
class StretchConfig:
    """Parámetros de entrada para el estiramiento por decorrelación."""
    colorspace: ColorSpace = "rgb"
    stats_mode: StatsMode = "covariance"
    solver: SolverMode = "qr_svd"
    target_std: float = 0.20             # ~50/255 en rango [0, 1]
    target_mean: float | None = None  # None = mantener media original
    roi: ROI | None = None
    sample_fraction: float = 1.0         # (0, 1]
    max_samples: int | None = None
    seed: int = 42
    rank_tol: float = 1e-6


@dataclass
class StretchTransform:
    """Resultado de la etapa fit(): matriz 3x3 y metadatos diagnósticos."""
    config: StretchConfig
    matrix: np.ndarray           # (3, 3) float32
    mean_in: np.ndarray          # (3,) float32
    mean_out: np.ndarray         # (3,) float32
    std_in: np.ndarray           # (3,) float32
    singular_values: np.ndarray  # (3,) float32
    effective_rank: int
    n_samples: int
    fit_time_ms: float = 0.0
    extra: dict = field(default_factory=dict)