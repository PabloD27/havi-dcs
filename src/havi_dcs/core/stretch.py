from __future__ import annotations

import time

import numpy as np

from .colorspaces import colorspace_to_rgb, rgb_to_colorspace, to_float32_rgb
from .solvers import solve_qr_svd, solve_svd
from .stats import extract_pixel_samples, prepare_centered_matrix
from .types import StretchConfig, StretchTransform


def fit_stretch(image: np.ndarray, config: StretchConfig | None = None) -> StretchTransform:
    """Estima la transformación afín 3x3 a partir de una imagen RGB (o su ROI)."""
    if config is None:
        config = StretchConfig()
    t0 = time.perf_counter()

    rgb = to_float32_rgb(image)
    cs_image = rgb_to_colorspace(rgb, config.colorspace)

    samples = extract_pixel_samples(
        cs_image,
        roi=config.roi,
        sample_fraction=config.sample_fraction,
        max_samples=config.max_samples,
        seed=config.seed,
    )

    A_tilde, mean_in, std_in = prepare_centered_matrix(samples, stats_mode=config.stats_mode)

    if config.solver == "svd":
        M, s, effective_rank = solve_svd(A_tilde, config.target_std, config.rank_tol)
    elif config.solver == "qr_svd":
        M, s, effective_rank = solve_qr_svd(A_tilde, config.target_std, config.rank_tol)
    else:
        raise ValueError(f"solver no soportado: {config.solver!r}.")

    if config.stats_mode == "correlation":
        inv_std = np.zeros_like(std_in, dtype=np.float32)
        valid = std_in > 1e-8
        inv_std[valid] = 1.0 / std_in[valid]
        M = (M * inv_std).astype(np.float32)

    if config.target_mean is None:
        mean_out = mean_in.copy()
    else:
        mean_out = np.full(3, config.target_mean, dtype=np.float32)

    fit_time_ms = (time.perf_counter() - t0) * 1000.0

    return StretchTransform(
        config=config,
        matrix=M,
        mean_in=mean_in,
        mean_out=mean_out,
        std_in=std_in,
        singular_values=s,
        effective_rank=effective_rank,
        n_samples=int(samples.shape[0]),
        fit_time_ms=fit_time_ms,
    )

def apply_stretch(image: np.ndarray, transform: StretchTransform) -> np.ndarray:
    """Aplica una transformación ya estimada a cualquier imagen RGB."""
    rgb = to_float32_rgb(image)
    cs_image = rgb_to_colorspace(rgb, transform.config.colorspace)

    stretched = (cs_image - transform.mean_in) @ transform.matrix.T + transform.mean_out
    return colorspace_to_rgb(stretched, transform.config.colorspace)

def decorrelation_stretch(
    image: np.ndarray,
    config: StretchConfig | None = None,
) -> tuple[np.ndarray, StretchTransform]:
    """Atajo conveniente que ejecuta fit_stretch y luego apply_stretch."""
    transform = fit_stretch(image, config)
    enhanced = apply_stretch(image, transform)
    return enhanced, transform