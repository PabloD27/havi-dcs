from __future__ import annotations

import time

import numpy as np

from .backend_torch import apply_stretch_torch, resolve_device
from .colorspaces import colorspace_to_rgb, rgb_to_colorspace, to_float32_rgb
from .solvers import solve_qr_svd, solve_svd
from .stats import extract_pixel_samples, prepare_centered_matrix
from .types import DeviceMode, StretchConfig, StretchTransform


def _validate_rgb_image(image: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Se esperaba una imagen (H, W, 3), se recibió {image.shape}.")
    if (
        image.dtype != np.uint8
        and image.dtype != np.uint16
        and not np.issubdtype(image.dtype, np.floating)
    ):
        raise ValueError(f"Tipo de dato no soportado: {image.dtype}.")


def _samples_to_float32_rgb(samples: np.ndarray, source_dtype: np.dtype) -> np.ndarray:
    """Normaliza muestras (N, 3) a float32 [0, 1] respetando el tipo de dato original."""
    if source_dtype == np.uint8:
        rgb_f32 = np.asarray(samples, dtype=np.float32) * np.float32(1.0 / 255.0)
    elif source_dtype == np.uint16:
        rgb_f32 = np.asarray(samples, dtype=np.float32) * np.float32(1.0 / 65535.0)
    elif np.issubdtype(source_dtype, np.floating):
        rgb_f32 = np.asarray(samples, dtype=np.float32)
        if rgb_f32.size > 0 and float(rgb_f32.max()) > 1.0:
            rgb_f32 = rgb_f32 * np.float32(1.0 / 255.0)
    else:
        raise ValueError(f"Tipo de dato no soportado: {source_dtype}.")
    return np.clip(rgb_f32, 0.0, 1.0)


def fit_stretch(image: np.ndarray, config: StretchConfig | None = None) -> StretchTransform:
    """Estima la transformación afín 3x3 recortando ROI y submuestreando antes de convertir color."""
    if config is None:
        config = StretchConfig()
    _validate_rgb_image(image)
    t0 = time.perf_counter()

    raw_samples = extract_pixel_samples(
        image,
        roi=config.roi,
        sample_fraction=config.sample_fraction,
        max_samples=config.max_samples,
        seed=config.seed,
    )
    samples_rgb = _samples_to_float32_rgb(raw_samples, image.dtype)
    samples = rgb_to_colorspace(samples_rgb[None, :, :], config.colorspace)[0]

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


def apply_stretch(
    image: np.ndarray,
    transform: StretchTransform,
    *,
    device: DeviceMode = "cpu",
    chunk_rows: int | None = None,
) -> np.ndarray:
    """Aplica una transformación ya estimada a cualquier imagen RGB (CPU o CUDA opcional)."""
    effective_device = resolve_device(device)
    if effective_device == "cuda":
        return apply_stretch_torch(image, transform, chunk_rows=chunk_rows, torch_device="cuda")

    rgb = to_float32_rgb(image)
    cs_image = rgb_to_colorspace(rgb, transform.config.colorspace)

    stretched = (cs_image - transform.mean_in) @ transform.matrix.T + transform.mean_out
    return colorspace_to_rgb(stretched, transform.config.colorspace)


def decorrelation_stretch(
    image: np.ndarray,
    config: StretchConfig | None = None,
    *,
    device: DeviceMode = "cpu",
    chunk_rows: int | None = None,
) -> tuple[np.ndarray, StretchTransform]:
    """Atajo conveniente que ejecuta fit_stretch (CPU) y luego apply_stretch (CPU o CUDA)."""
    transform = fit_stretch(image, config)
    enhanced = apply_stretch(image, transform, device=device, chunk_rows=chunk_rows)
    return enhanced, transform