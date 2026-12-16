from __future__ import annotations

import numpy as np

from .types import ROI, StatsMode


def extract_pixel_samples(
    image: np.ndarray,
    roi: ROI | None = None,
    sample_fraction: float = 1.0,
    max_samples: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Extrae una matriz (P, 3) float32 desde la imagen o su ROI con submuestreo."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Se esperaba una imagen (H, W, 3), se recibió {image.shape}.")
    if not (0.0 < sample_fraction <= 1.0):
        raise ValueError(f"sample_fraction debe estar en (0, 1], se recibió {sample_fraction}.")

    H, W = image.shape[:2]

    if roi is not None:
        y0, y1, x0, x1 = roi
        if not (0 <= y0 < y1 <= H and 0 <= x0 < x1 <= W):
            raise ValueError(f"ROI inválida {roi} para imagen de tamaño ({H}, {W}).")
        patch = image[y0:y1, x0:x1, :]
    else:
        patch = image

    pixels = patch.reshape(-1, 3).astype(np.float32, copy=False)
    n_total = pixels.shape[0]
    if n_total < 2:
        raise ValueError(f"Se requieren al menos 2 píxeles, se obtuvieron {n_total}.")

    k = round(n_total * sample_fraction)
    k = max(k, min(n_total, 1000))

    if max_samples is not None:
        if max_samples < 2:
            raise ValueError(f"max_samples debe ser >= 2, se recibió {max_samples}.")
        k = min(k, max_samples)

    k = min(k, n_total)

    if k < n_total:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_total, size=k)
        pixels = pixels[idx]

    return np.ascontiguousarray(pixels, dtype=np.float32)


def prepare_centered_matrix(
    samples: np.ndarray,
    stats_mode: StatsMode = "covariance",
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Centra (y opcionalmente estandariza) la matriz de píxeles (P, 3).

    Returns:
        A_tilde: Matriz centrada o estandarizada de forma (P, 3) float32.
        mean_in: Media por canal (3,) float32.
        std_in: Desviación estándar muestral por canal (3,) float32.
    """
    if samples.ndim != 2 or samples.shape[1] != 3 or samples.shape[0] < 2:
        raise ValueError(f"Se esperaba matriz (P, 3) con P >= 2, se recibió {samples.shape}.")
    if stats_mode not in ("covariance", "correlation"):
        raise ValueError(f"stats_mode no soportado: {stats_mode!r}.")

    mean_in = samples.mean(axis=0, dtype=np.float64).astype(np.float32)
    std_in = samples.std(axis=0, ddof=1, dtype=np.float64).astype(np.float32)

    A_tilde = samples.astype(np.float32, copy=False) - mean_in

    if stats_mode == "correlation":
        valid = std_in > eps
        A_tilde[:, valid] /= std_in[valid]

    return A_tilde, mean_in, std_in

