from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tifffile

from .backend_torch import apply_local_stretch_torch_to_buffer, resolve_device
from .colorspaces import colorspace_to_rgb, rgb_to_colorspace, to_float32_rgb
from .stretch import _samples_to_float32_rgb, _validate_rgb_image
from .types import ColorSpace, DeviceMode, StatsMode

LOCAL_MANIFEST_SCHEMA_VERSION = "1.0-local"

@dataclass(frozen=True)
class LocalStretchConfig:
    """Configuración reproducible de realce local sin costuras (L-DCS)."""

    colorspace: ColorSpace = "ycbcr"
    stats_mode: StatsMode = "covariance"
    grid_size: tuple[int, int] = (8, 8)
    window_scale: float = 1.5
    target_std: float = 0.18
    target_mean: float | None = None
    global_blend: float = 0.15
    equalize_mean: float = 0.5
    max_gain: float | None = 15.0
    max_samples_per_tile: int = 8192
    seed: int = 42
    rank_tol: float = 1e-6


@dataclass(frozen=True)
class LocalStretchTransform:
    """Campo compacto (Gh, Gw) de transformaciones afines 3x3 + offset para L-DCS."""

    config: LocalStretchConfig
    matrices: np.ndarray  # (Gh, Gw, 3, 3) float32
    offsets: np.ndarray  # (Gh, Gw, 3) float32, b = mean_out - M @ mean_in
    means_in: np.ndarray  # (Gh, Gw, 3) float32
    means_out: np.ndarray  # (Gh, Gw, 3) float32
    global_mean: np.ndarray  # (3,) float32
    image_shape: tuple[int, int]
    fit_time_ms: float

    def packed_affine_grid(self) -> np.ndarray:
        """Empaqueta (matrices, offsets) en un arreglo contiguo (Gh, Gw, 12) float32."""
        gh, gw = self.matrices.shape[:2]
        packed = np.empty((gh, gw, 12), dtype=np.float32)
        packed[..., :9] = self.matrices.reshape(gh, gw, 9)
        packed[..., 9:] = self.offsets
        return packed


def _validate_local_config(config: LocalStretchConfig) -> None:
    gh, gw = config.grid_size
    if gh < 1 or gw < 1:
        raise ValueError(f"grid_size debe ser >= (1, 1), se recibió {config.grid_size}.")
    if config.window_scale < 1.0:
        raise ValueError(f"window_scale debe ser >= 1.0, se recibió {config.window_scale}.")
    if config.target_std <= 0.0:
        raise ValueError(f"target_std debe ser positivo, se recibió {config.target_std}.")
    if not (0.0 <= config.global_blend <= 1.0):
        raise ValueError(f"global_blend debe estar en [0, 1], se recibió {config.global_blend}.")
    if not (0.0 <= config.equalize_mean <= 1.0):
        raise ValueError(f"equalize_mean debe estar en [0, 1], se recibió {config.equalize_mean}.")
    if config.max_gain is not None and config.max_gain <= 0.0:
        raise ValueError(f"max_gain debe ser positivo o None, se recibió {config.max_gain}.")
    if config.max_samples_per_tile < 16:
        raise ValueError(
            f"max_samples_per_tile debe ser >= 16, se recibió {config.max_samples_per_tile}."
        )


def _sample_window_raw(
    image: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    max_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Submuestrea una ventana sin materializarla completa en RAM (apto para memmap)."""
    win_h = y1 - y0
    win_w = x1 - x0
    n_win = win_h * win_w

    if n_win <= max_samples:
        return np.asarray(image[y0:y1, x0:x1]).reshape(-1, 3)

    raw_stride = math.floor(math.sqrt(n_win / max_samples))
    stride_y = max(1, min(raw_stride, max(1, win_h // 4)))
    stride_x = max(1, min(raw_stride, max(1, win_w // 4)))
    sub = np.asarray(image[y0:y1:stride_y, x0:x1:stride_x]).reshape(-1, 3)

    if sub.shape[0] > max_samples:
        idx = rng.choice(sub.shape[0], size=max_samples, replace=False)
        idx.sort()
        sub = sub[idx]
    return sub


def _detect_float_scale_255(image: np.ndarray, sample_probe: np.ndarray) -> bool:
    if not np.issubdtype(image.dtype, np.floating) or sample_probe.size == 0:
        return False
    return float(np.max(sample_probe)) > 1.0


def _normalize_samples(
    raw_samples: np.ndarray,
    source_dtype: np.dtype,
    *,
    float_scale_255: bool,
) -> np.ndarray:
    if np.issubdtype(source_dtype, np.floating):
        arr = np.asarray(raw_samples, dtype=np.float32)
        if float_scale_255:
            arr = arr * np.float32(1.0 / 255.0)
        return np.clip(arr, 0.0, 1.0)
    return _samples_to_float32_rgb(raw_samples, source_dtype)


def _solve_local_affine_3x3(
    cov_local: np.ndarray,
    cov_global: np.ndarray,
    mean_local: np.ndarray,
    mean_global: np.ndarray,
    config: LocalStretchConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula (M, offset, mean_out) regularizado hacia global y con tope espectral max_gain."""
    alpha = config.global_blend
    cov_blend = (1.0 - alpha) * cov_local + alpha * cov_global
    cov_blend = 0.5 * (cov_blend + cov_blend.T)

    if config.stats_mode == "covariance":
        eigvals, eigvecs = np.linalg.eigh(cov_blend)
        eigvals = np.maximum(eigvals, 0.0)
        sigma = np.sqrt(eigvals)
        max_ev = float(eigvals[-1]) if eigvals.size else 0.0
        scales = np.where(
            eigvals > (config.rank_tol**2) * max_ev,
            config.target_std / np.maximum(sigma, 1e-12),
            0.0,
        )
        if config.max_gain is not None:
            scales = np.minimum(scales, config.max_gain)
        matrix_f64 = (eigvecs * scales[None, :]) @ eigvecs.T
    elif config.stats_mode == "correlation":
        var_diag = np.maximum(np.diag(cov_blend), 0.0)
        std_diag = np.sqrt(var_diag)
        inv_std = np.where(std_diag > 1e-8, 1.0 / np.maximum(std_diag, 1e-8), 0.0)
        corr_blend = cov_blend * np.outer(inv_std, inv_std)
        corr_blend = 0.5 * (corr_blend + corr_blend.T)

        eigvals, eigvecs = np.linalg.eigh(corr_blend)
        eigvals = np.maximum(eigvals, 0.0)
        sigma = np.sqrt(eigvals)
        max_ev = float(eigvals[-1]) if eigvals.size else 0.0
        scales = np.where(
            eigvals > (config.rank_tol**2) * max_ev,
            config.target_std / np.maximum(sigma, 1e-12),
            0.0,
        )
        matrix_f64 = ((eigvecs * scales[None, :]) @ eigvecs.T) * inv_std[None, :]
        if config.max_gain is not None:
            u_mat, s_vals, vt_mat = np.linalg.svd(matrix_f64, full_matrices=False)
            s_capped = np.minimum(s_vals, config.max_gain)
            matrix_f64 = (u_mat * s_capped[None, :]) @ vt_mat
    else:
        raise ValueError(f"stats_mode no soportado: {config.stats_mode!r}.")

    if config.target_mean is not None:
        mean_out_f64 = np.full(3, config.target_mean, dtype=np.float64)
    else:
        beta = config.equalize_mean
        mean_out_f64 = (1.0 - beta) * mean_local + beta * mean_global

    offset_f64 = mean_out_f64 - matrix_f64 @ mean_local
    return (
        matrix_f64.astype(np.float32),
        offset_f64.astype(np.float32),
        mean_out_f64.astype(np.float32),
    )


def fit_local_stretch(
    image: np.ndarray,
    config: LocalStretchConfig | None = None,
) -> LocalStretchTransform:
    """Estima la grilla (Gh, Gw) de transformaciones locales sobre ventanas solapadas."""
    if config is None:
        config = LocalStretchConfig()
    _validate_rgb_image(image)
    _validate_local_config(config)

    t0 = time.perf_counter()
    h, w = image.shape[:2]
    gh, gw = config.grid_size
    rng = np.random.default_rng(config.seed)

    # Estadísticas globales sobre submuestreo uniforme (sirven de regularizador y referencia)
    global_raw = _sample_window_raw(image, 0, h, 0, w, max_samples=100_000, rng=rng)
    float_scale_255 = _detect_float_scale_255(image, global_raw)
    global_rgb = _normalize_samples(global_raw, image.dtype, float_scale_255=float_scale_255)
    global_cs = rgb_to_colorspace(global_rgb[None, :, :], config.colorspace)[0].astype(np.float64)

    mean_global = global_cs.mean(axis=0)
    xc_global = global_cs - mean_global
    cov_global = (xc_global.T @ xc_global) / max(global_cs.shape[0] - 1, 1)

    matrices = np.empty((gh, gw, 3, 3), dtype=np.float32)
    offsets = np.empty((gh, gw, 3), dtype=np.float32)
    means_in = np.empty((gh, gw, 3), dtype=np.float32)
    means_out = np.empty((gh, gw, 3), dtype=np.float32)

    tile_h = h / gh
    tile_w = w / gw
    half_h = 0.5 * tile_h * config.window_scale
    half_w = 0.5 * tile_w * config.window_scale

    for gy in range(gh):
        cy = (gy + 0.5) * tile_h
        wy0 = max(0, round(cy - half_h))
        wy1 = min(h, max(wy0 + 1, round(cy + half_h)))
        for gx in range(gw):
            cx = (gx + 0.5) * tile_w
            wx0 = max(0, round(cx - half_w))
            wx1 = min(w, max(wx0 + 1, round(cx + half_w)))

            tile_raw = _sample_window_raw(
                image,
                wy0,
                wy1,
                wx0,
                wx1,
                max_samples=config.max_samples_per_tile,
                rng=rng,
            )
            tile_rgb = _normalize_samples(tile_raw, image.dtype, float_scale_255=float_scale_255)
            tile_cs = rgb_to_colorspace(tile_rgb[None, :, :], config.colorspace)[0].astype(
                np.float64
            )

            mean_loc = tile_cs.mean(axis=0)
            xc_loc = tile_cs - mean_loc
            cov_loc = (xc_loc.T @ xc_loc) / max(tile_cs.shape[0] - 1, 1)

            mat_f32, off_f32, mout_f32 = _solve_local_affine_3x3(
                cov_loc,
                cov_global,
                mean_loc,
                mean_global,
                config,
            )
            matrices[gy, gx] = mat_f32
            offsets[gy, gx] = off_f32
            means_in[gy, gx] = mean_loc.astype(np.float32)
            means_out[gy, gx] = mout_f32

    fit_time_ms = (time.perf_counter() - t0) * 1000.0
    return LocalStretchTransform(
        config=config,
        matrices=matrices,
        offsets=offsets,
        means_in=means_in,
        means_out=means_out,
        global_mean=mean_global.astype(np.float32),
        image_shape=(h, w),
        fit_time_ms=fit_time_ms,
    )


def _write_block_to_buffer(block_f32: np.ndarray, out_buffer: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> None:
    if out_buffer.dtype == np.float32:
        out_buffer[y0:y1, x0:x1] = block_f32
    elif out_buffer.dtype == np.uint8:
        out_buffer[y0:y1, x0:x1] = (
            np.clip(block_f32 * 255.0, 0.0, 255.0).round().astype(np.uint8)
        )
    elif out_buffer.dtype == np.uint16:
        out_buffer[y0:y1, x0:x1] = (
            np.clip(block_f32 * 65535.0, 0.0, 65535.0).round().astype(np.uint16)
        )
    else:
        raise ValueError(f"dtype de salida no soportado: {out_buffer.dtype}.")


def _apply_local_stretch_cpu_to_buffer(
    image: np.ndarray,
    affine_grid: np.ndarray,
    colorspace: ColorSpace,
    out_buffer: np.ndarray,
    *,
    tile_size: int,
) -> None:
    h, w = image.shape[:2]
    gh, gw = affine_grid.shape[:2]

    # Detectar escala [0, 255] una sola vez en entradas flotantes
    float_scale_255 = (
        np.issubdtype(image.dtype, np.floating)
        and image.size > 0
        and float(np.max(image[:: max(1, h // 64), :: max(1, w // 64)])) > 1.0
    )

    scale_y = np.float32(gh / h)
    scale_x = np.float32(gw / w)

    for y0 in range(0, h, tile_size):
        y1 = min(h, y0 + tile_size)
        th = y1 - y0
        ys = np.arange(y0, y1, dtype=np.float32)
        uy = np.clip((ys + np.float32(0.5)) * scale_y - np.float32(0.5), 0.0, float(gh - 1))
        iy0 = np.floor(uy).astype(np.int64)
        iy1 = np.minimum(iy0 + 1, gh - 1)
        wy = (uy - iy0).astype(np.float32)[:, None, None]
        row_interp = (np.float32(1.0) - wy) * affine_grid[iy0] + wy * affine_grid[iy1]

        for x0 in range(0, w, tile_size):
            x1 = min(w, x0 + tile_size)
            xs = np.arange(x0, x1, dtype=np.float32)
            ux = np.clip((xs + np.float32(0.5)) * scale_x - np.float32(0.5), 0.0, float(gw - 1))
            ix0 = np.floor(ux).astype(np.int64)
            ix1 = np.minimum(ix0 + 1, gw - 1)
            wx = (ux - ix0).astype(np.float32)[None, :, None]

            raw_block = np.asarray(image[y0:y1, x0:x1])
            if np.issubdtype(raw_block.dtype, np.floating):
                rgb_block = np.asarray(raw_block, dtype=np.float32)
                if float_scale_255:
                    rgb_block = rgb_block * np.float32(1.0 / 255.0)
                rgb_block = np.clip(rgb_block, 0.0, 1.0)
            else:
                rgb_block = to_float32_rgb(raw_block)

            cs_block = rgb_to_colorspace(rgb_block, colorspace)
            stretched = np.empty_like(cs_block)

            # Aplica los mapas afines por tramos contiguos de ix0 (evita tensores de 12 canales)
            changes = np.flatnonzero(ix0[1:] != ix0[:-1]) + 1
            split_pts = np.concatenate(([0], changes, [ix0.size]))

            for seg in range(split_pts.size - 1):
                xa = int(split_pts[seg])
                xb = int(split_pts[seg + 1])
                j0 = int(ix0[xa])
                j1 = int(ix1[xa])

                cs_sub = cs_block[:, xa:xb, :]
                m0 = row_interp[:, j0, :9].reshape(th, 3, 3)
                b0 = row_interp[:, j0, 9:]
                y_out = cs_sub @ np.swapaxes(m0, 1, 2)
                y_out += b0[:, None, :]

                if j1 != j0:
                    m1 = row_interp[:, j1, :9].reshape(th, 3, 3)
                    b1 = row_interp[:, j1, 9:]
                    y_alt = cs_sub @ np.swapaxes(m1, 1, 2)
                    y_alt += b1[:, None, :]
                    y_alt -= y_out
                    y_alt *= wx[:, xa:xb, :]
                    y_out += y_alt

                stretched[:, xa:xb, :] = y_out

            out_rgb = colorspace_to_rgb(stretched, colorspace)
            _write_block_to_buffer(out_rgb, out_buffer, y0, y1, x0, x1)


def apply_local_stretch_to_buffer(
    image: np.ndarray,
    transform: LocalStretchTransform,
    out_buffer: np.ndarray,
    *,
    device: DeviceMode = "cpu",
    tile_size: int = 1024,
) -> None:
    """Aplica L-DCS sin costuras por mosaicos 2D directamente sobre out_buffer (RAM o memmap)."""
    _validate_rgb_image(image)
    if out_buffer.shape != image.shape:
        raise ValueError(
            f"out_buffer debe tener forma {image.shape}, se recibió {out_buffer.shape}."
        )
    if tile_size <= 0:
        raise ValueError(f"tile_size debe ser positivo, se recibió {tile_size}.")

    effective_device = resolve_device(device)
    affine_grid = transform.packed_affine_grid()

    if effective_device == "cuda":
        apply_local_stretch_torch_to_buffer(
            image,
            affine_grid,
            transform.config.colorspace,
            out_buffer,
            tile_size=tile_size,
            torch_device="cuda",
        )
        return

    _apply_local_stretch_cpu_to_buffer(
        image,
        affine_grid,
        transform.config.colorspace,
        out_buffer,
        tile_size=tile_size,
    )


def apply_local_stretch(
    image: np.ndarray,
    transform: LocalStretchTransform,
    *,
    device: DeviceMode = "cpu",
    tile_size: int = 1024,
) -> np.ndarray:
    """Aplica un LocalStretchTransform devolviendo RGB float32 en [0, 1]."""
    _validate_rgb_image(image)
    out = np.empty(image.shape, dtype=np.float32)
    apply_local_stretch_to_buffer(
        image,
        transform,
        out,
        device=device,
        tile_size=tile_size,
    )
    return out


def local_decorrelation_stretch(
    image: np.ndarray,
    config: LocalStretchConfig | None = None,
    *,
    device: DeviceMode = "cpu",
    tile_size: int = 1024,
) -> tuple[np.ndarray, LocalStretchTransform]:
    """Atajo que ejecuta fit_local_stretch (CPU) y apply_local_stretch por mosaicos (CPU/CUDA)."""
    transform = fit_local_stretch(image, config)
    enhanced = apply_local_stretch(image, transform, device=device, tile_size=tile_size)
    return enhanced, transform


def _close_memmap(arr: np.ndarray | None) -> None:
    if isinstance(arr, np.memmap):
        arr.flush()
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            mm.close()


def _open_tiff_source(path: Path) -> tuple[np.ndarray, bool]:
    """Intenta abrir un TIFF RGB sin compresión vía memmap (cero copia en RAM)."""
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        orientation_tag = page.tags.get("Orientation")
        orientation = int(orientation_tag.value) if orientation_tag is not None else 1
        is_rgb_hwc = (
            page.ndim == 3
            and page.shape[2] == 3
            and page.dtype in (np.uint8, np.uint16, np.float32)
            and orientation == 1
        )

    if is_rgb_hwc:
        try:
            mm = tifffile.memmap(path, mode="r")
            if mm.ndim == 3 and mm.shape[2] == 3:
                return mm, True
            _close_memmap(mm)
        except ValueError:
            pass

    from havi_dcs.io import read_image

    return read_image(path).image, False


def process_large_tiff_ldcs(
    input_path: Path | str,
    output_path: Path | str,
    config: LocalStretchConfig | None = None,
    *,
    bit_depth: Literal[8, 16] = 8,
    device: DeviceMode = "cpu",
    tile_size: int = 1024,
) -> tuple[Path, LocalStretchTransform, float]:
    """
    Procesa un ortomosaico o TIFF pesado con L-DCS out-of-core usando tifffile.memmap.

    Retorna (output_path, transform, apply_time_ms).
    """
    in_p = Path(input_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    out_dtype = np.uint16 if bit_depth == 16 else np.uint8
    src_arr: np.ndarray | None = None
    src_is_mm = False
    dst_mm: np.ndarray | None = None

    try:
        src_arr, src_is_mm = _open_tiff_source(in_p)
        transform = fit_local_stretch(src_arr, config)

        h, w = src_arr.shape[:2]
        n_bytes = h * w * 3 * np.dtype(out_dtype).itemsize
        use_bigtiff = n_bytes >= 3_500_000_000

        dst_mm = tifffile.memmap(
            out_p,
            shape=(h, w, 3),
            dtype=out_dtype,
            photometric="rgb",
            bigtiff=use_bigtiff,
        )

        t0 = time.perf_counter()
        apply_local_stretch_to_buffer(
            src_arr,
            transform,
            dst_mm,
            device=device,
            tile_size=tile_size,
        )
        apply_time_ms = (time.perf_counter() - t0) * 1000.0
        return out_p, transform, apply_time_ms
    finally:
        _close_memmap(dst_mm)
        if src_is_mm:
            _close_memmap(src_arr)


def _compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk_size):
            hasher.update(block)
    return hasher.hexdigest()


def build_local_manifest(
    *,
    transform: LocalStretchTransform,
    image_dtype: np.dtype | str,
    input_path: Path | str | None = None,
    apply_time_ms: float = 0.0,
    raw_decode: Any | None = None,
    output_path: Path | str | None = None,
    output_dtype: str = "uint8",
    device: str = "cpu",
    tile_size: int = 1024,
    out_of_core: bool = False,
    include_sha256: bool = True,
) -> dict[str, Any]:
    """Construye un manifiesto JSON reproducible (v1.0-local) para una corrida de L-DCS."""
    from havi_dcs import __version__

    in_path = Path(input_path) if input_path is not None else None
    out_name = Path(output_path).name if output_path is not None else None
    sha256 = (
        _compute_file_sha256(in_path)
        if (include_sha256 and in_path is not None and in_path.is_file())
        else None
    )

    cfg_dict = asdict(transform.config)
    cfg_dict["grid_size"] = list(transform.config.grid_size)

    raw_meta: Any = None
    if raw_decode is not None:
        raw_meta = asdict(raw_decode) if is_dataclass(raw_decode) else raw_decode

    return {
        "schema_version": LOCAL_MANIFEST_SCHEMA_VERSION,
        "tool": "havi-dcs",
        "tool_version": __version__,
        "mode": "local_dcs",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input": {
            "filename": in_path.name if in_path is not None else None,
            "shape_hw": [int(transform.image_shape[0]), int(transform.image_shape[1])],
            "dtype": str(image_dtype),
            "sha256": sha256,
            "raw_decode": raw_meta,
        },
        "output": {
            "filename": out_name,
            "dtype": output_dtype,
        },
        "config": cfg_dict,
        "execution": {
            "device": device,
            "tile_size": int(tile_size),
            "out_of_core": bool(out_of_core),
            "fit_time_ms": round(float(transform.fit_time_ms), 3),
            "apply_time_ms": round(float(apply_time_ms), 3),
        },
        "transform": {
            "grid_size": list(transform.config.grid_size),
            "global_mean": transform.global_mean.tolist(),
            "matrices": transform.matrices.tolist(),
            "offsets": transform.offsets.tolist(),
            "means_in": transform.means_in.tolist(),
            "means_out": transform.means_out.tolist(),
        },
    }


def local_manifest_to_transform(manifest: dict[str, Any]) -> LocalStretchTransform:
    """Reconstruye un LocalStretchTransform validado desde un manifiesto JSON v1.0-local."""
    if not isinstance(manifest, dict):
        raise TypeError("El manifiesto local debe ser un diccionario JSON.")
    if manifest.get("schema_version") != LOCAL_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"schema_version no soportada para L-DCS: {manifest.get('schema_version')!r}."
        )

    cfg_data = manifest.get("config")
    tf_data = manifest.get("transform")
    in_data = manifest.get("input")
    exec_data = manifest.get("execution") or {}
    if not isinstance(cfg_data, dict) or not isinstance(tf_data, dict) or not isinstance(
        in_data, dict
    ):
        raise TypeError(
            "El manifiesto local debe contener bloques 'input', 'config' y 'transform'."
        )

    raw_grid = cfg_data.get("grid_size")
    if not isinstance(raw_grid, (list, tuple)) or len(raw_grid) != 2:
        raise ValueError(f"grid_size invalido en manifiesto local: {raw_grid!r}.")
    gh, gw = int(raw_grid[0]), int(raw_grid[1])

    shape_hw = in_data.get("shape_hw")
    if not isinstance(shape_hw, (list, tuple)) or len(shape_hw) != 2:
        raise ValueError(f"input.shape_hw invalido en manifiesto local: {shape_hw!r}.")

    try:
        config = LocalStretchConfig(
            colorspace=cfg_data["colorspace"],
            stats_mode=cfg_data["stats_mode"],
            grid_size=(gh, gw),
            window_scale=float(cfg_data["window_scale"]),
            target_std=float(cfg_data["target_std"]),
            target_mean=(
                float(cfg_data["target_mean"]) if cfg_data.get("target_mean") is not None else None
            ),
            global_blend=float(cfg_data["global_blend"]),
            equalize_mean=float(cfg_data["equalize_mean"]),
            max_gain=(
                float(cfg_data["max_gain"]) if cfg_data.get("max_gain") is not None else None
            ),
            max_samples_per_tile=int(cfg_data["max_samples_per_tile"]),
            seed=int(cfg_data["seed"]),
            rank_tol=float(cfg_data["rank_tol"]),
        )
        matrices = np.asarray(tf_data["matrices"], dtype=np.float32)
        offsets = np.asarray(tf_data["offsets"], dtype=np.float32)
        means_in = np.asarray(tf_data["means_in"], dtype=np.float32)
        means_out = np.asarray(tf_data["means_out"], dtype=np.float32)
        global_mean = np.asarray(tf_data["global_mean"], dtype=np.float32)
    except KeyError as exc:
        raise ValueError(f"Falta un campo obligatorio en el manifiesto local: {exc}") from exc

    _validate_local_config(config)
    if matrices.shape != (gh, gw, 3, 3):
        raise ValueError(f"Forma invalida en matrices: esperada {(gh, gw, 3, 3)}, {matrices.shape}.")
    if offsets.shape != (gh, gw, 3) or means_in.shape != (gh, gw, 3) or means_out.shape != (
        gh,
        gw,
        3,
    ):
        raise ValueError("Forma invalida en offsets, means_in o means_out del manifiesto local.")
    if global_mean.shape != (3,):
        raise ValueError(f"Forma invalida en global_mean: esperada (3,), {global_mean.shape}.")

    return LocalStretchTransform(
        config=config,
        matrices=matrices,
        offsets=offsets,
        means_in=means_in,
        means_out=means_out,
        global_mean=global_mean,
        image_shape=(int(shape_hw[0]), int(shape_hw[1])),
        fit_time_ms=float(exec_data.get("fit_time_ms", 0.0)),
    )