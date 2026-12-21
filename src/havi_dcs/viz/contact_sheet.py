from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from havi_dcs.core import ROI, StretchTransform, to_float32_rgb
from havi_dcs.presets import StretchPreset, apply_preset, get_preset, list_presets


@dataclass(frozen=True)
class ContactSheetItem:
    """Resultado individual de un preset dentro de la grilla comparativa."""

    preset: StretchPreset
    preview_rgb: np.ndarray
    transform: StretchTransform
    elapsed_ms: float


@dataclass(frozen=True)
class ContactSheetResult:
    """Grilla comparativa armada junto a sus miniaturas y transformaciones."""

    grid: np.ndarray
    original_preview: np.ndarray
    items: list[ContactSheetItem]
    preview_scale: float
    total_time_ms: float


def _resize_preview(rgb_f32: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    h, w = rgb_f32.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale >= 1.0:
        return rgb_f32, 1.0

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    resized = cv2.resize(rgb_f32, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32, copy=False), scale


def _scale_roi(roi: ROI, scale: float, preview_shape: tuple[int, int]) -> ROI:
    ph, pw = preview_shape
    y0, y1, x0, x1 = roi
    sy0 = max(0, min(ph - 2, round(y0 * scale)))
    sx0 = max(0, min(pw - 2, round(x0 * scale)))
    sy1 = max(sy0 + 2, min(ph, round(y1 * scale)))
    sx1 = max(sx0 + 2, min(pw, round(x1 * scale)))
    return (sy0, sy1, sx0, sx1)


def _to_uint8_rgb(rgb_f32: np.ndarray) -> np.ndarray:
    return np.clip(rgb_f32 * 255.0, 0.0, 255.0).round().astype(np.uint8)


def _render_labeled_tile(
    tile_rgb: np.ndarray,
    title: str,
    subtitle: str = "",
    banner_height: int = 44,
) -> np.ndarray:
    """Agrega una barra superior oscura con titulo y subtitulo sin tapar la imagen."""
    h, w = tile_rgb.shape[:2]
    banner = np.full((banner_height, w, 3), (24, 24, 28), dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.62, w / 900.0))
    thickness = 1 if font_scale < 0.55 else 2

    cv2.putText(
        banner,
        title,
        (10, int(banner_height * 0.48)),
        font,
        font_scale,
        (245, 245, 245),
        thickness,
        cv2.LINE_AA,
    )
    if subtitle:
        cv2.putText(
            banner,
            subtitle,
            (10, int(banner_height * 0.86)),
            font,
            font_scale * 0.78,
            (175, 185, 195),
            1,
            cv2.LINE_AA,
        )

    out = np.empty((banner_height + h, w, 3), dtype=np.uint8)
    out[:banner_height] = banner
    out[banner_height:] = tile_rgb
    return out


def build_contact_sheet(
    image: np.ndarray,
    presets: Sequence[StretchPreset | str] | None = None,
    *,
    preview_max_dim: int = 800,
    cols: int = 4,
    include_original: bool = True,
    roi: ROI | None = None,
    padding: int = 10,
) -> ContactSheetResult:
    """Genera una grilla comparativa rapida en baja resolucion para varios presets."""
    if preview_max_dim <= 0:
        raise ValueError(f"preview_max_dim debe ser positivo, se recibio {preview_max_dim}.")
    if cols <= 0:
        raise ValueError(f"cols debe ser positivo, se recibio {cols}.")
    if padding < 0:
        raise ValueError(f"padding no puede ser negativo, se recibio {padding}.")

    t_start = time.perf_counter()
    rgb_f32 = to_float32_rgb(image)
    preview_f32, scale = _resize_preview(rgb_f32, preview_max_dim)
    original_u8 = _to_uint8_rgb(preview_f32)

    scaled_roi: ROI | None = None
    if roi is not None:
        scaled_roi = _scale_roi(roi, scale, preview_f32.shape[:2])

    resolved_presets = (
        list_presets()
        if presets is None
        else [get_preset(p) if isinstance(p, str) else p for p in presets]
    )
    if not resolved_presets:
        raise ValueError("Se requiere al menos un preset para generar el contact sheet.")

    items: list[ContactSheetItem] = []
    tiles: list[np.ndarray] = []

    if include_original:
        orig_tile_img = original_u8.copy()
        orig_subtitle = f"{rgb_f32.shape[1]}x{rgb_f32.shape[0]} (escala {scale:.2f}x)"
        if scaled_roi is not None:
            y0, y1, x0, x1 = scaled_roi
            cv2.rectangle(orig_tile_img, (x0, y0), (x1 - 1, y1 - 1), (255, 220, 40), 2)
            orig_subtitle = f"ROI activa | {orig_subtitle}"
        tiles.append(_render_labeled_tile(orig_tile_img, "Original", orig_subtitle))

    for preset in resolved_presets:
        t0 = time.perf_counter()
        enhanced_f32, tf = apply_preset(preview_f32, preset, roi=scaled_roi)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        enhanced_u8 = _to_uint8_rgb(enhanced_f32)

        items.append(
            ContactSheetItem(
                preset=preset,
                preview_rgb=enhanced_u8,
                transform=tf,
                elapsed_ms=elapsed_ms,
            )
        )
        tiles.append(
            _render_labeled_tile(
                enhanced_u8,
                preset.label,
                f"{preset.name} | {elapsed_ms:.1f} ms",
            )
        )

    n_tiles = len(tiles)
    n_cols = min(cols, n_tiles)
    n_rows = math.ceil(n_tiles / n_cols)
    tile_h, tile_w = tiles[0].shape[:2]

    grid_h = n_rows * tile_h + (n_rows + 1) * padding
    grid_w = n_cols * tile_w + (n_cols + 1) * padding
    grid = np.full((grid_h, grid_w, 3), (14, 14, 18), dtype=np.uint8)

    for idx, tile in enumerate(tiles):
        r = idx // n_cols
        c = idx % n_cols
        y0 = padding + r * (tile_h + padding)
        x0 = padding + c * (tile_w + padding)
        grid[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return ContactSheetResult(
        grid=grid,
        original_preview=original_u8,
        items=items,
        preview_scale=scale,
        total_time_ms=total_ms,
    )