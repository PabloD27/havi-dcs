from __future__ import annotations

import gc
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile

from havi_dcs.core import (
    LocalStretchConfig,
    LocalStretchTransform,
    StretchConfig,
    apply_local_stretch_to_buffer,
    apply_stretch,
    fit_local_stretch,
    fit_stretch,
    is_cuda_available,
    process_large_tiff_ldcs,
)


def make_shadow_rock_u8(h: int, w: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sh, sw = max(64, h // 8), max(64, w // 8)
    grad = np.linspace(0.25, 0.85, sw, dtype=np.float32)[None, :, None]
    noise = rng.normal(0.0, 0.02, size=(sh, sw, 3)).astype(np.float32)
    small = np.clip(grad * np.array([[[1.0, 0.92, 0.84]]], dtype=np.float32) + noise, 0.0, 1.0)
    full = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(full * 255.0, 0.0, 255.0).round().astype(np.uint8)


def _measure_ram_and_time(
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> tuple[Any, float, float]:
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return res, elapsed_ms, peak_bytes / (1024**2)


def _apply_ldcs_cuda_sync(
    image: np.ndarray,
    transform: LocalStretchTransform,
    out_buffer: np.ndarray,
    *,
    tile_size: int = 1024,
) -> None:
    import torch

    apply_local_stretch_to_buffer(
        image,
        transform,
        out_buffer,
        device="cuda",
        tile_size=tile_size,
    )
    torch.cuda.synchronize()


def run_profile(*, include_100mp_orthomosaic: bool = True) -> None:
    has_cuda = is_cuda_available()
    print(f"=== Perfilador L-DCS sin costuras | CUDA disponible: {has_cuda} ===\n")
    print("| Escenario | Modo | Tile | Fit (ms) | Apply (ms) | Total (ms) | RAM pico aux (MB) |")
    print("|---|---|---|---|---|---|---|")

    cfg_local = LocalStretchConfig(
        colorspace="ycbcr",
        grid_size=(8, 8),
        window_scale=1.5,
        target_std=0.18,
    )
    cfg_global = StretchConfig(colorspace="ycbcr", target_std=0.18, max_samples=100_000)

    for label, h, w in [("12 MP", 3000, 4000), ("24 MP", 4000, 6000), ("45 MP", 5472, 8208)]:
        img = make_shadow_rock_u8(h, w)

        # 1. DCS global (referencia en float32 completo)
        tf_g, g_fit_ms, g_fit_ram = _measure_ram_and_time(fit_stretch, img, cfg_global)
        _, g_app_ms, g_app_ram = _measure_ram_and_time(apply_stretch, img, tf_g)
        print(
            f"| {label} | DCS Global (CPU f32) | full | {g_fit_ms:.1f} | {g_app_ms:.1f} | "
            f"{g_fit_ms + g_app_ms:.1f} | {max(g_fit_ram, g_app_ram):.1f} |"
        )

        # 2. L-DCS sin costuras en CPU por mosaicos (salida uint8)
        out_u8 = np.empty_like(img)
        tf_l, l_fit_ms, l_fit_ram = _measure_ram_and_time(fit_local_stretch, img, cfg_local)
        _, l_app_ms, l_app_ram = _measure_ram_and_time(
            apply_local_stretch_to_buffer,
            img,
            tf_l,
            out_u8,
            device="cpu",
            tile_size=1024,
        )
        print(
            f"| {label} | L-DCS 8x8 (CPU mosaico) | 1024 | {l_fit_ms:.1f} | {l_app_ms:.1f} | "
            f"{l_fit_ms + l_app_ms:.1f} | {max(l_fit_ram, l_app_ram):.1f} |"
        )

        # 3. L-DCS sin costuras en GPU CUDA (si está disponible)
        if has_cuda:
            import torch

            # Warm-up
            _apply_ldcs_cuda_sync(img, tf_l, out_u8, tile_size=1024)
            torch.cuda.reset_peak_memory_stats()

            _, gpu_app_ms, gpu_ram = _measure_ram_and_time(
                _apply_ldcs_cuda_sync,
                img,
                tf_l,
                out_u8,
                tile_size=1024,
            )
            vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
            print(
                f"| {label} | L-DCS 8x8 (CUDA mosaico) | 1024 | {l_fit_ms:.1f} | {gpu_app_ms:.1f} | "
                f"{l_fit_ms + gpu_app_ms:.1f} | {max(l_fit_ram, gpu_ram):.1f} (+{vram_mb:.0f} VRAM) |"
            )

        del img, out_u8
        gc.collect()

    # 4. Ortomosaico sintético de 100 MP en disco (out-of-core con tifffile.memmap)
    if include_100mp_orthomosaic:
        with tempfile.TemporaryDirectory() as tmp_dir:
            in_tif = Path(tmp_dir) / "ortomosaico_100mp.tif"
            out_tif = Path(tmp_dir) / "ortomosaico_100mp_ldcs.tif"

            # Construye el TIFF de 100 MP (300 MB en disco) por franjas sin ocupar RAM
            mm = tifffile.memmap(
                in_tif,
                shape=(10_000, 10_000, 3),
                dtype=np.uint8,
                photometric="rgb",
            )
            strip = make_shadow_rock_u8(1000, 10_000, seed=77)
            for y0 in range(0, 10_000, 1000):
                mm[y0 : y0 + 1000] = strip
            mm.flush()
            mm_handle = getattr(mm, "_mmap", None)
            if mm_handle is not None:
                mm_handle.close()
            del mm, strip
            gc.collect()

            cfg_ortho = LocalStretchConfig(
                colorspace="ycbcr",
                grid_size=(16, 16),
                window_scale=1.5,
                target_std=0.18,
            )
            device_mode = "cuda" if has_cuda else "cpu"
            (_, tf_o, app_o_ms), tot_o_ms, ram_o_mb = _measure_ram_and_time(
                process_large_tiff_ldcs,
                in_tif,
                out_tif,
                cfg_ortho,
                bit_depth=8,
                device=device_mode,
                tile_size=1024,
            )
            print(
                f"| **100 MP (disco)** | L-DCS 16x16 ({device_mode.upper()} out-of-core) | 1024 | "
                f"{tf_o.fit_time_ms:.1f} | {app_o_ms:.1f} | {tot_o_ms:.1f} | **{ram_o_mb:.1f}** |"
            )


if __name__ == "__main__":
    run_profile()