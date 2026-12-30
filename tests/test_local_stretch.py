from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from havi_dcs.core import (
    LocalStretchConfig,
    apply_local_stretch,
    backend_torch,
    fit_local_stretch,
    local_decorrelation_stretch,
    process_large_tiff_ldcs,
)


def _make_uneven_shadow_panel(h: int = 128, w: int = 192, seed: int = 19) -> np.ndarray:
    """Simula un panel con mitad soleada, mitad en sombra profunda y pigmento rojo tenue."""
    rng = np.random.default_rng(seed)
    x_grad = np.linspace(0.22, 0.85, w, dtype=np.float32)[None, :, None]
    rock = x_grad * np.array([[[1.0, 0.93, 0.86]]], dtype=np.float32)
    noise = rng.normal(0.0, 0.01, size=(h, w, 3)).astype(np.float32)
    img = rock + noise

    # Pigmento ocre/rojo tenue presente tanto en la zona en sombra como en la soleada
    img[40:88, 25:55, 0] += 0.025
    img[40:88, 130:160, 0] += 0.035
    return np.clip(img * 255.0, 0.0, 255.0).round().astype(np.uint8)


@pytest.mark.parametrize("space,target_std", [("rgb", 0.18), ("ycbcr", 0.18), ("lab", 18.0)])
@pytest.mark.parametrize("stats_mode", ["covariance", "correlation"])
def test_ldcs_tiling_invariance_and_bounds(space: str, target_std: float, stats_mode: str) -> None:
    img = _make_uneven_shadow_panel(96, 128, seed=3)
    cfg = LocalStretchConfig(
        colorspace=space,  # type: ignore[arg-type]
        stats_mode=stats_mode,  # type: ignore[arg-type]
        grid_size=(4, 4),
        window_scale=1.5,
        target_std=target_std,
    )
    tf = fit_local_stretch(img, cfg)

    out_full = apply_local_stretch(img, tf, device="cpu", tile_size=512)
    out_tiled = apply_local_stretch(img, tf, device="cpu", tile_size=37)

    assert out_full.dtype == np.float32
    assert np.all(np.isfinite(out_full))
    assert out_full.min() >= 0.0 and out_full.max() <= 1.0
    # Procesar por mosaicos arbitrarios (37x37) debe ser idéntico a una sola pasada
    assert np.allclose(out_full, out_tiled, atol=1e-6)


def test_ldcs_seamless_continuity_and_shadow_equalization() -> None:
    img = _make_uneven_shadow_panel(128, 192, seed=21)
    cfg = LocalStretchConfig(
        colorspace="ycbcr",
        grid_size=(4, 6),
        window_scale=1.6,
        global_blend=0.15,
        equalize_mean=0.8,
        max_gain=12.0,
    )
    out, tf = local_decorrelation_stretch(img, cfg)

    assert tf.matrices.shape == (4, 6, 3, 3)
    assert tf.offsets.shape == (4, 6, 3)

    # Verificar que no aparezca una costura abrupta en los bordes internos de los tiles
    border_x = 192 // 6  # x = 32
    jump_border = float(np.mean(np.abs(out[:, border_x] - out[:, border_x - 1])))
    jump_interior = float(np.mean(np.abs(out[:, border_x + 5] - out[:, border_x + 4])))
    assert jump_border <= jump_interior * 1.35 + 0.02

    # La mitad en sombra debe haberse acercado a la luminosidad de la mitad iluminada
    left_mean = float(out[:, :64].mean())
    right_mean = float(out[:, 128:].mean())
    assert abs(right_mean - left_mean) < 0.25


def test_ldcs_flat_black_patch_no_nan_and_gain_capped() -> None:
    img = _make_uneven_shadow_panel(128, 128, seed=9)
    img[:64, :64] = 0  # Cuadrante completamente negro (varianza cero)

    cfg = LocalStretchConfig(
        colorspace="rgb",
        grid_size=(4, 4),
        window_scale=1.0,
        global_blend=0.0,
        max_gain=8.0,
    )
    out, tf = local_decorrelation_stretch(img, cfg)

    assert np.all(np.isfinite(out))
    # La norma espectral de toda matriz local debe respetar max_gain
    for gy in range(4):
        for gx in range(4):
            s_max = float(np.linalg.svd(tf.matrices[gy, gx], compute_uv=False)[0])
            assert s_max <= 8.0 + 1e-4


def test_process_large_tiff_ldcs_out_of_core_unicode_path(tmp_path: Path) -> None:
    sub_dir = tmp_path / "ortomosaico_práctica_ñ"
    sub_dir.mkdir(parents=True)
    in_tif = sub_dir / "panel_entrada.tif"
    out_tif = sub_dir / "panel_ldcs.tif"

    img = _make_uneven_shadow_panel(96, 128, seed=55)
    tifffile.imwrite(in_tif, img, photometric="rgb")

    cfg = LocalStretchConfig(colorspace="ycbcr", grid_size=(4, 4), target_std=0.18)
    written_path, tf, apply_ms = process_large_tiff_ldcs(
        in_tif,
        out_tif,
        cfg,
        bit_depth=8,
        device="cpu",
        tile_size=40,
    )

    assert written_path == out_tif
    assert out_tif.is_file()
    assert apply_ms >= 0.0

    # Igualdad bit a bit frente a ejecución en memoria con el mismo tile_size
    ref_same_tile = (
        np.clip(apply_local_stretch(img, tf, tile_size=40) * 255.0, 0.0, 255.0)
        .round()
        .astype(np.uint8)
    )
    # Invarianza frente a pasada única (tolerancia de 1 nivel por frontera .5 en BLAS/SIMD)
    ref_single_pass = (
        np.clip(apply_local_stretch(img, tf, tile_size=128) * 255.0, 0.0, 255.0)
        .round()
        .astype(np.uint8)
    )
    disk_u8 = tifffile.imread(out_tif)
    assert disk_u8.shape == img.shape
    assert disk_u8.dtype == np.uint8
    assert np.array_equal(disk_u8, ref_same_tile)
    assert int(np.max(np.abs(disk_u8.astype(np.int16) - ref_single_pass.astype(np.int16)))) <= 1


def test_ldcs_invalid_config_raises_value_error() -> None:
    img = _make_uneven_shadow_panel(32, 32)
    with pytest.raises(ValueError, match="grid_size"):
        fit_local_stretch(img, LocalStretchConfig(grid_size=(0, 4)))
    with pytest.raises(ValueError, match="window_scale"):
        fit_local_stretch(img, LocalStretchConfig(window_scale=0.5))
    with pytest.raises(ValueError, match="global_blend"):
        fit_local_stretch(img, LocalStretchConfig(global_blend=1.5))


@pytest.mark.parametrize("space,target_std", [("rgb", 0.18), ("ycbcr", 0.18), ("lab", 18.0)])
def test_ldcs_torch_parity_and_mosaic_tiling(space: str, target_std: float) -> None:
    torch = pytest.importorskip("torch")
    target_device = "cuda" if torch.cuda.is_available() else "cpu"

    img = _make_uneven_shadow_panel(80, 96, seed=31)
    cfg = LocalStretchConfig(
        colorspace=space,  # type: ignore[arg-type]
        grid_size=(4, 4),
        window_scale=1.5,
        target_std=target_std,
    )
    tf = fit_local_stretch(img, cfg)

    ref_cpu = apply_local_stretch(img, tf, device="cpu", tile_size=64)
    out_gpu = np.empty_like(ref_cpu)
    backend_torch.apply_local_stretch_torch_to_buffer(
        img,
        tf.packed_affine_grid(),
        cfg.colorspace,
        out_gpu,
        tile_size=33,
        torch_device=target_device,
    )

    assert np.allclose(ref_cpu, out_gpu, atol=2e-3)