from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from havi_dcs.cli import main as cli_main
from havi_dcs.core import StretchConfig, StretchTransform, apply_stretch, fit_stretch
from havi_dcs.io import build_manifest, save_image, save_manifest
from havi_dcs.lut import (
    CubeLUT,
    apply_lut_3d_trilinear,
    format_cube_lut,
    generate_lut_3d,
    parse_cube_lut,
    read_cube_lut,
    write_cube_lut,
)
from havi_dcs.presets import StretchPreset, get_preset, save_preset


def _make_sample_rock_u8(h: int = 64, w: int = 80, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.linspace(0.25, 0.80, w, dtype=np.float32)[None, :, None]
    tint = np.array([[[1.0, 0.88, 0.78]]], dtype=np.float32)
    noise = rng.normal(0.0, 0.04, size=(h, w, 3)).astype(np.float32)
    img = np.clip(base * tint + noise, 0.0, 1.0)
    img[16:48, 20:56, 0] = np.clip(img[16:48, 20:56, 0] + 0.08, 0.0, 1.0)
    return np.round(img * 255.0).astype(np.uint8)


def test_cube_lut_axis_ordering_r_fastest_g_middle_b_slowest() -> None:
    """Verifica el orden estándar Adobe .cube (R rápido, G medio, B lento) para WebGL2."""
    # Mapeo asimétrico lineal: R_out = 0.2*R + 0.8*G, G_out = B, B_out = 0.5*R
    matrix = np.array(
        [
            [0.2, 0.8, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    tf = StretchTransform(
        config=StretchConfig(colorspace="rgb"),
        matrix=matrix,
        mean_in=np.zeros(3, dtype=np.float64),
        mean_out=np.zeros(3, dtype=np.float64),
        std_in=np.ones(3, dtype=np.float64),
        singular_values=np.ones(3, dtype=np.float64),
        effective_rank=3,
        n_samples=100,
        fit_time_ms=0.1,
    )
    lut = generate_lut_3d(tf, size=2, title="Axis Check")
    text = format_cube_lut(lut)

    data_rows = [
        tuple(float(v) for v in line.split())
        for line in text.splitlines()
        if line
        and not line.startswith("#")
        and not line.startswith(("TITLE", "LUT_3D_SIZE", "DOMAIN_MIN", "DOMAIN_MAX"))
    ]
    assert len(data_rows) == 8

    # Entrada esperada en orden Adobe .cube para N=2:
    # idx 1 -> (R=1, G=0, B=0) => (0.2, 0.0, 0.5)
    # idx 2 -> (R=0, G=1, B=0) => (0.8, 0.0, 0.0)
    # idx 4 -> (R=0, G=0, B=1) => (0.0, 1.0, 0.0)
    assert np.allclose(data_rows[1], (0.2, 0.0, 0.5), atol=1e-5)
    assert np.allclose(data_rows[2], (0.8, 0.0, 0.0), atol=1e-5)
    assert np.allclose(data_rows[4], (0.0, 1.0, 0.0), atol=1e-5)

    # Validar además con el interpolador trilineal sobre colores puros y mixtos
    probe = np.array(
        [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.4, 0.6, 0.25]],
        ],
        dtype=np.float32,
    )
    expected = apply_stretch(probe, tf)
    actual = apply_lut_3d_trilinear(probe, lut)
    assert np.allclose(actual, expected, atol=1e-5)


def test_cube_lut_file_roundtrip_unicode_path(tmp_path: Path) -> None:
    img = _make_sample_rock_u8()
    tf = fit_stretch(img, StretchConfig(colorspace="ycbcr", target_std=0.18))
    lut = generate_lut_3d(tf, size=17, title="Panel Arica Ñ", source_name="muro_ñ.tif")

    out_file = tmp_path / "luts_práctica_ñ" / "panel_ycbcr.cube"
    written = write_cube_lut(lut, out_file)
    assert written == out_file
    assert out_file.is_file()

    reloaded = read_cube_lut(out_file)
    assert reloaded.size == 17
    assert reloaded.title == "Panel Arica Ñ"
    assert reloaded.domain_min == (0.0, 0.0, 0.0)
    assert reloaded.domain_max == (1.0, 1.0, 1.0)
    assert any("colorspace=ycbcr" in c for c in reloaded.comments)
    assert np.allclose(reloaded.table, lut.table, atol=1e-5)


@pytest.mark.parametrize(
    "space,target_std,max_mean_err",
    [
        ("rgb", 0.20, 0.005),
        ("ycbcr", 0.18, 0.005),
        ("lab", 18.0, 0.015),
    ],
)
def test_lut_trilinear_approximation_accuracy_and_refinement(
    space: str,
    target_std: float,
    max_mean_err: float,
) -> None:
    img = _make_sample_rock_u8(64, 80, seed=11)
    tf = fit_stretch(img, StretchConfig(colorspace=space, target_std=target_std))  # type: ignore[arg-type]
    exact = apply_stretch(img, tf)

    lut17 = generate_lut_3d(tf, size=17)
    lut33 = generate_lut_3d(tf, size=33)

    approx17 = apply_lut_3d_trilinear(img, lut17, chunk_rows=20)
    approx33 = apply_lut_3d_trilinear(img, lut33, chunk_rows=20)

    err17 = float(np.mean(np.abs(exact - approx17)))
    err33 = float(np.mean(np.abs(exact - approx33)))

    assert err33 <= max_mean_err
    assert err33 <= err17 + 1e-5


def test_cli_export_lut_from_manifest_preset_and_image(tmp_path: Path) -> None:
    img = _make_sample_rock_u8(64, 80, seed=29)
    img_path = save_image(img, tmp_path / "sitio_ref.png", bit_depth=8)
    tf = fit_stretch(img, get_preset("ycbcr_cov").config)

    # 1. Desde manifiesto JSON v1.0
    manifest = build_manifest(
        transform=tf,
        image_shape=img.shape[:2],
        image_dtype=img.dtype,
        input_path=img_path,
        include_sha256=False,
    )
    manifest_path = save_manifest(manifest, tmp_path / "sitio_ref_ycbcr.json")
    lut_from_manifest = tmp_path / "from_manifest.cube"
    assert (
        cli_main(
            [
                "export-lut",
                str(manifest_path),
                "-o",
                str(lut_from_manifest),
                "--size",
                "17",
                "--title",
                "Desde Manifiesto",
            ]
        )
        == 0
    )
    parsed_m = read_cube_lut(lut_from_manifest)
    assert parsed_m.size == 17
    assert parsed_m.title == "Desde Manifiesto"

    # 2. Desde preset calibrado con matriz fija
    fixed_preset = StretchPreset(
        name="arica_fijo",
        label="Arica Fijo",
        description="Preset calibrado de prueba.",
        config=tf.config,
        transform=tf,
    )
    preset_path = save_preset(fixed_preset, tmp_path / "arica_fijo.json")
    lut_from_preset = tmp_path / "from_preset.cube"
    assert (
        cli_main(
            [
                "export-lut",
                str(preset_path),
                "-o",
                str(lut_from_preset),
                "--size",
                "17",
            ]
        )
        == 0
    )
    parsed_p = read_cube_lut(lut_from_preset)
    assert np.allclose(parsed_m.table, parsed_p.table, atol=1e-6)

    # 3. Desde imagen de referencia + preset adaptativo + ROI
    lut_from_img = tmp_path / "from_img.cube"
    assert (
        cli_main(
            [
                "export-lut",
                str(img_path),
                "-p",
                "lab_cov",
                "--roi",
                "8",
                "56",
                "10",
                "70",
                "-o",
                str(lut_from_img),
                "--size",
                "17",
            ]
        )
        == 0
    )
    parsed_img = read_cube_lut(lut_from_img)
    assert parsed_img.size == 17
    assert any("colorspace=lab" in c for c in parsed_img.comments)


def test_lut_validation_and_malformed_cube_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="LUT_1D_SIZE"):
        parse_cube_lut("LUT_1D_SIZE 33\n0 0 0\n")

    with pytest.raises(ValueError, match="LUT_3D_SIZE"):
        parse_cube_lut("TITLE \"Sin size\"\n0.0 0.0 0.0\n")

    with pytest.raises(ValueError, match="inconsistente"):
        parse_cube_lut("LUT_3D_SIZE 2\n0.0 0.0 0.0\n1.0 1.0 1.0\n")

    with pytest.raises(ValueError, match="size debe ser un entero"):
        CubeLUT(size=1, table=np.zeros((1, 1, 1, 3), dtype=np.float32))

    # Preset adaptativo sin matriz fija pasado como fuente única a export-lut
    adaptive_path = save_preset(get_preset("rgb_cov"), tmp_path / "adaptativo.json")
    with pytest.raises(ValueError, match="no tiene matriz fija"):
        cli_main(["export-lut", str(adaptive_path), "-o", str(tmp_path / "fail.cube")])