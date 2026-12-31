from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from havi_dcs.cli import main as cli_main
from havi_dcs.core import (
    LOCAL_MANIFEST_SCHEMA_VERSION,
    LocalStretchConfig,
    apply_local_stretch,
    backend_torch,
    build_local_manifest,
    fit_local_stretch,
    local_manifest_to_transform,
)
from havi_dcs.io import save_image


def _make_shadow_panel_u8(h: int = 80, w: int = 96, seed: int = 13) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grad = np.linspace(0.2, 0.85, w, dtype=np.float32)[None, :, None]
    noise = rng.normal(0.0, 0.015, size=(h, w, 3)).astype(np.float32)
    rgb = np.clip(grad * np.array([[[1.0, 0.93, 0.85]]], dtype=np.float32) + noise, 0.0, 1.0)
    return np.round(rgb * 255.0).astype(np.uint8)


def test_local_manifest_roundtrip_reproduces_apply_local_stretch(tmp_path: Path) -> None:
    img = _make_shadow_panel_u8()
    in_path = save_image(img, tmp_path / "panel.png", bit_depth=8)
    cfg = LocalStretchConfig(
        colorspace="ycbcr",
        grid_size=(4, 4),
        window_scale=1.5,
        target_std=0.18,
    )
    tf = fit_local_stretch(img, cfg)
    out_orig = apply_local_stretch(img, tf, tile_size=64)

    manifest = build_local_manifest(
        transform=tf,
        image_dtype=img.dtype,
        input_path=in_path,
        apply_time_ms=12.5,
        output_path="panel_ldcs.png",
        output_dtype="uint8",
        device="cpu",
        tile_size=64,
        out_of_core=False,
    )
    reloaded = json.loads(json.dumps(manifest))
    tf_restored = local_manifest_to_transform(reloaded)
    out_restored = apply_local_stretch(img, tf_restored, tile_size=64)

    assert reloaded["schema_version"] == LOCAL_MANIFEST_SCHEMA_VERSION
    assert reloaded["input"]["sha256"] is not None
    assert np.allclose(out_orig, out_restored, atol=1e-6)


def test_cli_local_png_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend_torch, "is_cuda_available", lambda: False)
    img_path = save_image(_make_shadow_panel_u8(), tmp_path / "muro.png", bit_depth=8)
    out_dir = tmp_path / "salida_local"

    args = [
        "local",
        str(img_path),
        "-o",
        str(out_dir),
        "--colorspace",
        "lab",
        "--grid",
        "4",
        "4",
        "--tile-size",
        "48",
        "--device",
        "auto",
    ]
    assert cli_main(args) == 0

    out_img = out_dir / "muro_ldcs_lab_4x4.png"
    out_json = out_dir / "muro_ldcs_lab_4x4.json"
    assert out_img.is_file()
    assert out_json.is_file()

    meta = json.loads(out_json.read_text(encoding="utf-8"))
    assert meta["schema_version"] == LOCAL_MANIFEST_SCHEMA_VERSION
    assert meta["config"]["colorspace"] == "lab"
    assert meta["config"]["target_std"] == 18.0
    assert meta["execution"]["out_of_core"] is False

    # Segunda pasada con --resume no debe reescribir el archivo
    mtime_before = out_img.stat().st_mtime_ns
    assert cli_main([*args, "--resume"]) == 0
    assert out_img.stat().st_mtime_ns == mtime_before


def test_cli_local_out_of_core_tiff16(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend_torch, "is_cuda_available", lambda: False)
    in_tif = tmp_path / "ortomosaico.tif"
    out_dir = tmp_path / "salida_ooc"
    tifffile.imwrite(in_tif, _make_shadow_panel_u8(96, 128), photometric="rgb")

    code = cli_main(
        [
            "local",
            str(in_tif),
            "-o",
            str(out_dir),
            "--colorspace",
            "ycbcr",
            "--grid",
            "4",
            "4",
            "--format",
            "tif",
            "--bit-depth",
            "16",
            "--tile-size",
            "40",
            "--out-of-core",
            "--no-sha256",
            "--device",
            "auto",
        ]
    )
    assert code == 0

    out_tif = out_dir / "ortomosaico_ldcs_ycbcr_4x4.tif"
    out_json = out_dir / "ortomosaico_ldcs_ycbcr_4x4.json"
    assert out_tif.is_file()
    assert out_json.is_file()

    arr = tifffile.imread(out_tif)
    assert arr.shape == (96, 128, 3)
    assert arr.dtype == np.uint16

    meta = json.loads(out_json.read_text(encoding="utf-8"))
    assert meta["execution"]["out_of_core"] is True
    assert meta["input"]["sha256"] is None
    assert meta["output"]["dtype"] == "uint16"


def test_cli_local_out_of_core_requires_tif(tmp_path: Path) -> None:
    in_tif = tmp_path / "panel.tif"
    tifffile.imwrite(in_tif, _make_shadow_panel_u8(32, 32), photometric="rgb")

    with pytest.raises(ValueError, match="--format tif"):
        cli_main(
            [
                "local",
                str(in_tif),
                "-o",
                str(tmp_path / "out"),
                "--format",
                "png",
                "--out-of-core",
            ]
        )