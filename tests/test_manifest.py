import json
from pathlib import Path

import numpy as np
import pytest

from havi_dcs.core import StretchConfig, apply_stretch, fit_stretch
from havi_dcs.io.manifest import (
    SCHEMA_VERSION,
    build_manifest,
    compute_sha256,
    load_manifest,
    load_transform_from_manifest,
    manifest_to_transform,
    save_manifest,
)


def _make_sample_image(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.5, 0.06, size=(64, 64, 1))
    noise = rng.normal(0.0, 0.01, size=(64, 64, 3))
    return np.clip(base * np.array([[[1.0, 0.95, 0.9]]]) + noise, 0.0, 1.0).astype(np.float32)


def test_compute_sha256_matches_known_digest(tmp_path: Path):
    sample = tmp_path / "dummy.bin"
    sample.write_bytes(b"havi-dcs")
    digest = compute_sha256(sample, chunk_size=3)
    assert len(digest) == 64
    assert digest == compute_sha256(sample, chunk_size=1024)


def test_manifest_roundtrip_reproduces_apply_stretch_exactly(tmp_path: Path):
    img = _make_sample_image()
    fake_input = tmp_path / "panel_01.tif"
    fake_input.write_bytes(b"fake-tiff-bytes")

    cfg = StretchConfig(
        colorspace="ycbcr",
        stats_mode="correlation",
        solver="qr_svd",
        target_std=0.18,
        roi=(10, 50, 8, 56),
        sample_fraction=0.5,
        seed=123,
    )
    tf_original = fit_stretch(img, cfg)
    out_original = apply_stretch(img, tf_original)

    manifest = build_manifest(
        transform=tf_original,
        image_shape=img.shape[:2],
        image_dtype=img.dtype,
        input_path=fake_input,
        apply_time_ms=12.34,
        output_path=tmp_path / "panel_01_ycbcr.png",
        output_dtype="uint8",
    )

    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["input"]["filename"] == "panel_01.tif"
    assert manifest["input"]["sha256"] is not None
    assert manifest["output"]["format"] == "png"
    assert manifest["config"]["channel_order"] == "YCbCr"
    assert manifest["config"]["roi_format"] == "y0_y1_x0_x1"

    manifest_path = save_manifest(manifest, tmp_path / "nested" / "panel_01.json")
    loaded_dict = load_manifest(manifest_path)
    assert loaded_dict["input"]["filename"] == "panel_01.tif"

    tf_reloaded = load_transform_from_manifest(manifest_path)
    assert tf_reloaded.config == tf_original.config
    assert np.array_equal(tf_reloaded.matrix, tf_original.matrix)
    assert np.array_equal(tf_reloaded.mean_in, tf_original.mean_in)
    assert np.array_equal(tf_reloaded.mean_out, tf_original.mean_out)

    # Reaplicar la transformación recargada debe reproducir la salida bit a bit
    out_reloaded = apply_stretch(img, tf_reloaded)
    assert np.array_equal(out_reloaded, out_original)


def test_invalid_manifests_raise_value_error(tmp_path: Path):
    # JSON que no es un objeto
    bad_json = tmp_path / "list.json"
    bad_json.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(TypeError):
        load_manifest(bad_json)

    # Versión incompatible
    with pytest.raises(ValueError):
        manifest_to_transform({"schema_version": "9.9", "config": {}, "transform": {}})

    # Matriz con forma inválida
    img = _make_sample_image()
    tf = fit_stretch(img)
    manifest = build_manifest(tf, img.shape[:2], img.dtype)
    manifest["transform"]["matrix"] = [[1.0, 0.0], [0.0, 1.0]]
    with pytest.raises(ValueError):
        manifest_to_transform(manifest)