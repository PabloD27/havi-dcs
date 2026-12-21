from pathlib import Path

import numpy as np
import pytest

from havi_dcs.core import StretchConfig, apply_stretch, fit_stretch
from havi_dcs.presets import (
    BUILTIN_PRESETS,
    StretchPreset,
    apply_preset,
    get_preset,
    list_presets,
    load_preset,
    save_preset,
)


def _sample_rock(seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.5, 0.06, size=(48, 64, 1))
    noise = rng.normal(0.0, 0.01, size=(48, 64, 3))
    return np.clip(base * np.array([[[1.0, 0.94, 0.88]]]) + noise, 0.0, 1.0).astype(np.float32)


def test_builtin_presets_catalog_and_apply():
    presets = list_presets()
    assert len(presets) == len(BUILTIN_PRESETS) == 6
    img = _sample_rock()

    for preset in presets:
        loaded = get_preset(preset.name)
        assert loaded == preset
        out, tf = apply_preset(img, preset.name)
        assert out.shape == img.shape
        assert out.dtype == np.float32
        assert np.all((out >= 0.0) & (out <= 1.0))
        assert tf.config.colorspace == preset.config.colorspace


def test_preset_config_only_json_roundtrip(tmp_path: Path):
    custom = StretchPreset(
        name="ocre_local",
        label="Ocre Local",
        description="Ajuste para panel sur.",
        config=StretchConfig(
            colorspace="ycbcr",
            stats_mode="covariance",
            target_std=0.16,
            roi=(4, 40, 8, 56),
            seed=99,
        ),
    )
    path = save_preset(custom, tmp_path / "presets" / "ocre_local.json")
    reloaded = load_preset(path)
    assert reloaded == custom
    assert reloaded.transform is None


def test_preset_with_fixed_transform_reproduces_exactly(tmp_path: Path):
    img = _sample_rock(seed=21)
    cfg = StretchConfig(colorspace="rgb", stats_mode="correlation", target_std=0.20)
    tf = fit_stretch(img, cfg)
    expected = apply_stretch(img, tf)

    fixed_preset = StretchPreset(
        name="panel_calibrado",
        label="Panel Calibrado",
        description="Matriz congelada desde panel de referencia.",
        config=cfg,
        transform=tf,
    )
    path = save_preset(fixed_preset, tmp_path / "panel_calibrado.json")
    reloaded = load_preset(path)

    assert reloaded.transform is not None
    out, used_tf = apply_preset(img, reloaded)
    assert np.array_equal(used_tf.matrix, tf.matrix)
    assert np.array_equal(out, expected)


def test_preset_errors(tmp_path: Path):
    with pytest.raises(KeyError):
        get_preset("no_existe")

    bad_type = tmp_path / "bad.json"
    bad_type.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(TypeError):
        load_preset(bad_type)

    bad_ver = tmp_path / "bad_ver.json"
    bad_ver.write_text('{"preset_schema_version": "9.9"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_preset(bad_ver)