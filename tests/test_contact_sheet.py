from pathlib import Path

import numpy as np
import pytest

from havi_dcs.io import read_image, save_image
from havi_dcs.viz import build_contact_sheet


def _sample_panel(h: int = 240, w: int = 320) -> np.ndarray:
    rng = np.random.default_rng(5)
    base = rng.normal(0.52, 0.06, size=(h, w, 1))
    noise = rng.normal(0.0, 0.012, size=(h, w, 3))
    rgb = np.clip(base * np.array([[[1.0, 0.92, 0.85]]]) + noise, 0.0, 1.0)
    return (rgb * 255.0).round().astype(np.uint8)


def test_build_contact_sheet_default_catalog_and_scale():
    img = _sample_panel(240, 320)
    res = build_contact_sheet(img, preview_max_dim=160, cols=4, include_original=True)

    assert res.grid.dtype == np.uint8
    assert res.grid.ndim == 3
    assert res.grid.shape[2] == 3
    assert len(res.items) == 6
    assert res.original_preview.shape == (120, 160, 3)
    assert pytest.approx(res.preview_scale, rel=1e-4) == 0.5
    assert res.total_time_ms > 0.0


def test_build_contact_sheet_subset_roi_and_save_io(tmp_path: Path):
    img = _sample_panel(200, 300)
    res = build_contact_sheet(
        img,
        presets=["rgb_cov", "ycbcr_cov", "lab_corr"],
        preview_max_dim=150,
        cols=2,
        include_original=True,
        roi=(30, 170, 50, 250),
    )

    assert len(res.items) == 3
    assert res.items[0].preset.name == "rgb_cov"

    out_path = save_image(res.grid, tmp_path / "grilla_prueba.jpg", bit_depth=8)
    loaded = read_image(out_path)
    assert loaded.image.shape == res.grid.shape


def test_build_contact_sheet_invalid_args():
    img = _sample_panel(64, 64)
    with pytest.raises(ValueError):
        build_contact_sheet(img, preview_max_dim=0)
    with pytest.raises(ValueError):
        build_contact_sheet(img, cols=0)
    with pytest.raises(ValueError):
        build_contact_sheet(img, presets=[])