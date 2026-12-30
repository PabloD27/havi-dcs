import numpy as np
import pytest

from havi_dcs.core import colorspaces
from havi_dcs.core.colorspaces import (
    colorspace_to_rgb,
    rgb_to_colorspace,
    to_float32_rgb,
)


@pytest.mark.parametrize(
    ("space", "atol"),
    [
        ("rgb", 1e-6),
        ("ycbcr", 1e-3),
        ("lab", 1e-4),
    ],
)
def test_colorspace_roundtrip(space, atol):
    rng = np.random.default_rng(42)
    img = rng.random((64, 64, 3), dtype=np.float32)
    transformed = rgb_to_colorspace(img, space)
    recovered = colorspace_to_rgb(transformed, space)
    assert recovered.dtype == np.float32
    assert np.allclose(img, recovered, atol=atol)


def test_lab_reference_points_and_chunking(monkeypatch: pytest.MonkeyPatch):
    # Fuerza múltiples iteraciones del bucle por chunks en una imagen pequeña
    monkeypatch.setattr(colorspaces, "_LAB_CHUNK_PIXELS", 32)

    black = np.zeros((4, 4, 3), dtype=np.float32)
    white = np.ones((4, 4, 3), dtype=np.float32)

    lab_black = rgb_to_colorspace(black, "lab")
    lab_white = rgb_to_colorspace(white, "lab")

    assert np.allclose(lab_black, np.array([0.0, 0.0, 0.0]), atol=1e-4)
    assert np.allclose(lab_white, np.array([100.0, 0.0, 0.0]), atol=1e-4)

    rng = np.random.default_rng(7)
    img = rng.random((16, 16, 3), dtype=np.float32)
    recovered = colorspace_to_rgb(rgb_to_colorspace(img, "lab"), "lab")
    assert np.allclose(img, recovered, atol=1e-5)


def test_to_float32_rgb_uint8_and_uint16():
    img8 = np.full((16, 16, 3), 255, dtype=np.uint8)
    img16 = np.full((16, 16, 3), 65535, dtype=np.uint16)
    assert np.allclose(to_float32_rgb(img8), 1.0)
    assert np.allclose(to_float32_rgb(img16), 1.0)