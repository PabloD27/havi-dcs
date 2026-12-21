from pathlib import Path
from typing import Any, Self

import numpy as np
import pytest
import rawpy
import tifffile
from PIL import Image

from havi_dcs.io import LoadedImage, RawDecodeConfig, read_image, save_image


def test_jpeg_exif_orientation_is_transposed(tmp_path: Path):
    # Imagen apaisada (alto=20, ancho=40) con tag EXIF 6 (rotar 90 grados horario)
    arr = np.zeros((20, 40, 3), dtype=np.uint8)
    arr[0:5, 0:5] = [255, 0, 0]

    jpg_path = tmp_path / "práctica_tildes" / "foto_rotada.jpg"
    jpg_path.parent.mkdir(parents=True, exist_ok=True)

    pil_img = Image.fromarray(arr, mode="RGB")
    exif = pil_img.getexif()
    exif[274] = 6
    pil_img.save(jpg_path, format="JPEG", exif=exif, quality=95)

    loaded = read_image(jpg_path)
    assert loaded.source_format == "jpg"
    assert loaded.image.dtype == np.uint8
    assert loaded.image.shape == (40, 20, 3)


def test_tiff_16bit_roundtrip_and_unicode_path(tmp_path: Path):
    arr16 = np.linspace(0, 65535, 32 * 48 * 3, dtype=np.uint16).reshape(32, 48, 3)
    tif_path = tmp_path / "año_2026" / "panel_ñandú.tif"

    saved = save_image(arr16, tif_path, bit_depth=16)
    loaded = read_image(saved)

    assert loaded.source_format == "tiff"
    assert loaded.image.dtype == np.uint16
    assert np.array_equal(loaded.image, arr16)


def test_png_16bit_and_float32_save_roundtrip(tmp_path: Path):
    f32 = np.linspace(0.0, 1.0, 24 * 36 * 3, dtype=np.float32).reshape(24, 36, 3)
    png_path = tmp_path / "salida_16b_ñ.png"

    save_image(f32, png_path, bit_depth=16)
    loaded = read_image(png_path)

    assert loaded.source_format == "png"
    assert loaded.image.dtype == np.uint16
    assert loaded.image.shape == (24, 36, 3)
    recovered = loaded.image.astype(np.float32) / 65535.0
    assert np.allclose(recovered, f32, atol=1e-4)


def test_tiff_grayscale_and_rgba_normalize_to_rgb(tmp_path: Path):
    gray = np.full((16, 20), 1200, dtype=np.uint16)
    gray_path = tmp_path / "gray.tiff"
    tifffile.imwrite(gray_path, gray)
    assert read_image(gray_path).image.shape == (16, 20, 3)

    rgba = np.full((16, 20, 4), 200, dtype=np.uint8)
    rgba_path = tmp_path / "rgba.png"
    Image.fromarray(rgba, mode="RGBA").save(rgba_path)
    loaded_rgba = read_image(rgba_path)
    assert loaded_rgba.image.shape == (16, 20, 3)


def test_raw_reading_uses_binary_stream_and_records_decode_meta(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    fake_raw = tmp_path / "sitio_árica.dng"
    fake_raw.write_bytes(b"fake-raw-header")
    captured: dict[str, Any] = {}

    class _DummyRaw:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def postprocess(self, **kwargs: Any) -> np.ndarray:
            captured["kwargs"] = kwargs
            return np.full((12, 16, 3), 30000, dtype=np.uint16)

    def _fake_imread(stream: Any) -> _DummyRaw:
        captured["is_binary_stream"] = hasattr(stream, "read")
        return _DummyRaw()

    monkeypatch.setattr(rawpy, "imread", _fake_imread)

    cfg = RawDecodeConfig(use_camera_wb=True, no_auto_bright=True, output_bps=16, gamma=(1.0, 1.0))
    loaded = read_image(fake_raw, raw_config=cfg)

    assert isinstance(loaded, LoadedImage)
    assert captured["is_binary_stream"] is True
    assert captured["kwargs"]["output_bps"] == 16
    assert captured["kwargs"]["gamma"] == (1.0, 1.0)
    assert loaded.source_format == "raw"
    assert loaded.image.dtype == np.uint16
    assert loaded.raw_decode is not None
    assert loaded.raw_decode["gamma"] == [1.0, 1.0]


def test_io_invalid_inputs_raise_expected_errors(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        read_image(tmp_path / "no_existe.jpg")

    dummy_rgb = np.zeros((10, 10, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        save_image(dummy_rgb, tmp_path / "bad.jpg", bit_depth=16)

    with pytest.raises(ValueError):
        save_image(dummy_rgb, tmp_path / "bad.bmp", bit_depth=8)