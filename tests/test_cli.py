import json
from pathlib import Path

import numpy as np
import pytest

from havi_dcs.cli import main
from havi_dcs.io import load_transform_from_manifest, read_image, save_image


def _make_panel_uint16(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.5, 0.06, size=(64, 80, 1))
    noise = rng.normal(0.0, 0.01, size=(64, 80, 3))
    rgb = np.clip(base * np.array([[[1.0, 0.94, 0.88]]]) + noise, 0.0, 1.0)
    return (rgb * 65535.0).round().astype(np.uint16)


def test_cli_presets_command(capsys: pytest.CaptureFixture[str]):
    code = main(["presets"])
    out = capsys.readouterr().out
    assert code == 0
    assert "ycbcr_cov" in out
    assert "lab_corr" in out


def test_cli_batch_tiff16_contact_sheet_fault_isolation_and_resume(tmp_path: Path):
    in_dir = tmp_path / "entrada"
    out_dir = tmp_path / "salida"

    # Dos imagenes validas (TIFF 16-bit y JPG) + un archivo corrupto
    save_image(_make_panel_uint16(1), in_dir / "panel_a.tif", bit_depth=16)
    save_image(_make_panel_uint16(2), in_dir / "panel_b.jpg", bit_depth=8)
    (in_dir / "corrupto.tif").write_bytes(b"no-es-un-tiff-valido")

    # Primera corrida: debe procesar las 2 validas, aislar el error y escribir batch_errors.json
    exit_code = main(
        [
            "batch",
            str(in_dir),
            "-o",
            str(out_dir),
            "-p",
            "rgb_cov",
            "ycbcr_cov",
            "--format",
            "tif",
            "--bit-depth",
            "16",
            "--contact-sheet",
        ]
    )
    assert exit_code == 1

    tif_out = out_dir / "panel_a_ycbcr_cov.tif"
    json_out = out_dir / "panel_a_ycbcr_cov.json"
    cs_out = out_dir / "panel_a_contact_sheet.jpg"
    err_log = out_dir / "batch_errors.json"

    assert tif_out.is_file()
    assert json_out.is_file()
    assert cs_out.is_file()
    assert err_log.is_file()

    # Verificar salida en 16 bits y manifiesto recargable
    assert read_image(tif_out).image.dtype == np.uint16
    tf = load_transform_from_manifest(json_out)
    assert tf.matrix.shape == (3, 3)

    errors = json.loads(err_log.read_text(encoding="utf-8"))
    assert len(errors) == 1
    assert errors[0]["file"] == "corrupto.tif"

    # Eliminar el archivo corrupto y re-ejecutar con --resume: debe saltar lo ya generado
    (in_dir / "corrupto.tif").unlink()
    mtime_before = tif_out.stat().st_mtime_ns

    exit_code_resume = main(
        [
            "batch",
            str(in_dir),
            "-o",
            str(out_dir),
            "-p",
            "rgb_cov",
            "ycbcr_cov",
            "--format",
            "tif",
            "--bit-depth",
            "16",
            "--contact-sheet",
            "--resume",
        ]
    )
    assert exit_code_resume == 0
    assert tif_out.stat().st_mtime_ns == mtime_before


def test_cli_only_contact_sheet_single_file(tmp_path: Path):
    img_path = save_image(_make_panel_uint16(9), tmp_path / "unico.png", bit_depth=8)
    out_dir = tmp_path / "solo_grilla"

    code = main(
        [
            "batch",
            str(img_path),
            "-o",
            str(out_dir),
            "-p",
            "all",
            "--only-contact-sheet",
            "--preview-max-dim",
            "120",
        ]
    )
    assert code == 0
    assert (out_dir / "unico_contact_sheet.jpg").is_file()
    assert not (out_dir / "unico_rgb_cov.png").exists()