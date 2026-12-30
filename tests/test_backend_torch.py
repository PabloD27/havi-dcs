from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from havi_dcs.cli import main as cli_main
from havi_dcs.core import backend_torch, stretch
from havi_dcs.core.stretch import apply_stretch, decorrelation_stretch, fit_stretch
from havi_dcs.core.types import StretchConfig, StretchTransform
from havi_dcs.io import save_image
from havi_dcs.presets import apply_preset


def _make_rock_u8(h: int = 48, w: int = 64, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.52, 0.07, size=(h, w, 1))
    noise = rng.normal(0.0, 0.015, size=(h, w, 3))
    rgb = np.clip(base * np.array([[[1.0, 0.92, 0.85]]]) + noise, 0.0, 1.0)
    return np.round(rgb * 255.0).astype(np.uint8)


def test_hardware_info_and_cuda_check_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_torch, "is_torch_installed", lambda: False)
    assert backend_torch.is_cuda_available() is False
    assert backend_torch.get_hardware_info() == backend_torch.HardwareInfo(
        torch_installed=False,
        cuda_available=False,
        gpu_name=None,
    )


def test_resolve_device_cpu_auto_cuda_and_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_torch, "is_cuda_available", lambda: False)
    assert backend_torch.resolve_device("cpu") == "cpu"
    assert backend_torch.resolve_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="device='cuda'"):
        backend_torch.resolve_device("cuda")

    monkeypatch.setattr(backend_torch, "is_cuda_available", lambda: True)
    assert backend_torch.resolve_device("cpu") == "cpu"
    assert backend_torch.resolve_device("auto") == "cuda"
    assert backend_torch.resolve_device("cuda") == "cuda"

    with pytest.raises(ValueError, match="Dispositivo no soportado"):
        backend_torch.resolve_device("tpu")  # type: ignore[arg-type]


def test_apply_stretch_torch_input_validation() -> None:
    img = _make_rock_u8(16, 16)
    tf = fit_stretch(img, StretchConfig(colorspace="rgb", target_std=0.2))

    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        backend_torch.apply_stretch_torch(np.zeros((16, 16), dtype=np.uint8), tf)

    with pytest.raises(ValueError, match="chunk_rows"):
        backend_torch.apply_stretch_torch(img, tf, chunk_rows=0)


def test_apply_stretch_auto_fallback_matches_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_torch, "is_cuda_available", lambda: False)
    img = _make_rock_u8()
    cfg = StretchConfig(colorspace="ycbcr", target_std=0.18)

    out_cpu, tf_cpu = decorrelation_stretch(img, cfg, device="cpu")
    out_auto, tf_auto = decorrelation_stretch(img, cfg, device="auto")

    assert np.array_equal(out_cpu, out_auto)
    assert np.allclose(tf_cpu.matrix, tf_auto.matrix)


def test_apply_stretch_and_preset_dispatch_to_torch_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img = _make_rock_u8()
    tf = fit_stretch(img, StretchConfig(colorspace="rgb", target_std=0.2))
    called: list[tuple[str, int | None]] = []

    def _fake_apply_torch(
        image: np.ndarray,
        transform: StretchTransform,
        *,
        chunk_rows: int | None = None,
        torch_device: str = "cuda",
    ) -> np.ndarray:
        _ = (image, transform)
        called.append((torch_device, chunk_rows))
        return np.full(img.shape, 0.25, dtype=np.float32)

    monkeypatch.setattr(backend_torch, "is_cuda_available", lambda: True)
    monkeypatch.setattr(stretch, "apply_stretch_torch", _fake_apply_torch)

    out_direct = apply_stretch(img, tf, device="cuda", chunk_rows=16)
    out_preset, _ = apply_preset(img, "rgb_cov", device="auto")

    assert np.allclose(out_direct, 0.25)
    assert np.allclose(out_preset, 0.25)
    assert called == [("cuda", 16), ("cuda", None)]


def test_cli_batch_accepts_device_auto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend_torch, "is_cuda_available", lambda: False)
    img_path = save_image(_make_rock_u8(), tmp_path / "panel.png", bit_depth=8)
    out_dir = tmp_path / "salida"

    code = cli_main(
        [
            "batch",
            str(img_path),
            "-o",
            str(out_dir),
            "-p",
            "ycbcr_cov",
            "--device",
            "auto",
        ]
    )
    assert code == 0
    assert (out_dir / "panel_ycbcr_cov.png").is_file()
    assert (out_dir / "panel_ycbcr_cov.json").is_file()


@pytest.mark.parametrize(
    ("space", "target_std", "target_mean"),
    [
        ("rgb", 0.20, None),
        ("rgb", 0.15, 0.5),
        ("ycbcr", 0.18, None),
        ("lab", 18.0, None),
    ],
)
@pytest.mark.parametrize("dtype_kind", ["uint8", "uint16", "float32"])
def test_torch_kernels_parity_and_chunking(
    space: str,
    target_std: float,
    target_mean: float | None,
    dtype_kind: str,
) -> None:
    torch = pytest.importorskip("torch")
    target_device = "cuda" if torch.cuda.is_available() else "cpu"

    img_u8 = _make_rock_u8(48, 64, seed=23)
    if dtype_kind == "uint8":
        img: np.ndarray = img_u8
    elif dtype_kind == "uint16":
        img = np.round((img_u8.astype(np.float32) / 255.0) * 65535.0).astype(np.uint16)
    else:
        img = (img_u8.astype(np.float32) / 255.0).astype(np.float32)

    cfg = StretchConfig(
        colorspace=space,  # type: ignore[arg-type]
        target_std=target_std,
        target_mean=target_mean,
    )
    tf = fit_stretch(img, cfg)

    ref_cpu = apply_stretch(img, tf, device="cpu")
    out_full = backend_torch.apply_stretch_torch(
        img,
        tf,
        chunk_rows=None,
        torch_device=target_device,
    )
    out_chunked = backend_torch.apply_stretch_torch(
        img,
        tf,
        chunk_rows=13,
        torch_device=target_device,
    )

    assert out_full.dtype == np.float32
    assert out_chunked.dtype == np.float32
    assert np.allclose(ref_cpu, out_full, atol=2e-3)
    assert np.allclose(out_full, out_chunked, atol=1e-6)