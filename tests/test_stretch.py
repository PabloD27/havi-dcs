import numpy as np
import pytest

from havi_dcs.core.stretch import apply_stretch, decorrelation_stretch, fit_stretch
from havi_dcs.core.types import StretchConfig


def _make_rock_art_synthetic(h: int = 128, w: int = 128, seed: int = 42) -> np.ndarray:
    """Genera una imagen RGB float32 muy correlacionada (como roca natural)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0.5, 0.06, size=(h, w, 1))
    noise = rng.normal(0.0, 0.008, size=(h, w, 3))
    img = base * np.array([[[1.0, 0.96, 0.92]]]) + noise
    return np.clip(img, 0.0, 1.0).astype(np.float32)


@pytest.mark.parametrize("stats_mode", ["covariance", "correlation"])
@pytest.mark.parametrize("solver", ["svd", "qr_svd"])
def test_rgb_decorrelation_reduces_channel_correlation(stats_mode, solver):
    img = _make_rock_art_synthetic()
    cfg = StretchConfig(
        colorspace="rgb",
        stats_mode=stats_mode,
        solver=solver,
        target_std=0.10,  # Moderado para evitar clipping masivo en [0, 1]
    )
    out, tf = decorrelation_stretch(img, cfg)

    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert tf.effective_rank == 3
    assert tf.fit_time_ms >= 0.0

    # La matriz de correlación entre canales de salida debe acercarse a la identidad
    corr_out = np.corrcoef(out.reshape(-1, 3), rowvar=False)
    assert np.allclose(corr_out, np.eye(3), atol=0.05)


@pytest.mark.parametrize("space,target_std", [("lab", 15.0), ("ycbcr", 0.15)])
def test_non_rgb_colorspaces_pipeline(space, target_std):
    img = _make_rock_art_synthetic()
    cfg = StretchConfig(colorspace=space, target_std=target_std)
    out, tf = decorrelation_stretch(img, cfg)

    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert tf.effective_rank == 3


def test_fit_on_roi_and_apply_to_full_image():
    img = _make_rock_art_synthetic(100, 100)
    cfg = StretchConfig(roi=(20, 60, 20, 60), sample_fraction=0.5, seed=99)

    tf = fit_stretch(img, cfg)
    out = apply_stretch(img, tf)

    assert tf.n_samples == 1000  # min(1600, max(800, 1000))
    assert out.shape == img.shape
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("space,target_std", [("rgb", 0.2), ("ycbcr", 0.18), ("lab", 18.0)])
def test_fit_stretch_preserves_scaling_for_uint8_uint16_and_roi(space, target_std):
    img_f32 = _make_rock_art_synthetic(96, 96, seed=11)
    img_u16 = np.round(img_f32 * 65535.0).astype(np.uint16)
    img_u8 = np.round(img_f32 * 255.0).astype(np.uint8)
    roi = (16, 80, 12, 84)

    cfg_roi = StretchConfig(
        colorspace=space,
        target_std=target_std,
        roi=roi,
        sample_fraction=0.5,
        seed=7,
    )
    cfg_crop = StretchConfig(
        colorspace=space,
        target_std=target_std,
        roi=None,
        sample_fraction=0.5,
        seed=7,
    )

    tf_f32 = fit_stretch(img_f32, cfg_roi)
    tf_crop = fit_stretch(img_f32[roi[0] : roi[1], roi[2] : roi[3]], cfg_crop)
    tf_u16 = fit_stretch(img_u16, cfg_roi)
    tf_u8 = fit_stretch(img_u8, cfg_roi)

    assert np.allclose(tf_f32.matrix, tf_crop.matrix, atol=1e-6)
    assert np.allclose(tf_f32.mean_in, tf_crop.mean_in, atol=1e-6)
    assert np.allclose(tf_f32.matrix, tf_u16.matrix, rtol=1e-3, atol=1e-3)
    assert np.allclose(tf_f32.mean_in, tf_u8.mean_in, atol=0.5 if space == "lab" else 0.01)