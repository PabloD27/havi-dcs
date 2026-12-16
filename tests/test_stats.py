import numpy as np
import pytest

from havi_dcs.core.stats import extract_pixel_samples, prepare_centered_matrix


def test_extract_roi_and_determinism():
    rng = np.random.default_rng(0)
    img = rng.random((100, 80, 3), dtype=np.float32)

    # ROI de 20x30 = 600 píxeles
    samples_roi = extract_pixel_samples(img, roi=(10, 30, 20, 50), sample_fraction=1.0)
    assert samples_roi.shape == (600, 3)
    assert samples_roi.dtype == np.float32

    # Submuestreo reproducible con la misma seed
    s1 = extract_pixel_samples(img, sample_fraction=0.5, max_samples=500, seed=123)
    s2 = extract_pixel_samples(img, sample_fraction=0.5, max_samples=500, seed=123)
    assert s1.shape == (500, 3)
    assert np.array_equal(s1, s2)


def test_prepare_centered_covariance_and_correlation():
    rng = np.random.default_rng(7)
    samples = rng.normal(loc=[10.0, 50.0, 100.0], scale=[2.0, 5.0, 20.0], size=(2000, 3)).astype(np.float32)

    A_cov, _mean_in, std_in = prepare_centered_matrix(samples, stats_mode="covariance")
    assert np.allclose(A_cov.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(A_cov.std(axis=0, ddof=1), std_in, atol=1e-4)

    A_cor, _, _ = prepare_centered_matrix(samples, stats_mode="correlation")
    assert np.allclose(A_cor.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(A_cor.std(axis=0, ddof=1), 1.0, atol=1e-4)


def test_prepare_centered_constant_channel_no_nan():
    samples = np.array([[1.0, 5.0, 2.0], [2.0, 5.0, 4.0], [3.0, 5.0, 6.0]], dtype=np.float32)
    A_cor, _, std_in = prepare_centered_matrix(samples, stats_mode="correlation")
    assert std_in[1] == 0.0
    assert np.all(np.isfinite(A_cor))
    assert np.allclose(A_cor[:, 1], 0.0)


def test_invalid_inputs_raise_value_error():
    img = np.zeros((10, 10, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        extract_pixel_samples(img, roi=(5, 5, 0, 5))
    with pytest.raises(ValueError):
        extract_pixel_samples(img, max_samples=1)
    with pytest.raises(ValueError):
        prepare_centered_matrix(np.zeros((10, 3), dtype=np.float32), stats_mode="invalid")