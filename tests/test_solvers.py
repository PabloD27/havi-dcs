import numpy as np
import pytest

from havi_dcs.core.solvers import solve_qr_svd, solve_svd


def _make_correlated_data(n: int = 5000, seed: int = 42) -> np.ndarray:
    """Genera datos (N, 3) centrados con alta correlación entre canales."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 1.0, size=(n, 1))
    noise = rng.normal(0.0, 0.08, size=(n, 3))
    X = base * np.array([[1.0, 0.95, 0.90]]) + noise
    X -= X.mean(axis=0, keepdims=True)
    return X.astype(np.float32)


def test_svd_and_qr_svd_equivalence_and_decorrelation():
    A = _make_correlated_data()
    target_std = 0.25

    M_svd, s_svd, rank_svd = solve_svd(A, target_std=target_std)
    M_qr, s_qr, rank_qr = solve_qr_svd(A, target_std=target_std)

    assert rank_svd == 3 and rank_qr == 3
    assert M_svd.dtype == np.float32 and M_qr.dtype == np.float32
    assert np.allclose(s_svd, s_qr, rtol=1e-4, atol=1e-4)
    assert np.allclose(M_svd, M_qr, rtol=1e-4, atol=1e-4)

    # Verificar que A @ M.T queda decorrelacionado con varianza = target_std^2
    Y = A @ M_qr.T
    cov_out = np.cov(Y, rowvar=False)
    expected_cov = (target_std ** 2) * np.eye(3)
    assert np.allclose(cov_out, expected_cov, atol=1e-3)


@pytest.mark.parametrize("solver", [solve_svd, solve_qr_svd])
def test_degenerate_rank_deficient_channels(solver):
    rng = np.random.default_rng(7)
    c0 = rng.normal(0.0, 1.0, size=(1000, 1))
    c1 = rng.normal(0.0, 0.5, size=(1000, 1))

    # Caso 1: tercer canal idéntico al primero (rango 2)
    A_dup = np.hstack([c0, c1, c0]).astype(np.float32)
    A_dup -= A_dup.mean(axis=0, keepdims=True)
    M_dup, _, rank_dup = solver(A_dup, target_std=0.2, rank_tol=1e-4)
    assert rank_dup == 2
    assert np.all(np.isfinite(M_dup))

    # Caso 2: tercer canal constante en cero (rango 2)
    A_zero = np.hstack([c0, c1, np.zeros_like(c0)]).astype(np.float32)
    A_zero -= A_zero.mean(axis=0, keepdims=True)
    M_zero, _, rank_zero = solver(A_zero, target_std=0.2, rank_tol=1e-4)
    assert rank_zero == 2
    assert np.all(np.isfinite(M_zero))


@pytest.mark.parametrize("solver", [solve_svd, solve_qr_svd])
def test_invalid_solver_inputs(solver):
    valid = _make_correlated_data(100)
    with pytest.raises(ValueError):
        solver(np.zeros((10,), dtype=np.float32), target_std=0.2)
    with pytest.raises(ValueError):
        solver(np.zeros((10, 4), dtype=np.float32), target_std=0.2)
    with pytest.raises(ValueError):
        solver(valid, target_std=0.0)
    with pytest.raises(ValueError):
        solver(valid, target_std=0.2, rank_tol=-1e-6)