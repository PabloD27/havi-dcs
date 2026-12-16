from __future__ import annotations

import numpy as np


def _validate_solver_inputs(A_tilde: np.ndarray, target_std: float, rank_tol: float) -> None:
    """Valida las entradas comunes de los solvers."""
    if A_tilde.ndim != 2 or A_tilde.shape[1] != 3 or A_tilde.shape[0] < 2:
        raise ValueError(
            f"Se esperaba A_tilde de forma (P, 3) con P >= 2, se recibió {A_tilde.shape}."
        )
    if target_std <= 0.0:
        raise ValueError(f"target_std debe ser > 0, se recibió {target_std}.")
    if rank_tol < 0.0:
        raise ValueError(f"rank_tol debe ser >= 0, se recibió {rank_tol}.")


def _build_stretch_matrix(
    V: np.ndarray,
    singular_values: np.ndarray,
    n_samples: int,
    target_std: float,
    rank_tol: float,
) -> tuple[np.ndarray, int]:
    """
    Construye M = sqrt(P - 1) * target_std * V * diag(inv_s) * V^T
    descartando valores singulares menores o iguales a rank_tol.
    """
    V64 = V.astype(np.float64)
    s = singular_values.astype(np.float64)

    mask = s > rank_tol
    effective_rank = int(np.sum(mask))

    inv_s = np.zeros_like(s, dtype=np.float64)
    inv_s[mask] = 1.0 / s[mask]

    scale = np.sqrt(n_samples - 1) * target_std * inv_s
    M = (V64 * scale) @ V64.T

    return M.astype(np.float32), effective_rank


def solve_svd(
    A_tilde: np.ndarray,
    target_std: float,
    rank_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Estima la matriz 3x3 mediante SVD compacta directa sobre A_tilde."""
    _validate_solver_inputs(A_tilde, target_std, rank_tol)

    _, s, Vt = np.linalg.svd(A_tilde, full_matrices=False)
    M, effective_rank = _build_stretch_matrix(Vt.T, s, A_tilde.shape[0], target_std, rank_tol)

    return M, s.astype(np.float32), effective_rank


def solve_qr_svd(
    A_tilde: np.ndarray,
    target_std: float,
    rank_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Estima la matriz 3x3 mediante Q-less QR seguido de SVD sobre R (3x3)."""
    _validate_solver_inputs(A_tilde, target_std, rank_tol)

    R = np.linalg.qr(A_tilde, mode="r")
    _, s, Vt = np.linalg.svd(R.astype(np.float64), full_matrices=False)
    M, effective_rank = _build_stretch_matrix(Vt.T, s, A_tilde.shape[0], target_std, rank_tol)

    return M, s.astype(np.float32), effective_rank