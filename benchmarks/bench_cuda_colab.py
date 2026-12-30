from __future__ import annotations

import csv
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch

ColorSpace = Literal["rgb", "ycbcr", "lab"]
StatsMode = Literal["covariance", "correlation"]

TARGET_STD_BY_SPACE: dict[ColorSpace, float] = {
    "rgb": 0.20,
    "ycbcr": 0.18,
    "lab": 18.0,
}

# Curva break-even: desde vistas medianas hasta camaras full-frame de 45 MP
RESOLUTIONS: list[tuple[str, int, int]] = [
    ("4 MP", 2000, 2000),
    ("12 MP", 3000, 4000),
    ("24 MP", 4000, 6000),
    ("45 MP", 5472, 8208),
]

BUILTIN_6_PRESETS: list[tuple[str, ColorSpace, StatsMode]] = [
    ("rgb_cov", "rgb", "covariance"),
    ("rgb_corr", "rgb", "correlation"),
    ("ycbcr_cov", "ycbcr", "covariance"),
    ("ycbcr_corr", "ycbcr", "correlation"),
    ("lab_cov", "lab", "covariance"),
    ("lab_corr", "lab", "correlation"),
]


@dataclass
class BenchRow:
    resolution: str
    megapixels: float
    colorspace: ColorSpace
    cpu_fit_ms: float
    cpu_apply_ms: float
    cpu_e2e_ms: float
    gpu_h2d_ms: float
    gpu_fit_ms: float
    gpu_apply_ms: float
    gpu_d2h_ms: float
    hybrid_e2e_ms: float
    gpu_e2e_ms: float
    speedup_compute: float
    speedup_hybrid: float
    speedup_gpu_e2e: float
    peak_vram_mb: float
    matrix_max_err: float
    output_max_u8_diff: int


def make_synthetic_rock_u8(h: int, w: int, seed: int = 42) -> np.ndarray:
    """Genera una imagen RGB uint8 sintetica con canales fuertemente correlacionados."""
    rng = np.random.default_rng(seed)
    sh, sw = max(64, h // 8), max(64, w // 8)
    base_small = rng.normal(0.52, 0.08, size=(sh, sw, 1)).astype(np.float32)
    tint_small = rng.normal(0.0, 0.015, size=(sh, sw, 3)).astype(np.float32)
    small = np.clip(
        base_small * np.array([[[1.0, 0.92, 0.84]]], dtype=np.float32) + tint_small,
        0.0,
        1.0,
    )
    full = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(full * 255.0, 0.0, 255.0).round().astype(np.uint8)


# =============================================================================
# 1. CONVERSIONES DE COLOR: CPU (OpenCV) y GPU (PyTorch)
# =============================================================================


def rgb_to_cs_cpu(rgb_f32: np.ndarray, space: ColorSpace) -> np.ndarray:
    if space == "rgb":
        return rgb_f32
    if space == "ycbcr":
        ycrcb = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2YCrCb)
        return ycrcb[..., [0, 2, 1]]  # (Y, Cb, Cr)
    if space == "lab":
        return cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2Lab)
    raise ValueError(f"Espacio no soportado: {space}")


def cs_to_rgb_cpu(cs_f32: np.ndarray, space: ColorSpace) -> np.ndarray:
    if space == "rgb":
        return np.clip(cs_f32, 0.0, 1.0)
    if space == "ycbcr":
        ycrcb = cs_f32[..., [0, 2, 1]].astype(np.float32, copy=False)
        rgb = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        return np.clip(rgb, 0.0, 1.0)
    if space == "lab":
        lab = cs_f32.astype(np.float32, copy=True)
        lab[..., 0] = np.clip(lab[..., 0], 0.0, 100.0)
        lab[..., 1] = np.clip(lab[..., 1], -127.0, 127.0)
        lab[..., 2] = np.clip(lab[..., 2], -127.0, 127.0)
        rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        return np.clip(rgb, 0.0, 1.0)
    raise ValueError(f"Espacio no soportado: {space}")


def _build_color_matrices(device: torch.device) -> dict[str, torch.Tensor]:
    # BT.601 full-range igual a OpenCV float32 (COLOR_RGB2YCrCb reordenado a Y, Cb, Cr)
    rgb2ycbcr = torch.tensor(
        [
            [0.299, 0.587, 0.114],
            [-0.299 * 0.564, -0.587 * 0.564, (1.0 - 0.114) * 0.564],
            [(1.0 - 0.299) * 0.713, -0.587 * 0.713, -0.114 * 0.713],
        ],
        dtype=torch.float32,
        device=device,
    )
    ycbcr_bias = torch.tensor([0.0, 0.5, 0.5], dtype=torch.float32, device=device)
    ycbcr2rgb = torch.tensor(
        [
            [1.0, 0.0, 1.403],
            [1.0, -0.344, -0.714],
            [1.0, 1.773, 0.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    # sRGB <-> XYZ (D65 normalizado por punto blanco usado por OpenCV)
    rgb2xyz_norm = torch.tensor(
        [
            [0.412453 / 0.950456, 0.357580 / 0.950456, 0.180423 / 0.950456],
            [0.212671, 0.715160, 0.072169],
            [0.019334 / 1.088754, 0.119193 / 1.088754, 0.950227 / 1.088754],
        ],
        dtype=torch.float32,
        device=device,
    )
    xyz_norm2rgb = torch.linalg.inv(rgb2xyz_norm)
    return {
        "rgb2ycbcr": rgb2ycbcr,
        "ycbcr_bias": ycbcr_bias,
        "ycbcr2rgb": ycbcr2rgb,
        "rgb2xyz_norm": rgb2xyz_norm,
        "xyz_norm2rgb": xyz_norm2rgb,
    }


def rgb_to_cs_gpu(
    rgb: torch.Tensor,
    space: ColorSpace,
    mats: dict[str, torch.Tensor],
) -> torch.Tensor:
    if space == "rgb":
        return rgb
    if space == "ycbcr":
        return rgb @ mats["rgb2ycbcr"].T + mats["ycbcr_bias"]
    if space == "lab":
        lin = torch.where(
            rgb > 0.04045,
            ((rgb + 0.055) / 1.055).clamp_min(0.0).pow(2.4),
            rgb / 12.92,
        )
        xyz = lin @ mats["rgb2xyz_norm"].T
        f = torch.where(
            xyz > 0.008856,
            xyz.clamp_min(1e-12).pow(1.0 / 3.0),
            7.787 * xyz + (16.0 / 116.0),
        )
        l_ch = 116.0 * f[..., 1] - 16.0
        a_ch = 500.0 * (f[..., 0] - f[..., 1])
        b_ch = 200.0 * (f[..., 1] - f[..., 2])
        return torch.stack((l_ch, a_ch, b_ch), dim=-1)
    raise ValueError(f"Espacio no soportado: {space}")


def cs_to_rgb_gpu(
    cs: torch.Tensor,
    space: ColorSpace,
    mats: dict[str, torch.Tensor],
) -> torch.Tensor:
    if space == "rgb":
        return cs.clamp(0.0, 1.0)
    if space == "ycbcr":
        rgb = (cs - mats["ycbcr_bias"]) @ mats["ycbcr2rgb"].T
        return rgb.clamp(0.0, 1.0)
    if space == "lab":
        l_ch = cs[..., 0].clamp(0.0, 100.0)
        a_ch = cs[..., 1].clamp(-127.0, 127.0)
        b_ch = cs[..., 2].clamp(-127.0, 127.0)
        fy = (l_ch + 16.0) / 116.0
        fx = fy + a_ch / 500.0
        fz = fy - b_ch / 200.0
        f = torch.stack((fx, fy, fz), dim=-1)
        xyz_norm = torch.where(
            f > (6.0 / 29.0),
            f.pow(3.0),
            (f - (16.0 / 116.0)) / 7.787,
        )
        lin = (xyz_norm @ mats["xyz_norm2rgb"].T).clamp(0.0, 1.0)
        rgb = torch.where(
            lin > 0.0031308,
            1.055 * lin.clamp_min(1e-12).pow(1.0 / 2.4) - 0.055,
            12.92 * lin,
        )
        return rgb.clamp(0.0, 1.0)
    raise ValueError(f"Espacio no soportado: {space}")


# =============================================================================
# 2. DCS GLOBAL: FIT (CPU y GPU) + APPLY (CPU y GPU)
# =============================================================================


def fit_cpu(
    img_u8: np.ndarray,
    space: ColorSpace,
    target_std: float,
    sample_idx: np.ndarray,
    stats_mode: StatsMode = "covariance",
    rank_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Linea base justa en CPU: submuestrea antes de cvtColor y resuelve Q-less QR-SVD."""
    flat_u8 = img_u8.reshape(-1, 3)
    samples_rgb = flat_u8[sample_idx].astype(np.float32) * (1.0 / 255.0)
    samples_cs = rgb_to_cs_cpu(samples_rgb[None, :, :], space)[0]

    mean_in = samples_cs.mean(axis=0, dtype=np.float64).astype(np.float32)
    xc = samples_cs - mean_in

    if stats_mode == "correlation":
        std_in = xc.std(axis=0, ddof=1, dtype=np.float64).astype(np.float32)
        inv_std = np.where(std_in > 1e-12, 1.0 / np.maximum(std_in, 1e-12), 0.0).astype(np.float32)
        x_work = xc * inv_std[None, :]
    else:
        inv_std = np.ones(3, dtype=np.float32)
        x_work = xc

    r_mat = np.linalg.qr(x_work, mode="r")
    _, s_vals, vt = np.linalg.svd(r_mat, full_matrices=False)

    n = x_work.shape[0]
    sigma = s_vals / np.sqrt(max(n - 1, 1))
    s_max = float(s_vals[0]) if s_vals.size else 0.0
    scales = np.where(
        s_vals > rank_tol * s_max,
        target_std / np.maximum(sigma, 1e-12),
        0.0,
    ).astype(np.float32)
    matrix = ((vt.T * scales[None, :]) @ vt) * inv_std[None, :]
    return matrix.astype(np.float32), mean_in


def apply_cpu(
    img_u8: np.ndarray,
    space: ColorSpace,
    matrix: np.ndarray,
    mean_in: np.ndarray,
) -> np.ndarray:
    rgb_f32 = img_u8.astype(np.float32) * (1.0 / 255.0)
    cs = rgb_to_cs_cpu(rgb_f32, space)
    h, w, _ = cs.shape
    flat = cs.reshape(-1, 3)
    stretched = (flat - mean_in) @ matrix.T + mean_in
    out_rgb = cs_to_rgb_cpu(stretched.reshape(h, w, 3), space)
    return np.clip(out_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)


@torch.inference_mode()
def fit_gpu(
    rgb_gpu: torch.Tensor,
    space: ColorSpace,
    target_std: float,
    sample_idx_gpu: torch.Tensor,
    mats: dict[str, torch.Tensor],
    stats_mode: StatsMode = "covariance",
    rank_tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    samples_rgb = rgb_gpu.reshape(-1, 3).index_select(0, sample_idx_gpu)
    samples_cs = rgb_to_cs_gpu(samples_rgb, space, mats)

    mean_in = samples_cs.mean(dim=0)
    xc = samples_cs - mean_in

    if stats_mode == "correlation":
        std_in = xc.std(dim=0, unbiased=True)
        inv_std = torch.where(
            std_in > 1e-12,
            1.0 / std_in.clamp_min(1e-12),
            torch.zeros_like(std_in),
        )
        x_work = xc * inv_std.unsqueeze(0)
    else:
        inv_std = torch.ones(3, dtype=torch.float32, device=rgb_gpu.device)
        x_work = xc

    r_mat = torch.linalg.qr(x_work, mode="r").R
    _, s_vals, vh = torch.linalg.svd(r_mat, full_matrices=False)

    n = x_work.shape[0]
    sigma = s_vals / (max(n - 1, 1) ** 0.5)
    s_max = s_vals[0]
    scales = torch.where(
        s_vals > rank_tol * s_max,
        target_std / sigma.clamp_min(1e-12),
        torch.zeros_like(s_vals),
    )
    matrix = ((vh.T * scales.unsqueeze(0)) @ vh) * inv_std.unsqueeze(0)
    return matrix, mean_in


@torch.inference_mode()
def apply_gpu(
    rgb_gpu: torch.Tensor,
    space: ColorSpace,
    matrix: torch.Tensor,
    mean_in: torch.Tensor,
    mats: dict[str, torch.Tensor],
    chunk_rows: int | None = None,
) -> torch.Tensor:
    """Aplica la transformacion en GPU; usa chunks por filas si la imagen es muy grande."""
    h, w, _ = rgb_gpu.shape
    if chunk_rows is None or chunk_rows >= h:
        cs = rgb_to_cs_gpu(rgb_gpu, space, mats)
        stretched = (cs - mean_in) @ matrix.T + mean_in
        out_rgb = cs_to_rgb_gpu(stretched, space, mats)
        return out_rgb.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8)

    out_u8 = torch.empty((h, w, 3), dtype=torch.uint8, device=rgb_gpu.device)
    for y0 in range(0, h, chunk_rows):
        y1 = min(h, y0 + chunk_rows)
        cs = rgb_to_cs_gpu(rgb_gpu[y0:y1], space, mats)
        stretched = (cs - mean_in) @ matrix.T + mean_in
        out_rgb = cs_to_rgb_gpu(stretched, space, mats)
        out_u8[y0:y1] = out_rgb.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8)
    return out_u8


# =============================================================================
# 3. MICRO-BENCHMARK L-DCS (REALCE LOCAL POR TILES EN 24 MP)
# =============================================================================


def ldcs_tiled_cpu(
    img_u8: np.ndarray,
    grid_h: int,
    grid_w: int,
    target_std: float = 0.18,
    rank_tol: float = 1e-6,
) -> np.ndarray:
    """Nucleo base de L-DCS en CPU (YCbCr): ajusta y aplica una matriz 3x3 por bloque."""
    rgb_f32 = img_u8.astype(np.float32) * (1.0 / 255.0)
    ycbcr = rgb_to_cs_cpu(rgb_f32, "ycbcr")
    h, w, _ = ycbcr.shape
    th, tw = h // grid_h, w // grid_w
    out_cs = np.empty_like(ycbcr)

    for gy in range(grid_h):
        y0, y1 = gy * th, (gy + 1) * th
        for gx in range(grid_w):
            x0, x1 = gx * tw, (gx + 1) * tw
            tile = ycbcr[y0:y1, x0:x1].reshape(-1, 3)
            mean = tile.mean(axis=0, dtype=np.float64).astype(np.float32)
            xc = tile - mean
            cov = (xc.T @ xc) / max(tile.shape[0] - 1, 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            eigvals = np.maximum(eigvals, 0.0)
            sigma = np.sqrt(eigvals)
            max_ev = float(eigvals[-1]) if eigvals.size else 0.0
            scales = np.where(
                eigvals > (rank_tol**2) * max_ev,
                target_std / np.maximum(sigma, 1e-12),
                0.0,
            ).astype(np.float32)
            mat = (eigvecs * scales[None, :]) @ eigvecs.T
            out_cs[y0:y1, x0:x1] = (xc @ mat.T + mean).reshape(th, tw, 3)

    out_rgb = cs_to_rgb_cpu(out_cs, "ycbcr")
    return np.clip(out_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)


@torch.inference_mode()
def ldcs_tiled_gpu(
    rgb_gpu: torch.Tensor,
    grid_h: int,
    grid_w: int,
    mats: dict[str, torch.Tensor],
    target_std: float = 0.18,
    rank_tol: float = 1e-6,
) -> torch.Tensor:
    """Nucleo base de L-DCS en GPU (YCbCr): covarianzas y eigh en lote sobre todos los tiles."""
    ycbcr = rgb_to_cs_gpu(rgb_gpu, "ycbcr", mats)
    h, w, _ = ycbcr.shape
    th, tw = h // grid_h, w // grid_w
    n_tiles = grid_h * grid_w
    n_px = th * tw

    # (grid_h, th, grid_w, tw, 3) -> (n_tiles, n_px, 3)
    tiles = (
        ycbcr.view(grid_h, th, grid_w, tw, 3)
        .permute(0, 2, 1, 3, 4)
        .reshape(n_tiles, n_px, 3)
    )
    means = tiles.mean(dim=1, keepdim=True)
    xc = tiles - means
    cov = torch.bmm(xc.transpose(1, 2), xc) / max(n_px - 1, 1)

    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvals = eigvals.clamp_min(0.0)
    sigma = eigvals.sqrt()
    max_ev = eigvals[:, -1:].clamp_min(1e-24)
    scales = torch.where(
        eigvals > (rank_tol**2) * max_ev,
        target_std / sigma.clamp_min(1e-12),
        torch.zeros_like(eigvals),
    )
    mat_batch = torch.bmm(eigvecs * scales.unsqueeze(1), eigvecs.transpose(1, 2))
    stretched = torch.bmm(xc, mat_batch.transpose(1, 2)) + means

    out_cs = (
        stretched.view(grid_h, grid_w, th, tw, 3)
        .permute(0, 2, 1, 3, 4)
        .reshape(h, w, 3)
    )
    out_rgb = cs_to_rgb_gpu(out_cs, "ycbcr", mats)
    return out_rgb.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8)


# =============================================================================
# 4. EJECUCION DE LOS 4 ESCENARIOS
# =============================================================================


def run_benchmark(
    *,
    spaces: tuple[ColorSpace, ...] = ("rgb", "ycbcr", "lab"),
    max_samples: int = 100_000,
    n_warmup: int = 2,
    n_repeats: int = 3,
    csv_path: Path = Path("bench_cuda_results.csv"),
) -> list[BenchRow]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No se detecto GPU CUDA. En Google Colab ve a: "
            "Entorno de ejecucion -> Cambiar tipo de entorno -> T4 GPU."
        )

    device = torch.device("cuda")
    mats = _build_color_matrices(device)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    print("=== Entorno de Benchmark (havi-dcs) ===")
    print(f"Python: {platform.python_version()} | NumPy: {np.__version__} | OpenCV: {cv2.__version__}")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | Mediana de {n_repeats} corridas\n")

    rows: list[BenchRow] = []

    print("=== ESCENARIOS 1 y 2: Hibrido (CPU fit + GPU apply) vs CPU vs GPU | Curva Break-Even ===")
    for res_label, h, w in RESOLUTIONS:
        mp = (h * w) / 1_000_000.0
        img_u8 = make_synthetic_rock_u8(h, w, seed=42)

        rng = np.random.default_rng(123)
        n_pixels = h * w
        sample_idx_np = rng.integers(0, n_pixels, size=min(n_pixels, max_samples), dtype=np.int64)
        sample_idx_gpu = torch.from_numpy(sample_idx_np).to(device)
        chunk_rows = 1024 if n_pixels >= 40_000_000 else None

        for space in spaces:
            target_std = TARGET_STD_BY_SPACE[space]

            # Warm-up CPU
            mat_cpu, mean_cpu = fit_cpu(img_u8, space, target_std, sample_idx_np)
            out_cpu = apply_cpu(img_u8, space, mat_cpu, mean_cpu)

            cpu_fit_t: list[float] = []
            cpu_apply_t: list[float] = []
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                mat_cpu, mean_cpu = fit_cpu(img_u8, space, target_std, sample_idx_np)
                t1 = time.perf_counter()
                out_cpu = apply_cpu(img_u8, space, mat_cpu, mean_cpu)
                t2 = time.perf_counter()
                cpu_fit_t.append((t1 - t0) * 1000.0)
                cpu_apply_t.append((t2 - t1) * 1000.0)

            # Warm-up GPU
            for _ in range(n_warmup):
                t_f32 = torch.from_numpy(img_u8).to(device).to(torch.float32).mul_(1.0 / 255.0)
                m_g, mu_g = fit_gpu(t_f32, space, target_std, sample_idx_gpu, mats)
                o_g = apply_gpu(t_f32, space, m_g, mu_g, mats, chunk_rows=chunk_rows)
                _ = o_g.cpu().numpy()
                del t_f32, o_g
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            h2d_t: list[float] = []
            gpu_fit_t: list[float] = []
            gpu_apply_t: list[float] = []
            d2h_t: list[float] = []
            mat_gpu_cpu = np.zeros((3, 3), dtype=np.float32)
            out_gpu_np = np.zeros_like(out_cpu)

            for _ in range(n_repeats):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                t_u8 = torch.from_numpy(img_u8).to(device)
                t_f32 = t_u8.to(torch.float32).mul_(1.0 / 255.0)
                del t_u8
                torch.cuda.synchronize()
                t1 = time.perf_counter()

                m_g, mu_g = fit_gpu(t_f32, space, target_std, sample_idx_gpu, mats)
                torch.cuda.synchronize()
                t2 = time.perf_counter()

                o_g = apply_gpu(t_f32, space, m_g, mu_g, mats, chunk_rows=chunk_rows)
                torch.cuda.synchronize()
                t3 = time.perf_counter()

                out_gpu_np = o_g.cpu().numpy()
                torch.cuda.synchronize()
                t4 = time.perf_counter()

                mat_gpu_cpu = m_g.cpu().numpy()
                h2d_t.append((t1 - t0) * 1000.0)
                gpu_fit_t.append((t2 - t1) * 1000.0)
                gpu_apply_t.append((t3 - t2) * 1000.0)
                d2h_t.append((t4 - t3) * 1000.0)
                del t_f32, o_g

            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

            cpu_fit_med = float(np.median(cpu_fit_t))
            cpu_apply_med = float(np.median(cpu_apply_t))
            cpu_e2e_med = cpu_fit_med + cpu_apply_med

            h2d_med = float(np.median(h2d_t))
            gpu_fit_med = float(np.median(gpu_fit_t))
            gpu_apply_med = float(np.median(gpu_apply_t))
            d2h_med = float(np.median(d2h_t))

            # Hibrido: fit determinista en CPU + H2D + apply en GPU + D2H
            hybrid_e2e_med = cpu_fit_med + h2d_med + gpu_apply_med + d2h_med
            gpu_e2e_med = h2d_med + gpu_fit_med + gpu_apply_med + d2h_med
            gpu_comp_med = gpu_fit_med + gpu_apply_med

            mat_err = float(np.max(np.abs(mat_cpu - mat_gpu_cpu)))
            out_diff = int(np.max(np.abs(out_cpu.astype(np.int16) - out_gpu_np.astype(np.int16))))

            rows.append(
                BenchRow(
                    resolution=res_label,
                    megapixels=round(mp, 2),
                    colorspace=space,
                    cpu_fit_ms=round(cpu_fit_med, 2),
                    cpu_apply_ms=round(cpu_apply_med, 2),
                    cpu_e2e_ms=round(cpu_e2e_med, 2),
                    gpu_h2d_ms=round(h2d_med, 2),
                    gpu_fit_ms=round(gpu_fit_med, 2),
                    gpu_apply_ms=round(gpu_apply_med, 2),
                    gpu_d2h_ms=round(d2h_med, 2),
                    hybrid_e2e_ms=round(hybrid_e2e_med, 2),
                    gpu_e2e_ms=round(gpu_e2e_med, 2),
                    speedup_compute=round(cpu_e2e_med / max(gpu_comp_med, 1e-6), 2),
                    speedup_hybrid=round(cpu_e2e_med / max(hybrid_e2e_med, 1e-6), 2),
                    speedup_gpu_e2e=round(cpu_e2e_med / max(gpu_e2e_med, 1e-6), 2),
                    peak_vram_mb=round(peak_vram_mb, 1),
                    matrix_max_err=mat_err,
                    output_max_u8_diff=out_diff,
                )
            )

        del img_u8, sample_idx_gpu
        torch.cuda.empty_cache()

    header = (
        "| Res | Espacio | CPU fit | CPU apply | CPU E2E | H2D | GPU fit | GPU apply | D2H | "
        "Hibrido E2E | GPU E2E | Spd Comp | Spd Hibrido | Spd GPU E2E | VRAM MB | Err Mat | Diff u8 |"
    )
    print(header)
    print("|" + "---|" * 17)
    for r in rows:
        print(
            f"| {r.resolution} | {r.colorspace} | {r.cpu_fit_ms:.1f} | {r.cpu_apply_ms:.1f} | "
            f"{r.cpu_e2e_ms:.1f} | {r.gpu_h2d_ms:.1f} | {r.gpu_fit_ms:.1f} | {r.gpu_apply_ms:.1f} | "
            f"{r.gpu_d2h_ms:.1f} | {r.hybrid_e2e_ms:.1f} | {r.gpu_e2e_ms:.1f} | "
            f"**{r.speedup_compute:.1f}x** | **{r.speedup_hybrid:.2f}x** | "
            f"**{r.speedup_gpu_e2e:.2f}x** | {r.peak_vram_mb:.0f} | "
            f"{r.matrix_max_err:.1e} | {r.output_max_u8_diff} |"
        )

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(BenchRow.__dataclass_fields__.keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(r.__dict__)
    print(f"\nCSV guardado en: {csv_path.resolve()}\n")

    # =========================================================================
    # ESCENARIO 3: 6 PRESETS REALES EN 24 MP CON 1 SOLA COPIA H2D
    # =========================================================================
    print("=== ESCENARIO 3: Transferencia Amortizada (6 presets reales en 24 MP, 1 H2D) ===")
    img_24 = make_synthetic_rock_u8(4000, 6000, seed=7)
    rng = np.random.default_rng(7)
    idx_np = rng.integers(0, 4000 * 6000, size=max_samples, dtype=np.int64)
    idx_gpu = torch.from_numpy(idx_np).to(device)

    t0 = time.perf_counter()
    for _, sp, mode in BUILTIN_6_PRESETS:
        m_c, mu_c = fit_cpu(img_24, sp, TARGET_STD_BY_SPACE[sp], idx_np, stats_mode=mode)
        _ = apply_cpu(img_24, sp, m_c, mu_c)
    cpu_6_ms = (time.perf_counter() - t0) * 1000.0

    # Hibrido amortizado: 1 H2D + 6 fits en CPU + 6 applies en GPU + 6 D2H
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    t_f32 = torch.from_numpy(img_24).to(device).to(torch.float32).mul_(1.0 / 255.0)
    hyb_outs = []
    for _, sp, mode in BUILTIN_6_PRESETS:
        m_c, mu_c = fit_cpu(img_24, sp, TARGET_STD_BY_SPACE[sp], idx_np, stats_mode=mode)
        m_g = torch.from_numpy(m_c).to(device)
        mu_g = torch.from_numpy(mu_c).to(device)
        o_g = apply_gpu(t_f32, sp, m_g, mu_g, mats)
        hyb_outs.append(o_g.cpu().numpy())
    torch.cuda.synchronize()
    hyb_6_ms = (time.perf_counter() - t0) * 1000.0
    del t_f32, hyb_outs

    # Todo GPU amortizado: 1 H2D + 6 fits en GPU + 6 applies en GPU + 6 D2H
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    t_f32 = torch.from_numpy(img_24).to(device).to(torch.float32).mul_(1.0 / 255.0)
    gpu_outs = []
    for _, sp, mode in BUILTIN_6_PRESETS:
        m_g, mu_g = fit_gpu(t_f32, sp, TARGET_STD_BY_SPACE[sp], idx_gpu, mats, stats_mode=mode)
        o_g = apply_gpu(t_f32, sp, m_g, mu_g, mats)
        gpu_outs.append(o_g.cpu().numpy())
    torch.cuda.synchronize()
    gpu_6_ms = (time.perf_counter() - t0) * 1000.0
    del t_f32, gpu_outs
    torch.cuda.empty_cache()

    print(
        f"| Modo (6 presets 24 MP) | Tiempo total | Speedup vs CPU |\n"
        f"|---|---|---|\n"
        f"| CPU (NumPy + OpenCV) | {cpu_6_ms:.1f} ms | 1.00x |\n"
        f"| Hibrido (1 H2D + 6 CPU fit + 6 GPU apply + 6 D2H) | {hyb_6_ms:.1f} ms | "
        f"**{cpu_6_ms / hyb_6_ms:.2f}x** |\n"
        f"| Todo GPU (1 H2D + 6 GPU fit + 6 GPU apply + 6 D2H) | {gpu_6_ms:.1f} ms | "
        f"**{cpu_6_ms / gpu_6_ms:.2f}x** |\n"
    )

    # =========================================================================
    # ESCENARIO 4: PROYECCION L-DCS (REALCE LOCAL POR TILES EN 24 MP YCbCr)
    # =========================================================================
    print("=== ESCENARIO 4: Micro-Benchmark L-DCS por bloques (24 MP, YCbCr) ===")
    print("| Grilla (tiles) | CPU E2E | GPU Comp | GPU E2E (con H2D+D2H) | Spd Comp | Spd E2E | Diff u8 |")
    print("|---|---|---|---|---|---|---|")

    for gh, gw in [(8, 8), (16, 16)]:
        # Warm-up
        out_l_cpu = ldcs_tiled_cpu(img_24, gh, gw)
        t_tmp = torch.from_numpy(img_24).to(device).to(torch.float32).mul_(1.0 / 255.0)
        _ = ldcs_tiled_gpu(t_tmp, gh, gw, mats).cpu().numpy()
        del t_tmp
        torch.cuda.synchronize()

        cpu_lt: list[float] = []
        gpu_comp_lt: list[float] = []
        gpu_e2e_lt: list[float] = []
        out_l_gpu = np.zeros_like(out_l_cpu)

        for _ in range(n_repeats):
            t0 = time.perf_counter()
            out_l_cpu = ldcs_tiled_cpu(img_24, gh, gw)
            cpu_lt.append((time.perf_counter() - t0) * 1000.0)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            t_f32 = torch.from_numpy(img_24).to(device).to(torch.float32).mul_(1.0 / 255.0)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            o_g = ldcs_tiled_gpu(t_f32, gh, gw, mats)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            out_l_gpu = o_g.cpu().numpy()
            torch.cuda.synchronize()
            t3 = time.perf_counter()

            gpu_comp_lt.append((t2 - t1) * 1000.0)
            gpu_e2e_lt.append((t3 - t0) * 1000.0)
            del t_f32, o_g

        c_med = float(np.median(cpu_lt))
        gc_med = float(np.median(gpu_comp_lt))
        ge_med = float(np.median(gpu_e2e_lt))
        l_diff = int(np.max(np.abs(out_l_cpu.astype(np.int16) - out_l_gpu.astype(np.int16))))
        print(
            f"| {gh}x{gw} ({gh * gw} tiles) | {c_med:.1f} ms | {gc_med:.1f} ms | "
            f"{ge_med:.1f} ms | **{c_med / gc_med:.1f}x** | **{c_med / ge_med:.2f}x** | {l_diff} |"
        )

    del img_24, idx_gpu
    torch.cuda.empty_cache()
    return rows


if __name__ == "__main__":
    run_benchmark()