from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from .colorspaces import (
    _LAB_DELTA,
    _LAB_EPSILON,
    _LAB_KAPPA_SCALE,
    _LAB_OFFSET,
    _SRGB_TO_XYZ_D65_NORM_F64,
    _XYZ_D65_NORM_TO_SRGB_F64,
)
from .types import ColorSpace, DeviceMode, StretchTransform

if TYPE_CHECKING:
    import torch

DEFAULT_CHUNK_THRESHOLD_PIXELS: int = 20_000_000
DEFAULT_CHUNK_ROWS: int = 1024


@dataclass(frozen=True)
class HardwareInfo:
    """Resumen liviano de disponibilidad de aceleracion PyTorch/CUDA."""

    torch_installed: bool
    cuda_available: bool
    gpu_name: str | None = None


def is_torch_installed() -> bool:
    """Verifica si PyTorch esta instalado sin importarlo."""
    return importlib.util.find_spec("torch") is not None


def is_cuda_available() -> bool:
    """Retorna True solo si PyTorch esta instalado y reporta al menos una GPU CUDA."""
    if not is_torch_installed():
        return False
    import torch

    return bool(torch.cuda.is_available())


def get_hardware_info() -> HardwareInfo:
    """Consulta disponibilidad de PyTorch y nombre de GPU CUDA sin fallar en CPU."""
    if not is_torch_installed():
        return HardwareInfo(torch_installed=False, cuda_available=False, gpu_name=None)
    import torch

    if torch.cuda.is_available():
        return HardwareInfo(
            torch_installed=True,
            cuda_available=True,
            gpu_name=str(torch.cuda.get_device_name(0)),
        )
    return HardwareInfo(torch_installed=True, cuda_available=False, gpu_name=None)


def resolve_device(device: DeviceMode = "cpu") -> Literal["cpu", "cuda"]:
    """Resuelve el motor efectivo ('cpu' o 'cuda') segun disponibilidad real."""
    if device == "cpu":
        return "cpu"
    if device == "auto":
        return "cuda" if is_cuda_available() else "cpu"
    if device == "cuda":
        if is_cuda_available():
            return "cuda"
        raise RuntimeError(
            "Se solicito device='cuda', pero PyTorch con soporte CUDA no esta disponible. "
            "Instala PyTorch con CUDA o usa device='auto' / device='cpu'."
        )
    raise ValueError(f"Dispositivo no soportado: {device!r}. Usa 'cpu', 'cuda' o 'auto'.")


def _build_color_matrices(device: torch.device) -> dict[str, torch.Tensor]:
    import torch

    # BT.601 full-range equivalente a OpenCV float32 (COLOR_RGB2YCrCb reordenado a Y, Cb, Cr)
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
    rgb2xyz_norm = torch.from_numpy(_SRGB_TO_XYZ_D65_NORM_F64.astype(np.float32)).to(device)
    xyz_norm2rgb = torch.from_numpy(_XYZ_D65_NORM_TO_SRGB_F64.astype(np.float32)).to(device)
    return {
        "rgb2ycbcr": rgb2ycbcr,
        "ycbcr_bias": ycbcr_bias,
        "ycbcr2rgb": ycbcr2rgb,
        "rgb2xyz_norm": rgb2xyz_norm,
        "xyz_norm2rgb": xyz_norm2rgb,
    }


def _rgb_to_cs_torch(
    rgb: torch.Tensor,
    space: ColorSpace,
    mats: dict[str, torch.Tensor],
) -> torch.Tensor:
    import torch

    if space == "rgb":
        return rgb
    if space == "ycbcr":
        return rgb @ mats["rgb2ycbcr"].T + mats["ycbcr_bias"]
    if space == "lab":
        rgb_c = rgb.clamp(0.0, 1.0)
        lin = torch.where(
            rgb_c > 0.04045,
            ((rgb_c + 0.055) / 1.055).pow(2.4),
            rgb_c / 12.92,
        )
        xyz = lin @ mats["rgb2xyz_norm"].T
        f = torch.where(
            xyz > _LAB_EPSILON,
            xyz.clamp_min(1e-12).pow(1.0 / 3.0),
            _LAB_KAPPA_SCALE * xyz + _LAB_OFFSET,
        )
        l_ch = 116.0 * f[..., 1] - 16.0
        a_ch = 500.0 * (f[..., 0] - f[..., 1])
        b_ch = 200.0 * (f[..., 1] - f[..., 2])
        return torch.stack((l_ch, a_ch, b_ch), dim=-1)
    raise ValueError(f"Espacio de color no soportado: {space!r}.")


def _cs_to_rgb_torch(
    cs: torch.Tensor,
    space: ColorSpace,
    mats: dict[str, torch.Tensor],
) -> torch.Tensor:
    import torch

    if space == "rgb":
        return cs.clamp(0.0, 1.0)
    if space == "ycbcr":
        cs_c = cs.clamp(0.0, 1.0)
        rgb = (cs_c - mats["ycbcr_bias"]) @ mats["ycbcr2rgb"].T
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
            f > _LAB_DELTA,
            f * f * f,
            (f - _LAB_OFFSET) / _LAB_KAPPA_SCALE,
        )
        lin = (xyz_norm @ mats["xyz_norm2rgb"].T).clamp(0.0, 1.0)
        rgb = torch.where(
            lin > 0.0031308,
            1.055 * lin.clamp_min(1e-12).pow(1.0 / 2.4) - 0.055,
            12.92 * lin,
        )
        return rgb.clamp(0.0, 1.0)
    raise ValueError(f"Espacio de color no soportado: {space!r}.")


def _chunk_to_rgb_tensor(
    chunk: np.ndarray,
    device: torch.device,
    *,
    float_scale_255: bool,
) -> torch.Tensor:
    import torch

    if chunk.dtype == np.uint8:
        # Sube uint8 (4x menos trafico PCIe) y normaliza directo en el dispositivo
        t_u8 = torch.from_numpy(np.ascontiguousarray(chunk)).to(device)
        return t_u8.to(torch.float32).mul_(1.0 / 255.0)
    if chunk.dtype == np.uint16:
        arr = np.ascontiguousarray(chunk, dtype=np.float32) * np.float32(1.0 / 65535.0)
        return torch.from_numpy(arr).to(device).clamp_(0.0, 1.0)
    if np.issubdtype(chunk.dtype, np.floating):
        arr = np.ascontiguousarray(chunk, dtype=np.float32)
        t_f32 = torch.from_numpy(arr).to(device)
        if float_scale_255:
            t_f32 = t_f32 * (1.0 / 255.0)
        return t_f32.clamp_(0.0, 1.0)
    raise ValueError(f"Tipo de dato no soportado: {chunk.dtype}.")


def apply_stretch_torch(
    image: np.ndarray,
    transform: StretchTransform,
    *,
    chunk_rows: int | None = None,
    torch_device: str = "cuda",
) -> np.ndarray:
    """Aplica StretchTransform en PyTorch (CUDA por defecto) devolviendo RGB float32 [0, 1]."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Se esperaba una imagen (H, W, 3), se recibió {image.shape}.")
    if chunk_rows is not None and chunk_rows <= 0:
        raise ValueError(f"chunk_rows debe ser positivo, se recibió {chunk_rows}.")

    import torch

    device = torch.device(torch_device)
    h, w, _ = image.shape
    n_pixels = h * w
    eff_chunk = chunk_rows
    if eff_chunk is None and n_pixels >= DEFAULT_CHUNK_THRESHOLD_PIXELS:
        eff_chunk = DEFAULT_CHUNK_ROWS

    float_scale_255 = (
        np.issubdtype(image.dtype, np.floating)
        and image.size > 0
        and float(image.max()) > 1.0
    )

    space = transform.config.colorspace
    mats = _build_color_matrices(device)
    mat_t = torch.from_numpy(np.ascontiguousarray(transform.matrix, dtype=np.float32)).to(device)
    mean_in_t = torch.from_numpy(
        np.ascontiguousarray(transform.mean_in, dtype=np.float32)
    ).to(device)
    mean_out_t = torch.from_numpy(
        np.ascontiguousarray(transform.mean_out, dtype=np.float32)
    ).to(device)

    with torch.inference_mode():
        if eff_chunk is None or eff_chunk >= h:
            rgb_t = _chunk_to_rgb_tensor(image, device, float_scale_255=float_scale_255)
            cs_t = _rgb_to_cs_torch(rgb_t, space, mats)
            stretched_t = (cs_t - mean_in_t) @ mat_t.T + mean_out_t
            out_t = _cs_to_rgb_torch(stretched_t, space, mats)
            return out_t.cpu().numpy().astype(np.float32, copy=False)

        out = np.empty((h, w, 3), dtype=np.float32)
        for y0 in range(0, h, eff_chunk):
            y1 = min(h, y0 + eff_chunk)
            rgb_t = _chunk_to_rgb_tensor(
                image[y0:y1],
                device,
                float_scale_255=float_scale_255,
            )
            cs_t = _rgb_to_cs_torch(rgb_t, space, mats)
            stretched_t = (cs_t - mean_in_t) @ mat_t.T + mean_out_t
            out_t = _cs_to_rgb_torch(stretched_t, space, mats)
            out[y0:y1] = out_t.cpu().numpy()
        return out

def apply_local_stretch_torch_to_buffer(
    image: np.ndarray,
    affine_grid: np.ndarray,
    colorspace: ColorSpace,
    out_buffer: np.ndarray,
    *,
    tile_size: int = 1024,
    torch_device: str = "cuda",
) -> None:
    """Aplica el campo afín (Gh, Gw, 12) por mosaicos 2D en PyTorch/CUDA sobre out_buffer."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Se esperaba una imagen (H, W, 3), se recibió {image.shape}.")
    if tile_size <= 0:
        raise ValueError(f"tile_size debe ser positivo, se recibió {tile_size}.")

    import torch

    device = torch.device(torch_device)
    h, w = image.shape[:2]
    gh, gw = affine_grid.shape[:2]

    float_scale_255 = (
        np.issubdtype(image.dtype, np.floating)
        and image.size > 0
        and float(np.max(image[:: max(1, h // 64), :: max(1, w // 64)])) > 1.0
    )

    mats = _build_color_matrices(device)
    grid_t = torch.from_numpy(np.ascontiguousarray(affine_grid, dtype=np.float32)).to(device)
    scale_y = float(gh) / float(h)
    scale_x = float(gw) / float(w)

    with torch.inference_mode():
        for y0 in range(0, h, tile_size):
            y1 = min(h, y0 + tile_size)
            ys = torch.arange(y0, y1, dtype=torch.float32, device=device)
            uy = ((ys + 0.5) * scale_y - 0.5).clamp(0.0, float(gh - 1))
            iy0 = uy.floor().to(torch.long)
            iy1 = (iy0 + 1).clamp_max(gh - 1)
            wy = (uy - iy0.to(torch.float32)).view(-1, 1, 1)
            row_interp = (1.0 - wy) * grid_t[iy0] + wy * grid_t[iy1]

            for x0 in range(0, w, tile_size):
                x1 = min(w, x0 + tile_size)
                xs = torch.arange(x0, x1, dtype=torch.float32, device=device)
                ux = ((xs + 0.5) * scale_x - 0.5).clamp(0.0, float(gw - 1))
                ix0 = ux.floor().to(torch.long)
                ix1 = (ix0 + 1).clamp_max(gw - 1)
                wx = (ux - ix0.to(torch.float32)).view(1, -1, 1)

                params = (1.0 - wx) * row_interp[:, ix0, :] + wx * row_interp[:, ix1, :]

                rgb_t = _chunk_to_rgb_tensor(
                    np.asarray(image[y0:y1, x0:x1]),
                    device,
                    float_scale_255=float_scale_255,
                )
                cs_t = _rgb_to_cs_torch(rgb_t, colorspace, mats)
                c0 = cs_t[..., 0]
                c1 = cs_t[..., 1]
                c2 = cs_t[..., 2]

                out0 = (
                    params[..., 0] * c0
                    + params[..., 1] * c1
                    + params[..., 2] * c2
                    + params[..., 9]
                )
                out1 = (
                    params[..., 3] * c0
                    + params[..., 4] * c1
                    + params[..., 5] * c2
                    + params[..., 10]
                )
                out2 = (
                    params[..., 6] * c0
                    + params[..., 7] * c1
                    + params[..., 8] * c2
                    + params[..., 11]
                )
                stretched_t = torch.stack((out0, out1, out2), dim=-1)
                out_rgb_t = _cs_to_rgb_torch(stretched_t, colorspace, mats)

                if out_buffer.dtype == np.float32:
                    out_buffer[y0:y1, x0:x1] = out_rgb_t.cpu().numpy()
                elif out_buffer.dtype == np.uint8:
                    # Cuantiza directo en GPU para reducir 4x la transferencia D2H
                    out_u8 = out_rgb_t.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8)
                    out_buffer[y0:y1, x0:x1] = out_u8.cpu().numpy()
                elif out_buffer.dtype == np.uint16:
                    out_np = out_rgb_t.cpu().numpy()
                    out_buffer[y0:y1, x0:x1] = (
                        np.clip(out_np * 65535.0, 0.0, 65535.0).round().astype(np.uint16)
                    )
                else:
                    raise ValueError(f"dtype de salida no soportado: {out_buffer.dtype}.")