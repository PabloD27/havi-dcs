from __future__ import annotations

import cv2
import numpy as np

from .types import ColorSpace

# Constantes exactas CIE 1976 (continuidad C1 en delta = 6/29) y sRGB D65 (IEC 61966-2-1)
_LAB_DELTA: float = 6.0 / 29.0
_LAB_EPSILON: float = _LAB_DELTA**3
_LAB_KAPPA_SCALE: float = 1.0 / (3.0 * _LAB_DELTA**2)
_LAB_OFFSET: float = 4.0 / 29.0
_LAB_CHUNK_PIXELS: int = 524_288

_SRGB_TO_XYZ_D65_NORM_F64 = np.array(
    [
        [0.4124564 / 0.95047, 0.3575761 / 0.95047, 0.1804375 / 0.95047],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339 / 1.08883, 0.1191920 / 1.08883, 0.9503041 / 1.08883],
    ],
    dtype=np.float64,
)
_XYZ_D65_NORM_TO_SRGB_F64 = np.linalg.inv(_SRGB_TO_XYZ_D65_NORM_F64)

_SRGB_TO_XYZ_D65_NORM_T = _SRGB_TO_XYZ_D65_NORM_F64.T.astype(np.float32)
_XYZ_D65_NORM_TO_SRGB_T = _XYZ_D65_NORM_TO_SRGB_F64.T.astype(np.float32)


def _rgb_to_lab_analytical(rgb_f32: np.ndarray) -> np.ndarray:
    """Convierte sRGB float32 [0, 1] a CIE LAB (D65) de forma analítica y por chunks."""
    orig_shape = rgb_f32.shape
    flat_in = np.ascontiguousarray(rgb_f32, dtype=np.float32).reshape(-1, 3)
    n_pixels = flat_in.shape[0]
    flat_out = np.empty((n_pixels, 3), dtype=np.float32)

    eps = np.float32(_LAB_EPSILON)
    kappa = np.float32(_LAB_KAPPA_SCALE)
    offset = np.float32(_LAB_OFFSET)
    inv_1055 = np.float32(1.0 / 1.055)
    inv_1292 = np.float32(1.0 / 12.92)

    for start in range(0, n_pixels, _LAB_CHUNK_PIXELS):
        end = min(start + _LAB_CHUNK_PIXELS, n_pixels)
        rgb = np.clip(flat_in[start:end], 0.0, 1.0)

        lin = np.where(
            rgb > np.float32(0.04045),
            np.power((rgb + np.float32(0.055)) * inv_1055, np.float32(2.4)),
            rgb * inv_1292,
        )
        xyz = lin @ _SRGB_TO_XYZ_D65_NORM_T
        f = np.where(
            xyz > eps,
            np.cbrt(np.maximum(xyz, np.float32(0.0))),
            kappa * xyz + offset,
        )

        chunk_out = flat_out[start:end]
        chunk_out[:, 0] = np.float32(116.0) * f[:, 1] - np.float32(16.0)
        chunk_out[:, 1] = np.float32(500.0) * (f[:, 0] - f[:, 1])
        chunk_out[:, 2] = np.float32(200.0) * (f[:, 1] - f[:, 2])

    return flat_out.reshape(orig_shape)


def _lab_to_rgb_analytical(lab_f32: np.ndarray) -> np.ndarray:
    """Convierte CIE LAB (D65) float32 a sRGB [0, 1] de forma analítica y por chunks."""
    orig_shape = lab_f32.shape
    flat_in = np.ascontiguousarray(lab_f32, dtype=np.float32).reshape(-1, 3)
    n_pixels = flat_in.shape[0]
    flat_out = np.empty((n_pixels, 3), dtype=np.float32)

    delta = np.float32(_LAB_DELTA)
    inv_kappa = np.float32(1.0 / _LAB_KAPPA_SCALE)
    offset = np.float32(_LAB_OFFSET)
    inv_gamma = np.float32(1.0 / 2.4)

    for start in range(0, n_pixels, _LAB_CHUNK_PIXELS):
        end = min(start + _LAB_CHUNK_PIXELS, n_pixels)
        chunk = flat_in[start:end]

        l_ch = np.clip(chunk[:, 0], 0.0, 100.0)
        a_ch = np.clip(chunk[:, 1], -127.0, 127.0)
        b_ch = np.clip(chunk[:, 2], -127.0, 127.0)

        fy = (l_ch + np.float32(16.0)) * np.float32(1.0 / 116.0)
        fx = fy + a_ch * np.float32(1.0 / 500.0)
        fz = fy - b_ch * np.float32(1.0 / 200.0)
        f = np.stack((fx, fy, fz), axis=-1)

        xyz = np.where(f > delta, f * f * f, (f - offset) * inv_kappa)
        lin = np.clip(xyz @ _XYZ_D65_NORM_TO_SRGB_T, 0.0, 1.0)
        rgb = np.where(
            lin > np.float32(0.0031308),
            np.float32(1.055) * np.power(lin, inv_gamma) - np.float32(0.055),
            np.float32(12.92) * lin,
        )
        flat_out[start:end] = np.clip(rgb, 0.0, 1.0)

    return flat_out.reshape(orig_shape)


def to_float32_rgb(image: np.ndarray) -> np.ndarray:
    """Convierte una imagen RGB (uint8, uint16 o float) a float32 en [0, 1]."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Se esperaba una imagen (H, W, 3), se recibió {image.shape}.")

    if image.dtype == np.uint8:
        img_f32 = image.astype(np.float32) * np.float32(1.0 / 255.0)
    elif image.dtype == np.uint16:
        img_f32 = image.astype(np.float32) * np.float32(1.0 / 65535.0)
    elif np.issubdtype(image.dtype, np.floating):
        img_f32 = np.asarray(image, dtype=np.float32)
        if img_f32.size > 0 and float(img_f32.max()) > 1.0:
            img_f32 = img_f32 * np.float32(1.0 / 255.0)
    else:
        raise ValueError(f"Tipo de dato no soportado: {image.dtype}.")

    return np.clip(img_f32, 0.0, 1.0)


def rgb_to_colorspace(rgb: np.ndarray, space: ColorSpace) -> np.ndarray:
    """Convierte RGB float32 [0, 1] al espacio 'rgb', 'lab' o 'ycbcr'."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Se esperaba una imagen (H, W, 3), se recibió {rgb.shape}.")

    rgb_f32 = np.ascontiguousarray(rgb, dtype=np.float32)

    if space == "rgb":
        return rgb_f32
    if space == "lab":
        return _rgb_to_lab_analytical(rgb_f32)
    if space == "ycbcr":
        ycrcb = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2YCrCb)
        return np.ascontiguousarray(ycrcb[..., [0, 2, 1]], dtype=np.float32)

    raise ValueError(f"Espacio de color no soportado: {space!r}.")


def colorspace_to_rgb(data: np.ndarray, space: ColorSpace) -> np.ndarray:
    """Convierte desde el espacio de trabajo de vuelta a RGB float32 en [0, 1]."""
    if data.ndim != 3 or data.shape[2] != 3:
        raise ValueError(f"Se esperaba una imagen (H, W, 3), se recibió {data.shape}.")

    arr = np.ascontiguousarray(data, dtype=np.float32)

    if space == "rgb":
        rgb = arr
    elif space == "lab":
        rgb = _lab_to_rgb_analytical(arr)
    elif space == "ycbcr":
        ycrcb = np.clip(arr[..., [0, 2, 1]], 0.0, 1.0)
        rgb = cv2.cvtColor(np.ascontiguousarray(ycrcb, dtype=np.float32), cv2.COLOR_YCrCb2RGB)
    else:
        raise ValueError(f"Espacio de color no soportado: {space!r}.")

    return np.clip(rgb, 0.0, 1.0)