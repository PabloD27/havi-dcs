from __future__ import annotations

import cv2
import numpy as np

from .types import ColorSpace


def to_float32_rgb(image: np.ndarray) -> np.ndarray:
    """Convierte una imagen RGB (uint8, uint16 o float) a float32 en [0, 1]."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Se esperaba una imagen (H, W, 3), se recibió {image.shape}.")

    if image.dtype == np.uint8:
        img_f32 = image.astype(np.float32) / 255.0
    elif image.dtype == np.uint16:
        img_f32 = image.astype(np.float32) / 65535.0
    elif np.issubdtype(image.dtype, np.floating):
        img_f32 = np.asarray(image, dtype=np.float32)
        if img_f32.size > 0 and img_f32.max() > 1.0:
            img_f32 = img_f32 / 255.0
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
        return cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2Lab)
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
        lab = arr.copy()
        lab[..., 0] = np.clip(lab[..., 0], 0.0, 100.0)
        lab[..., 1:] = np.clip(lab[..., 1:], -127.0, 127.0)
        rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    elif space == "ycbcr":
        ycrcb = np.clip(arr[..., [0, 2, 1]], 0.0, 1.0)
        rgb = cv2.cvtColor(np.ascontiguousarray(ycrcb, dtype=np.float32), cv2.COLOR_YCrCb2RGB)
    else:
        raise ValueError(f"Espacio de color no soportado: {space!r}.")

    return np.clip(rgb, 0.0, 1.0)