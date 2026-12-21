from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import rawpy
import tifffile
from PIL import Image, ImageOps

from havi_dcs.core.colorspaces import to_float32_rgb

RAW_EXTENSIONS: frozenset[str] = frozenset(
    {".arw", ".cr2", ".cr3", ".dng", ".nef", ".orf", ".pef", ".raf", ".raw", ".rw2", ".srw"}
)
TIFF_EXTENSIONS: frozenset[str] = frozenset({".tif", ".tiff"})
PNG_EXTENSIONS: frozenset[str] = frozenset({".png"})
JPEG_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg"})


@dataclass(frozen=True)
class RawDecodeConfig:
    """Parámetros reproducibles para revelado de archivos RAW vía rawpy."""

    use_camera_wb: bool = True
    no_auto_bright: bool = True
    output_bps: Literal[8, 16] = 16
    gamma: tuple[float, float] = (2.222, 4.5)  # sRGB estándar; usar (1.0, 1.0) para lineal


@dataclass(frozen=True)
class LoadedImage:
    """Imagen cargada en formato RGB (H, W, 3) junto a metadatos de lectura."""

    image: np.ndarray
    source_path: Path
    source_format: str
    raw_decode: dict[str, Any] | None = None


def _apply_orientation(arr: np.ndarray, orientation: int | None) -> np.ndarray:
    """Aplica la rotación/volteo estándar EXIF/TIFF (códigos 1..8) y retorna arreglo contiguo."""
    if orientation is None or orientation == 1:
        return np.ascontiguousarray(arr)
    if orientation == 2:
        return np.ascontiguousarray(np.fliplr(arr))
    if orientation == 3:
        return np.ascontiguousarray(np.rot90(arr, 2))
    if orientation == 4:
        return np.ascontiguousarray(np.flipud(arr))
    if orientation == 5:
        return np.ascontiguousarray(np.rot90(np.fliplr(arr), 1))
    if orientation == 6:
        return np.ascontiguousarray(np.rot90(arr, 3))
    if orientation == 7:
        return np.ascontiguousarray(np.rot90(np.fliplr(arr), 3))
    if orientation == 8:
        return np.ascontiguousarray(np.rot90(arr, 1))
    return np.ascontiguousarray(arr)


def _ensure_rgb_hwc(arr: np.ndarray) -> np.ndarray:
    """Normaliza arreglos 2D, RGBA o planares (C, H, W) a RGB (H, W, 3) contiguo."""
    if arr.ndim == 2:
        return np.ascontiguousarray(np.stack([arr, arr, arr], axis=-1))

    if arr.ndim != 3:
        raise ValueError(f"Se esperaba imagen 2D o 3D, se recibió forma {arr.shape}.")

    # Detectar TIFF planar (C, H, W) con 3 o 4 canales
    if arr.shape[0] in (3, 4) and arr.shape[2] > 4:
        arr = np.transpose(arr, (1, 2, 0))

    channels = arr.shape[2]
    if channels == 1:
        return np.ascontiguousarray(np.repeat(arr, 3, axis=2))
    if channels == 3:
        return np.ascontiguousarray(arr)
    if channels == 4:
        return np.ascontiguousarray(arr[:, :, :3])

    raise ValueError(f"Número de canales no soportado: {channels} (forma {arr.shape}).")


def _read_raw(path: Path, raw_config: RawDecodeConfig) -> LoadedImage:
    """Revela un archivo RAW leyendo desde stream binario (seguro con tildes en Windows)."""
    with path.open("rb") as f, rawpy.imread(f) as raw:
        rgb = raw.postprocess(
            use_camera_wb=raw_config.use_camera_wb,
            no_auto_bright=raw_config.no_auto_bright,
            output_bps=raw_config.output_bps,
            gamma=raw_config.gamma,
        )

    decode_meta = asdict(raw_config)
    decode_meta["gamma"] = list(raw_config.gamma)
    return LoadedImage(
        image=_ensure_rgb_hwc(rgb),
        source_path=path,
        source_format="raw",
        raw_decode=decode_meta,
    )


def _read_tiff(path: Path) -> LoadedImage:
    """Lee TIFF (8-bit, 16-bit o float) vía tifffile respetando orientación si existe."""
    with tifffile.TiffFile(path) as tif:
        arr = tif.asarray()
        orientation_tag = tif.pages[0].tags.get("Orientation")
        orientation = int(orientation_tag.value) if orientation_tag is not None else None

    rgb = _ensure_rgb_hwc(arr)
    rgb = _apply_orientation(rgb, orientation)
    return LoadedImage(image=rgb, source_path=path, source_format="tiff")


def _read_png(path: Path) -> LoadedImage:
    """Lee PNG en 8 o 16 bits preservando profundidad y respetando orientación EXIF."""
    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError(f"No se pudo decodificar la imagen PNG: {path}")

    if decoded.ndim == 3 and decoded.shape[2] == 3:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    elif decoded.ndim == 3 and decoded.shape[2] == 4:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGB)
    else:
        rgb = _ensure_rgb_hwc(decoded)

    with Image.open(path) as pil_img:
        orientation = pil_img.getexif().get(274)

    rgb = _apply_orientation(rgb, int(orientation) if orientation is not None else None)
    return LoadedImage(image=rgb, source_path=path, source_format="png")


def _read_pillow(path: Path) -> LoadedImage:
    """Lee JPG/WEBP/BMP vía Pillow aplicando corrección de orientación EXIF."""
    with Image.open(path) as pil_img:
        transposed = ImageOps.exif_transpose(pil_img)
        rgb_img = transposed.convert("RGB")
        arr = np.asarray(rgb_img)

    fmt = path.suffix.lstrip(".").lower() or "unknown"
    return LoadedImage(image=np.ascontiguousarray(arr), source_path=path, source_format=fmt)


def read_image(
    path: Path | str,
    raw_config: RawDecodeConfig | None = None,
) -> LoadedImage:
    """Lee JPG/PNG, TIFF (8/16-bit) o RAW en un arreglo RGB (H, W, 3) consistente."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"No existe el archivo de imagen: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in RAW_EXTENSIONS:
        cfg = raw_config if raw_config is not None else RawDecodeConfig()
        return _read_raw(file_path, cfg)
    if suffix in TIFF_EXTENSIONS:
        return _read_tiff(file_path)
    if suffix in PNG_EXTENSIONS:
        return _read_png(file_path)
    return _read_pillow(file_path)


def _prepare_output_array(image: np.ndarray, bit_depth: Literal[8, 16]) -> np.ndarray:
    """Convierte una imagen RGB (float32 [0, 1], uint8 o uint16) a uint8 o uint16."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Se esperaba imagen RGB (H, W, 3), se recibió forma {image.shape}.")

    if bit_depth == 8:
        if image.dtype == np.uint8:
            return np.ascontiguousarray(image)
        f32 = to_float32_rgb(image)
        return np.clip(f32 * 255.0, 0.0, 255.0).round().astype(np.uint8)

    if bit_depth == 16:
        if image.dtype == np.uint16:
            return np.ascontiguousarray(image)
        f32 = to_float32_rgb(image)
        return np.clip(f32 * 65535.0, 0.0, 65535.0).round().astype(np.uint16)

    raise ValueError(f"bit_depth no soportado: {bit_depth!r}. Usa 8 o 16.")


def save_image(
    image: np.ndarray,
    path: Path | str,
    bit_depth: Literal[8, 16] = 8,
    jpeg_quality: int = 95,
) -> Path:
    """Guarda una imagen RGB en TIFF (8/16-bit), PNG (8/16-bit) o JPEG (8-bit)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()

    arr = _prepare_output_array(image, bit_depth)

    if suffix in TIFF_EXTENSIONS:
        tifffile.imwrite(out_path, arr, photometric="rgb")
        return out_path

    if suffix in JPEG_EXTENSIONS:
        if bit_depth != 8:
            raise ValueError("JPEG solo soporta 8 bits; usa TIFF o PNG para guardar en 16 bits.")
        Image.fromarray(arr, mode="RGB").save(out_path, format="JPEG", quality=jpeg_quality)
        return out_path

    if suffix in PNG_EXTENSIONS:
        if bit_depth == 8:
            Image.fromarray(arr, mode="RGB").save(out_path, format="PNG")
            return out_path
        bgr16 = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr16)
        if not ok:
            raise RuntimeError(f"No se pudo codificar PNG de 16 bits: {out_path}")
        buf.tofile(str(out_path))
        return out_path

    raise ValueError(f"Formato de salida no soportado: {suffix!r}. Usa .tif, .png o .jpg.")