from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

import havi_dcs
from havi_dcs.core.types import ROI, ColorSpace, StretchConfig, StretchTransform

SCHEMA_VERSION = "1.0"
ROI_FORMAT = "y0_y1_x0_x1"
CHANNEL_ORDER_MAP: dict[ColorSpace, str] = {
    "rgb": "RGB",
    "ycbcr": "YCbCr",
    "lab": "CIE_LAB",
}


def _safe_pkg_version(pkg_name: str) -> str | None:
    """Retorna la versión instalada de un paquete o None si no existe."""
    try:
        return version(pkg_name)
    except PackageNotFoundError:
        return None


def compute_sha256(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Calcula el hash SHA-256 leyendo por bloques para cuidar la RAM."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_git_info() -> dict[str, str | bool | None]:
    """Obtiene el commit corto actual y si el repositorio tiene cambios sin commitear."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except (subprocess.SubprocessError, OSError):
        return {"git_commit": "unknown", "git_dirty": None}


def build_manifest(
    transform: StretchTransform,
    image_shape: tuple[int, int],
    image_dtype: str | np.dtype[Any],
    input_path: Path | str | None = None,
    apply_time_ms: float | None = None,
    raw_decode: dict[str, Any] | None = None,
    output_path: Path | str | None = None,
    output_dtype: str | None = None,
    include_sha256: bool = True,
) -> dict[str, Any]:
    """Construye el manifiesto JSON v1.0 serializable a partir de un StretchTransform."""
    height, width = int(image_shape[0]), int(image_shape[1])

    if input_path is not None:
        in_p = Path(input_path)
        in_filename: str | None = in_p.name
        sha256: str | None = compute_sha256(in_p) if include_sha256 and in_p.is_file() else None
    else:
        in_filename = None
        sha256 = None

    if output_path is None and output_dtype is None:
        output_info: dict[str, Any] | None = None
    else:
        out_p = Path(output_path) if output_path is not None else None
        output_info = {
            "filename": out_p.name if out_p is not None else None,
            "format": out_p.suffix.lstrip(".").lower() if out_p is not None else None,
            "dtype": output_dtype,
        }

    cfg_dict = asdict(transform.config)
    if cfg_dict["roi"] is not None:
        cfg_dict["roi"] = list(cfg_dict["roi"])
    cfg_dict["channel_order"] = CHANNEL_ORDER_MAP[transform.config.colorspace]
    cfg_dict["roi_format"] = ROI_FORMAT

    opencv_ver = _safe_pkg_version("opencv-python") or _safe_pkg_version("opencv-python-headless")
    software_info: dict[str, Any] = {
        "package": "havi-dcs",
        "version": getattr(havi_dcs, "__version__", "0.0.0"),
        **get_git_info(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": opencv_ver,
        "tifffile": _safe_pkg_version("tifffile"),
        "rawpy": _safe_pkg_version("rawpy"),
    }

    fit_ms = round(float(transform.fit_time_ms), 2)
    apply_ms = round(float(apply_time_ms), 2) if apply_time_ms is not None else None
    total_ms = round(float(transform.fit_time_ms + apply_time_ms), 2) if apply_time_ms is not None else None

    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "software": software_info,
        "input": {
            "filename": in_filename,
            "sha256": sha256,
            "width": width,
            "height": height,
            "dtype": str(image_dtype),
            "raw_decode": raw_decode,
        },
        "output": output_info,
        "config": cfg_dict,
        "transform": {
            "matrix": transform.matrix.tolist(),
            "mean_in": transform.mean_in.tolist(),
            "mean_out": transform.mean_out.tolist(),
            "std_in": transform.std_in.tolist(),
            "singular_values": transform.singular_values.tolist(),
            "effective_rank": int(transform.effective_rank),
            "n_samples": int(transform.n_samples),
        },
        "runtime": {
            "fit_time_ms": fit_ms,
            "apply_time_ms": apply_ms,
            "total_time_ms": total_ms,
        },
    }


def save_manifest(manifest: dict[str, Any], path: Path | str) -> Path:
    """Guarda el manifiesto en formato JSON UTF-8 con indentación legible."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_manifest(path: Path | str) -> dict[str, Any]:
    """Lee un manifiesto JSON desde disco y valida que sea un objeto JSON."""
    raw_text = Path(path).read_text(encoding="utf-8")
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise TypeError(f"El manifiesto debe ser un objeto JSON, se recibió {type(data).__name__}.")
    return data


def _as_float32_array(data: dict[str, Any], key: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    """Extrae un campo del diccionario transform como ndarray float32 validando su forma."""
    if key not in data:
        raise ValueError(f"Falta el campo obligatorio 'transform.{key}' en el manifiesto.")
    arr = np.asarray(data[key], dtype=np.float32)
    if arr.shape != expected_shape:
        raise ValueError(
            f"Forma inválida para 'transform.{key}': se esperaba {expected_shape}, se recibió {arr.shape}."
        )
    return arr


def manifest_to_transform(manifest: dict[str, Any]) -> StretchTransform:
    """Reconstruye un StretchTransform (y su StretchConfig) desde un manifiesto v1.0."""
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version no soportada: {manifest.get('schema_version')!r} (esperada {SCHEMA_VERSION!r})."
        )

    cfg_data = manifest.get("config")
    tf_data = manifest.get("transform")
    if not isinstance(cfg_data, dict) or not isinstance(tf_data, dict):
        raise TypeError("El manifiesto debe contener los bloques 'config' y 'transform' como objetos.")

    raw_roi = cfg_data.get("roi")
    roi: ROI | None = None
    if raw_roi is not None:
        if not isinstance(raw_roi, (list, tuple)) or len(raw_roi) != 4:
            raise ValueError(f"ROI inválida en manifiesto: se esperaban 4 enteros, se recibió {raw_roi!r}.")
        roi = (int(raw_roi[0]), int(raw_roi[1]), int(raw_roi[2]), int(raw_roi[3]))

    try:
        config = StretchConfig(
            colorspace=cfg_data["colorspace"],
            stats_mode=cfg_data["stats_mode"],
            solver=cfg_data["solver"],
            target_std=float(cfg_data["target_std"]),
            target_mean=float(cfg_data["target_mean"]) if cfg_data.get("target_mean") is not None else None,
            roi=roi,
            sample_fraction=float(cfg_data["sample_fraction"]),
            max_samples=int(cfg_data["max_samples"]) if cfg_data.get("max_samples") is not None else None,
            seed=int(cfg_data["seed"]),
            rank_tol=float(cfg_data["rank_tol"]),
        )
    except KeyError as exc:
        raise ValueError(f"Falta un campo obligatorio en 'config': {exc}") from exc

    matrix = _as_float32_array(tf_data, "matrix", (3, 3))
    mean_in = _as_float32_array(tf_data, "mean_in", (3,))
    mean_out = _as_float32_array(tf_data, "mean_out", (3,))
    std_in = _as_float32_array(tf_data, "std_in", (3,))
    singular_values = _as_float32_array(tf_data, "singular_values", (3,))

    try:
        effective_rank = int(tf_data["effective_rank"])
        n_samples = int(tf_data["n_samples"])
    except KeyError as exc:
        raise ValueError(f"Falta un campo obligatorio en 'transform': {exc}") from exc

    runtime_data = manifest.get("runtime")
    fit_time_ms = float(runtime_data.get("fit_time_ms", 0.0)) if isinstance(runtime_data, dict) else 0.0

    return StretchTransform(
        config=config,
        matrix=matrix,
        mean_in=mean_in,
        mean_out=mean_out,
        std_in=std_in,
        singular_values=singular_values,
        effective_rank=effective_rank,
        n_samples=n_samples,
        fit_time_ms=fit_time_ms,
    )


def load_transform_from_manifest(path: Path | str) -> StretchTransform:
    """Atajo para cargar un archivo JSON y obtener directo el StretchTransform listo para apply_stretch."""
    return manifest_to_transform(load_manifest(path))