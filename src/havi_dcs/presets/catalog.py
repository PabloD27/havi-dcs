from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from havi_dcs.core import (
    ROI,
    DeviceMode,
    StretchConfig,
    StretchTransform,
    apply_stretch,
    fit_stretch,
)

PRESET_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class StretchPreset:
    """Preset nombrado de realce (adaptativo por config o fijo con matriz guardada)."""

    name: str
    label: str
    description: str
    config: StretchConfig
    transform: StretchTransform | None = None


BUILTIN_PRESETS: dict[str, StretchPreset] = {
    "rgb_cov": StretchPreset(
        name="rgb_cov",
        label="RGB (Cov)",
        description="Realce balanceado en espacio RGB por covarianza.",
        config=StretchConfig(
            colorspace="rgb",
            stats_mode="covariance",
            solver="qr_svd",
            target_std=0.20,
            sample_fraction=1.0,
            max_samples=100_000,
        ),
    ),
    "rgb_corr": StretchPreset(
        name="rgb_corr",
        label="RGB (Corr)",
        description="RGB normalizado por canal para separar pigmentos debiles.",
        config=StretchConfig(
            colorspace="rgb",
            stats_mode="correlation",
            solver="qr_svd",
            target_std=0.20,
            sample_fraction=1.0,
            max_samples=100_000,
        ),
    ),
    "ycbcr_cov": StretchPreset(
        name="ycbcr_cov",
        label="YCbCr (Cov)",
        description="Amplifica crominancia Cb/Cr preservando luminancia (rojos y ocres).",
        config=StretchConfig(
            colorspace="ycbcr",
            stats_mode="covariance",
            solver="qr_svd",
            target_std=0.18,
            sample_fraction=1.0,
            max_samples=100_000,
        ),
    ),
    "ycbcr_corr": StretchPreset(
        name="ycbcr_corr",
        label="YCbCr (Corr)",
        description="Crominancia YCbCr equilibrada para superposiciones de pigmento.",
        config=StretchConfig(
            colorspace="ycbcr",
            stats_mode="correlation",
            solver="qr_svd",
            target_std=0.18,
            sample_fraction=1.0,
            max_samples=100_000,
        ),
    ),
    "lab_cov": StretchPreset(
        name="lab_cov",
        label="LAB (Cov)",
        description="Realce perceptual en CIE LAB por covarianza.",
        config=StretchConfig(
            colorspace="lab",
            stats_mode="covariance",
            solver="qr_svd",
            target_std=18.0,
            sample_fraction=1.0,
            max_samples=100_000,
        ),
    ),
    "lab_corr": StretchPreset(
        name="lab_corr",
        label="LAB (Corr)",
        description="CIE LAB normalizado para motivos muy tenues y grabados.",
        config=StretchConfig(
            colorspace="lab",
            stats_mode="correlation",
            solver="qr_svd",
            target_std=18.0,
            sample_fraction=1.0,
            max_samples=100_000,
        ),
    ),
}


def list_presets() -> list[StretchPreset]:
    """Retorna la lista ordenada de presets integrados en havi-dcs."""
    return list(BUILTIN_PRESETS.values())


def get_preset(name: str) -> StretchPreset:
    """Obtiene un preset integrado por nombre clave."""
    key = name.strip().lower()
    if key not in BUILTIN_PRESETS:
        available = ", ".join(BUILTIN_PRESETS)
        raise KeyError(f"Preset desconocido: {name!r}. Disponibles: {available}.")
    return BUILTIN_PRESETS[key]


def apply_preset(
    image: np.ndarray,
    preset: StretchPreset | str,
    roi: ROI | None = None,
    *,
    device: DeviceMode = "cpu",
) -> tuple[np.ndarray, StretchTransform]:
    """
    Aplica un preset a una imagen RGB.

    Si el preset incluye una transformacion fija guardada, la aplica directo;
    en caso contrario estima la matriz sobre la imagen (o la ROI indicada).
    """
    resolved = get_preset(preset) if isinstance(preset, str) else preset

    if resolved.transform is not None:
        return apply_stretch(image, resolved.transform, device=device), resolved.transform

    cfg = replace(resolved.config, roi=roi) if roi is not None else resolved.config
    tf = fit_stretch(image, cfg)
    return apply_stretch(image, tf, device=device), tf


def _preset_to_dict(preset: StretchPreset) -> dict[str, Any]:
    cfg_dict = asdict(preset.config)
    if cfg_dict["roi"] is not None:
        cfg_dict["roi"] = list(cfg_dict["roi"])

    tf_dict: dict[str, Any] | None = None
    if preset.transform is not None:
        tf = preset.transform
        tf_dict = {
            "matrix": tf.matrix.tolist(),
            "mean_in": tf.mean_in.tolist(),
            "mean_out": tf.mean_out.tolist(),
            "std_in": tf.std_in.tolist(),
            "singular_values": tf.singular_values.tolist(),
            "effective_rank": int(tf.effective_rank),
            "n_samples": int(tf.n_samples),
            "fit_time_ms": float(tf.fit_time_ms),
        }

    return {
        "preset_schema_version": PRESET_SCHEMA_VERSION,
        "name": preset.name,
        "label": preset.label,
        "description": preset.description,
        "config": cfg_dict,
        "transform": tf_dict,
    }


def _extract_array(data: dict[str, Any], key: str, shape: tuple[int, ...]) -> np.ndarray:
    if key not in data:
        raise ValueError(f"Falta el campo obligatorio 'transform.{key}' en el preset.")
    arr = np.asarray(data[key], dtype=np.float32)
    if arr.shape != shape:
        raise ValueError(
            f"Forma invalida en 'transform.{key}': esperada {shape}, recibida {arr.shape}."
        )
    return arr


def save_preset(preset: StretchPreset, path: Path | str) -> Path:
    """Guarda un StretchPreset (con o sin matriz fija) en JSON UTF-8."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _preset_to_dict(preset)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_preset(path: Path | str) -> StretchPreset:
    """Carga y valida un StretchPreset desde un archivo JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(
            f"El archivo de preset debe ser un objeto JSON, se recibio {type(data).__name__}."
        )

    if data.get("preset_schema_version") != PRESET_SCHEMA_VERSION:
        raise ValueError(
            f"preset_schema_version no soportada: {data.get('preset_schema_version')!r}."
        )

    cfg_data = data.get("config")
    if not isinstance(cfg_data, dict):
        raise TypeError("El preset debe contener un bloque 'config' tipo objeto.")

    raw_roi = cfg_data.get("roi")
    roi: ROI | None = None
    if raw_roi is not None:
        if not isinstance(raw_roi, (list, tuple)) or len(raw_roi) != 4:
            raise ValueError(f"ROI invalida en preset: {raw_roi!r}.")
        roi = (int(raw_roi[0]), int(raw_roi[1]), int(raw_roi[2]), int(raw_roi[3]))

    try:
        config = StretchConfig(
            colorspace=cfg_data["colorspace"],
            stats_mode=cfg_data["stats_mode"],
            solver=cfg_data["solver"],
            target_std=float(cfg_data["target_std"]),
            target_mean=(
                float(cfg_data["target_mean"]) if cfg_data.get("target_mean") is not None else None
            ),
            roi=roi,
            sample_fraction=float(cfg_data["sample_fraction"]),
            max_samples=(
                int(cfg_data["max_samples"]) if cfg_data.get("max_samples") is not None else None
            ),
            seed=int(cfg_data["seed"]),
            rank_tol=float(cfg_data["rank_tol"]),
        )
        name = str(data["name"])
        label = str(data["label"])
        description = str(data.get("description", ""))
    except KeyError as exc:
        raise ValueError(f"Falta un campo obligatorio en el preset: {exc}") from exc

    tf_data = data.get("transform")
    transform: StretchTransform | None = None
    if tf_data is not None:
        if not isinstance(tf_data, dict):
            raise TypeError("El bloque 'transform' del preset debe ser un objeto o null.")
        try:
            transform = StretchTransform(
                config=config,
                matrix=_extract_array(tf_data, "matrix", (3, 3)),
                mean_in=_extract_array(tf_data, "mean_in", (3,)),
                mean_out=_extract_array(tf_data, "mean_out", (3,)),
                std_in=_extract_array(tf_data, "std_in", (3,)),
                singular_values=_extract_array(tf_data, "singular_values", (3,)),
                effective_rank=int(tf_data["effective_rank"]),
                n_samples=int(tf_data["n_samples"]),
                fit_time_ms=float(tf_data.get("fit_time_ms", 0.0)),
            )
        except KeyError as exc:
            raise ValueError(f"Falta un campo obligatorio en 'transform': {exc}") from exc

    return StretchPreset(
        name=name,
        label=label,
        description=description,
        config=config,
        transform=transform,
    )