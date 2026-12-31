from __future__ import annotations

import hashlib
import io
import json
import tempfile
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from havi_dcs.core import (
    ROI,
    ColorSpace,
    DeviceMode,
    LocalStretchConfig,
    LocalStretchTransform,
    StatsMode,
    StretchConfig,
    StretchTransform,
    apply_local_stretch,
    apply_stretch,
    build_local_manifest,
    fit_local_stretch,
    fit_stretch,
    get_hardware_info,
    to_float32_rgb,
)
from havi_dcs.io import (
    RAW_EXTENSIONS,
    LoadedImage,
    RawDecodeConfig,
    build_manifest,
    manifest_to_transform,
    read_image,
    save_image,
)
from havi_dcs.lut import format_cube_lut, generate_lut_3d
from havi_dcs.presets import (
    StretchPreset,
    apply_preset,
    list_presets,
    load_preset,
)
from havi_dcs.viz import ContactSheetResult, build_contact_sheet

try:
    from streamlit_cropper import st_cropper
except ImportError:
    st_cropper = None

UPLOAD_TYPES: list[str] = sorted(
    ["jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp"]
    + [ext.lstrip(".") for ext in RAW_EXTENSIONS]
)


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    f32 = to_float32_rgb(image)
    return np.clip(f32 * 255.0, 0.0, 255.0).round().astype(np.uint8)


def _make_preview_rgb(image: np.ndarray, max_dim: int = 1000) -> tuple[np.ndarray, float]:
    rgb_f32 = to_float32_rgb(image)
    h, w = rgb_f32.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale >= 1.0:
        return rgb_f32, 1.0
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    resized = cv2.resize(rgb_f32, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32, copy=False), scale


def _scale_roi_to_preview(roi: ROI, scale: float, preview_shape: tuple[int, int]) -> ROI:
    ph, pw = preview_shape
    y0, y1, x0, x1 = roi
    sy0 = max(0, min(ph - 2, round(y0 * scale)))
    sx0 = max(0, min(pw - 2, round(x0 * scale)))
    sy1 = max(sy0 + 2, min(ph, round(y1 * scale)))
    sx1 = max(sx0 + 2, min(pw, round(x1 * scale)))
    return (sy0, sy1, sx0, sx1)


def _box_to_rois(
    box: dict[str, Any] | None,
    preview_shape: tuple[int, int],
    full_shape: tuple[int, int],
) -> tuple[ROI | None, ROI | None]:
    """Convierte el recuadro {left, top, width, height} de st_cropper a ROIs (preview, original)."""
    if not isinstance(box, dict):
        return None, None

    ph, pw = preview_shape
    fh, fw = full_shape

    left = float(box.get("left", 0))
    top = float(box.get("top", 0))
    bw = float(box.get("width", 0))
    bh = float(box.get("height", 0))

    px0 = max(0, min(pw - 1, round(left)))
    py0 = max(0, min(ph - 1, round(top)))
    px1 = max(px0, min(pw, round(left + bw)))
    py1 = max(py0, min(ph, round(top + bh)))

    if (py1 - py0) < 4 or (px1 - px0) < 4:
        return None, None

    prev_roi: ROI = (py0, py1, px0, px1)
    if (ph, pw) == (fh, fw):
        return prev_roi, prev_roi

    scale_y = fh / ph
    scale_x = fw / pw
    fy0 = max(0, min(fh - 4, round(py0 * scale_y)))
    fx0 = max(0, min(fw - 4, round(px0 * scale_x)))
    fy1 = max(fy0 + 4, min(fh, round(py1 * scale_y)))
    fx1 = max(fx0 + 4, min(fw, round(px1 * scale_x)))
    return prev_roi, (fy0, fy1, fx0, fx1)


def _draw_roi_box(rgb_u8: np.ndarray, roi: ROI) -> np.ndarray:
    canvas = rgb_u8.copy()
    y0, y1, x0, x1 = roi
    cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), (255, 220, 40), 3)
    return canvas


@st.cache_data(max_entries=2, show_spinner="Cargando imagen y corrigiendo orientacion EXIF...")
def _load_uploaded_image(
    file_bytes: bytes,
    filename: str,
    raw_linear: bool,
) -> tuple[LoadedImage, str]:
    """Escribe temporalmente los bytes subidos para leer con havi_dcs.io.read_image."""
    sha256 = hashlib.sha256(file_bytes).hexdigest()
    raw_cfg = (
        RawDecodeConfig(output_bps=16, gamma=(1.0, 1.0))
        if raw_linear
        else RawDecodeConfig(output_bps=16)
    )
    safe_name = Path(filename).name
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / safe_name
        tmp_path.write_bytes(file_bytes)
        loaded = read_image(tmp_path, raw_config=raw_cfg)
    return loaded, sha256


@st.cache_data(max_entries=2, show_spinner="Generando grilla comparativa...")
def _cached_contact_sheet(
    file_sha256: str,
    raw_linear: bool,
    preview_max_dim: int,
    roi: ROI | None,
    _image: np.ndarray,
) -> ContactSheetResult:
    """Cachea la grilla para no recalcular los 6 presets en cada interaccion."""
    _ = (file_sha256, raw_linear)
    return build_contact_sheet(
        _image,
        presets=list_presets(),
        preview_max_dim=preview_max_dim,
        cols=3,
        include_original=True,
        roi=roi,
    )


def _encode_image_bytes(
    image: np.ndarray,
    out_format: Literal["png", "tif", "jpg"],
    bit_depth: Literal[8, 16],
) -> bytes:
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = Path(tmp_dir) / f"export.{out_format}"
        save_image(image, out_path, bit_depth=bit_depth)
        return out_path.read_bytes()


def _build_export_package(
    *,
    enhanced_f32: np.ndarray,
    transform: StretchTransform,
    loaded: LoadedImage,
    original_filename: str,
    file_sha256: str,
    tag: str,
    apply_time_ms: float,
    out_format: Literal["png", "tif", "jpg"],
    bit_depth: Literal[8, 16],
    include_sha256: bool,
) -> dict[str, Any]:
    stem = Path(original_filename).stem
    img_name = f"{stem}_{tag}.{out_format}"
    json_name = f"{stem}_{tag}.json"
    zip_name = f"{stem}_{tag}_havi_dcs.zip"
    out_dtype = "uint16" if bit_depth == 16 else "uint8"

    img_bytes = _encode_image_bytes(enhanced_f32, out_format, bit_depth)
    manifest = build_manifest(
        transform=transform,
        image_shape=loaded.image.shape[:2],
        image_dtype=loaded.image.dtype,
        input_path=None,
        apply_time_ms=apply_time_ms,
        raw_decode=loaded.raw_decode,
        output_path=img_name,
        output_dtype=out_dtype,
        include_sha256=False,
    )
    manifest["input"]["filename"] = Path(original_filename).name
    manifest["input"]["sha256"] = file_sha256 if include_sha256 else None
    json_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    json_bytes = json_text.encode("utf-8")

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(img_name, img_bytes)
        zf.writestr(json_name, json_bytes)

    preview_f32, _ = _make_preview_rgb(enhanced_f32, max_dim=1100)
    return {
        "tag": tag,
        "img_name": img_name,
        "json_name": json_name,
        "zip_name": zip_name,
        "img_bytes": img_bytes,
        "json_bytes": json_bytes,
        "zip_bytes": zip_buf.getvalue(),
        "manifest": manifest,
        "preview_u8": _to_uint8_rgb(preview_f32),
        "apply_ms": apply_time_ms,
        "fit_ms": transform.fit_time_ms,
        "transform": transform,
    }


def _format_local_cli_command(
    filename: str,
    cfg: LocalStretchConfig,
    *,
    tile_size: int,
    out_format: Literal["png", "tif", "jpg"],
    bit_depth: Literal[8, 16],
    device: DeviceMode,
) -> str:
    gh, gw = cfg.grid_size
    max_gain_val = 0.0 if cfg.max_gain is None else cfg.max_gain
    return (
        f'havi-dcs local "{Path(filename).name}" '
        f"--colorspace {cfg.colorspace} --stats-mode {cfg.stats_mode} "
        f"--grid {gh} {gw} --window-scale {cfg.window_scale:.2f} "
        f"--target-std {cfg.target_std:.2f} --global-blend {cfg.global_blend:.2f} "
        f"--equalize-mean {cfg.equalize_mean:.2f} --max-gain {max_gain_val:.1f} "
        f"--tile-size {tile_size} --format {out_format} --bit-depth {bit_depth} "
        f"--device {device}"
    )


def _build_local_export_package(
    *,
    enhanced_f32: np.ndarray,
    transform: LocalStretchTransform,
    loaded: LoadedImage,
    original_filename: str,
    file_sha256: str,
    apply_time_ms: float,
    out_format: Literal["png", "tif", "jpg"],
    bit_depth: Literal[8, 16],
    include_sha256: bool,
    device: DeviceMode,
    tile_size: int,
) -> dict[str, Any]:
    gh, gw = transform.config.grid_size
    tag = f"ldcs_{transform.config.colorspace}_{gh}x{gw}"
    stem = Path(original_filename).stem
    img_name = f"{stem}_{tag}.{out_format}"
    json_name = f"{stem}_{tag}.json"
    zip_name = f"{stem}_{tag}_havi_dcs.zip"
    out_dtype = "uint16" if bit_depth == 16 else "uint8"

    img_bytes = _encode_image_bytes(enhanced_f32, out_format, bit_depth)
    manifest = build_local_manifest(
        transform=transform,
        image_dtype=loaded.image.dtype,
        input_path=None,
        apply_time_ms=apply_time_ms,
        raw_decode=loaded.raw_decode,
        output_path=img_name,
        output_dtype=out_dtype,
        device=device,
        tile_size=tile_size,
        out_of_core=False,
        include_sha256=False,
    )
    manifest["input"]["filename"] = Path(original_filename).name
    manifest["input"]["sha256"] = file_sha256 if include_sha256 else None
    json_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    json_bytes = json_text.encode("utf-8")

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(img_name, img_bytes)
        zf.writestr(json_name, json_bytes)

    preview_f32, _ = _make_preview_rgb(enhanced_f32, max_dim=1100)
    return {
        "tag": tag,
        "img_name": img_name,
        "json_name": json_name,
        "zip_name": zip_name,
        "img_bytes": img_bytes,
        "json_bytes": json_bytes,
        "zip_bytes": zip_buf.getvalue(),
        "manifest": manifest,
        "preview_u8": _to_uint8_rgb(preview_f32),
        "apply_ms": apply_time_ms,
        "fit_ms": transform.fit_time_ms,
        "transform": transform,
        "tile_size": tile_size,
        "device": device,
        "cli_cmd": _format_local_cli_command(
            original_filename,
            transform.config,
            tile_size=tile_size,
            out_format=out_format,
            bit_depth=bit_depth,
            device=device,
        ),
    }


def _preset_json_bytes(
    name: str,
    label: str,
    transform: StretchTransform,
) -> bytes:
    cfg_dict = asdict(transform.config)
    if cfg_dict["roi"] is not None:
        cfg_dict["roi"] = list(cfg_dict["roi"])
    payload = {
        "preset_schema_version": "1.0",
        "name": name,
        "label": label,
        "description": "Preset con matriz calibrada exportado desde UI v0 de havi-dcs.",
        "config": cfg_dict,
        "transform": {
            "matrix": transform.matrix.tolist(),
            "mean_in": transform.mean_in.tolist(),
            "mean_out": transform.mean_out.tolist(),
            "std_in": transform.std_in.tolist(),
            "singular_values": transform.singular_values.tolist(),
            "effective_rank": int(transform.effective_rank),
            "n_samples": int(transform.n_samples),
            "fit_time_ms": float(transform.fit_time_ms),
        },
    }
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _render_download_bar(pkg: dict[str, Any], key_prefix: str) -> None:
    mime_map = {"png": "image/png", "tif": "image/tiff", "jpg": "image/jpeg"}
    ext = Path(pkg["img_name"]).suffix.lstrip(".").lower()

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            f"Descargar imagen ({pkg['img_name']})",
            data=pkg["img_bytes"],
            file_name=pkg["img_name"],
            mime=mime_map.get(ext, "application/octet-stream"),
            key=f"{key_prefix}_dl_img",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "Descargar manifiesto (.json)",
            data=pkg["json_bytes"],
            file_name=pkg["json_name"],
            mime="application/json",
            key=f"{key_prefix}_dl_json",
            use_container_width=True,
        )
    with c3:
        st.download_button(
            "Descargar paquete (.zip)",
            data=pkg["zip_bytes"],
            file_name=pkg["zip_name"],
            mime="application/zip",
            key=f"{key_prefix}_dl_zip",
            use_container_width=True,
        )


def _render_traceability_panel(pkg: dict[str, Any], key_prefix: str) -> None:
    manifest = pkg["manifest"]
    tf: StretchTransform = pkg["transform"]
    with st.expander("Trazabilidad cientifica (Matriz 3x3, ROI y Manifiesto JSON v1.0)"):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fit (ms)", f"{pkg['fit_ms']:.1f}")
        m2.metric("Apply (ms)", f"{pkg['apply_ms']:.1f}")
        m3.metric("Rango efectivo", str(tf.effective_rank))
        m4.metric("Muestras", f"{tf.n_samples:,}")

        st.markdown("**Matriz de transformacion 3x3**")
        st.dataframe(
            np.round(tf.matrix, 4),
            use_container_width=True,
        )

        preset_name = f"calibrado_{pkg['tag']}"
        cube_lut = generate_lut_3d(
            tf,
            size=33,
            title=f"havi-dcs {pkg['tag']}",
            source_name=str(manifest["input"].get("filename") or ""),
        )
        cube_bytes = format_cube_lut(cube_lut).encode("utf-8")

        b1, b2 = st.columns(2)
        with b1:
            st.download_button(
                "Guardar esta matriz como preset reutilizable (.json)",
                data=_preset_json_bytes(preset_name, f"Calibrado ({pkg['tag']})", tf),
                file_name=f"{preset_name}.json",
                mime="application/json",
                key=f"{key_prefix}_dl_preset",
                use_container_width=True,
            )
        with b2:
            st.download_button(
                "Exportar LUT 3D para terreno (.cube, 33x33x33)",
                data=cube_bytes,
                file_name=f"{preset_name}_lut33.cube",
                mime="text/plain",
                key=f"{key_prefix}_dl_cube",
                use_container_width=True,
            )
        st.json(manifest, expanded=False)


def _render_local_traceability_panel(pkg: dict[str, Any]) -> None:
    manifest = pkg["manifest"]
    tf: LocalStretchTransform = pkg["transform"]
    gh, gw = tf.config.grid_size
    with st.expander(
        "Trazabilidad cientifica L-DCS (Grilla, Parametros y Manifiesto JSON v1.0-local)"
    ):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fit local (ms)", f"{pkg['fit_ms']:.1f}")
        m2.metric("Apply mosaico (ms)", f"{pkg['apply_ms']:.1f}")
        m3.metric("Grilla", f"{gh} x {gw} ({gh * gw} tiles)")
        m4.metric("Mosaico / Motor", f"{pkg['tile_size']} px / {pkg['device']}")

        st.markdown("**Comando CLI reproducible**")
        st.code(pkg["cli_cmd"], language="bash")
        st.json(manifest, expanded=False)


def _init_session_state(img_key: str, height: int, width: int) -> None:
    defaults: dict[str, Any] = {
        "cs_space": "ycbcr",
        "cs_mode": "covariance",
        "cs_solver": "qr_svd",
        "cs_std": 0.18,
        "active_preset_name": "ycbcr_cov",
        "roi_enabled": False,
        "roi_box_full": None,
        "roi_y": (round(height * 0.1), round(height * 0.9)),
        "roi_x": (round(width * 0.1), round(width * 0.9)),
        "grid_highres_pkg": None,
        "inspect_highres_pkg": None,
        "local_space": "ycbcr",
        "local_mode": "covariance",
        "local_grid_h": 8,
        "local_grid_w": 8,
        "local_std": 0.18,
        "local_window_scale": 1.5,
        "local_global_blend": 0.15,
        "local_equalize_mean": 0.5,
        "local_max_gain": 15.0,
        "local_tile_size": 1024,
        "local_highres_pkg": None,
    }
    if st.session_state.get("active_img_key") != img_key:
        st.session_state["active_img_key"] = img_key
        for key, value in defaults.items():
            st.session_state[key] = value
    else:
        for key, value in defaults.items():
            st.session_state.setdefault(key, value)


def _select_preset_callback(preset: StretchPreset) -> None:
    st.session_state["cs_space"] = preset.config.colorspace
    st.session_state["cs_mode"] = preset.config.stats_mode
    st.session_state["cs_solver"] = preset.config.solver
    st.session_state["cs_std"] = float(preset.config.target_std)
    st.session_state["active_preset_name"] = preset.name


def _on_colorspace_change() -> None:
    space: ColorSpace = st.session_state["cs_space"]
    if space == "lab":
        st.session_state["cs_std"] = 18.0
    elif space == "ycbcr":
        st.session_state["cs_std"] = 0.18
    else:
        st.session_state["cs_std"] = 0.20
    st.session_state["active_preset_name"] = f"{space}_custom"


def _on_local_colorspace_change() -> None:
    space: ColorSpace = st.session_state["local_space"]
    if space == "lab":
        st.session_state["local_std"] = 18.0
    elif space == "ycbcr":
        st.session_state["local_std"] = 0.18
    else:
        st.session_state["local_std"] = 0.20


def _parse_uploaded_json(raw_bytes: bytes) -> tuple[str, StretchTransform | None, StretchConfig]:
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise TypeError("El archivo JSON debe ser un objeto.")

    if "schema_version" in data:
        tf = manifest_to_transform(data)
        return "Manifiesto JSON v1.0 (matriz fija)", tf, tf.config

    if "preset_schema_version" in data:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "preset.json"
            tmp_path.write_bytes(raw_bytes)
            preset = load_preset(tmp_path)
        mode_desc = (
            f"Preset '{preset.label}' (matriz fija)"
            if preset.transform is not None
            else f"Preset '{preset.label}' (adaptativo)"
        )
        return mode_desc, preset.transform, preset.config

    raise ValueError("El JSON no corresponde a un manifiesto v1.0 ni a un preset de havi-dcs.")


def main() -> None:
    st.set_page_config(
        page_title="havi-dcs | Realce Reproducible (v0.1)",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("havi-dcs — Realce por Decorrelacion (UI v0.1)")
    st.caption(
        "Prototipo interactivo del Proyecto HAVI: grillas rapidas, seleccion visual de ROI, "
        "realce local sin costuras (L-DCS), soporte RAW/TIFF 16-bit y trazabilidad JSON."
    )

    with st.sidebar:
        st.header("Configuracion general")
        hw = get_hardware_info()
        if hw.cuda_available:
            st.success(f"**GPU detectada:** {hw.gpu_name}")
            selected_device: DeviceMode = st.radio(
                "Motor de render en alta resolucion",
                options=["auto", "cuda", "cpu"],
                index=0,
                horizontal=True,
                help="La vista previa corre en CPU; la GPU acelera el render completo.",
            )
        else:
            selected_device = "cpu"
            detail = (
                "PyTorch instalado sin GPU CUDA"
                if hw.torch_installed
                else "PyTorch/CUDA no instalado"
            )
            st.info(f"**Motor:** CPU (NumPy) — {detail}")

        st.subheader("Exportacion")
        out_format: Literal["png", "tif", "jpg"] = st.selectbox(
            "Formato de salida",
            options=["png", "tif", "jpg"],
            index=0,
            help="Usa TIFF o PNG para conservar 16 bits sin perdida.",
        )
        if out_format == "jpg":
            bit_depth: Literal[8, 16] = 8
            st.caption("JPEG exporta siempre en 8 bits.")
        else:
            bit_depth = st.radio(
                "Profundidad de bits",
                options=[8, 16],
                index=0,
                horizontal=True,
            )

        include_sha256 = st.checkbox(
            "Incluir hash SHA-256 en JSON",
            value=True,
            help="Asegura integridad exacta del archivo original.",
        )
        raw_linear = st.checkbox(
            "Revelado RAW lineal (gamma 1.0)",
            value=False,
            help="Solo aplica al cargar archivos RAW de camara.",
        )
        preview_dim = st.slider(
            "Resolucion de vista previa (px)",
            min_value=400,
            max_value=1000,
            value=650,
            step=50,
            help="Afecta velocidad de la grilla y del ajuste en vivo; no afecta la alta resolucion.",
        )

    uploaded = st.file_uploader(
        "Arrastra una fotografia arqueologica aqui (JPG, PNG, TIFF 8/16-bit o RAW)",
        type=UPLOAD_TYPES,
    )

    if uploaded is None:
        st.info(
            "Sube una imagen arriba para comenzar. Luego podras explorar los 6 presets en la "
            "**Grilla rapida**, dibujar una **ROI lado a lado** o aplicar **Realce Local (L-DCS)**."
        )
        return

    file_bytes = uploaded.getvalue()
    try:
        loaded, file_sha256 = _load_uploaded_image(file_bytes, uploaded.name, raw_linear)
    except (ValueError, TypeError, OSError) as exc:
        st.error(f"No se pudo leer la imagen '{uploaded.name}': {exc}")
        return

    height, width = loaded.image.shape[:2]
    mp = (height * width) / 1_000_000.0
    img_key = f"{file_sha256}:{raw_linear}"
    _init_session_state(img_key, height, width)

    with st.sidebar:
        st.divider()
        st.subheader("Imagen cargada")
        st.write(f"**Archivo:** `{uploaded.name}`")
        st.write(f"**Resolucion:** {width} x {height} ({mp:.2f} MP)")
        st.write(f"**Formato / dtype:** `{loaded.source_format}` / `{loaded.image.dtype}`")

    tab_grid, tab_inspect, tab_local = st.tabs(
        [
            "1. Grilla rapida (Contact Sheet)",
            "2. Inspeccion lado a lado y ROI",
            "3. Realce Local (L-DCS)",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: GRILLA RAPIDA + CLIC PARA RENDER EN ALTA RESOLUCION
    # ------------------------------------------------------------------
    with tab_grid:
        saved_roi: ROI | None = st.session_state.get("roi_box_full")
        can_use_grid_roi = bool(st.session_state["roi_enabled"] and saved_roi is not None)
        use_roi_in_grid = st.checkbox(
            "Aplicar la ROI dibujada en la Pestana 2 tambien a la grilla",
            value=False,
            disabled=not can_use_grid_roi,
        )
        grid_roi: ROI | None = saved_roi if (use_roi_in_grid and can_use_grid_roi) else None

        cs_res = _cached_contact_sheet(
            file_sha256,
            raw_linear,
            preview_dim,
            grid_roi,
            loaded.image,
        )

        hdr_l, hdr_r = st.columns([3, 1])
        with hdr_l:
            st.caption(
                f"6 presets evaluados en vista previa ({cs_res.original_preview.shape[1]}x"
                f"{cs_res.original_preview.shape[0]}) en **{cs_res.total_time_ms:.1f} ms**. "
                "Haz clic en cualquier preset para renderizarlo en alta resolucion."
            )
        with hdr_r:
            cs_bytes = _encode_image_bytes(cs_res.grid, "jpg", 8)
            st.download_button(
                "Descargar grilla completa (.jpg)",
                data=cs_bytes,
                file_name=f"{Path(uploaded.name).stem}_contact_sheet.jpg",
                mime="image/jpeg",
                use_container_width=True,
            )

        cols_per_row = 3
        all_cards: list[tuple[str, str, np.ndarray, StretchPreset | None]] = [
            (
                "Original",
                f"{width}x{height} ({mp:.2f} MP)",
                (
                    _draw_roi_box(
                        cs_res.original_preview,
                        _scale_roi_to_preview(
                            grid_roi,
                            cs_res.preview_scale,
                            cs_res.original_preview.shape[:2],
                        ),
                    )
                    if grid_roi is not None
                    else cs_res.original_preview
                ),
                None,
            )
        ]
        for item in cs_res.items:
            all_cards.append(
                (
                    item.preset.label,
                    f"{item.preset.description} ({item.elapsed_ms:.1f} ms)",
                    item.preview_rgb,
                    item.preset,
                )
            )

        for start in range(0, len(all_cards), cols_per_row):
            row_cols = st.columns(cols_per_row)
            for col_idx, card in enumerate(all_cards[start : start + cols_per_row]):
                title, desc, thumb, preset_obj = card
                with row_cols[col_idx]:
                    st.image(thumb, caption=f"{title} — {desc}", use_container_width=True)
                    if preset_obj is not None and st.button(
                        f"Renderizar {preset_obj.label} en alta",
                        key=f"btn_hi_{preset_obj.name}",
                        use_container_width=True,
                    ):
                        with st.spinner(f"Procesando {preset_obj.label} en {mp:.2f} MP..."):
                            t0 = time.perf_counter()
                            enhanced_hi, tf_hi = apply_preset(
                                loaded.image,
                                preset_obj,
                                roi=grid_roi,
                                device=selected_device,
                            )
                            total_ms = (time.perf_counter() - t0) * 1000.0
                            apply_ms = max(0.0, total_ms - tf_hi.fit_time_ms)
                            st.session_state["grid_highres_pkg"] = _build_export_package(
                                enhanced_f32=enhanced_hi,
                                transform=tf_hi,
                                loaded=loaded,
                                original_filename=uploaded.name,
                                file_sha256=file_sha256,
                                tag=preset_obj.name,
                                apply_time_ms=apply_ms,
                                out_format=out_format,
                                bit_depth=bit_depth,
                                include_sha256=include_sha256,
                            )

        if st.session_state["grid_highres_pkg"] is not None:
            pkg = st.session_state["grid_highres_pkg"]
            st.divider()
            st.subheader(f"Render en alta resolucion listo: `{pkg['tag']}`")
            _render_download_bar(pkg, key_prefix="grid_hi")
            st.image(
                pkg["preview_u8"],
                caption=(
                    f"Salida completa ({width}x{height}) | "
                    f"fit={pkg['fit_ms']:.1f} ms, apply={pkg['apply_ms']:.1f} ms"
                ),
                use_container_width=True,
            )
            _render_traceability_panel(pkg, key_prefix="grid_hi")

    # ------------------------------------------------------------------
    # TAB 2: INSPECCION LADO A LADO, ROI VISUAL Y REPLICACION DESDE JSON
    # ------------------------------------------------------------------
    with tab_inspect:
        source_mode = st.radio(
            "Modo de realce",
            options=["Presets y ajuste interactivo", "Reaplicar matriz desde JSON previo"],
            horizontal=True,
        )

        fixed_transform: StretchTransform | None = None
        custom_config: StretchConfig | None = None
        active_tag: str = st.session_state["active_preset_name"]
        roi_enabled = False
        space: ColorSpace = st.session_state["cs_space"]
        stats_mode: StatsMode = st.session_state["cs_mode"]
        solver: Literal["qr_svd", "svd"] = st.session_state["cs_solver"]
        target_std = float(st.session_state["cs_std"])
        can_render_inspect = True

        if source_mode == "Presets y ajuste interactivo":
            st.markdown("**Presets rapidos**")
            presets_list = list_presets()
            btn_cols = st.columns(len(presets_list))
            for idx, preset in enumerate(presets_list):
                btn_cols[idx].button(
                    preset.label,
                    key=f"quick_{preset.name}",
                    on_click=_select_preset_callback,
                    args=(preset,),
                    use_container_width=True,
                )

            c_sp, c_md, c_sv, c_std = st.columns([1, 1, 1, 1.5])
            with c_sp:
                space = st.selectbox(
                    "Espacio de color",
                    options=["rgb", "ycbcr", "lab"],
                    key="cs_space",
                    on_change=_on_colorspace_change,
                )
            with c_md:
                stats_mode = st.selectbox(
                    "Estadistica",
                    options=["covariance", "correlation"],
                    key="cs_mode",
                )
            with c_sv:
                solver = st.selectbox(
                    "Solver",
                    options=["qr_svd", "svd"],
                    key="cs_solver",
                )
            with c_std:
                if space == "lab":
                    std_min, std_max, std_step = 5.0, 35.0, 1.0
                else:
                    std_min, std_max, std_step = 0.05, 0.35, 0.01
                clamped_std = min(std_max, max(std_min, float(st.session_state["cs_std"])))
                st.session_state["cs_std"] = clamped_std
                target_std = st.slider(
                    "Intensidad (target_std)",
                    min_value=std_min,
                    max_value=std_max,
                    step=std_step,
                    key="cs_std",
                )

            roi_enabled = st.checkbox(
                "Activar recorte ROI (dibuja el recuadro amarillo directo sobre la imagen original)",
                key="roi_enabled",
            )
            if not roi_enabled:
                st.session_state["roi_box_full"] = None
        else:
            json_file = st.file_uploader(
                "Sube un manifiesto JSON v1.0 o un preset guardado (.json)",
                type=["json"],
                key="json_reapply_uploader",
            )
            if json_file is None:
                st.info("Carga un archivo `.json` para reaplicar su matriz exacta a esta foto.")
                can_render_inspect = False
            else:
                try:
                    desc, fixed_transform, custom_config = _parse_uploaded_json(
                        json_file.getvalue()
                    )
                    st.success(f"Cargado correctamente: **{desc}**")
                    active_tag = f"reaplicado_{Path(json_file.name).stem}"
                except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                    st.error(f"Archivo JSON invalido: {exc}")
                    can_render_inspect = False

        if can_render_inspect:
            preview_f32, scale = _make_preview_rgb(loaded.image, max_dim=preview_dim)
            orig_u8 = _to_uint8_rgb(preview_f32)
            prev_roi: ROI | None = None
            active_roi: ROI | None = None

            col_l, col_r = st.columns(2)
            with col_l:
                if source_mode == "Presets y ajuste interactivo" and roi_enabled:
                    if st_cropper is not None:
                        st.caption(
                            "Original — arrastra el recuadro amarillo o sus bordes para definir ROI"
                        )
                        box = st_cropper(
                            Image.fromarray(orig_u8),
                            realtime_update=True,
                            box_color="#FFDC28",
                            aspect_ratio=None,
                            return_type="box",
                            key=f"roi_cropper_{img_key}_{preview_dim}",
                        )
                        prev_roi, active_roi = _box_to_rois(
                            box,
                            preview_f32.shape[:2],
                            (height, width),
                        )
                        if active_roi is None:
                            st.warning("Ajusta el recuadro a al menos 4x4 pixeles.")
                        else:
                            st.session_state["roi_box_full"] = active_roi
                    else:
                        st.info(
                            "Instala `streamlit-cropper` para seleccionar la ROI con el mouse "
                            "(usando sliders como respaldo)."
                        )
                        ry0, ry1 = st.slider("ROI Vertical (y0, y1)", 0, height, key="roi_y")
                        rx0, rx1 = st.slider("ROI Horizontal (x0, x1)", 0, width, key="roi_x")
                        if ry1 - ry0 < 4 or rx1 - rx0 < 4:
                            st.warning("La ROI debe tener al menos 4 pixeles de alto y ancho.")
                        else:
                            active_roi = (ry0, ry1, rx0, rx1)
                            st.session_state["roi_box_full"] = active_roi
                            prev_roi = _scale_roi_to_preview(
                                active_roi,
                                scale,
                                preview_f32.shape[:2],
                            )
                        orig_display = (
                            _draw_roi_box(orig_u8, prev_roi) if prev_roi is not None else orig_u8
                        )
                        st.image(orig_display, caption="Original (con ROI)", use_container_width=True)
                else:
                    orig_display = orig_u8
                    has_cfg_roi = (
                        fixed_transform is None
                        and custom_config is not None
                        and custom_config.roi is not None
                    )
                    if has_cfg_roi and custom_config is not None and custom_config.roi is not None:
                        prev_roi = _scale_roi_to_preview(
                            custom_config.roi,
                            scale,
                            preview_f32.shape[:2],
                        )
                        orig_display = _draw_roi_box(orig_u8, prev_roi)
                    st.image(orig_display, caption="Original", use_container_width=True)

            if source_mode == "Presets y ajuste interactivo":
                custom_config = StretchConfig(
                    colorspace=space,
                    stats_mode=stats_mode,
                    solver=solver,
                    target_std=float(target_std),
                    roi=active_roi,
                    sample_fraction=1.0,
                    max_samples=100_000,
                )
                active_tag = f"{space}_{stats_mode}" + ("_roi" if active_roi is not None else "")

            if fixed_transform is not None:
                t0 = time.perf_counter()
                prev_out = apply_stretch(preview_f32, fixed_transform)
                prev_ms = (time.perf_counter() - t0) * 1000.0
                prev_tf = fixed_transform
            else:
                assert custom_config is not None
                prev_cfg = StretchConfig(
                    colorspace=custom_config.colorspace,
                    stats_mode=custom_config.stats_mode,
                    solver=custom_config.solver,
                    target_std=custom_config.target_std,
                    target_mean=custom_config.target_mean,
                    roi=prev_roi,
                    sample_fraction=custom_config.sample_fraction,
                    max_samples=custom_config.max_samples,
                    seed=custom_config.seed,
                    rank_tol=custom_config.rank_tol,
                )
                t0 = time.perf_counter()
                prev_tf = fit_stretch(preview_f32, prev_cfg)
                prev_out = apply_stretch(preview_f32, prev_tf)
                prev_ms = (time.perf_counter() - t0) * 1000.0

            with col_r:
                st.image(
                    _to_uint8_rgb(prev_out),
                    caption=f"Vista previa realzada ({prev_ms:.1f} ms | {prev_tf.config.colorspace})",
                    use_container_width=True,
                )

            if roi_enabled and active_roi is not None:
                ry0, ry1, rx0, rx1 = active_roi
                st.caption(
                    f"ROI activa (original): {rx1 - rx0} x {ry1 - ry0} px | "
                    f"Coordenadas CLI reproducibles: `--roi {ry0} {ry1} {rx0} {rx1}`"
                )

            if st.button(
                f"Aplicar a alta resolucion ({width}x{height}) y preparar descarga",
                type="primary",
                use_container_width=True,
            ):
                with st.spinner(f"Procesando imagen completa ({mp:.2f} MP)..."):
                    if fixed_transform is not None:
                        tf_full = fixed_transform
                        t0 = time.perf_counter()
                        out_full = apply_stretch(loaded.image, tf_full, device=selected_device)
                        apply_ms = (time.perf_counter() - t0) * 1000.0
                    else:
                        assert custom_config is not None
                        tf_full = fit_stretch(loaded.image, custom_config)
                        t0 = time.perf_counter()
                        out_full = apply_stretch(loaded.image, tf_full, device=selected_device)
                        apply_ms = (time.perf_counter() - t0) * 1000.0

                    st.session_state["inspect_highres_pkg"] = _build_export_package(
                        enhanced_f32=out_full,
                        transform=tf_full,
                        loaded=loaded,
                        original_filename=uploaded.name,
                        file_sha256=file_sha256,
                        tag=active_tag,
                        apply_time_ms=apply_ms,
                        out_format=out_format,
                        bit_depth=bit_depth,
                        include_sha256=include_sha256,
                    )

            if st.session_state["inspect_highres_pkg"] is not None:
                pkg = st.session_state["inspect_highres_pkg"]
                st.divider()
                st.success(
                    f"Imagen en alta resolucion lista (`{pkg['img_name']}` | "
                    f"fit={pkg['fit_ms']:.1f} ms, apply={pkg['apply_ms']:.1f} ms)"
                )
                _render_download_bar(pkg, key_prefix="inspect_hi")
                _render_traceability_panel(pkg, key_prefix="inspect_hi")

    # ------------------------------------------------------------------
    # TAB 3: REALCE LOCAL SIN COSTURAS (L-DCS) PARA SOMBRAS E ILUMINACION IRREGULAR
    # ------------------------------------------------------------------
    with tab_local:
        st.caption(
            "Realce local por ventanas solapadas con interpolacion bilineal de campos afines "
            "(estilo CLAHE en 3D sin bordes de bloque). Recomendado para paneles con sombras "
            "parciales, iluminacion irregular u ortomosaicos extensos."
        )

        lc1, lc2, lc3, lc4, lc5 = st.columns([1, 1, 0.9, 0.9, 1.4])
        with lc1:
            l_space: ColorSpace = st.selectbox(
                "Espacio de color",
                options=["ycbcr", "lab", "rgb"],
                key="local_space",
                on_change=_on_local_colorspace_change,
            )
        with lc2:
            l_mode: StatsMode = st.selectbox(
                "Estadistica local",
                options=["covariance", "correlation"],
                key="local_mode",
            )
        with lc3:
            l_gh = int(
                st.number_input(
                    "Filas grilla",
                    min_value=2,
                    max_value=16,
                    step=1,
                    key="local_grid_h",
                )
            )
        with lc4:
            l_gw = int(
                st.number_input(
                    "Cols grilla",
                    min_value=2,
                    max_value=16,
                    step=1,
                    key="local_grid_w",
                )
            )
        with lc5:
            if l_space == "lab":
                l_min, l_max, l_step = 5.0, 35.0, 1.0
            else:
                l_min, l_max, l_step = 0.05, 0.35, 0.01
            st.session_state["local_std"] = min(
                l_max,
                max(l_min, float(st.session_state["local_std"])),
            )
            l_std = float(
                st.slider(
                    "Intensidad local (target_std)",
                    min_value=l_min,
                    max_value=l_max,
                    step=l_step,
                    key="local_std",
                )
            )

        with st.expander("Ajustes de solapamiento, sombras y mosaicos", expanded=False):
            ac1, ac2, ac3, ac4, ac5 = st.columns(5)
            with ac1:
                l_win_scale = float(
                    st.slider(
                        "Solapamiento (window_scale)",
                        min_value=1.0,
                        max_value=2.5,
                        step=0.1,
                        key="local_window_scale",
                        help="1.5 agrega 50% de contexto vecino a cada celda.",
                    )
                )
            with ac2:
                l_blend = float(
                    st.slider(
                        "Mezcla global (global_blend)",
                        min_value=0.0,
                        max_value=1.0,
                        step=0.05,
                        key="local_global_blend",
                        help="Regulariza la covarianza local hacia la global.",
                    )
                )
            with ac3:
                l_eq_mean = float(
                    st.slider(
                        "Compensar sombras (equalize_mean)",
                        min_value=0.0,
                        max_value=1.0,
                        step=0.05,
                        key="local_equalize_mean",
                        help="Acerca la luminosidad de zonas oscuras a la media global.",
                    )
                )
            with ac4:
                l_max_gain_raw = float(
                    st.slider(
                        "Tope ganancia (max_gain)",
                        min_value=0.0,
                        max_value=30.0,
                        step=1.0,
                        key="local_max_gain",
                        help="Evita amplificar ruido en zonas planas; 0 desactiva el limite.",
                    )
                )
            with ac5:
                l_tile_size = int(
                    st.selectbox(
                        "Mosaico 2D (px)",
                        options=[512, 1024, 2048],
                        key="local_tile_size",
                        help="Controla la RAM auxiliar durante el render completo.",
                    )
                )

        local_cfg = LocalStretchConfig(
            colorspace=l_space,
            stats_mode=l_mode,
            grid_size=(l_gh, l_gw),
            window_scale=l_win_scale,
            target_std=l_std,
            global_blend=l_blend,
            equalize_mean=l_eq_mean,
            max_gain=l_max_gain_raw if l_max_gain_raw > 0.0 else None,
        )

        compare_ref = st.radio(
            "Comparar L-DCS contra",
            options=["Original", "DCS Global (mismo espacio y target_std)"],
            horizontal=True,
            key="local_compare_ref",
        )

        l_preview_f32, _ = _make_preview_rgb(loaded.image, max_dim=preview_dim)
        if compare_ref == "Original":
            ref_u8 = _to_uint8_rgb(l_preview_f32)
            ref_caption = f"Original ({width}x{height})"
        else:
            ref_cfg = StretchConfig(
                colorspace=l_space,
                stats_mode=l_mode,
                solver="qr_svd",
                target_std=l_std,
                sample_fraction=1.0,
                max_samples=100_000,
            )
            t0_ref = time.perf_counter()
            tf_ref = fit_stretch(l_preview_f32, ref_cfg)
            ref_out = apply_stretch(l_preview_f32, tf_ref)
            ref_ms = (time.perf_counter() - t0_ref) * 1000.0
            ref_u8 = _to_uint8_rgb(ref_out)
            ref_caption = f"DCS Global ({l_space}/{l_mode} | {ref_ms:.1f} ms)"

        t0_loc = time.perf_counter()
        prev_local_tf = fit_local_stretch(l_preview_f32, local_cfg)
        prev_local_out = apply_local_stretch(
            l_preview_f32,
            prev_local_tf,
            device="cpu",
            tile_size=min(l_tile_size, 512),
        )
        prev_local_ms = (time.perf_counter() - t0_loc) * 1000.0

        lcol_l, lcol_r = st.columns(2)
        with lcol_l:
            st.image(ref_u8, caption=ref_caption, use_container_width=True)
        with lcol_r:
            st.image(
                _to_uint8_rgb(prev_local_out),
                caption=(
                    f"L-DCS {l_gh}x{l_gw} sin costuras "
                    f"({prev_local_ms:.1f} ms | fit={prev_local_tf.fit_time_ms:.1f} ms)"
                ),
                use_container_width=True,
            )

        cli_preview_cmd = _format_local_cli_command(
            uploaded.name,
            local_cfg,
            tile_size=l_tile_size,
            out_format=out_format,
            bit_depth=bit_depth,
            device=selected_device,
        )
        st.caption(
            f"CLI equivalente: `{cli_preview_cmd}` "
            "(para ortomosaicos TIFF muy pesados agrega `--format tif --out-of-core`)."
        )

        if st.button(
            f"Aplicar L-DCS {l_gh}x{l_gw} a alta resolucion ({width}x{height}) y preparar descarga",
            type="primary",
            use_container_width=True,
            key="btn_local_hi",
        ):
            with st.spinner(
                f"Procesando L-DCS {l_gh}x{l_gw} en {mp:.2f} MP (motor: {selected_device})..."
            ):
                tf_local_full = fit_local_stretch(loaded.image, local_cfg)
                t0 = time.perf_counter()
                out_local_full = apply_local_stretch(
                    loaded.image,
                    tf_local_full,
                    device=selected_device,
                    tile_size=l_tile_size,
                )
                apply_local_ms = (time.perf_counter() - t0) * 1000.0

                st.session_state["local_highres_pkg"] = _build_local_export_package(
                    enhanced_f32=out_local_full,
                    transform=tf_local_full,
                    loaded=loaded,
                    original_filename=uploaded.name,
                    file_sha256=file_sha256,
                    apply_time_ms=apply_local_ms,
                    out_format=out_format,
                    bit_depth=bit_depth,
                    include_sha256=include_sha256,
                    device=selected_device,
                    tile_size=l_tile_size,
                )

        if st.session_state["local_highres_pkg"] is not None:
            lpkg = st.session_state["local_highres_pkg"]
            st.divider()
            st.success(
                f"L-DCS en alta resolucion listo (`{lpkg['img_name']}` | "
                f"fit={lpkg['fit_ms']:.1f} ms, apply={lpkg['apply_ms']:.1f} ms)"
            )
            _render_download_bar(lpkg, key_prefix="local_hi")
            _render_local_traceability_panel(lpkg)


if __name__ == "__main__":
    main()