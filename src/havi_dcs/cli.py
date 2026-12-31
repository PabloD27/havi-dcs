from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import tifffile

from havi_dcs.core import (
    ROI,
    ColorSpace,
    DeviceMode,
    LocalStretchConfig,
    StretchTransform,
    apply_local_stretch,
    build_local_manifest,
    fit_local_stretch,
    fit_stretch,
    process_large_tiff_ldcs,
    resolve_device,
)
from havi_dcs.io import (
    RAW_EXTENSIONS,
    TIFF_EXTENSIONS,
    RawDecodeConfig,
    build_manifest,
    manifest_to_transform,
    read_image,
    save_image,
    save_manifest,
)
from havi_dcs.lut import DEFAULT_LUT_SIZE, generate_lut_3d, write_cube_lut
from havi_dcs.presets import (
    StretchPreset,
    apply_preset,
    get_preset,
    list_presets,
    load_preset,
)
from havi_dcs.viz import build_contact_sheet

SUPPORTED_INPUT_EXTENSIONS: frozenset[str] = (
    RAW_EXTENSIONS | TIFF_EXTENSIONS | {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
)

DEFAULT_LOCAL_TARGET_STD: dict[ColorSpace, float] = {
    "rgb": 0.20,
    "ycbcr": 0.18,
    "lab": 18.0,
}


@dataclass
class BatchSummary:
    """Resumen cuantitativo de una ejecucion por lotes."""

    total_files: int = 0
    processed_outputs: int = 0
    skipped_outputs: int = 0
    contact_sheets_written: int = 0
    failed_files: list[dict[str, str]] | None = None

    def __post_init__(self) -> None:
        if self.failed_files is None:
            self.failed_files = []


def _emit(message: str, *, err: bool = False) -> None:
    stream = sys.stderr if err else sys.stdout
    stream.write(f"{message}\n")


def discover_images(input_path: Path, *, recursive: bool = False) -> list[Path]:
    """Encuentra una imagen individual o todas las imagenes soportadas en una carpeta."""
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"La ruta de entrada no existe: {input_path}")

    iterator = input_path.rglob("*") if recursive else input_path.iterdir()
    found = [
        p
        for p in iterator
        if p.is_file() and p.suffix.lower() in SUPPORTED_INPUT_EXTENSIONS
    ]
    return sorted(found)


def resolve_presets(specs: Sequence[str]) -> list[StretchPreset]:
    """Resuelve nombres integrados, 'all' o rutas a archivos .json de presets."""
    resolved: list[StretchPreset] = []
    seen_names: set[str] = set()

    for raw_spec in specs:
        spec = raw_spec.strip()
        if spec.lower() == "all":
            candidates = list_presets()
        elif Path(spec).is_file():
            candidates = [load_preset(spec)]
        else:
            candidates = [get_preset(spec)]

        for preset in candidates:
            if preset.name not in seen_names:
                resolved.append(preset)
                seen_names.add(preset.name)

    return resolved


def run_batch(
    input_path: Path,
    output_dir: Path,
    *,
    presets: Sequence[StretchPreset],
    out_format: Literal["png", "tif", "jpg"] = "png",
    bit_depth: Literal[8, 16] = 8,
    roi: ROI | None = None,
    raw_config: RawDecodeConfig | None = None,
    contact_sheet: bool = False,
    only_contact_sheet: bool = False,
    preview_max_dim: int = 700,
    include_sha256: bool = True,
    resume: bool = False,
    recursive: bool = False,
    device: DeviceMode = "cpu",
) -> BatchSummary:
    """Procesa por lotes una imagen o carpeta con tolerancia a fallos y soporte --resume."""
    if out_format == "jpg" and bit_depth != 8:
        raise ValueError(
            "El formato 'jpg' solo soporta --bit-depth 8. Usa 'tif' o 'png' para 16 bits."
        )

    effective_device = resolve_device(device)
    images = discover_images(input_path, recursive=recursive)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = BatchSummary(total_files=len(images))

    if not images:
        _emit(f"No se encontraron imagenes soportadas en: {input_path}")
        return summary

    base_dir = input_path if input_path.is_dir() else input_path.parent
    out_dtype = "uint16" if bit_depth == 16 else "uint8"

    for idx, img_path in enumerate(images, start=1):
        rel_parent = img_path.parent.relative_to(base_dir)
        target_dir = output_dir / rel_parent
        stem = img_path.stem

        cs_path = target_dir / f"{stem}_contact_sheet.jpg"
        need_cs = (contact_sheet or only_contact_sheet) and not (resume and cs_path.is_file())

        pending_presets: list[tuple[StretchPreset, Path, Path]] = []
        if not only_contact_sheet:
            for preset in presets:
                img_out = target_dir / f"{stem}_{preset.name}.{out_format}"
                json_out = target_dir / f"{stem}_{preset.name}.json"
                if resume and img_out.is_file() and json_out.is_file():
                    summary.skipped_outputs += 1
                else:
                    pending_presets.append((preset, img_out, json_out))

        if not need_cs and not pending_presets:
            _emit(f"[{idx}/{len(images)}] Saltado (--resume): {img_path.name}")
            continue

        try:
            loaded = read_image(img_path, raw_config=raw_config)

            if need_cs:
                cs_res = build_contact_sheet(
                    loaded.image,
                    presets=presets,
                    preview_max_dim=preview_max_dim,
                    roi=roi,
                )
                save_image(cs_res.grid, cs_path, bit_depth=8)
                summary.contact_sheets_written += 1

            for preset, img_out, json_out in pending_presets:
                t0 = time.perf_counter()
                enhanced, tf = apply_preset(
                    loaded.image,
                    preset,
                    roi=roi,
                    device=effective_device,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                apply_ms = (
                    elapsed_ms
                    if preset.transform is not None
                    else max(0.0, elapsed_ms - tf.fit_time_ms)
                )

                save_image(enhanced, img_out, bit_depth=bit_depth)
                manifest = build_manifest(
                    transform=tf,
                    image_shape=loaded.image.shape[:2],
                    image_dtype=loaded.image.dtype,
                    input_path=img_path,
                    apply_time_ms=apply_ms,
                    raw_decode=loaded.raw_decode,
                    output_path=img_out,
                    output_dtype=out_dtype,
                    include_sha256=include_sha256,
                )
                save_manifest(manifest, json_out)
                summary.processed_outputs += 1

            _emit(f"[{idx}/{len(images)}] OK: {img_path.name}")

        except Exception as exc:  # noqa: BLE001
            assert summary.failed_files is not None
            summary.failed_files.append({"file": str(img_path.name), "error": str(exc)})
            _emit(f"[{idx}/{len(images)}] ERROR en {img_path.name}: {exc}", err=True)

    if summary.failed_files:
        error_log = output_dir / "batch_errors.json"
        error_log.write_text(
            json.dumps(summary.failed_files, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _emit(f"Registro de errores guardado en: {error_log}", err=True)

    _emit(
        f"Resumen: archivos={summary.total_files} | salidas={summary.processed_outputs} | "
        f"saltados={summary.skipped_outputs} | grillas={summary.contact_sheets_written} | "
        f"errores={len(summary.failed_files or [])}"
    )
    return summary


def run_local_batch(
    input_path: Path,
    output_dir: Path,
    *,
    config: LocalStretchConfig,
    out_format: Literal["png", "tif", "jpg"] = "png",
    bit_depth: Literal[8, 16] = 8,
    raw_config: RawDecodeConfig | None = None,
    tile_size: int = 1024,
    out_of_core: bool = False,
    include_sha256: bool = True,
    resume: bool = False,
    recursive: bool = False,
    device: DeviceMode = "cpu",
) -> BatchSummary:
    """Ejecuta L-DCS sin costuras sobre una imagen, carpeta u ortomosaico TIFF pesado."""
    if out_format == "jpg" and bit_depth != 8:
        raise ValueError(
            "El formato 'jpg' solo soporta --bit-depth 8. Usa 'tif' o 'png' para 16 bits."
        )
    if out_of_core and out_format != "tif":
        raise ValueError("El modo --out-of-core requiere --format tif para escribir por memmap.")
    if tile_size <= 0:
        raise ValueError(f"--tile-size debe ser positivo, se recibio {tile_size}.")

    effective_device = resolve_device(device)
    images = discover_images(input_path, recursive=recursive)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = BatchSummary(total_files=len(images))

    if not images:
        _emit(f"No se encontraron imagenes soportadas en: {input_path}")
        return summary

    base_dir = input_path if input_path.is_dir() else input_path.parent
    out_dtype = "uint16" if bit_depth == 16 else "uint8"
    gh, gw = config.grid_size
    tag = f"ldcs_{config.colorspace}_{gh}x{gw}"

    for idx, img_path in enumerate(images, start=1):
        rel_parent = img_path.parent.relative_to(base_dir)
        target_dir = output_dir / rel_parent
        stem = img_path.stem

        img_out = target_dir / f"{stem}_{tag}.{out_format}"
        json_out = target_dir / f"{stem}_{tag}.json"

        if resume and img_out.is_file() and json_out.is_file():
            summary.skipped_outputs += 1
            _emit(f"[{idx}/{len(images)}] Saltado (--resume): {img_path.name}")
            continue

        try:
            use_ooc = out_of_core and img_path.suffix.lower() in TIFF_EXTENSIONS
            if use_ooc:
                with tifffile.TiffFile(img_path) as tif:
                    src_dtype = str(tif.pages[0].dtype)
                _, tf, apply_ms = process_large_tiff_ldcs(
                    img_path,
                    img_out,
                    config,
                    bit_depth=bit_depth,
                    device=effective_device,
                    tile_size=tile_size,
                )
                raw_decode_meta = None
            else:
                loaded = read_image(img_path, raw_config=raw_config)
                src_dtype = str(loaded.image.dtype)
                tf = fit_local_stretch(loaded.image, config)
                t0 = time.perf_counter()
                enhanced = apply_local_stretch(
                    loaded.image,
                    tf,
                    device=effective_device,
                    tile_size=tile_size,
                )
                apply_ms = (time.perf_counter() - t0) * 1000.0
                save_image(enhanced, img_out, bit_depth=bit_depth)
                raw_decode_meta = loaded.raw_decode

            manifest = build_local_manifest(
                transform=tf,
                image_dtype=src_dtype,
                input_path=img_path,
                apply_time_ms=apply_ms,
                raw_decode=raw_decode_meta,
                output_path=img_out,
                output_dtype=out_dtype,
                device=effective_device,
                tile_size=tile_size,
                out_of_core=use_ooc,
                include_sha256=include_sha256,
            )
            save_manifest(manifest, json_out)
            summary.processed_outputs += 1
            _emit(
                f"[{idx}/{len(images)}] OK: {img_path.name} "
                f"(fit={tf.fit_time_ms:.1f} ms, apply={apply_ms:.1f} ms, "
                f"ooc={'si' if use_ooc else 'no'})"
            )

        except Exception as exc:  # noqa: BLE001
            assert summary.failed_files is not None
            summary.failed_files.append({"file": str(img_path.name), "error": str(exc)})
            _emit(f"[{idx}/{len(images)}] ERROR en {img_path.name}: {exc}", err=True)

    if summary.failed_files:
        error_log = output_dir / "batch_errors.json"
        error_log.write_text(
            json.dumps(summary.failed_files, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _emit(f"Registro de errores guardado en: {error_log}", err=True)

    _emit(
        f"Resumen L-DCS: archivos={summary.total_files} | salidas={summary.processed_outputs} | "
        f"saltados={summary.skipped_outputs} | errores={len(summary.failed_files or [])}"
    )
    return summary


def run_export_lut(
    source_path: Path,
    output_path: Path | None = None,
    *,
    preset_spec: str = "ycbcr_cov",
    size: int = DEFAULT_LUT_SIZE,
    title: str | None = None,
    roi: ROI | None = None,
    raw_config: RawDecodeConfig | None = None,
) -> Path:
    """Exporta una transformacion fija a LUT 3D (.cube) desde JSON o imagen de referencia."""
    if not source_path.is_file():
        raise FileNotFoundError(f"No se encontro el archivo fuente: {source_path}")

    transform: StretchTransform
    default_tag: str

    if source_path.suffix.lower() == ".json":
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("El archivo JSON debe contener un objeto.")

        if "schema_version" in payload:
            transform = manifest_to_transform(payload)
            default_tag = source_path.stem
        elif "preset_schema_version" in payload:
            preset = load_preset(source_path)
            if preset.transform is None:
                raise ValueError(
                    f"El preset '{preset.name}' es adaptativo y no tiene matriz fija. "
                    "Pasa una imagen de referencia con '-p <preset.json>' para calibrarlo."
                )
            transform = preset.transform
            default_tag = preset.name
        else:
            raise ValueError(
                "El JSON no corresponde a un manifiesto v1.0 ni a un preset calibrado de havi-dcs."
            )
    else:
        preset = resolve_presets([preset_spec])[0]
        if preset.transform is not None:
            transform = preset.transform
        else:
            loaded = read_image(source_path, raw_config=raw_config)
            cfg = replace(preset.config, roi=roi) if roi is not None else preset.config
            transform = fit_stretch(loaded.image, cfg)
        default_tag = f"{source_path.stem}_{preset.name}"

    out_p = (
        output_path
        if output_path is not None
        else Path("outputs/luts") / f"{default_tag}_lut{size}.cube"
    )
    resolved_title = title if title is not None else f"havi-dcs {default_tag}"

    lut = generate_lut_3d(
        transform,
        size=size,
        title=resolved_title,
        source_name=source_path.name,
    )
    written = write_cube_lut(lut, out_p)
    _emit(
        f"LUT 3D (.cube) exportada: {written} "
        f"(size={size}^3={size**3:,} nodos | {transform.config.colorspace}/"
        f"{transform.config.stats_mode})"
    )
    return written


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos de la CLI havi-dcs."""
    parser = argparse.ArgumentParser(
        prog="havi-dcs",
        description="Realce por decorrelacion reproducible para patrimonio arqueologico.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("presets", help="Lista los presets integrados disponibles.")

    batch_p = subparsers.add_parser(
        "batch",
        help="Procesa una imagen o carpeta completa (RAW, TIFF 16-bit, PNG, JPG).",
    )
    batch_p.add_argument("input", type=Path, help="Ruta a una imagen o carpeta de entrada.")
    batch_p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("outputs/batch"),
        help="Carpeta de salida (por defecto: outputs/batch).",
    )
    batch_p.add_argument(
        "-p",
        "--preset",
        nargs="+",
        default=["ycbcr_cov"],
        help="Uno o mas presets integrados, 'all' o rutas a .json de presets.",
    )
    batch_p.add_argument(
        "--format",
        choices=["png", "tif", "jpg"],
        default="png",
        help="Formato de imagen de salida (por defecto: png).",
    )
    batch_p.add_argument(
        "--bit-depth",
        type=int,
        choices=[8, 16],
        default=8,
        help="Profundidad de bits de salida: 8 o 16 (por defecto: 8).",
    )
    batch_p.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("Y0", "Y1", "X0", "X1"),
        default=None,
        help="ROI opcional en coordenadas de entrada (y0 y1 x0 x1).",
    )
    batch_p.add_argument(
        "--contact-sheet",
        action="store_true",
        help="Genera ademas una grilla comparativa por cada imagen.",
    )
    batch_p.add_argument(
        "--only-contact-sheet",
        action="store_true",
        help="Genera solo grillas comparativas rapidas sin exportar imagenes en alta.",
    )
    batch_p.add_argument(
        "--preview-max-dim",
        type=int,
        default=700,
        help="Lado maximo en pixeles para las miniaturas del contact sheet.",
    )
    batch_p.add_argument(
        "--raw-linear",
        action="store_true",
        help="Revela archivos RAW con gamma lineal (1.0, 1.0) en 16 bits.",
    )
    batch_p.add_argument(
        "--no-sha256",
        action="store_true",
        help="Omite el calculo de SHA-256 en el manifiesto (util en ortomosaicos muy pesados).",
    )
    batch_p.add_argument(
        "--resume",
        action="store_true",
        help="Salta salidas que ya existan en disco para retomar corridas interrumpidas.",
    )
    batch_p.add_argument(
        "--recursive",
        action="store_true",
        help="Busca imagenes dentro de subcarpetas manteniendo la estructura.",
    )
    batch_p.add_argument(
        "--device",
        choices=["cpu", "auto", "cuda"],
        default="cpu",
        help="Motor para apply_stretch: cpu (defecto), auto (usa CUDA si existe) o cuda.",
    )

    local_p = subparsers.add_parser(
        "local",
        help="Aplica realce local sin costuras (L-DCS) por mosaicos y soporte out-of-core.",
    )
    local_p.add_argument("input", type=Path, help="Ruta a una imagen, TIFF pesado o carpeta.")
    local_p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("outputs/local"),
        help="Carpeta de salida (por defecto: outputs/local).",
    )
    local_p.add_argument(
        "--colorspace",
        choices=["rgb", "ycbcr", "lab"],
        default="ycbcr",
        help="Espacio de color de trabajo (por defecto: ycbcr).",
    )
    local_p.add_argument(
        "--stats-mode",
        choices=["covariance", "correlation"],
        default="covariance",
        help="Estadistica local: covariance (defecto) o correlation.",
    )
    local_p.add_argument(
        "--grid",
        type=int,
        nargs=2,
        metavar=("GH", "GW"),
        default=[8, 8],
        help="Tamano de grilla local (filas columnas), por defecto: 8 8.",
    )
    local_p.add_argument(
        "--window-scale",
        type=float,
        default=1.5,
        help="Factor de solapamiento de ventanas (>= 1.0, por defecto: 1.5).",
    )
    local_p.add_argument(
        "--target-std",
        type=float,
        default=None,
        help="Desviacion objetivo (defecto automatico: 0.20 RGB, 0.18 YCbCr, 18.0 LAB).",
    )
    local_p.add_argument(
        "--global-blend",
        type=float,
        default=0.15,
        help="Regularizacion hacia covarianza global en [0, 1] (por defecto: 0.15).",
    )
    local_p.add_argument(
        "--equalize-mean",
        type=float,
        default=0.5,
        help="Nivel de compensacion de sombras hacia la media global [0, 1] (defecto: 0.5).",
    )
    local_p.add_argument(
        "--max-gain",
        type=float,
        default=15.0,
        help="Tope espectral de ganancia local (<= 0 desactiva el limite, defecto: 15.0).",
    )
    local_p.add_argument(
        "--tile-size",
        type=int,
        default=1024,
        help="Lado en pixeles de los mosaicos 2D de procesamiento (por defecto: 1024).",
    )
    local_p.add_argument(
        "--out-of-core",
        action="store_true",
        help="Procesa TIFFs pesados via tifffile.memmap con RAM acotada (requiere --format tif).",
    )
    local_p.add_argument(
        "--format",
        choices=["png", "tif", "jpg"],
        default="png",
        help="Formato de salida (por defecto: png; usa tif con --out-of-core).",
    )
    local_p.add_argument(
        "--bit-depth",
        type=int,
        choices=[8, 16],
        default=8,
        help="Profundidad de bits de salida: 8 o 16 (por defecto: 8).",
    )
    local_p.add_argument(
        "--raw-linear",
        action="store_true",
        help="Revela archivos RAW con gamma lineal (1.0, 1.0) en 16 bits.",
    )
    local_p.add_argument(
        "--no-sha256",
        action="store_true",
        help="Omite el calculo de SHA-256 en el manifiesto (util en ortomosaicos muy pesados).",
    )
    local_p.add_argument(
        "--resume",
        action="store_true",
        help="Salta salidas ya generadas en disco.",
    )
    local_p.add_argument(
        "--recursive",
        action="store_true",
        help="Busca imagenes en subcarpetas manteniendo la jerarquia.",
    )
    local_p.add_argument(
        "--device",
        choices=["cpu", "auto", "cuda"],
        default="cpu",
        help="Motor para apply_local_stretch: cpu (defecto), auto o cuda.",
    )

    lut_p = subparsers.add_parser(
        "export-lut",
        help="Exporta una transformacion fija a LUT 3D (.cube) para el visor WebGL2 offline.",
    )
    lut_p.add_argument(
        "source",
        type=Path,
        help="Manifiesto JSON v1.0, preset calibrado (.json) o imagen de referencia.",
    )
    lut_p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Ruta del archivo .cube de salida (defecto: outputs/luts/<nombre>_lut<N>.cube).",
    )
    lut_p.add_argument(
        "-p",
        "--preset",
        default="ycbcr_cov",
        help="Preset a calibrar cuando 'source' es una imagen (defecto: ycbcr_cov).",
    )
    lut_p.add_argument(
        "--size",
        type=int,
        default=DEFAULT_LUT_SIZE,
        help="Dimension N de la malla NxNxN (tipico: 17, 33 o 65; defecto: 33).",
    )
    lut_p.add_argument(
        "--title",
        type=str,
        default=None,
        help="Titulo embebido en la cabecera TITLE del archivo .cube.",
    )
    lut_p.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("Y0", "Y1", "X0", "X1"),
        default=None,
        help="ROI opcional (y0 y1 x0 x1) si se calibra sobre una imagen de referencia.",
    )
    lut_p.add_argument(
        "--raw-linear",
        action="store_true",
        help="Revela archivos RAW con gamma lineal (1.0, 1.0) en 16 bits.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada principal del comando havi-dcs."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "presets":
        for preset in list_presets():
            cfg = preset.config
            _emit(
                f"{preset.name:<12} | {preset.label:<12} | "
                f"{cfg.colorspace}/{cfg.stats_mode} (std={cfg.target_std}) | {preset.description}"
            )
        return 0

    raw_cfg = (
        RawDecodeConfig(output_bps=16, gamma=(1.0, 1.0))
        if args.raw_linear
        else RawDecodeConfig(output_bps=16)
    )

    if args.command == "export-lut":
        lut_roi: ROI | None = tuple(args.roi) if args.roi is not None else None
        run_export_lut(
            args.source,
            args.output,
            preset_spec=args.preset,
            size=int(args.size),
            title=args.title,
            roi=lut_roi,
            raw_config=raw_cfg,
        )
        return 0

    bit_depth: Literal[8, 16] = 16 if args.bit_depth == 16 else 8

    if args.command == "local":
        space: ColorSpace = args.colorspace
        target_std = (
            float(args.target_std)
            if args.target_std is not None
            else DEFAULT_LOCAL_TARGET_STD[space]
        )
        max_gain = float(args.max_gain) if args.max_gain > 0.0 else None
        local_cfg = LocalStretchConfig(
            colorspace=space,
            stats_mode=args.stats_mode,
            grid_size=(int(args.grid[0]), int(args.grid[1])),
            window_scale=float(args.window_scale),
            target_std=target_std,
            global_blend=float(args.global_blend),
            equalize_mean=float(args.equalize_mean),
            max_gain=max_gain,
        )
        summary = run_local_batch(
            args.input,
            args.output,
            config=local_cfg,
            out_format=args.format,
            bit_depth=bit_depth,
            raw_config=raw_cfg,
            tile_size=int(args.tile_size),
            out_of_core=bool(args.out_of_core),
            include_sha256=not args.no_sha256,
            resume=args.resume,
            recursive=args.recursive,
            device=args.device,
        )
        return 1 if summary.failed_files else 0

    presets = resolve_presets(args.preset)
    roi: ROI | None = tuple(args.roi) if args.roi is not None else None

    summary = run_batch(
        args.input,
        args.output,
        presets=presets,
        out_format=args.format,
        bit_depth=bit_depth,
        roi=roi,
        raw_config=raw_cfg,
        contact_sheet=args.contact_sheet,
        only_contact_sheet=args.only_contact_sheet,
        preview_max_dim=args.preview_max_dim,
        include_sha256=not args.no_sha256,
        resume=args.resume,
        recursive=args.recursive,
        device=args.device,
    )
    return 1 if summary.failed_files else 0


if __name__ == "__main__":
    raise SystemExit(main())