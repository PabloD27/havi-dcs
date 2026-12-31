from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from havi_dcs.core import StretchTransform, apply_stretch, to_float32_rgb

MIN_LUT_SIZE = 2
MAX_LUT_SIZE = 256
DEFAULT_LUT_SIZE = 33


@dataclass(frozen=True)
class CubeLUT:
    """Representación en memoria de una LUT 3D en formato estándar Adobe/Iridas (.cube)."""

    size: int
    table: np.ndarray  # (size, size, size, 3) float32 indexado como [B, G, R, canal]
    title: str = "havi-dcs LUT"
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
    comments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.size, int) or not (MIN_LUT_SIZE <= self.size <= MAX_LUT_SIZE):
            raise ValueError(
                f"size debe ser un entero en [{MIN_LUT_SIZE}, {MAX_LUT_SIZE}], "
                f"se recibió {self.size!r}."
            )
        expected_shape = (self.size, self.size, self.size, 3)
        if self.table.shape != expected_shape:
            raise ValueError(
                f"table debe tener forma {expected_shape}, se recibió {self.table.shape}."
            )


def _sanitize_title(title: str) -> str:
    cleaned = " ".join(title.replace('"', "'").splitlines()).strip()
    return cleaned or "havi-dcs LUT"


def _default_transform_comments(
    transform: StretchTransform,
    *,
    source_name: str | None = None,
) -> tuple[str, ...]:
    from havi_dcs import __version__

    cfg = transform.config
    flat_mat = ", ".join(f"{val:.6f}" for val in transform.matrix.reshape(-1))
    lines = [
        f"Generado por havi-dcs v{__version__}",
        (
            f"colorspace={cfg.colorspace} stats_mode={cfg.stats_mode} "
            f"solver={cfg.solver} target_std={cfg.target_std}"
        ),
        f"matrix_3x3=[{flat_mat}]",
    ]
    if source_name:
        lines.append(f"source={source_name}")
    return tuple(lines)


def generate_lut_3d(
    transform: StretchTransform,
    *,
    size: int = DEFAULT_LUT_SIZE,
    title: str | None = None,
    comments: Sequence[str] | None = None,
    source_name: str | None = None,
) -> CubeLUT:
    """Evalúa una transformación fija de havi-dcs sobre una malla 3D RGB [0, 1]^3."""
    if not isinstance(size, int) or isinstance(size, bool):
        raise TypeError(f"size debe ser un entero, se recibió {type(size).__name__}.")
    if not (MIN_LUT_SIZE <= size <= MAX_LUT_SIZE):
        raise ValueError(
            f"size debe estar en [{MIN_LUT_SIZE}, {MAX_LUT_SIZE}], se recibió {size}."
        )

    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    # Ejes [B, G, R]: en orden C, R varía más rápido, luego G y finalmente B (estándar .cube)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    lattice_rgb = np.stack((rr, gg, bb), axis=-1).reshape(size * size, size, 3)

    mapped_rgb = apply_stretch(lattice_rgb, transform, device="cpu")
    table = np.clip(mapped_rgb, 0.0, 1.0).astype(np.float32, copy=False).reshape(
        size, size, size, 3
    )

    resolved_title = (
        _sanitize_title(title)
        if title is not None
        else f"havi-dcs {transform.config.colorspace} {transform.config.stats_mode}"
    )
    resolved_comments = (
        tuple(str(line).strip() for line in comments if str(line).strip())
        if comments is not None
        else _default_transform_comments(transform, source_name=source_name)
    )

    return CubeLUT(
        size=size,
        table=table,
        title=resolved_title,
        comments=resolved_comments,
    )


def format_cube_lut(lut: CubeLUT, *, precision: int = 6) -> str:
    """Serializa una CubeLUT al formato textual estándar Adobe/Iridas (.cube)."""
    if precision < 3 or precision > 9:
        raise ValueError(f"precision debe estar en [3, 9], se recibió {precision}.")

    header: list[str] = [f"# {line}" for line in lut.comments]
    header.append(f'TITLE "{_sanitize_title(lut.title)}"')
    header.append(f"LUT_3D_SIZE {lut.size}")
    dmin = lut.domain_min
    dmax = lut.domain_max
    header.append(f"DOMAIN_MIN {dmin[0]:.{precision}f} {dmin[1]:.{precision}f} {dmin[2]:.{precision}f}")
    header.append(f"DOMAIN_MAX {dmax[0]:.{precision}f} {dmax[1]:.{precision}f} {dmax[2]:.{precision}f}")

    flat = lut.table.reshape(-1, 3).tolist()
    fmt = f"{{0:.{precision}f}} {{1:.{precision}f}} {{2:.{precision}f}}"
    body = [fmt.format(r, g, b) for r, g, b in flat]
    return "\n".join([*header, *body]) + "\n"


def write_cube_lut(
    lut: CubeLUT,
    output_path: Path | str,
    *,
    precision: int = 6,
) -> Path:
    """Guarda una CubeLUT en disco en codificación UTF-8 con soporte de rutas Unicode."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(format_cube_lut(lut, precision=precision), encoding="utf-8")
    return out_p


def parse_cube_lut(text: str) -> CubeLUT:
    """Parsea el contenido textual de un archivo .cube 3D."""
    if not isinstance(text, str):
        raise TypeError("text debe ser una cadena de caracteres.")

    title = "Untitled LUT"
    size: int | None = None
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
    comments: list[str] = []
    values: list[tuple[float, float, float]] = []

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            comments.append(line.lstrip("#").strip())
            continue

        tokens = line.split()
        keyword = tokens[0].upper()

        if keyword == "TITLE":
            rest = line[len(tokens[0]) :].strip()
            if len(rest) >= 2 and rest[0] == '"' and rest[-1] == '"':
                rest = rest[1:-1]
            title = rest or title
        elif keyword == "LUT_1D_SIZE":
            raise ValueError("Solo se soportan LUT 3D (LUT_3D_SIZE); LUT_1D_SIZE no es compatible.")
        elif keyword == "LUT_3D_SIZE":
            if len(tokens) != 2:
                raise ValueError(f"Línea {lineno}: declaración LUT_3D_SIZE inválida.")
            size = int(tokens[1])
            if not (MIN_LUT_SIZE <= size <= MAX_LUT_SIZE):
                raise ValueError(
                    f"Línea {lineno}: LUT_3D_SIZE fuera de rango [{MIN_LUT_SIZE}, {MAX_LUT_SIZE}]."
                )
        elif keyword == "DOMAIN_MIN":
            if len(tokens) != 4:
                raise ValueError(f"Línea {lineno}: DOMAIN_MIN debe tener 3 valores.")
            domain_min = (float(tokens[1]), float(tokens[2]), float(tokens[3]))
        elif keyword == "DOMAIN_MAX":
            if len(tokens) != 4:
                raise ValueError(f"Línea {lineno}: DOMAIN_MAX debe tener 3 valores.")
            domain_max = (float(tokens[1]), float(tokens[2]), float(tokens[3]))
        else:
            if len(tokens) != 3:
                raise ValueError(
                    f"Línea {lineno}: se esperaban 3 valores RGB en la tabla, se leyó {line!r}."
                )
            try:
                values.append((float(tokens[0]), float(tokens[1]), float(tokens[2])))
            except ValueError as exc:
                raise ValueError(
                    f"Línea {lineno}: valor numérico inválido en la tabla LUT: {line!r}."
                ) from exc

    if size is None:
        raise ValueError("El archivo .cube no declara LUT_3D_SIZE.")

    expected_count = size**3
    if len(values) != expected_count:
        raise ValueError(
            f"Cantidad de nodos inconsistente con LUT_3D_SIZE={size}: "
            f"esperados {expected_count}, leídos {len(values)}."
        )

    table = np.asarray(values, dtype=np.float32).reshape(size, size, size, 3)
    return CubeLUT(
        size=size,
        table=table,
        title=title,
        domain_min=domain_min,
        domain_max=domain_max,
        comments=tuple(comments),
    )


def read_cube_lut(path: Path | str) -> CubeLUT:
    """Lee y valida un archivo .cube 3D desde disco."""
    lut_path = Path(path)
    if not lut_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo LUT: {lut_path}")
    return parse_cube_lut(lut_path.read_text(encoding="utf-8"))


def apply_lut_3d_trilinear(
    image: np.ndarray,
    lut: CubeLUT,
    *,
    chunk_rows: int = 1024,
) -> np.ndarray:
    """
    Aplica una CubeLUT a una imagen RGB usando interpolación trilineal exacta en CPU.

    Equivale al filtrado `gl.LINEAR` sobre `TEXTURE_3D` en WebGL2 y permite cuantificar
    el error de aproximación de la LUT frente a `apply_stretch`.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Se esperaba una imagen (H, W, 3), se recibió {image.shape}.")
    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows debe ser positivo, se recibió {chunk_rows}.")

    h, w = image.shape[:2]
    n = lut.size
    table = lut.table
    dmin = np.asarray(lut.domain_min, dtype=np.float32)
    dmax = np.asarray(lut.domain_max, dtype=np.float32)
    span = np.where((dmax - dmin) > 1e-8, dmax - dmin, 1.0).astype(np.float32)
    scale = np.float32(n - 1)

    out = np.empty((h, w, 3), dtype=np.float32)

    for y0 in range(0, h, chunk_rows):
        y1 = min(h, y0 + chunk_rows)
        rgb = to_float32_rgb(np.asarray(image[y0:y1]))
        norm = np.clip((rgb - dmin) / span, 0.0, 1.0)

        rf = norm[..., 0] * scale
        gf = norm[..., 1] * scale
        bf = norm[..., 2] * scale

        r0 = np.floor(rf).astype(np.int64)
        g0 = np.floor(gf).astype(np.int64)
        b0 = np.floor(bf).astype(np.int64)
        r1 = np.minimum(r0 + 1, n - 1)
        g1 = np.minimum(g0 + 1, n - 1)
        b1 = np.minimum(b0 + 1, n - 1)

        dr = (rf - r0).astype(np.float32)[..., None]
        dg = (gf - g0).astype(np.float32)[..., None]
        db = (bf - b0).astype(np.float32)[..., None]

        c000 = table[b0, g0, r0]
        c001 = table[b0, g0, r1]
        c010 = table[b0, g1, r0]
        c011 = table[b0, g1, r1]
        c100 = table[b1, g0, r0]
        c101 = table[b1, g0, r1]
        c110 = table[b1, g1, r0]
        c111 = table[b1, g1, r1]

        c00 = c000 + dr * (c001 - c000)
        c01 = c010 + dr * (c011 - c010)
        c10 = c100 + dr * (c101 - c100)
        c11 = c110 + dr * (c111 - c110)

        c0 = c00 + dg * (c01 - c00)
        c1 = c10 + dg * (c11 - c10)

        out[y0:y1] = np.clip(c0 + db * (c1 - c0), 0.0, 1.0)

    return out