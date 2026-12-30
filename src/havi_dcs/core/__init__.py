from __future__ import annotations

from .backend_torch import HardwareInfo, get_hardware_info, is_cuda_available, resolve_device
from .colorspaces import colorspace_to_rgb, rgb_to_colorspace, to_float32_rgb
from .local_stretch import (
    LocalStretchConfig,
    LocalStretchTransform,
    apply_local_stretch,
    apply_local_stretch_to_buffer,
    fit_local_stretch,
    local_decorrelation_stretch,
    process_large_tiff_ldcs,
)
from .solvers import solve_qr_svd, solve_svd
from .stats import extract_pixel_samples, prepare_centered_matrix
from .stretch import apply_stretch, decorrelation_stretch, fit_stretch
from .types import (
    ROI,
    ColorSpace,
    DeviceMode,
    SolverMode,
    StatsMode,
    StretchConfig,
    StretchTransform,
)

__all__ = [
    "ROI",
    "ColorSpace",
    "DeviceMode",
    "HardwareInfo",
    "LocalStretchConfig",
    "LocalStretchTransform",
    "SolverMode",
    "StatsMode",
    "StretchConfig",
    "StretchTransform",
    "apply_local_stretch",
    "apply_local_stretch_to_buffer",
    "apply_stretch",
    "colorspace_to_rgb",
    "decorrelation_stretch",
    "extract_pixel_samples",
    "fit_local_stretch",
    "fit_stretch",
    "get_hardware_info",
    "is_cuda_available",
    "local_decorrelation_stretch",
    "prepare_centered_matrix",
    "process_large_tiff_ldcs",
    "resolve_device",
    "rgb_to_colorspace",
    "solve_qr_svd",
    "solve_svd",
    "to_float32_rgb",
]