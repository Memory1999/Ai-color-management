"""Color engine: curves, TVI, ink, ICC, screens, and the job pipeline."""

from .compensation import compensation_lut, tvi_curve_from_midtone
from .convert import ColorConversionError, convert_color, image_to_lab, inspect_icc, srgb_profile_bytes
from .curves import (
    apply_luts,
    lut_from_points,
    place_curve_point,
    preset_highlight,
    preset_linear,
    preset_midtone,
    preset_shadow,
)
from .ink import (
    apply_gcr,
    coverage_stats,
    delta_e_2000,
    delta_e_stats,
    enforce_tac,
    gray_axis_black_lut,
    tac_heatmap,
)
from .pipeline import apply_pipeline, apply_pipeline_tiled, make_proxy
from .preview import composite_rgb, separation_view, tac_heatmap_rgb
from .screen import (
    assign_screen_angles,
    default_angles,
    moire_warnings,
    simulate_halftone,
    system_spec,
)
from .trap import apply_trap, trap_radius_px

__all__ = [
    "lut_from_points",
    "place_curve_point",
    "preset_linear",
    "preset_midtone",
    "preset_highlight",
    "preset_shadow",
    "apply_luts",
    "tvi_curve_from_midtone",
    "compensation_lut",
    "coverage_stats",
    "tac_heatmap",
    "apply_gcr",
    "enforce_tac",
    "gray_axis_black_lut",
    "delta_e_2000",
    "delta_e_stats",
    "srgb_profile_bytes",
    "inspect_icc",
    "ColorConversionError",
    "convert_color",
    "image_to_lab",
    "default_angles",
    "assign_screen_angles",
    "system_spec",
    "moire_warnings",
    "simulate_halftone",
    "apply_trap",
    "trap_radius_px",
    "composite_rgb",
    "separation_view",
    "tac_heatmap_rgb",
    "apply_pipeline",
    "apply_pipeline_tiled",
    "make_proxy",
]
