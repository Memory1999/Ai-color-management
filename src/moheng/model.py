"""Shared image and job contract for the 墨衡 color engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WorkingImage:
    """Raster in memory.

    ``channels`` is uint8 with shape ``(H, W, N)``. For ink channels, 0 is no
    ink (paper) and 255 is solid. RGB images stay in display encoding.
    """

    channels: np.ndarray
    channel_names: list[str]
    color_mode: str  # "cmyk" | "rgb" | "gray"
    dpi: tuple[float, float]
    icc_profile: bytes | None
    source_path: str
    page_index: int
    page_count: int
    info: dict


@dataclass
class DocumentInfo:
    path: str
    kind: str
    page_count: int
    warnings: list[str]
    output_intent: str | None
    spot_names: list[str]
    page_sizes: list[tuple[float, float]]


# IS Classic defaults. Inlined so the job model does not import the engine.
# Spot names cycle 165 then 45, matching the angle-exchange checkboxes.
_CLASSIC_PROCESS = {"C": 165.0, "M": 45.0, "Y": 0.0, "K": 105.0}
_CLASSIC_SPOT_CYCLE = (165.0, 45.0)


def _default_screen_angles(channel_names: list[str]) -> dict[str, float]:
    angles: dict[str, float] = {}
    extra = 0
    for name in channel_names:
        if name in _CLASSIC_PROCESS:
            angles[name] = _CLASSIC_PROCESS[name]
        else:
            angles[name] = _CLASSIC_SPOT_CYCLE[extra % len(_CLASSIC_SPOT_CYCLE)]
            extra += 1
    return angles


def default_job_params(channel_names: list[str]) -> dict:
    """Default plate/screen/convert settings for ``channel_names``.

    Curve and TVI coordinates are fractions in 0..1. ``tac_limit`` is a
    fraction of 4.0 (3.2 means 320% total area coverage). ``tvi`` values are
    absolute gain (0.16 means +16 points). An empty ``tvi`` dict skips
    compensation.
    """

    names = list(channel_names)
    return {
        "convert": True,
        "intent": "relative",  # perceptual | relative | saturation | absolute
        "black_point_compensation": True,
        "source_profile": None,
        "dest_profile": None,
        "reseparate": False,  # CMYK→CMYK through source/embedded and dest profiles
        "curves": {name: [(0.0, 0.0), (1.0, 1.0)] for name in names},
        "tvi": {},
        "gcr_strength": 0.0,
        "gcr_black_start": 0.0,
        "gcr_black_width": 1.0,
        "tac_limit": 3.2,
        "use_gray_axis": True,
        "screen_system": "classic",  # classic | founder | custom
        "screen_lpi": 150.0,
        "screen_dot": "round-square",  # round | round-square | ellipse | square | line
        "screen_modulation": "am",  # am (clustered dot) | fm (stochastic)
        "screen_plate_dpi": 2540,
        "screen_feature_um": 14,
        "screen_angles": _default_screen_angles(names),
        "screen_assignment": {"C": "C", "M": "M", "Y": "Y", "K": "K"},
        "spot_angle_cycle": [165.0, 45.0],
        "screen_object_policy": "ignore",  # ignore | use
        "screen_optimize_step": True,
        "screen_frequency_policy": "override",  # override | document
        "trap_mm": 0.0,
        "trap_direction": "spread",  # spread | choke
        "trap_channels": [name for name in names if name in {"C", "M", "Y"}],
    }


__all__ = ["WorkingImage", "DocumentInfo", "default_job_params"]
