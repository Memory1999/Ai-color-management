"""Tone curves and per-channel LUT application."""

from __future__ import annotations

import numpy as np


def _to_u8(unit: np.ndarray) -> np.ndarray:
    """Quantize 0..1 samples with ``np.rint``, snapping binary dust to integers."""

    scaled = np.asarray(unit, dtype=np.float64) * 255.0
    nearest = np.rint(scaled)
    dust = np.abs(scaled - nearest) < 1e-8
    scaled = np.where(dust, nearest, scaled)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def _normalize_points(points, force_endpoints: bool) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for x, y in points or []:
        pts.append((float(np.clip(x, 0.0, 1.0)), float(np.clip(y, 0.0, 1.0))))
    if force_endpoints:
        if not any(x <= 1e-12 for x, _ in pts):
            pts.append((0.0, 0.0))
        if not any(x >= 1.0 - 1e-12 for x, _ in pts):
            pts.append((1.0, 1.0))
    pts.sort(key=lambda p: (p[0], p[1]))
    collapsed: list[tuple[float, float]] = []
    for x, y in pts:
        if collapsed and abs(collapsed[-1][0] - x) <= 1e-12:
            collapsed[-1] = (collapsed[-1][0], max(collapsed[-1][1], y))
        else:
            collapsed.append((x, y))
    out: list[tuple[float, float]] = []
    last = 0.0
    for x, y in collapsed:
        y = min(1.0, max(last, y))
        out.append((float(x), float(y)))
        last = y
    if out and out[0][0] == 0.0:
        out[0] = (0.0, out[0][1])
    if out and out[-1][0] == 1.0:
        out[-1] = (1.0, out[-1][1])
    return out


def lut_from_points(points, size: int = 256) -> np.ndarray:
    """Piecewise-linear uint8 LUT of length ``size``.

    ``points`` are ``(x, y)`` in 0..1. Missing endpoints are forced to
    ``(0, 0)`` and ``(1, 1)``. Points are sorted by x and y is made
    non-decreasing so the LUT itself is monotone.
    """

    size = int(size)
    if size <= 0:
        return np.zeros(0, dtype=np.uint8)
    if size == 1:
        return np.zeros(1, dtype=np.uint8)
    norm = _normalize_points(points, force_endpoints=True)
    if len(norm) < 2:
        norm = [(0.0, 0.0), (1.0, 1.0)]
    xs = np.array([p[0] for p in norm], dtype=np.float64)
    ys = np.array([p[1] for p in norm], dtype=np.float64)
    grid = np.linspace(0.0, 1.0, size)
    return _to_u8(np.interp(grid, xs, ys))


def preset_linear() -> list[tuple[float, float]]:
    return [(0.0, 0.0), (1.0, 1.0)]


def preset_midtone(amount: float) -> list[tuple[float, float]]:
    """Move the 50% point by ``amount`` (typically -0.2..0.2)."""

    y = float(np.clip(0.5 + float(amount), 0.0, 1.0))
    return _normalize_points([(0.0, 0.0), (0.5, y), (1.0, 1.0)], force_endpoints=False)


def preset_highlight(amount: float) -> list[tuple[float, float]]:
    """Move the quarter-tone (highlight) point by ``amount``."""

    y = float(np.clip(0.25 + float(amount), 0.0, 1.0))
    return _normalize_points([(0.0, 0.0), (0.25, y), (1.0, 1.0)], force_endpoints=False)


def preset_shadow(amount: float) -> list[tuple[float, float]]:
    """Move the three-quarter-tone (shadow) point by ``amount``."""

    y = float(np.clip(0.75 + float(amount), 0.0, 1.0))
    return _normalize_points([(0.0, 0.0), (0.75, y), (1.0, 1.0)], force_endpoints=False)


def _as_uint8_lut(lut: np.ndarray) -> np.ndarray:
    lut = np.asarray(lut)
    if lut.dtype == np.uint8:
        return lut
    if np.issubdtype(lut.dtype, np.floating):
        peak = float(np.max(lut)) if lut.size else 0.0
        if peak <= 1.0 + 1e-6:
            return _to_u8(lut)
    return np.clip(np.rint(lut.astype(np.float64)), 0, 255).astype(np.uint8)


def _editor_points(points) -> list[tuple[float, float]]:
    """Interior knots plus fixed endpoints (0, 0) and (1, 1), sorted by x."""

    interior: list[tuple[float, float]] = []
    for pair in points or []:
        try:
            x = float(pair[0])
            y = float(pair[1])
        except (TypeError, ValueError, IndexError):
            continue
        if x <= 1e-4 or x >= 1.0 - 1e-4:
            continue
        interior.append((min(1.0, max(0.0, x)), min(1.0, max(0.0, y))))
    interior.sort(key=lambda item: item[0])
    deduped: list[tuple[float, float]] = []
    for x, y in interior:
        if deduped and abs(deduped[-1][0] - x) < 1e-4:
            continue
        deduped.append((x, y))
    return [(0.0, 0.0), *deduped, (1.0, 1.0)]


def place_curve_point(points, x: float, y: float, selected: int | None = None):
    """Move the selected interior point, or insert one.

    Endpoints stay (0, 0) and (1, 1). ``x`` cannot cross its neighbors, and
    ``y`` is clamped between those neighbors so the curve stays non-decreasing.
    Returns ``(points, selected_index)``.
    """

    pts = _editor_points(points)
    try:
        x = float(x)
        y = float(y)
    except (TypeError, ValueError):
        return pts, None
    if not np.isfinite(x) or not np.isfinite(y):
        return pts, None
    x = float(min(1.0, max(0.0, x)))
    y = float(min(1.0, max(0.0, y)))

    if selected is not None:
        try:
            index = int(selected)
        except (TypeError, ValueError):
            index = -1
        if 0 < index < len(pts) - 1:
            left_x = pts[index - 1][0] + 0.01
            right_x = pts[index + 1][0] - 0.01
            if right_x <= left_x:
                return pts, index
            x = min(max(x, left_x), right_x)
            low = pts[index - 1][1]
            high = pts[index + 1][1]
            if high < low:
                low, high = high, low
            y = min(max(y, low), high)
            pts[index] = (float(x), float(y))
            return pts, index

    if x <= 0.01 or x >= 0.99 or len(pts) >= 18:
        return pts, None
    for index in range(1, len(pts) - 1):
        if abs(pts[index][0] - x) < 0.01:
            return place_curve_point(pts, x, y, index)
    insert_at = 1
    for index, (px, _py) in enumerate(pts):
        if px < x:
            insert_at = index + 1
    left = pts[insert_at - 1]
    right = pts[insert_at]
    if right[0] - left[0] < 0.02:
        return pts, None
    x = min(max(x, left[0] + 0.01), right[0] - 0.01)
    low, high = left[1], right[1]
    if high < low:
        low, high = high, low
    y = min(max(y, low), high)
    pts.insert(insert_at, (float(x), float(y)))
    return pts, insert_at


def apply_luts(channels: np.ndarray, luts: dict[int, np.ndarray]) -> np.ndarray:
    """Return a new uint8 array with per-channel LUTs applied.

    ``luts`` maps a channel index to a uint8 table indexed by the source code.
    """

    out = np.array(np.asarray(channels), copy=True)
    if out.dtype != np.uint8:
        out = np.clip(np.rint(out.astype(np.float64)), 0, 255).astype(np.uint8)
    if not luts:
        return out
    for idx, lut in luts.items():
        table = _as_uint8_lut(lut)
        out[..., int(idx)] = table[out[..., int(idx)]]
    return out


__all__ = [
    "lut_from_points",
    "preset_linear",
    "preset_midtone",
    "preset_highlight",
    "preset_shadow",
    "apply_luts",
    "place_curve_point",
]
