"""Pixel trapping. Spread grows a lighter ink into a darker neighbour; choke pulls back.

This is a geometric plate adjustment, not a press fingerprint. Radius is
``mm * dpi / 25.4`` pixels. Flat solids do not grow into blank paper: new ink
is written only on an edge with a different channel, and only when the source
side is lighter than the side being entered (light ink traps under dark ink).
"""

from __future__ import annotations

import math

import numpy as np

# Relative visual density of process inks; an unknown spot ink sits in between.
_INK_DENSITY = {"C": 0.30, "M": 0.60, "Y": 0.15, "K": 1.00}


def _ink_density(name: str) -> float:
    return _INK_DENSITY.get(str(name).upper(), 0.50)


def trap_radius_px(width_mm: float, dpi: float) -> int:
    """Integer Chebyshev radius. 0 mm, or less than half a pixel, is off."""

    try:
        mm = float(width_mm)
        resolution = float(dpi[0] if isinstance(dpi, (tuple, list)) else dpi)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(mm) or not math.isfinite(resolution):
        return 0
    if mm <= 0 or resolution <= 0:
        return 0
    radius = mm * resolution / 25.4
    if radius < 0.5:
        return 0
    return int(round(radius))


def _disk_offsets(radius: int) -> list[tuple[int, int]]:
    """Offsets inside a Euclidean disk of ``radius`` pixels (corners excluded)."""

    r2 = radius * radius + 1e-9
    out = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= r2:
                out.append((dy, dx))
    return out


def _dilate_disk(plane: np.ndarray, radius: int, offsets: list[tuple[int, int]]) -> np.ndarray:
    """Grayscale maximum filter on a disk; outside the image is paper (0)."""

    height, width = plane.shape[:2]
    padded = np.pad(plane, radius, mode="constant", constant_values=0)
    out = None
    for dy, dx in offsets:
        view = padded[radius + dy : radius + dy + height, radius + dx : radius + dx + width]
        out = view.copy() if out is None else np.maximum(out, view)
    return out


def _erode_disk(plane: np.ndarray, radius: int, offsets: list[tuple[int, int]]) -> np.ndarray:
    """Grayscale minimum filter on a disk; outside the image does not eat the border."""

    height, width = plane.shape[:2]
    padded = np.pad(plane, radius, mode="constant", constant_values=255)
    out = None
    for dy, dx in offsets:
        view = padded[radius + dy : radius + dy + height, radius + dx : radius + dx + width]
        out = view.copy() if out is None else np.minimum(out, view)
    return out


def _dilate_max(plane: np.ndarray, radius: int, pad_value: float) -> np.ndarray:
    """Square maximum filter for float maps, keeping the float dtype."""

    if radius <= 0:
        return plane
    size = radius * 2 + 1
    horizontal = np.pad(plane, ((0, 0), (radius, radius)), mode="constant", constant_values=pad_value)
    out = np.lib.stride_tricks.sliding_window_view(horizontal, size, axis=1).max(axis=-1)
    vertical = np.pad(out, ((radius, radius), (0, 0)), mode="constant", constant_values=pad_value)
    return np.lib.stride_tricks.sliding_window_view(vertical, size, axis=0).max(axis=-1)


def _normalize_direction(direction: str) -> str:
    key = str(direction or "spread").strip().lower()
    if key in {"choke", "shrink", "内缩"}:
        return "choke"
    return "spread"


def apply_trap(
    channels: np.ndarray,
    channel_names,
    width_mm: float,
    dpi: float,
    spread_names,
    direction: str = "spread",
) -> np.ndarray:
    """Return a new uint8 image with trapping applied to ``spread_names``.

    Spread dilates each selected ink on a Euclidean disk and writes the new
    values only where that ink was lighter, another process or spot channel
    is present, and the source side has a lower weighted ink density than the
    pixel being entered. Choke erodes the selected ink on a disk only where
    it meets a lighter neighbour, and only where the widened ink body still
    exists after an opening, so thin lines and small type are not erased. The
    interior of a solid is left alone, and ink does not grow into blank paper.
    """

    arr = np.asarray(channels)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr.astype(np.float64)), 0, 255).astype(np.uint8)
    else:
        arr = np.array(arr, copy=True)
    radius = trap_radius_px(width_mm, dpi)
    if radius <= 0 or arr.size == 0 or arr.shape[-1] == 0:
        return arr

    names = [str(name) for name in channel_names]
    selected = {str(name) for name in (spread_names or [])}
    if not selected:
        return arr
    count = min(len(names), int(arr.shape[-1]))
    planes = [arr[..., index] for index in range(count)]
    mode = _normalize_direction(direction)
    offsets = _disk_offsets(radius)
    # Weighted ink density of the original pixels, used to decide which side
    # of an edge is the lighter one. Computed before any plane is modified.
    darkness = np.zeros(arr.shape[:2], dtype=np.float32)
    for index in range(count):
        darkness += np.float32(_ink_density(names[index])) * planes[index].astype(np.float32) / np.float32(255.0)

    for index in range(count):
        if names[index] not in selected:
            continue
        others = [planes[other] for other in range(count) if other != index]
        if not others:
            continue
        other = others[0]
        for extra in others[1:]:
            other = np.maximum(other, extra)
        plane = planes[index]
        if mode == "spread":
            grown = _dilate_disk(plane, radius, offsets)
            write = (grown > plane) & (other > 0)
            if np.any(write):
                # Darkness at the neighbour that supplied the grown value.
                source_dark = np.where(
                    (plane == grown) & (plane > 0), darkness, np.float32(-1.0)
                ).astype(np.float32)
                src_dark = _dilate_max(source_dark, radius, -1.0)
                write &= (src_dark >= 0.0) & (src_dark < darkness - np.float32(1e-6))
            planes[index] = np.where(write, grown, plane).astype(np.uint8)
        else:
            shrunk = _erode_disk(plane, radius, offsets)
            near = _dilate_disk(other, radius, offsets) > 0
            if not np.any(near):
                continue
            # Thin-line protection: the opening restores a solid body; pixels
            # an opening would delete belong to a line narrower than the disk.
            opened = _dilate_disk(shrunk, radius, offsets)
            write = (shrunk < plane) & near & (opened >= plane)
            if np.any(write):
                # Only a darker ink pulls back; a lighter one retreating would
                # open a paper gap at the boundary.
                neighbour_dark = np.where(
                    (plane == 0) & (other > 0), darkness, np.float32(-1.0)
                ).astype(np.float32)
                near_dark = _dilate_max(neighbour_dark, radius, -1.0)
                write &= (near_dark >= 0.0) & (darkness > near_dark + np.float32(1e-6))
            planes[index] = np.where(write, shrunk, plane).astype(np.uint8)

    if len(planes) == 1 and np.asarray(channels).ndim == 2:
        return planes[0]
    out = np.stack(planes, axis=-1)
    if arr.shape[-1] > count:
        out = np.concatenate((out, arr[..., count:]), axis=-1)
    return np.ascontiguousarray(out, dtype=np.uint8)


def recommend_trap_mm(
    paper: str = "coated", lpi: float = 150.0, dpi: float = 2540.0
) -> tuple[float, str]:
    """Suggest a trapping width from paper stock and screen ruling.

    Returns ``(mm, explanation)``. These are industry starting points, not a
    press fingerprint; the print shop's own trapping spec always wins.
    """

    base = {
        "coated": 0.08,
        "uncoated": 0.15,
        "newsprint": 0.20,
    }.get(str(paper).lower(), 0.10)
    # Finer screens need a slightly smaller trap; coarse screens a larger one.
    try:
        ruling = float(lpi)
        if ruling > 0:
            factor = 150.0 / ruling
            factor = min(1.3, max(0.7, factor))
            base *= factor
    except (TypeError, ValueError):
        pass
    base = round(min(0.30, max(0.03, base)), 2)
    try:
        pixels = float(base) * float(dpi) / 25.4
    except (TypeError, ValueError):
        pixels = 0.0
    label = {
        "coated": "涂布纸",
        "uncoated": "非涂布纸",
        "newsprint": "新闻纸",
    }.get(str(paper).lower(), "通用")
    note = f"{label}，{lpi:.0f} lpi 建议 {base:.2f} mm（约 {pixels:.0f} 像素 @ {dpi:.0f} dpi）。仅作起点，以印厂实测为准。"
    return base, note


__all__ = ["apply_trap", "trap_radius_px", "recommend_trap_mm"]
