"""Tone-value-increase curves and the plate LUT that cancels them."""

from __future__ import annotations

import numpy as np

from .curves import _to_u8


def tvi_curve_from_midtone(gain50: float) -> list[tuple[float, float]]:
    """Smooth TVI samples of ``gain(t) = gain50 * sin(pi * t)``.

    Knots are tone 0, 0.25, 0.5, 0.75 and 1. Gain is absolute (0.16 = +16
    points) and is zero at paper and at solid.
    """

    gain = float(gain50)
    tones = (0.0, 0.25, 0.5, 0.75, 1.0)
    return [(t, gain * float(np.sin(np.pi * t))) for t in tones]


def _gain_knots(tvi_points) -> tuple[np.ndarray, np.ndarray]:
    if not tvi_points:
        return np.array([0.0, 1.0], dtype=np.float64), np.array([0.0, 0.0], dtype=np.float64)
    ordered = sorted((float(tone), float(gain)) for tone, gain in tvi_points)
    xs: list[float] = []
    ys: list[float] = []
    for tone, gain in ordered:
        tone = min(1.0, max(0.0, tone))
        if xs and abs(xs[-1] - tone) <= 1e-12:
            ys[-1] = gain
        else:
            xs.append(tone)
            ys.append(gain)
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def compensation_lut(tvi_points, size: int = 256) -> np.ndarray:
    """Uint8 LUT mapping a target tone to the file tone that prints it.

    TVI is read as ``printed = file + gain(file)``. Gain is interpolated over
    tone. For each target on the ``size`` grid, the file value whose printed
    tone is closest (same grid) is chosen. Endpoints stay 0 and 255 so paper
    and solid are not moved.
    """

    size = int(size)
    if size <= 0:
        return np.zeros(0, dtype=np.uint8)
    if size == 1:
        return np.zeros(1, dtype=np.uint8)
    tones, gains = _gain_knots(tvi_points)
    file_axis = np.linspace(0.0, 1.0, size)
    gain = np.interp(file_axis, tones, gains)
    printed = file_axis + gain
    # (target, candidate file). 256² is tiny; argmin picks the smallest file
    # value when several land equally close.
    distance = np.abs(printed[np.newaxis, :] - file_axis[:, np.newaxis])
    nearest = np.argmin(distance, axis=1)
    lut = _to_u8(file_axis[nearest])
    lut[0] = 0
    lut[-1] = 255
    return lut


def parse_tvi_csv(text: str) -> dict[str, list[tuple[float, float]]]:
    """Parse measured TVI rows into per-channel ``(tone, gain)`` knots.

    Each non-empty, non-``#`` line holds ``channel, tone, gain`` separated by
    comma, semicolon, tab or spaces, for example ``C,25,6`` / ``M,50,16``.
    Values are read as percent; if every tone is <= 1 the numbers are taken
    as fractions. Endpoints (0, 0) and (1, 0) are added when missing so paper
    and solid stay fixed. Unknown channels are kept (spot channels can have
    their own compensation); rows that cannot be parsed are skipped.
    """

    rows: list[tuple[str, float, float]] = []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part for part in line.replace(",", " ").replace(";", " ").replace("\t", " ").split(" ") if part]
        if len(parts) < 3:
            continue
        try:
            tone = float(parts[1])
            gain = float(parts[2])
        except ValueError:
            continue
        if not np.isfinite(tone) or not np.isfinite(gain):
            continue
        rows.append((parts[0].strip(), tone, gain))
    if not rows:
        return {}
    fractions = all(0.0 <= tone <= 1.0 for _name, tone, _gain in rows) and max(
        abs(gain) for _name, _tone, gain in rows
    ) <= 0.5
    scale = 1.0 if fractions else 1.0 / 100.0
    tables: dict[str, dict[float, float]] = {}
    for name, tone, gain in rows:
        tone = tone * scale
        gain = gain * scale
        if tone < 0.0 or tone > 1.0:
            continue
        tables.setdefault(name, {})[round(tone, 4)] = gain
    out: dict[str, list[tuple[float, float]]] = {}
    for name, table in tables.items():
        table.setdefault(0.0, 0.0)
        table.setdefault(1.0, 0.0)
        out[name] = [(float(tone), float(gain)) for tone, gain in sorted(table.items())]
    return out


__all__ = ["tvi_curve_from_midtone", "compensation_lut", "parse_tvi_csv"]
