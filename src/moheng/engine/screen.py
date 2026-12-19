"""AM screen angles and a clustered-dot halftone preview (not a plate RIP)."""

from __future__ import annotations

import math

import numpy as np

from .curves import _to_u8
from .preview import _overprint_spot, _spot_table

_BASE_SCREEN_ANGLES = {"C": 15.0, "M": 75.0, "Y": 0.0, "K": 45.0}
_EXTRA_SCREEN_ANGLES = (30.0, 60.0, 22.5, 67.5, 37.5, 52.5, 7.5, 82.5)
_MAX_HALFTONE_PIXELS = 800 * 800

# IS Classic is the default angle set used by the screening panel. IS 方正 keeps
# the older 15/75/0/45 set that ``default_angles`` still returns.
CLASSIC_ANGLE_SET = (165.0, 45.0, 0.0, 105.0)
FOUNDER_ANGLE_SET = (15.0, 75.0, 0.0, 45.0)
CLASSIC_PROCESS = {"C": 165.0, "M": 45.0, "Y": 0.0, "K": 105.0}
FOUNDER_PROCESS = {"C": 15.0, "M": 75.0, "Y": 0.0, "K": 45.0}
_PROCESS_ROWS = ("C", "M", "Y", "K")


def default_angles(channel_names) -> dict[str, float]:
    """C 15°, M 75°, Y 0°, K 45°. Later names cycle through the spot set."""

    angles: dict[str, float] = {}
    extra = 0
    for name in channel_names:
        if name in _BASE_SCREEN_ANGLES:
            angles[name] = _BASE_SCREEN_ANGLES[name]
        else:
            angles[name] = _EXTRA_SCREEN_ANGLES[extra % len(_EXTRA_SCREEN_ANGLES)]
            extra += 1
    return angles


def _circular_distance(a: float, b: float) -> float:
    """Smallest screen-angle distance, folding the 90° AM symmetry."""

    delta = abs(float(a) - float(b)) % 90.0
    return min(delta, 90.0 - delta)


def system_spec(system: str) -> dict:
    """Angle set and default dot for a screening system.

    ``custom`` keeps the classic angle list so the exchange rows still have
    something to show, and does not force a dot shape.
    """

    key = str(system or "classic").strip().lower()
    if key in {"founder", "fangzheng", "方正", "is-founder", "is_founder"}:
        return {
            "id": "founder",
            "angles": FOUNDER_ANGLE_SET,
            "process": dict(FOUNDER_PROCESS),
            "dot": "round",
        }
    if key in {"custom", "自定义"}:
        return {
            "id": "custom",
            "angles": CLASSIC_ANGLE_SET,
            "process": dict(CLASSIC_PROCESS),
            "dot": None,
        }
    return {
        "id": "classic",
        "angles": CLASSIC_ANGLE_SET,
        "process": dict(CLASSIC_PROCESS),
        "dot": "round-square",
    }


def _angle_listed(angle: float, angles) -> bool:
    return any(abs(float(angle) - float(item)) < 0.051 for item in angles)


def _unique_assignment(assignment: dict, rows) -> dict[str, str]:
    """One ink per system-angle row. The first row keeps a duplicated ink."""

    used: set[str] = set()
    resolved: dict[str, str] = {}
    for row in rows:
        ink = str(assignment.get(row, row))
        if ink not in rows or ink in used:
            ink = None
        if ink is None:
            resolved[row] = ""
        else:
            resolved[row] = ink
            used.add(ink)
    for row in rows:
        if resolved[row]:
            continue
        for ink in rows:
            if ink not in used:
                resolved[row] = ink
                used.add(ink)
                break
    return resolved


def assign_screen_angles(
    channel_names,
    system: str = "classic",
    assignment: dict | None = None,
    cycle=None,
    angle_set=None,
) -> dict[str, float]:
    """Map each channel to a screen angle.

    Process rows C/M/Y/K own the system angles (classic 165/45/0/105, 方正
    15/75/0/45). ``assignment`` maps a row to the ink that receives that row's
    angle, so two inks can be swapped. Spot names cycle through ``cycle``.
    When ``cycle`` is omitted, classic uses 165 then 45. A set that does not
    contain both of those uses its first two angles (方正: 15 then 75).
    """

    spec = system_spec(system)
    angles = tuple(float(item) for item in (angle_set or spec["angles"]))
    if angle_set is not None and len(angles) >= 4:
        process = {"C": angles[0], "M": angles[1], "Y": angles[2], "K": angles[3]}
    else:
        process = {key: float(value) for key, value in spec["process"].items()}
    rows = _PROCESS_ROWS
    raw = {row: row for row in rows}
    if assignment:
        for row, ink in assignment.items():
            key = str(row)
            if key in raw:
                raw[key] = str(ink)
    ink_of_row = _unique_assignment(raw, rows)
    ink_angle = {ink_of_row[row]: float(process[row]) for row in rows}

    if cycle is None:
        preferred = (165.0, 45.0)
        cycle_list = [float(angle) for angle in preferred if _angle_listed(angle, angles)]
        # Classic keeps 165 and 45. A set that does not contain both (方正 is
        # 15/75/0/45) uses its own first two angles, same as the panel checkboxes.
        if len(cycle_list) < 2:
            cycle_list = list(angles[:2] or angles)
    else:
        cycle_list = [float(angle) for angle in cycle if _angle_listed(angle, angles)]
        if not cycle_list:
            cycle_list = list(angles)

    result: dict[str, float] = {}
    extra = 0
    for name in channel_names:
        key = str(name)
        if key in ink_angle:
            result[key] = float(ink_angle[key])
            continue
        result[key] = float(cycle_list[extra % len(cycle_list)])
        extra += 1
    return result


def moire_warnings(angles: dict) -> list[str]:
    """Chinese warnings when any pair is under 15° apart modulo 90°."""

    items = list(angles.items())
    warnings: list[str] = []
    for i in range(len(items)):
        name_a, angle_a = items[i]
        for j in range(i + 1, len(items)):
            name_b, angle_b = items[j]
            distance = _circular_distance(angle_a, angle_b)
            if distance < 15.0:
                warnings.append(
                    f"{name_a} 与 {name_b} 网角过近（圆周距离 {distance:.1f}°，小于 15°），可能产生莫尔纹"
                )
    return warnings


def _normalize_dot(dot: str) -> str:
    key = str(dot or "round").strip().lower().replace("_", "-")
    table = {
        "round": "round",
        "ellipse": "ellipse",
        "elliptical": "ellipse",
        "square": "square",
        "line": "line",
        "round-square": "round-square",
        "roundsquare": "round-square",
    }
    return table.get(key, "round")


def _cell_coverage(du: np.ndarray, dv: np.ndarray, kind: str) -> np.ndarray:
    """0 at the cell center, 1 at the far corner of the unit cell."""

    if kind == "square":
        return np.maximum(np.abs(du), np.abs(dv)) / np.float32(0.5)
    if kind == "ellipse":
        # Scaled x stretches the Euclidean metric so the dot grows as an ellipse.
        sx = np.float32(1.6)
        dist = np.sqrt((du * sx) ** 2 + dv ** 2)
        corner = np.sqrt((np.float32(0.5) * sx) ** 2 + np.float32(0.5) ** 2)
        return dist / corner
    if kind == "line":
        # Single-direction ruling: coverage varies only across the rotated axis.
        return np.abs(dv) / np.float32(0.5)
    dist = np.sqrt(du * du + dv * dv)
    return dist / np.sqrt(np.float32(0.5))


def _round_square_coverage(du: np.ndarray, dv: np.ndarray, tone: np.ndarray) -> np.ndarray:
    """Round in highlights and shadows, square through the midtones.

    The blend is ``sin(pi * tone)``: 0 at paper and solid, 1 at 50%.
    """

    round_c = np.sqrt(du * du + dv * dv) / np.sqrt(np.float32(0.5))
    square_c = np.maximum(np.abs(du), np.abs(dv)) / np.float32(0.5)
    blend = np.sin(np.pi * np.clip(tone, 0.0, 1.0)).astype(np.float32)
    return (np.float32(1.0) - blend) * round_c + blend * square_c


def _downsample_box(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    if height * width <= _MAX_HALFTONE_PIXELS:
        return image
    scale = math.sqrt(_MAX_HALFTONE_PIXELS / float(height * width))
    new_h = max(1, int(math.floor(height * scale)))
    new_w = max(1, int(math.floor(width * scale)))
    while new_h * new_w > _MAX_HALFTONE_PIXELS and (new_h > 1 or new_w > 1):
        if new_h >= new_w and new_h > 1:
            new_h -= 1
        elif new_w > 1:
            new_w -= 1
        else:
            break
    ys = np.linspace(0, height - 1, new_h).astype(np.intp)
    xs = np.linspace(0, width - 1, new_w).astype(np.intp)
    return image[ys][:, xs]


def simulate_halftone(
    cmyk_uint8: np.ndarray,
    lpi: float,
    dpi: float,
    angles: dict,
    dot: str,
    channel_names,
    downsample: bool = True,
    spot_colors: dict | None = None,
    modulation: str = "am",
) -> np.ndarray:
    """AM (clustered-dot) or FM (stochastic) halftone preview to uint8 RGB.

    ``period = dpi / lpi`` pixels. Each channel's grid is rotated by its screen
    angle. Round uses Euclidean radius, ellipse a scaled-x radius, square
    Chebyshev distance. Round-square is round in highlights and shadows and
    square through the midtones. Line is a single-direction ruling. Tone 0
    stays a white cell and tone 1 a solid cell. Spots past CMYK darken RGB by
    ``0.35`` times the binary dot. Images above 800×800 pixels are downsampled
    to that budget first unless ``downsample`` is false (the loupe passes a
    small crop at plate resolution and keeps those pixels).
    """

    image = np.asarray(cmyk_uint8)
    if image.ndim == 2:
        image = image[..., np.newaxis]
    if downsample:
        image = _downsample_box(image)
    if image.dtype != np.uint8:
        image = np.clip(np.rint(image.astype(np.float64)), 0, 255).astype(np.uint8)

    height, width = image.shape[:2]
    names = list(channel_names)
    count = min(len(names), image.shape[-1])
    kind = _normalize_dot(dot)
    if not isinstance(angles, dict) or angles is None:
        angles = default_angles(names)

    dpi_value = float(dpi[0] if isinstance(dpi, (tuple, list)) else dpi)
    if not math.isfinite(dpi_value) or dpi_value <= 0:
        dpi_value = 300.0
    lpi_value = float(lpi) if lpi else 150.0
    if not math.isfinite(lpi_value) or lpi_value <= 0:
        lpi_value = 150.0
    period = max(dpi_value / lpi_value, 1e-3)

    tones = image[..., :count].astype(np.float32) / np.float32(255.0)
    yy, xx = np.mgrid[0:height, 0:width]
    xx = xx.astype(np.float32)
    yy = yy.astype(np.float32)

    is_fm = str(modulation or "am").lower() in {"fm", "stochastic", "调频"}

    binaries: list[np.ndarray] = []
    for index in range(count):
        name = names[index]
        tone = tones[..., index]
        if is_fm:
            # Stochastic screen: a fixed per-channel threshold field. Each ink
            # gets its own seed so the FM dots do not land on top of each other.
            rng = np.random.default_rng(1000 + index)
            threshold = rng.random((height, width)).astype(np.float32)
            ink = threshold < tone
        else:
            angle = angles.get(name)
            if angle is None:
                angle = default_angles([name])[name]
            theta = np.float32(math.radians(float(angle)))
            cos_t = np.float32(math.cos(float(theta)))
            sin_t = np.float32(math.sin(float(theta)))
            xr = xx * cos_t + yy * sin_t
            yr = -xx * sin_t + yy * cos_t
            cell_x = np.remainder(xr, np.float32(period)) / np.float32(period)
            cell_y = np.remainder(yr, np.float32(period)) / np.float32(period)
            du = cell_x - np.float32(0.5)
            dv = cell_y - np.float32(0.5)
            if kind == "round-square":
                coverage = _round_square_coverage(du, dv, tone)
            else:
                coverage = _cell_coverage(du, dv, kind)
            coverage = np.clip(coverage, 0.0, 1.0)
            ink = coverage <= tone
        ink = np.where(tone <= np.float32(0.0), False, ink)
        ink = np.where(tone >= np.float32(1.0), True, ink)
        binaries.append(ink.astype(np.float32))

    def channel(index: int) -> np.ndarray:
        if index < len(binaries):
            return binaries[index]
        return np.zeros((height, width), dtype=np.float32)

    cyan, magenta, yellow, black = channel(0), channel(1), channel(2), channel(3)
    red = (1.0 - cyan) * (1.0 - black)
    green = (1.0 - magenta) * (1.0 - black)
    blue = (1.0 - yellow) * (1.0 - black)
    spots = _spot_table(spot_colors)
    for offset, spot in enumerate(binaries[4:]):
        name = names[4 + offset].upper() if 4 + offset < len(names) else ""
        color = spots.get(name)
        if color is None:
            factor = 1.0 - np.float32(0.35) * spot
            red = red * factor
            green = green * factor
            blue = blue * factor
            continue
        over = (
            _overprint_spot(
                np.stack((red, green, blue), axis=-1).astype(np.float64) * 255.0,
                spot.astype(np.float64),
                color,
            )
            / 255.0
        )
        red, green, blue = over[..., 0], over[..., 1], over[..., 2]
    rgb = np.stack((red, green, blue), axis=-1).astype(np.float64)
    return _to_u8(rgb)


def auto_assign_angles(angles: dict, min_gap: float = 15.0) -> tuple[dict, list[str]]:
    """Reassign spot angles so every pair is at least ``min_gap`` apart.

    Process angles (C/M/Y/K) are kept where possible; only spot colours that
    collide are moved to the nearest free slot on the 0..90° circle. Returns
    the new angle map and a human-readable list of changes.
    """

    names = [str(name) for name in (angles or {}).keys()]
    if not names:
        return {}, []
    values: dict[str, float] = {}
    for name in names:
        try:
            values[name] = float(angles[name]) % 90.0
        except (TypeError, ValueError):
            values[name] = 0.0
    process = {"C", "M", "Y", "K"}
    fixed = {name: value for name, value in values.items() if name.upper() in process}
    spots = [name for name in names if name.upper() not in process]
    # Candidate slots every 5°, plus the existing process angles.
    candidates = [float(i) for i in range(0, 90, 5)]
    for value in fixed.values():
        if value not in candidates:
            candidates.append(round(value, 3))
    candidates.sort()
    changes: list[str] = []
    for name in spots:
        current = values[name]
        if all(_circular_distance(current, other) >= min_gap for other in fixed.values()):
            fixed[name] = current
            continue
        best = None
        best_cost = None
        for candidate in candidates:
            if any(_circular_distance(candidate, other) < min_gap for other in fixed.values()):
                continue
            cost = _circular_distance(candidate, current)
            if best_cost is None or cost < best_cost:
                best, best_cost = candidate, cost
        if best is None:
            # Too many spots to fit: keep the original; warn instead.
            fixed[name] = current
            changes.append(f"{name} 无法自动避开（专色过多）")
        else:
            fixed[name] = best
            if abs(best - current) > 0.05:
                changes.append(f"{name}：{current:.1f}° → {best:.1f}°")
    # Keep process angles exactly as entered; only spot angles were changed.
    result = {name: float(angles[name]) if name in process else float(fixed[name]) for name in names}
    remaining = [warning for warning in moire_warnings(result) if "小于 15°" in warning]
    return result, changes + remaining


__all__ = [
    "default_angles",
    "auto_assign_angles",
    "moire_warnings",
    "simulate_halftone",
    "assign_screen_angles",
    "system_spec",
    "CLASSIC_ANGLE_SET",
    "FOUNDER_ANGLE_SET",
    "CLASSIC_PROCESS",
    "FOUNDER_PROCESS",
]
