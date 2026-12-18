"""Ordered color pipeline: convert, GCR/TAC, tone curves/TVI, TAC re-check, trap."""

from __future__ import annotations

import numpy as np

from .compensation import compensation_lut
from .convert import image_to_lab, inspect_icc, srgb_profile_bytes
from .convert import convert_color
from .curves import apply_luts, lut_from_points
from .ink import apply_gcr, coverage_stats, delta_e_2000, delta_e_stats, enforce_tac, gray_axis_black_lut
from .trap import apply_trap

_DE_LIMIT = 200_000

_LIMITS = {
    "gcr_strength": (0.0, 1.0),
    "gcr_black_start": (0.0, 1.0),
    "gcr_black_width": (0.0, 1.0),
    "tac_limit": (1.0, 4.0),
    "trap_mm": (0.0, 2.0),
}


def _param_float(params: dict, key: str, default: float, lo: float | None = None, hi: float | None = None) -> float:
    """Read a numeric parameter; bad text falls back to the default.

    Ink parameters come from sliders, JSON and tests, so an out-of-range or
    non-numeric value must clamp instead of aborting the whole preview.
    """

    value = params.get(key, default)
    if value is None or isinstance(value, bool):
        value = default
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float(default)
    if not np.isfinite(number):
        number = float(default)
    bounds = _LIMITS.get(key)
    if bounds is not None:
        lo = bounds[0] if lo is None else lo
        hi = bounds[1] if hi is None else hi
    if lo is not None:
        number = max(float(lo), number)
    if hi is not None:
        number = min(float(hi), number)
    return number


def _rgb_source_profile(params: dict) -> tuple[bytes, str | None]:
    """Source profile for RGB→CMYK: explicit import, then embedded, then sRGB.

    A file's embedded RGB profile (for example Adobe RGB) must win over the
    sRGB assumption, otherwise saturated colours separate to the wrong inks.
    A profile of the wrong colour space or an unusable embedded profile falls
    back with a note instead of failing the open.
    """

    fallback_note: str | None = None
    explicit = params.get("source_profile")
    if explicit:
        info = inspect_icc(explicit)
        if info["valid"] and info["space"] in {"RGB", "GRAY"}:
            return bytes(explicit), None
        fallback_note = "导入的源描述文件不是 RGB/灰度输入描述文件，已忽略"
    embedded = params.get("embedded_source_profile")
    if embedded:
        info = inspect_icc(embedded)
        if info["valid"] and info["space"] in {"RGB", "GRAY"}:
            return bytes(embedded), fallback_note
        return srgb_profile_bytes(), fallback_note or "文件内嵌的源描述文件无法使用，已按 sRGB 转换"
    return srgb_profile_bytes(), fallback_note


def _cmyk_source_profile(params: dict) -> tuple[bytes | None, str | None]:
    """CMYK source profile for re-separation or gray-axis generation."""

    for candidate in (params.get("source_profile"), params.get("embedded_source_profile")):
        if not candidate:
            continue
        info = inspect_icc(candidate)
        if info["valid"] and info["space"] == "CMYK":
            return bytes(candidate), None
    return None, "缺少可用的 CMYK 源描述文件，已保持原分色"


def _cmyk_axis_profile(params: dict) -> bytes | None:
    """Profile that defines the printing condition of a CMYK raster."""

    if params.get("reseparate") and params.get("dest_profile"):
        return params.get("dest_profile")
    fallback = None
    for candidate in (params.get("dest_profile"), params.get("source_profile"), params.get("embedded_source_profile")):
        if not candidate:
            continue
        if fallback is None:
            fallback = candidate
        info = inspect_icc(candidate)
        if info["valid"] and info["space"] == "CMYK":
            return candidate
    # An unusable profile still goes to the LUT builder so its identity
    # fallback is reported as "cannot build gray axis" rather than "missing".
    return fallback


def _channel_count(channels: np.ndarray) -> int:
    arr = np.asarray(channels)
    if arr.ndim == 2:
        return 1
    if arr.ndim == 3:
        return int(arr.shape[-1])
    return 0


def _as_uint8(channels: np.ndarray) -> np.ndarray:
    arr = np.asarray(channels)
    if arr.dtype == np.uint8:
        return np.array(arr, copy=True)
    return np.clip(np.rint(arr.astype(np.float64)), 0, 255).astype(np.uint8)


def _is_identity_curve(points) -> bool:
    if not points:
        return True
    for x, y in points:
        xf = float(x)
        yf = float(y)
        if abs(xf - yf) > 1e-9 or xf < -1e-9 or xf > 1.0 + 1e-9:
            return False
    return True


def _will_be_cmyk(channels: np.ndarray, color_mode: str, params: dict) -> bool:
    mode = (color_mode or "").lower()
    if mode == "cmyk":
        return _channel_count(channels) >= 4
    if mode == "gray":
        return True
    if mode == "rgb" and bool(params.get("convert", True)):
        return True
    return False


def _resolve_black_lut(channels: np.ndarray, color_mode: str, params: dict):
    """Gray-axis LUT once per job, plus a note when the mapping is not real.

    Unused when GCR strength is 0, so skip it. The identity table means the
    profile could not transform CMYK or no printing profile exists; K is then
    added 1:1, which changes density, so the operator has to be told.
    """

    strength = _param_float(params, "gcr_strength", 0.0)
    if strength <= 0.0 or not _will_be_cmyk(channels, color_mode, params):
        return None, None
    if not bool(params.get("use_gray_axis", True)):
        return None, "已关闭灰轴匹配：黑版按替代量等量增加，密度可能偏离"
    mode = (color_mode or "").lower()
    if mode == "rgb":
        profile = params.get("dest_profile")
    else:
        profile = _cmyk_axis_profile(params)
    if not profile:
        return None, "未导入印刷描述文件：黑版按替代量等量增加（未按灰轴匹配），密度可能偏离"
    lut = gray_axis_black_lut(profile)
    identity = np.linspace(0.0, 1.0, int(np.asarray(lut).size), dtype=np.float64)
    if np.asarray(lut).size <= 1 or np.allclose(lut, identity, atol=1e-6):
        return lut, "印刷描述文件无法建立灰轴映射：黑版按替代量等量增加，密度可能偏离"
    return lut, None


def _delta_plan(color_mode: str, params: dict):
    mode = (color_mode or "").lower()
    convert = bool(params.get("convert", True))
    strength = _param_float(params, "gcr_strength", 0.0)
    source = params.get("source_profile")
    dest = params.get("dest_profile")
    if mode == "rgb" and convert and dest:
        return {
            "kind": "cross",
            "src_profile": _rgb_source_profile(params)[0],
            "dst_profile": dest,
        }
    if mode == "cmyk" and bool(params.get("reseparate")) and dest:
        source_cmyk, _note = _cmyk_source_profile(params)
        if source_cmyk:
            return {"kind": "resep", "src_profile": source_cmyk, "dst_profile": dest}
    profile = dest or source
    if strength > 0.0 and profile and mode in ("cmyk", "gray"):
        return {"kind": "cmyk", "profile": profile}
    if strength > 0.0 and profile and mode == "rgb" and convert and not dest:
        return None
    return None


def _sample_rc(height: int, width: int, limit: int = _DE_LIMIT):
    n = int(height) * int(width)
    if n <= 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    step = 1 if n <= limit else int(np.ceil(n / float(limit)))
    index = np.arange(0, n, step, dtype=np.int64)[:limit]
    return (index // width).astype(np.int32), (index % width).astype(np.int32)


def _promote_gray(original: np.ndarray) -> np.ndarray:
    if original.ndim == 2:
        gray = original
        height, width = original.shape
    else:
        height, width = original.shape[:2]
        gray = original[..., 0]
    out = np.zeros((height, width, 4), dtype=np.uint8)
    out[..., 3] = np.clip(gray, 0, 255).astype(np.uint8)
    return out


def _apply_named_luts(work: np.ndarray, names: list[str], mapping: dict, kind: str) -> np.ndarray:
    luts = {}
    for index, name in enumerate(names):
        points = mapping.get(name) if mapping else None
        if not points:
            continue
        if kind == "curve" and _is_identity_curve(points):
            continue
        if kind == "tvi":
            luts[index] = compensation_lut(points)
        else:
            luts[index] = lut_from_points(points)
    if luts:
        return apply_luts(work, luts)
    return work


def _process_tile(channels, channel_names, color_mode, params, black_lut, de_plan):
    notes: list[str] = []
    mode = (color_mode or "").lower()
    names = list(channel_names)
    original = np.asarray(channels)

    if mode == "rgb" and bool(params.get("convert", True)):
        source, source_note = _rgb_source_profile(params)
        if source_note:
            notes.append(source_note)
        work, note = convert_color(
            original,
            "rgb",
            "cmyk",
            source,
            params.get("dest_profile"),
            params.get("intent", "relative"),
            bool(params.get("black_point_compensation", True)),
        )
        if note:
            notes.append(note)
        names = ["C", "M", "Y", "K"]
        mode = "cmyk"
    elif mode == "gray":
        work = _promote_gray(original)
        names = ["C", "M", "Y", "K"]
        mode = "cmyk"
        notes.append("灰度已放入黑版")
    elif mode == "cmyk" and bool(params.get("reseparate")) and params.get("dest_profile"):
        work = _as_uint8(original)
        cmyk_source, source_note = _cmyk_source_profile(params)
        if cmyk_source is None:
            notes.append(source_note)
        else:
            work, _convert_note = convert_color(
                work,
                "cmyk",
                "cmyk",
                cmyk_source,
                params.get("dest_profile"),
                params.get("intent", "relative"),
                bool(params.get("black_point_compensation", True)),
            )
            notes.append("已按印刷描述文件重新分色（CMYK→CMYK）")
    else:
        work = _as_uint8(original)

    tac_limit = _param_float(params, "tac_limit", 3.2)
    is_cmyk = mode == "cmyk" and work.ndim == 3 and work.shape[-1] >= 4
    before_gcr = None
    if is_cmyk:
        if de_plan and de_plan.get("kind") == "cmyk":
            before_gcr = np.array(work, copy=True)
        work = apply_gcr(
            work,
            strength=_param_float(params, "gcr_strength", 0.0),
            black_start=_param_float(params, "gcr_black_start", 0.0),
            black_width=_param_float(params, "gcr_black_width", 1.0),
            tac_limit=tac_limit,
            black_lut=black_lut,
        )

    # Plate compensation and curves act on the final ink amounts: after GCR so
    # the black plate that GCR created is compensated as well, and before the
    # final TAC check because a curve can lift C/M/Y back above the limit.
    work = _apply_named_luts(work, names, params.get("tvi") or {}, "tvi")
    work = _apply_named_luts(work, names, params.get("curves") or {}, "curve")
    if is_cmyk:
        work = enforce_tac(work, tac_limit)

    if de_plan and de_plan.get("kind") == "cross":
        before_de = original if original.ndim == 3 else original[..., np.newaxis]
    elif de_plan and de_plan.get("kind") == "resep":
        before_de = _as_uint8(original)
    elif de_plan and de_plan.get("kind") == "cmyk":
        before_de = before_gcr
    else:
        before_de = None
    meta = {"notes": notes, "channel_names": names, "color_mode": mode}
    return work, meta, before_de


def _delta_on_samples(before: np.ndarray, after: np.ndarray, plan: dict):
    try:
        if before.size == 0:
            return None
        if plan["kind"] == "cross":
            lab_b = image_to_lab(before.reshape(1, -1, before.shape[-1]), "rgb", plan["src_profile"])
            lab_a = image_to_lab(after.reshape(1, -1, after.shape[-1]), "cmyk", plan["dst_profile"])
        elif plan["kind"] == "resep":
            lab_b = image_to_lab(before.reshape(1, -1, before.shape[-1]), "cmyk", plan["src_profile"])
            lab_a = image_to_lab(after.reshape(1, -1, after.shape[-1]), "cmyk", plan["dst_profile"])
        else:
            lab_b = image_to_lab(before.reshape(1, -1, before.shape[-1]), "cmyk", plan["profile"])
            lab_a = image_to_lab(after.reshape(1, -1, after.shape[-1]), "cmyk", plan["profile"])
        delta = lab_b - lab_a
        de = np.sqrt(np.sum(delta * delta, axis=-1))
        keep = np.isfinite(de)
        de = de[keep]
        if de.size == 0:
            return {"mean": None, "max": None}
        de00 = delta_e_2000(lab_b[keep], lab_a[keep])
        return {
            "mean": float(np.mean(de)),
            "max": float(np.max(de)),
            "de00_mean": float(np.mean(de00)),
            "de00_max": float(np.max(de00)),
        }
    except Exception:
        return {"mean": None, "max": None}


def _trap_dpi(params: dict) -> float:
    value = params.get("trap_dpi", params.get("dpi", 300.0))
    if isinstance(value, (tuple, list)):
        value = value[0] if value else 300.0
    try:
        dpi = float(value)
    except (TypeError, ValueError):
        return 300.0
    if dpi <= 0:
        return 300.0
    return dpi


def _apply_trap(work: np.ndarray, names: list[str], params: dict) -> np.ndarray:
    """Trap after GCR so the plates that get exported already include it.

    ``trap_mm`` of 0 leaves the image alone. ``trap_dpi`` is the pixel scale of
    this raster (the preview proxy and the export raster pass their own dpi).
    """

    mm = _param_float(params, "trap_mm", 0.0)
    if mm <= 0.0 or work.ndim != 3 or work.shape[-1] < 1:
        return work
    selected = params.get("trap_channels") or []
    if not selected:
        return work
    return apply_trap(
        work,
        names,
        mm,
        _trap_dpi(params),
        list(selected),
        str(params.get("trap_direction") or "spread"),
    )


def _empty_info(channel_names, color_mode):
    return {
        "notes": [],
        "stats": None,
        "delta_e": None,
        "channel_names": list(channel_names),
        "color_mode": color_mode,
    }


def _apply(channels, channel_names, color_mode, params, tile_rows):
    """Shared path for a single pass and for row tiles.

    Pixel math does not cross rows, so concatenating tiles matches one pass.
    The gray-axis LUT is built once. Coverage and ΔE are measured on the
    assembled image (ΔE via the same stride sample either way).
    """

    params = {} if params is None else params
    arr = np.asarray(channels)
    if arr.ndim not in (2, 3):
        raise ValueError("channels must have shape (H, W) or (H, W, N)")
    height = int(arr.shape[0])
    width = int(arr.shape[1]) if arr.ndim >= 2 else 0
    if height == 0 or width == 0:
        work, meta, _ = _process_tile(arr, channel_names, color_mode, params, None, None)
        work = _apply_trap(work, list(meta["channel_names"]), params)
        info = _empty_info(meta["channel_names"], meta["color_mode"])
        info["notes"] = meta["notes"]
        if meta["color_mode"] == "cmyk" and work.ndim == 3 and work.shape[-1] >= 4:
            info["stats"] = coverage_stats(work, tac_limit=_param_float(params, "tac_limit", 3.2))
        return work, info

    black_lut, black_note = _resolve_black_lut(arr, color_mode, params)
    tac_limit = _param_float(params, "tac_limit", 3.2)
    de_plan = _delta_plan(color_mode, params)
    rows_idx, cols_idx = _sample_rc(height, width) if de_plan else (None, None)

    if tile_rows is None or int(tile_rows) <= 0 or int(tile_rows) >= height:
        ranges = [(0, height)]
    else:
        step = int(tile_rows)
        ranges = [(y, min(height, y + step)) for y in range(0, height, step)]

    pieces = []
    sample_before = []
    sample_after = []
    meta = None
    for y0, y1 in ranges:
        tile = arr[y0:y1]
        out, tile_meta, before_de = _process_tile(
            tile, channel_names, color_mode, params, black_lut, de_plan
        )
        pieces.append(out)
        if meta is None:
            meta = tile_meta
        if de_plan and before_de is not None and rows_idx is not None and rows_idx.size:
            selected = (rows_idx >= y0) & (rows_idx < y1)
            if np.any(selected):
                local_rows = rows_idx[selected] - y0
                local_cols = cols_idx[selected]
                sample_before.append(np.asarray(before_de)[local_rows, local_cols])
                sample_after.append(out[local_rows, local_cols])

    result = pieces[0] if len(pieces) == 1 else np.concatenate(pieces, axis=0)
    # Trap sees the whole page so a row tile does not cut the spread short.
    result = _apply_trap(result, list(meta["channel_names"]), params)
    stats = None
    if meta["color_mode"] == "cmyk" and result.ndim == 3 and result.shape[-1] >= 4:
        stats = coverage_stats(result, tac_limit=tac_limit)
    notes = list(meta["notes"])
    if black_note and black_note not in notes:
        notes.append(black_note)
    if stats is not None and stats.get("max_tac", 0.0) > tac_limit + 1.0 / 255.0:
        notes.append(
            f"陷印后边缘总墨量超过上限（最大 {stats['max_tac'] * 100:.0f}%，上限 {tac_limit * 100:.0f}%），请检查陷印宽度与通道"
        )
    delta = None
    if de_plan and sample_before:
        delta = _delta_on_samples(
            np.concatenate(sample_before, axis=0),
            np.concatenate(sample_after, axis=0),
            de_plan,
        )
    elif de_plan:
        delta = {"mean": None, "max": None}
    return result, {
        "notes": notes,
        "stats": stats,
        "delta_e": delta,
        "channel_names": list(meta["channel_names"]),
        "color_mode": meta["color_mode"],
    }


def apply_pipeline(channels, channel_names, color_mode, params) -> tuple[np.ndarray, dict]:
    """Run convert → GCR/TAC → TVI → curves → TAC re-check → trap.

    RGB with ``convert`` (default true) becomes CMYK via ``convert_color``,
    using an imported ``source_profile``, else a valid embedded RGB profile
    (``embedded_source_profile``), else sRGB, and ``dest_profile``. A supplied
    destination profile that cannot be used raises ``ColorConversionError``;
    only the no-profile case falls back to the naive UCR split with the note
    ``未按印刷标准``. Gray is placed on K with C=M=Y=0 and the note
    ``灰度已放入黑版``.

    CMYK then gets GCR and the TAC clamp. When ``use_gray_axis`` is set and a
    destination (else source) profile exists, removed neutral CMY is mapped
    through that profile's L* before it is added to K; when the mapping is not
    available the note explains that K is added 1:1. Compensation LUTs from
    ``params["tvi"]`` and curve LUTs from ``params["curves"]`` are keyed by the
    channel name in effect after conversion and applied *after* GCR, so a K
    plate created by GCR is compensated too. A final TAC clamp re-checks the
    limit because a curve can lift C/M/Y again. Trapping runs last when
    ``trap_mm`` is greater than 0. The selected names in ``trap_channels``
    spread or choke by ``trap_mm * trap_dpi / 25.4`` pixels; spread is gated
    so a lighter ink enters a darker neighbour only. Coverage stats include
    the trap. ΔE samples are taken before the trap.

    The info dict contains ``notes``, ``stats`` (coverage of a CMYK result,
    otherwise None), ``delta_e`` (mean/max CIE76 plus ``de00_mean`` /
    ``de00_max`` CIEDE2000 when a profile was available and convert or GCR
    ran; otherwise None), plus ``channel_names`` and ``color_mode``.
    """

    return _apply(channels, channel_names, color_mode, params, tile_rows=None)


def apply_pipeline_tiled(channels, channel_names, color_mode, params, tile_rows: int = 512):
    """Same result as ``apply_pipeline``, processed in row tiles.

    The gray-axis black LUT is computed once for the whole image.
    """

    return _apply(channels, channel_names, color_mode, params, tile_rows=tile_rows)


def make_proxy(channels: np.ndarray, max_edge: int = 1600) -> np.ndarray:
    """Uint8 downsample by an integer stride so the long edge is <= ``max_edge``."""

    arr = np.asarray(channels)
    if arr.ndim < 2:
        return np.array(arr, copy=True)
    height, width = int(arr.shape[0]), int(arr.shape[1])
    long_edge = max(height, width)
    if max_edge is None or int(max_edge) <= 0 or long_edge <= int(max_edge):
        return np.array(arr, copy=True)
    stride = int(np.ceil(long_edge / float(max_edge)))
    stride = max(stride, 1)
    return np.array(arr[::stride, ::stride], copy=True)


# Re-exported so a caller can measure ΔE without going through the pipeline.
__all__ = ["apply_pipeline", "apply_pipeline_tiled", "make_proxy", "delta_e_stats"]
