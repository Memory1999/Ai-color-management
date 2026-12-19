"""Coverage, TAC limiting, GCR, gray-axis black, and CIE76."""

from __future__ import annotations

import numpy as np

from .convert import image_to_lab
from .curves import _to_u8


def _first4(cmyk: np.ndarray) -> np.ndarray:
    """Float64 ink fractions for the first four channels, missing ones as 0."""

    arr = np.asarray(cmyk)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    planes = arr[..., : min(4, arr.shape[-1])].astype(np.float64)
    if np.issubdtype(arr.dtype, np.integer):
        planes = planes / 255.0
    if planes.shape[-1] < 4:
        pad = np.zeros(planes.shape[:-1] + (4,), dtype=np.float64)
        pad[..., : planes.shape[-1]] = planes
        planes = pad
    return planes


def tac_heatmap(cmyk: np.ndarray) -> np.ndarray:
    """Float32 TAC (sum of the first four channels, 0..4) for each pixel."""

    return _first4(cmyk).sum(axis=-1).astype(np.float32)


def coverage_stats(cmyk_uint8: np.ndarray, tac_limit: float = 3.0) -> dict:
    """Mean C,M,Y,K coverage plus TAC summaries.

    Coverage and TAC are in 0..1 ink units (TAC can reach 4). ``area_over_limit``
    is the fraction of pixels with TAC greater than ``tac_limit``.
    ``area_over_300`` is the fraction with TAC greater than 3.0.
    """

    planes = _first4(cmyk_uint8)
    tac = planes.sum(axis=-1)
    empty = tac.size == 0
    if empty:
        means = np.zeros(4, dtype=np.float64)
        mean_tac = 0.0
        max_tac = 0.0
        area_over_limit = 0.0
        area_over_300 = 0.0
    else:
        means = planes.reshape(-1, 4).mean(axis=0)
        mean_tac = float(tac.mean())
        max_tac = float(tac.max())
        area_over_limit = float(np.mean(tac > float(tac_limit)))
        area_over_300 = float(np.mean(tac > 3.0))
    coverage = {
        "C": float(means[0]),
        "M": float(means[1]),
        "Y": float(means[2]),
        "K": float(means[3]),
    }
    return {
        "C": coverage["C"],
        "M": coverage["M"],
        "Y": coverage["Y"],
        "K": coverage["K"],
        "coverage": coverage,
        "mean_tac": mean_tac,
        "max_tac": max_tac,
        "area_over_limit": area_over_limit,
        "area_over_300": area_over_300,
    }


def _sample_lut(lut: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """Linear sample of a uint8 or 0..1 float LUT. ``amount`` is 0..1."""

    table = np.asarray(lut)
    if table.ndim != 1 or table.size == 0:
        return np.clip(np.asarray(amount, dtype=np.float64), 0.0, 1.0)
    if np.issubdtype(table.dtype, np.integer):
        values = table.astype(np.float64) / 255.0
    else:
        values = table.astype(np.float64)
        peak = float(np.nanmax(values)) if values.size else 0.0
        if peak > 1.5:
            values = values / 255.0
    values = np.clip(values, 0.0, 1.0)
    if values.size == 1:
        return np.full(np.shape(amount), float(values[0]), dtype=np.float64)
    position = np.clip(np.asarray(amount, dtype=np.float64), 0.0, 1.0) * (values.size - 1)
    i0 = np.floor(position).astype(np.int32)
    i1 = np.minimum(i0 + 1, values.size - 1)
    frac = position - i0
    return values[i0] * (1.0 - frac) + values[i1] * frac


def _enforce_tac_u8(ci, mi, yi, ki, tac_limit: float):
    """Shave CMY only so the integer sum stays within tac_limit + 1/255.

    K is never increased here. If K alone already exceeds the limit, CMY go to
    zero and K is left as it is.
    """

    max_sum = float(tac_limit) * 255.0 + 1.0
    total = ci + mi + yi + ki
    excess = total.astype(np.float64) - max_sum
    remove = np.ceil(np.maximum(excess, 0.0) - 1e-6)
    remove = np.maximum(remove, 0.0).astype(np.int32)
    cmy = ci + mi + yi
    remove = np.minimum(remove, np.maximum(cmy, 0))

    raw_c = np.zeros(ci.shape, dtype=np.float64)
    raw_m = np.zeros(ci.shape, dtype=np.float64)
    raw_y = np.zeros(ci.shape, dtype=np.float64)
    cmy_f = cmy.astype(np.float64)
    safe = cmy > 0
    np.divide(ci.astype(np.float64), cmy_f, out=raw_c, where=safe)
    np.divide(mi.astype(np.float64), cmy_f, out=raw_m, where=safe)
    np.divide(yi.astype(np.float64), cmy_f, out=raw_y, where=safe)
    raw_c *= remove
    raw_m *= remove
    raw_y *= remove
    rc = np.minimum(np.floor(raw_c + 1e-9).astype(np.int32), ci)
    rm = np.minimum(np.floor(raw_m + 1e-9).astype(np.int32), mi)
    ry = np.minimum(np.floor(raw_y + 1e-9).astype(np.int32), yi)
    left = remove - (rc + rm + ry)
    frac_c = raw_c - np.floor(raw_c)
    frac_m = raw_m - np.floor(raw_m)
    frac_y = raw_y - np.floor(raw_y)
    for _ in range(3):
        if not np.any(left > 0):
            break
        can_c = (left > 0) & ((ci - rc) > 0)
        can_m = (left > 0) & ((mi - rm) > 0)
        can_y = (left > 0) & ((yi - ry) > 0)
        score_c = np.where(can_c, frac_c, -1.0)
        score_m = np.where(can_m, frac_m, -1.0)
        score_y = np.where(can_y, frac_y, -1.0)
        which = np.argmax(np.stack((score_c, score_m, score_y), axis=-1), axis=-1)
        best = np.maximum(np.maximum(score_c, score_m), score_y)
        do = best >= 0.0
        rc += ((which == 0) & do).astype(np.int32)
        rm += ((which == 1) & do).astype(np.int32)
        ry += ((which == 2) & do).astype(np.int32)
        frac_c = np.where((which == 0) & do, -1.0, frac_c)
        frac_m = np.where((which == 1) & do, -1.0, frac_m)
        frac_y = np.where((which == 2) & do, -1.0, frac_y)
        left = left - do.astype(np.int32)

    ci = ci - rc
    mi = mi - rm
    yi = yi - ry
    for _ in range(4):
        total = ci + mi + yi + ki
        over = total.astype(np.float64) > max_sum + 1e-6
        if not np.any(over):
            break
        stacked = np.stack((ci, mi, yi), axis=-1)
        which = np.argmax(stacked, axis=-1)
        can = over & (stacked.max(axis=-1) > 0)
        if not np.any(can):
            break
        ci = ci - ((which == 0) & can).astype(np.int32)
        mi = mi - ((which == 1) & can).astype(np.int32)
        yi = yi - ((which == 2) & can).astype(np.int32)
    return (
        np.clip(ci, 0, 255).astype(np.uint8),
        np.clip(mi, 0, 255).astype(np.uint8),
        np.clip(yi, 0, 255).astype(np.uint8),
        np.clip(ki, 0, 255).astype(np.uint8),
    )


def apply_gcr(
    cmyk_uint8: np.ndarray,
    strength: float,
    black_start: float,
    black_width: float,
    tac_limit: float,
    black_lut: np.ndarray | None = None,
) -> np.ndarray:
    """Gray-component replacement on the first four channels.

    ``g = min(C, M, Y)``. Removal is ``strength * smoothstep((g-start)/width) * g``
    unless strength or width is <= 0. The same amount is subtracted from C, M
    and Y, so chromatic excess is kept. K increases by that amount, or by a
    lookup of it when ``black_lut`` is given (uint8 or float 0..1). If TAC
    exceeds ``tac_limit``, C, M and Y are scaled together so they sum to
    ``max(0, tac_limit - K)``. K is never increased by that clamp. Spot channels
    past K are copied unchanged.
    """

    src = np.asarray(cmyk_uint8)
    if src.dtype != np.uint8:
        src = np.clip(np.rint(src.astype(np.float64)), 0, 255).astype(np.uint8)
    else:
        src = np.array(src, copy=True)
    if src.ndim != 3 or src.shape[-1] < 4:
        return src

    c = src[..., 0].astype(np.float64) / 255.0
    m = src[..., 1].astype(np.float64) / 255.0
    y = src[..., 2].astype(np.float64) / 255.0
    k = src[..., 3].astype(np.float64) / 255.0
    gray = np.minimum(np.minimum(c, m), y)
    strength_f = float(strength)
    width = float(black_width)
    if width <= 0.0 or strength_f <= 0.0:
        remove = np.zeros_like(gray)
    else:
        t = np.clip((gray - float(black_start)) / width, 0.0, 1.0)
        smooth = t * t * (3.0 - 2.0 * t)
        remove = strength_f * smooth * gray

    c = np.clip(c - remove, 0.0, 1.0)
    m = np.clip(m - remove, 0.0, 1.0)
    y = np.clip(y - remove, 0.0, 1.0)
    if black_lut is None:
        k_add = remove
    else:
        k_add = _sample_lut(black_lut, remove)
    k = np.clip(np.minimum(1.0, k + k_add), 0.0, 1.0)

    sum_cmy = c + m + y
    total = sum_cmy + k
    over = total > float(tac_limit)
    target = np.maximum(float(tac_limit) - k, 0.0)
    scale = np.ones(sum_cmy.shape, dtype=np.float64)
    positive = over & (sum_cmy > 1e-12)
    np.divide(target, sum_cmy, out=scale, where=positive)
    scale = np.where(over & ~positive, 0.0, scale)
    scale = np.minimum(scale, 1.0)
    c = np.clip(c * scale, 0.0, 1.0)
    m = np.clip(m * scale, 0.0, 1.0)
    y = np.clip(y * scale, 0.0, 1.0)

    ci = _to_u8(c).astype(np.int32)
    mi = _to_u8(m).astype(np.int32)
    yi = _to_u8(y).astype(np.int32)
    ki = _to_u8(k).astype(np.int32)
    ci, mi, yi, ki = _enforce_tac_u8(ci, mi, yi, ki, float(tac_limit))
    src[..., 0] = ci
    src[..., 1] = mi
    src[..., 2] = yi
    src[..., 3] = ki
    return src


def enforce_tac(cmyk_uint8: np.ndarray, tac_limit: float) -> np.ndarray:
    """Clamp the first four channels to ``tac_limit`` without touching spots.

    Used after tone curves: a plate curve can lift C/M/Y after GCR and push
    the pixel back over the limit, so the invariant has to be re-checked on
    the final values. K is never changed here. Returns a new array.
    """

    src = np.asarray(cmyk_uint8)
    if src.dtype != np.uint8:
        src = np.clip(np.rint(src.astype(np.float64)), 0, 255).astype(np.uint8)
    else:
        src = np.array(src, copy=True)
    if src.ndim != 3 or src.shape[-1] < 4:
        return src
    ci = src[..., 0].astype(np.int32)
    mi = src[..., 1].astype(np.int32)
    yi = src[..., 2].astype(np.int32)
    ki = src[..., 3].astype(np.int32)
    max_sum = float(tac_limit) * 255.0 + 1.0
    if int((ci + mi + yi + ki).max()) <= max_sum:
        return src
    ci, mi, yi, ki = _enforce_tac_u8(ci, mi, yi, ki, float(tac_limit))
    src[..., 0] = ci
    src[..., 1] = mi
    src[..., 2] = yi
    src[..., 3] = ki
    return src


def _identity_black_lut(size: int) -> np.ndarray:
    size = int(size)
    if size <= 1:
        return np.zeros(max(size, 0), dtype=np.float64)
    return np.linspace(0.0, 1.0, size, dtype=np.float64)


def _measure_lab(profile_bytes: bytes, ink: np.ndarray, inverted: bool) -> np.ndarray:
    """Lab (N, 3) of ink amounts shaped (N, 4) in 0..1. ``inverted`` stores 255 as no ink."""

    enc = 1.0 - ink if inverted else ink
    u8 = _to_u8(enc).reshape(1, ink.shape[0], 4)
    lab = image_to_lab(u8, "cmyk", profile_bytes)
    return lab[0]


def gray_axis_black_lut(profile_bytes: bytes, size: int = 256) -> np.ndarray:
    """Float64 LUT mapping removed neutral CMY (0..1) to the K with the least Lab error.

    For each t, Lab of (t, t, t, 0) is measured with Pillow ImageCms through
    ``profile_bytes``. K in (0, 0, 0, k) is chosen to minimise CIE76 ΔE over
    the full L*a*b* triple (not L* alone), so the black ink also tracks the
    a*/b* drift of the removed neutral. If the profile cannot transform CMYK,
    the identity ``i/(size-1)`` is returned.
    """

    size = int(size)
    identity = _identity_black_lut(size)
    if not profile_bytes or size <= 1:
        return identity
    try:
        paper = np.zeros((1, 4), dtype=np.float64)
        solid_k = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        L_paper = float(_measure_lab(profile_bytes, paper, False)[0, 0])
        L_black = float(_measure_lab(profile_bytes, solid_k, False)[0, 0])
        inverted = False
        if L_black > L_paper + 0.3:
            inverted = True
            L_paper = float(_measure_lab(profile_bytes, paper, True)[0, 0])
            L_black = float(_measure_lab(profile_bytes, solid_k, True)[0, 0])
        if not np.isfinite(L_paper) or not np.isfinite(L_black) or L_paper < L_black + 1.0:
            return identity

        t = np.linspace(0.0, 1.0, size)
        zeros = np.zeros(size, dtype=np.float64)
        cmy = np.stack((t, t, t, zeros), axis=1)
        k_only = np.stack((zeros, zeros, zeros, t), axis=1)
        lab_t = _measure_lab(profile_bytes, cmy, inverted)
        lab_k = _measure_lab(profile_bytes, k_only, inverted)
        if not np.all(np.isfinite(lab_t)) or not np.all(np.isfinite(lab_k)):
            return identity
        if float(lab_k[0, 0]) < float(lab_k[-1, 0]) + 1.0:
            return identity
        # L* can step upward by one code on the 8-bit ramp; a/b* stay as read.
        L_k = np.minimum.accumulate(lab_k[:, 0])

        diff = lab_t[:, np.newaxis, :] - lab_k[np.newaxis, :, :]
        distance = np.sum(diff * diff, axis=-1)
        lut = np.argmin(distance, axis=1).astype(np.float64) / float(size - 1)
        if not np.all(np.isfinite(lut)):
            return identity
        lut = np.clip(lut, 0.0, 1.0)
        lut[0] = 0.0
        lut = np.maximum.accumulate(lut)
        return np.clip(lut, 0.0, 1.0)
    except Exception:
        return identity


def _sample_pair(before: np.ndarray, after: np.ndarray, limit: int = 200_000):
    if before.shape[:2] != after.shape[:2]:
        raise ValueError("images differ in height or width")
    height, width = before.shape[:2]
    n = int(height) * int(width)
    flat_b = before.reshape(n, -1)
    flat_a = after.reshape(n, -1)
    if n > limit:
        step = int(np.ceil(n / float(limit)))
        flat_b = flat_b[::step][:limit]
        flat_a = flat_a[::step][:limit]
    return flat_b, flat_a


def _mode_of(channels: int) -> str | None:
    if channels >= 4:
        return "cmyk"
    if channels == 3:
        return "rgb"
    if channels == 1:
        return "gray"
    return None


def delta_e_2000(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    """CIEDE2000 colour difference for float Lab arrays shaped (..., 3).

    ISO 12647-2 proof tolerances are written in dE00, so the engine reports it
    next to the historical CIE76 number.
    """

    a = np.asarray(lab_a, dtype=np.float64)
    b = np.asarray(lab_b, dtype=np.float64)
    L1, a1, b1 = a[..., 0], a[..., 1], a[..., 2]
    L2, a2, b2 = b[..., 0], b[..., 1], b[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar = (C1 + C2) / 2.0
    Cbar7 = Cbar**7
    G = 0.5 * (1.0 - np.sqrt(Cbar7 / (Cbar7 + 25.0**7 + 1e-30)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    h1p = np.where(C1p < 1e-12, 0.0, h1p)
    h2p = np.where(C2p < 1e-12, 0.0, h2p)

    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, np.where(dh < -180.0, dh + 360.0, dh))
    zero_c = (C1p * C2p) < 1e-12
    dhp = np.where(zero_c, 0.0, dh)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)

    Lbar = (L1 + L2) / 2.0
    Cbarp = (C1p + C2p) / 2.0
    hsum = h1p + h2p
    hbarp = np.where(
        zero_c,
        hsum,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            hsum / 2.0,
            np.where(hsum < 360.0, (hsum + 360.0) / 2.0, (hsum - 360.0) / 2.0),
        ),
    )
    T = (
        1.0
        - 0.17 * np.cos(np.radians(hbarp - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbarp))
        + 0.32 * np.cos(np.radians(3.0 * hbarp + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbarp - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((hbarp - 275.0) / 25.0) ** 2))
    Cbarp7 = Cbarp**7
    Rc = 2.0 * np.sqrt(Cbarp7 / (Cbarp7 + 25.0**7 + 1e-30))
    L50 = (Lbar - 50.0) ** 2
    Sl = 1.0 + 0.015 * L50 / np.sqrt(20.0 + L50)
    Sc = 1.0 + 0.045 * Cbarp
    Sh = 1.0 + 0.015 * Cbarp * T
    Rt = -np.sin(np.radians(2.0 * dtheta)) * Rc
    tl = dLp / Sl
    tc = dCp / Sc
    th = dHp / Sh
    return np.sqrt(np.maximum(tl * tl + tc * tc + th * th + Rt * tc * th, 0.0))


def _stat_block(lab_b: np.ndarray, lab_a: np.ndarray) -> dict:
    delta = lab_b - lab_a
    de76 = np.sqrt(np.sum(delta * delta, axis=-1))
    de76 = de76[np.isfinite(de76)]
    de00 = delta_e_2000(lab_b, lab_a)
    de00 = de00[np.isfinite(de00)]
    if de00.size == 0:
        return {"mean": None, "max": None}
    return {
        "mean": float(np.mean(de76)) if de76.size else None,
        "max": float(np.max(de76)) if de76.size else None,
        "de00_mean": float(np.mean(de00)),
        "de00_max": float(np.max(de00)),
    }


def delta_e_stats(before_uint8: np.ndarray, after_uint8: np.ndarray, profile_bytes: bytes) -> dict:
    """Mean and max CIE76 between two images, on at most 200k pixels.

    Both images are transformed with ``profile_bytes``. A failed transform
    returns ``{"mean": None, "max": None}``.
    """

    failed = {"mean": None, "max": None}
    if not profile_bytes:
        return failed
    try:
        before = np.asarray(before_uint8)
        after = np.asarray(after_uint8)
        if before.ndim == 2:
            before = before[..., np.newaxis]
        if after.ndim == 2:
            after = after[..., np.newaxis]
        flat_b, flat_a = _sample_pair(before, after)
        if flat_b.shape[-1] != flat_a.shape[-1]:
            return failed
        mode = _mode_of(flat_b.shape[-1])
        if mode is None:
            return failed
        lab_b = image_to_lab(flat_b.reshape(1, -1, flat_b.shape[-1]), mode, profile_bytes)
        lab_a = image_to_lab(flat_a.reshape(1, -1, flat_a.shape[-1]), mode, profile_bytes)
        if lab_b.size == 0 or not np.any(np.isfinite(lab_b - lab_a)):
            return failed
        return _stat_block(lab_b, lab_a)
    except Exception:
        return failed


def gray_balance_stats(cmyk_uint8: np.ndarray, tolerance: float = 0.06) -> dict:
    """CMY balance on near-neutral pixels of a processed CMYK page.

    A neutral patch should have C≈M≈Y; the returned means and spread show
    which process ink dominates the grey axis. Pure K is excluded so the
    statistic reflects the chromatic inks that must be balanced.
    """

    arr = np.asarray(cmyk_uint8)
    if arr.ndim != 3 or arr.shape[-1] < 4:
        return {"count": 0, "c": None, "m": None, "y": None, "spread": None}
    cmy = arr[..., :3].astype(np.float64) / 255.0
    k = arr[..., 3].astype(np.float64) / 255.0
    # Candidate neutrals: chromatic inks close to each other and not paper.
    spread = np.max(cmy, axis=-1) - np.min(cmy, axis=-1)
    mask = (spread <= float(tolerance)) & (np.mean(cmy, axis=-1) > 0.02)
    if k.size:
        mask &= k < 0.95
    count = int(np.count_nonzero(mask))
    if count < 16:
        return {"count": count, "c": None, "m": None, "y": None, "spread": None}
    values = cmy[mask]
    means = np.mean(values, axis=0)
    return {
        "count": count,
        "c": float(means[0]),
        "m": float(means[1]),
        "y": float(means[2]),
        "spread": float(np.mean(values.max(axis=-1) - values.min(axis=-1))),
    }


__all__ = [
    "coverage_stats",
    "tac_heatmap",
    "apply_gcr",
    "enforce_tac",
    "gray_axis_black_lut",
    "delta_e_2000",
    "delta_e_stats",
    "gray_balance_stats",
]
