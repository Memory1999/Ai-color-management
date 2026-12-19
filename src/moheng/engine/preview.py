"""Continuous-tone RGB composites, separation plates, and the TAC map."""

from __future__ import annotations

import numpy as np

from .convert import _icc_convert, inspect_icc, srgb_profile_bytes
from .curves import _to_u8
from .ink import tac_heatmap

_TAC_HEAT_LIMIT = 3.2


def _display_u8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return np.array(arr, copy=True)
    return np.clip(np.rint(arr.astype(np.float64)), 0, 255).astype(np.uint8)


def _hue_to_rgb(hue_deg: np.ndarray) -> np.ndarray:
    """HSV with S = V = 1. Hue 240 is blue, 120 green, 60 yellow, 0 red."""

    sector = (np.asarray(hue_deg, dtype=np.float64) / 60.0) % 6.0
    index = np.floor(sector).astype(np.int32)
    frac = sector - index
    red = np.zeros(sector.shape, dtype=np.float64)
    green = np.zeros(sector.shape, dtype=np.float64)
    blue = np.zeros(sector.shape, dtype=np.float64)
    masks = [index == i for i in range(6)]
    # i=0 red→yellow, 1 yellow→green, 2 green→cyan, 3 cyan→blue, 4 blue→magenta, 5 magenta→red
    red[masks[0]] = 1.0
    green[masks[0]] = frac[masks[0]]
    red[masks[1]] = 1.0 - frac[masks[1]]
    green[masks[1]] = 1.0
    green[masks[2]] = 1.0
    blue[masks[2]] = frac[masks[2]]
    green[masks[3]] = 1.0 - frac[masks[3]]
    blue[masks[3]] = 1.0
    red[masks[4]] = frac[masks[4]]
    blue[masks[4]] = 1.0
    red[masks[5]] = 1.0
    blue[masks[5]] = 1.0 - frac[masks[5]]
    return np.stack((red, green, blue), axis=-1)


def _spot_table(spot_colors) -> dict:
    if not isinstance(spot_colors, dict):
        return {}
    table = {}
    for name, value in spot_colors.items():
        try:
            if len(value) >= 3:
                table[str(name).upper()] = tuple(max(0, min(255, int(round(float(v))))) for v in value[:3])
        except Exception:
            continue
    return table


def _overprint_spot(rgb: np.ndarray, coverage: np.ndarray, color) -> np.ndarray:
    """Multiply a modelled spot ink over an RGB float image in 0..255.

    With an alternate display colour the coverage moves each channel toward
    the ink colour; without one the ink simply darkens all channels.
    """

    alpha = np.asarray(coverage, dtype=np.float64)[..., None]
    if color is None:
        return rgb * (1.0 - alpha)
    ink = np.asarray(color, dtype=np.float64)[None, None, :]
    return rgb * (1.0 - alpha * (1.0 - ink / 255.0))


def composite_rgb(
    channels: np.ndarray,
    channel_names,
    proof_profile: bytes | None = None,
    intent: str = "relative",
    bpc: bool = True,
    spot_colors: dict | None = None,
    spot_overprint: bool = True,
) -> np.ndarray:
    """Uint8 RGB preview.

    Names R,G,B are returned as-is. A Gray channel is replicated. CMYK uses
    ``R=(1-C)*(1-K)`` (and G/B likewise) as a fast fallback. When
    ``proof_profile`` is a valid CMYK output profile, the four plates go
    through lcms to sRGB instead, so the screen shows a soft proof of the
    printing condition rather than ink arithmetic. Extra spot channels use
    ``spot_colors`` (name → display RGB, for example the PDF Separation
    alternate solid) when known, otherwise they darken all display channels.
    ``spot_overprint`` controls whether a spot multiplies over the plates
    below (True) or knocks them out first (False).
    """

    arr = np.asarray(channels)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    names = [str(name) for name in channel_names]
    upper = [name.upper() for name in names]
    spots = _spot_table(spot_colors)

    if len(upper) >= 3 and upper[:3] == ["R", "G", "B"]:
        return _display_u8(arr[..., :3])

    if len(upper) == 1 and upper[0] in ("GRAY", "GREY"):
        plane = _display_u8(arr[..., 0])
        return np.stack((plane, plane, plane), axis=-1)

    def plane(name: str) -> np.ndarray:
        if name in upper:
            return arr[..., upper.index(name)].astype(np.float64) / 255.0
        return np.zeros(arr.shape[:2], dtype=np.float64)

    if any(name in upper for name in ("C", "M", "Y", "K")):
        proof = _soft_proof_cmyk(arr, names, proof_profile, intent, bpc, spots, spot_overprint)
        if proof is not None:
            return proof
        cyan, magenta, yellow, black = plane("C"), plane("M"), plane("Y"), plane("K")
        red = (1.0 - cyan) * (1.0 - black)
        green = (1.0 - magenta) * (1.0 - black)
        blue = (1.0 - yellow) * (1.0 - black)
        for index, name in enumerate(upper):
            if name in ("C", "M", "Y", "K") or index >= arr.shape[-1]:
                continue
            spot = arr[..., index].astype(np.float64) / 255.0
            base = np.stack((red, green, blue), axis=-1)
            if not spot_overprint:
                base = base * (1.0 - spot[..., None]) + 1.0 * spot[..., None]
            over = _overprint_spot(base * 255.0, spot, spots.get(name)) / 255.0
            red, green, blue = over[..., 0], over[..., 1], over[..., 2]
        return _to_u8(np.stack((red, green, blue), axis=-1))

    if arr.shape[-1] == 1:
        plane_u8 = _display_u8(arr[..., 0])
        return np.stack((plane_u8, plane_u8, plane_u8), axis=-1)
    if arr.shape[-1] >= 3:
        return _display_u8(arr[..., :3])
    plane_u8 = _display_u8(arr[..., 0])
    return np.stack((plane_u8, plane_u8, plane_u8), axis=-1)


def _soft_proof_cmyk(arr: np.ndarray, names, proof_profile, intent: str, bpc: bool, spots: dict, spot_overprint: bool = True) -> np.ndarray | None:
    """CMYK plates to sRGB through the printing profile, or None to fall back."""

    if not proof_profile or arr.shape[-1] < 4:
        return None
    try:
        info = inspect_icc(proof_profile)
        if not info["valid"] or info["space"] != "CMYK":
            return None
        cmyk = np.ascontiguousarray(arr[..., :4], dtype=np.uint8)
        rgb = _icc_convert(cmyk, "cmyk", "rgb", proof_profile, srgb_profile_bytes(), intent, bpc)
        display = np.asarray(rgb, dtype=np.float64)
        for index in range(4, arr.shape[-1]):
            name = names[index].upper() if index < len(names) else ""
            coverage = np.asarray(arr[..., index], dtype=np.float64) / 255.0
            if not spot_overprint:
                display = display * (1.0 - coverage[..., None]) + 255.0 * coverage[..., None]
            display = _overprint_spot(display, coverage, spots.get(name))
        return np.clip(np.rint(display), 0, 255).astype(np.uint8)
    except Exception:
        return None


def separation_view(channels: np.ndarray, index: int) -> np.ndarray:
    """Uint8 RGB plate view: ink 0 is white, ink 255 is black."""

    arr = np.asarray(channels)
    if arr.ndim == 2:
        plane = arr if int(index) == 0 else arr
    else:
        plane = arr[..., int(index)]
    inverted = np.clip(255 - plane.astype(np.int16), 0, 255).astype(np.uint8)
    return np.stack((inverted, inverted, inverted), axis=-1)


def tac_heatmap_rgb(cmyk: np.ndarray, tac_limit: float = _TAC_HEAT_LIMIT) -> np.ndarray:
    """Uint8 RGB map of TAC from 0 (blue) through green and yellow to red at ``tac_limit``.

    Coverage above the limit stays red. The panel passes the job's TAC limit
    so the map turns red where the job would reject the pixel, not always at
    320 %.
    """

    try:
        limit = float(tac_limit)
    except (TypeError, ValueError):
        limit = _TAC_HEAT_LIMIT
    if not np.isfinite(limit) or limit <= 0:
        limit = _TAC_HEAT_LIMIT
    tac = np.asarray(tac_heatmap(cmyk), dtype=np.float64)
    amount = np.clip(tac / limit, 0.0, 1.0)
    hue = (1.0 - amount) * 240.0
    return _to_u8(_hue_to_rgb(hue))


__all__ = ["composite_rgb", "separation_view", "tac_heatmap_rgb"]
