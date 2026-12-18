"""Display resampling and the document-dpi limits.

Plate screening resolution is a different number and does not belong here.
Document viewing and export run from 72 to 600 dpi. A user-chosen export dpi
is used as given inside that range: 450 is not raised or lowered to 300.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from moheng.model import WorkingImage

# width * height * 4 above this is too large for a full-page preview raster.
MAX_FULL_SAMPLES = 80_000_000
VIEW_DPI_MIN = 72.0
VIEW_DPI_MAX = 600.0


def clamp_view_dpi(value, default: float = 150.0) -> float:
    try:
        dpi = float(value)
    except (TypeError, ValueError):
        dpi = float(default)
    if not math.isfinite(dpi):
        dpi = float(default)
    return float(min(VIEW_DPI_MAX, max(VIEW_DPI_MIN, dpi)))


def resolve_export_dpi(file_dpi, choice) -> float:
    """Export dpi.

    ``choice is None`` means follow the file, and use at least 300. A numeric
    choice (150, 300, 400, 450, …) is the dpi that gets rasterized. It is only
    limited to the 72–600 viewing/export range, never forced back to 300.
    """

    if choice is None:
        try:
            base = float(file_dpi)
        except (TypeError, ValueError):
            base = 0.0
        if not math.isfinite(base) or base <= 0:
            base = 300.0
        return max(base, 300.0)
    try:
        value = float(choice)
    except (TypeError, ValueError):
        return resolve_export_dpi(file_dpi, None)
    if not math.isfinite(value):
        return resolve_export_dpi(file_dpi, None)
    return float(min(VIEW_DPI_MAX, max(VIEW_DPI_MIN, value)))


def safe_preview_dpi(width_pt: float, height_pt: float, requested_dpi: float, channels: int = 4) -> float:
    """Full-page preview dpi that stays near or under ``MAX_FULL_SAMPLES``.

    The requested dpi is kept when ``width * height * channels`` fits. A huge
    page is loaded at a lower dpi; the visible crop is still rendered at the
    requested dpi by the caller.
    """

    requested = clamp_view_dpi(requested_dpi)
    try:
        width_in = float(width_pt) / 72.0
        height_in = float(height_pt) / 72.0
    except (TypeError, ValueError):
        return requested
    if not math.isfinite(width_in) or not math.isfinite(height_in):
        return requested
    if width_in <= 0 or height_in <= 0:
        return requested
    samples = width_in * requested * height_in * requested * max(1, int(channels))
    if samples <= MAX_FULL_SAMPLES:
        return requested
    scale = math.sqrt(MAX_FULL_SAMPLES / samples)
    return max(24.0, requested * scale)


def resample_channels(channels: np.ndarray, src_dpi: float, dst_dpi: float, crop=None, resample=None) -> np.ndarray:
    """High-quality display resample. The source array is not modified.

    ``crop`` is ``(x0, y0, x1, y1)`` as fractions of the full image, origin at
    the top left. Each channel is resized on its own so CMYK is not converted
    through RGB. Multichannel ink data defaults to bilinear (no ringing at
    solid edges); three-channel RGB keeps Lanczos. ``resample`` overrides the
    Pillow filter when given.
    """

    arr = np.asarray(channels)
    squeezed = arr.ndim == 2
    if squeezed:
        arr = arr[..., np.newaxis]
    if arr.ndim != 3:
        raise ValueError(f"无法缩放形状 {getattr(channels, 'shape', None)}")
    try:
        src = float(src_dpi[0] if isinstance(src_dpi, (tuple, list)) else src_dpi)
        dst = float(dst_dpi)
    except (TypeError, ValueError) as exc:
        raise ValueError("分辨率无效") from exc
    if not math.isfinite(src) or src <= 0 or not math.isfinite(dst) or dst <= 0:
        raise ValueError("分辨率无效")
    height, width = int(arr.shape[0]), int(arr.shape[1])
    if crop is None:
        fx0, fy0, fx1, fy1 = 0.0, 0.0, 1.0, 1.0
    else:
        fx0, fy0, fx1, fy1 = (float(crop[0]), float(crop[1]), float(crop[2]), float(crop[3]))
    fx0 = min(1.0, max(0.0, fx0))
    fy0 = min(1.0, max(0.0, fy0))
    fx1 = min(1.0, max(fx0, fx1))
    fy1 = min(1.0, max(fy0, fy1))
    x0 = fx0 * width
    x1 = max(x0 + 1e-6, fx1 * width)
    y0 = fy0 * height
    y1 = max(y0 + 1e-6, fy1 * height)
    out_w = max(1, int(round((x1 - x0) * dst / src)))
    out_h = max(1, int(round((y1 - y0) * dst / src)))
    if (
        out_w == width
        and out_h == height
        and abs(fx0) < 1e-6
        and abs(fy0) < 1e-6
        and abs(fx1 - 1.0) < 1e-6
        and abs(fy1 - 1.0) < 1e-6
    ):
        out = np.array(arr, copy=True)
        return out[..., 0] if squeezed else out
    box = (x0, y0, min(width, x1), min(height, y1))
    planes = []
    if resample is None:
        # Ink plates (CMYK, spot, one-channel) are resampled without a ringing
        # kernel: Lanczos overshoot at solid edges would clip and shift ink
        # coverage. RGB display data keeps the sharper Lanczos kernel.
        resample = (
            Image.Resampling.LANCZOS
            if int(arr.shape[-1]) == 3
            else Image.Resampling.BILINEAR
        )
    for index in range(int(arr.shape[-1])):
        plane = np.ascontiguousarray(arr[..., index])
        if plane.dtype != np.uint8:
            plane = np.clip(np.rint(plane.astype(np.float64)), 0, 255).astype(np.uint8)
        image = Image.fromarray(plane)
        resized = image.resize((out_w, out_h), resample, box=box)
        planes.append(np.asarray(resized))
    out = np.stack(planes, axis=-1)
    if squeezed:
        return out[..., 0]
    return np.ascontiguousarray(out)


def resample_working(image: WorkingImage, dpi: float, crop=None) -> WorkingImage:
    """Copy ``image`` at ``dpi``. Physical page size stays the same."""

    src = float(image.dpi[0]) if image.dpi else float(dpi)
    channels = resample_channels(image.channels, src, float(dpi), crop)
    if channels.ndim == 2:
        channels = channels[..., np.newaxis]
    info = dict(image.info or {})
    info["width"] = int(channels.shape[1])
    info["height"] = int(channels.shape[0])
    info["resampled_from_dpi"] = src
    return WorkingImage(
        channels=np.ascontiguousarray(channels),
        channel_names=list(image.channel_names),
        color_mode=image.color_mode,
        dpi=(float(dpi), float(dpi)),
        icc_profile=image.icc_profile,
        source_path=image.source_path,
        page_index=image.page_index,
        page_count=image.page_count,
        info=info,
    )


__all__ = [
    "MAX_FULL_SAMPLES",
    "VIEW_DPI_MIN",
    "VIEW_DPI_MAX",
    "clamp_view_dpi",
    "resolve_export_dpi",
    "safe_preview_dpi",
    "resample_channels",
    "resample_working",
]
