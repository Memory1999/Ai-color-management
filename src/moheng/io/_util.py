"""Small helpers shared by the file readers."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from PIL import Image


def coerce_icc(value) -> bytes | None:
    if value is None or value == b"":
        return None
    if isinstance(value, bytes):
        return value
    if isinstance(value, memoryview):
        data = value.tobytes()
        return data or None
    try:
        data = bytes(value)
    except Exception:
        return None
    return data or None


def _clean_dpi(value: float) -> float:
    nearest = round(value)
    if abs(value - nearest) < 0.01:
        return float(nearest)
    return round(value, 4)


def pair_dpi(value, fallback: float | None = None) -> tuple[float, float] | None:
    if value is not None:
        try:
            x = _clean_dpi(float(value[0]))
            y = _clean_dpi(float(value[1]))
        except Exception:
            x = y = 0.0
        if x > 0 and y > 0:
            return (x, y)
    if fallback is None:
        return None
    fb = float(fallback)
    if fb <= 0:
        fb = 150.0
    return (fb, fb)


def page_points(width: int, height: int, dpi: tuple[float, float]) -> tuple[float, float]:
    return (float(width) / float(dpi[0]) * 72.0, float(height) / float(dpi[1]) * 72.0)


def as_uint8_hwc(arr: np.ndarray) -> np.ndarray:
    data = np.asarray(arr)
    if data.ndim == 2:
        data = data[:, :, None]
    if data.ndim != 3:
        raise ValueError(f"图像数组应为 (H, W, N)，实际维度 {data.ndim}")
    if data.dtype != np.uint8:
        data = np.clip(data, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(data)


@contextmanager
def pillow_unlimited():
    """Allow large prepress rasters without Pillow's decompression-bomb cap."""

    previous = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        yield
    finally:
        Image.MAX_IMAGE_PIXELS = previous
