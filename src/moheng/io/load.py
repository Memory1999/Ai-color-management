"""Open a file and return one working page."""

from __future__ import annotations

import os

from moheng.io.localfile import ensure_readable
from moheng.io.pdf import inspect_pdf, load_pdf_page
from moheng.io.psd import inspect_psd, load_psd_page
from moheng.io.raster import inspect_raster, load_raster_page
from moheng.io.sniff import detect
from moheng.io.tiff import inspect_tiff, load_tiff_page
from moheng.model import DocumentInfo, WorkingImage


def inspect_document(path: str) -> DocumentInfo:
    original = os.fspath(path)
    local = ensure_readable(original)
    kind = detect(local)
    if kind == "pdf":
        info = inspect_pdf(local)
    elif kind == "psd":
        info = inspect_psd(local)
    elif kind == "tiff":
        info = inspect_tiff(local)
    elif kind in {"jpeg", "png"}:
        info = inspect_raster(local, kind)
    else:
        try:
            info = inspect_raster(local, "image")
        except Exception as exc:
            raise ValueError(f"无法识别的文件：{original}") from exc
    info.path = original
    return info


def load_page(path: str, page_index: int = 0, dpi: float = 150, crop=None) -> WorkingImage:
    """Load one page.

    For PDF, ``dpi`` is the raster resolution and ``crop`` is an optional
    ``(x0, y0, x1, y1)`` fraction of the page (origin at the top left). For
    images, ``dpi`` is only a fallback when the file has no resolution, unless
    ``crop`` is set: then the native pixels are resampled to ``dpi`` inside
    that fraction. The file on disk is not modified.
    """

    original = os.fspath(path)
    local = ensure_readable(original)
    if page_index < 0:
        raise IndexError(f"页码 {page_index} 超出范围")
    kind = detect(local)
    fallback = float(dpi)
    if kind == "pdf":
        image = load_pdf_page(local, page_index, fallback, crop=crop)
    elif kind == "psd":
        image = load_psd_page(local, page_index, fallback)
    elif kind == "tiff":
        image = load_tiff_page(local, page_index, fallback)
    else:
        image = load_raster_page(local, page_index, fallback)
    image.source_path = original
    if crop is not None and kind != "pdf":
        from moheng.io.resample import resample_working

        image = resample_working(image, fallback, crop)
        image.source_path = original
    return image
