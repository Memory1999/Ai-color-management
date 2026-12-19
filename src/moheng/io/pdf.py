"""PDF page info via pikepdf, and CMYK rasterization.

Ghostscript's ``tiff32nc`` device is used when ``gs`` is on PATH, because it
keeps DeviceCMYK numbers. Otherwise a Quartz DeviceCMYK bitmap is used when a
known cyan/magenta/yellow/black patch round-trips. If that context cannot be
created, the page is drawn in DeviceRGB and left as RGB for a later ICC
conversion.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np
import pikepdf
from PIL import Image

from moheng.io._util import coerce_icc, pair_dpi
from moheng.model import DocumentInfo, WorkingImage

RGB_FALLBACK_WARNING = (
    "PDF 已按 RGB 渲染后再转四色，油墨数值是转换结果，不是文件内原始分色"
)


def find_ghostscript() -> str | None:
    """Locate gs even when launched from Finder without a shell PATH.

    A GUI app does not inherit the Homebrew PATH that a terminal has, so
    ``shutil.which("gs")`` alone silently falls back to Quartz and merges
    spot inks into the process plates. Probe the standard Homebrew prefixes.
    """

    found = shutil.which("gs")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/gs", "/usr/local/bin/gs"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None

_SKIP_KEYS = {
    "/Parent",
    "/Kids",
    "/P",
    "/Dest",
    "/D",
    "/Next",
    "/Prev",
    "/First",
    "/Last",
    "/StructParent",
    "/StructParents",
}

# Filled by the first Quartz probe: {"flip": bool} or False when unavailable.
_QUARTZ_CMYK: dict | bool | None = None


def inspect_pdf(path: str) -> DocumentInfo:
    warnings: list[str] = []
    sizes: list[tuple[float, float]] = []
    spots: list[str] = []
    seen_names: set[str] = set()
    output_intent = None
    with pikepdf.open(path) as pdf:
        try:
            output_intent = _output_intent_name(pdf)
        except Exception as exc:
            warnings.append(f"输出意图读取失败：{exc}")
        for index, page in enumerate(pdf.pages):
            try:
                sizes.append(_page_size_points(page))
            except Exception as exc:
                warnings.append(f"第 {index + 1} 页尺寸读取失败：{exc}")
                sizes.append((0.0, 0.0))
            try:
                found: list[str] = []
                _walk(page.obj, found, set(), 0, {"n": 0})
                for name in found:
                    if name not in seen_names:
                        seen_names.add(name)
                        spots.append(name)
            except Exception as exc:
                warnings.append(f"第 {index + 1} 页色彩信息读取失败：{exc}")
        count = len(pdf.pages)
    return DocumentInfo(
        path=path,
        kind="pdf",
        page_count=count,
        warnings=warnings,
        output_intent=output_intent,
        spot_names=spots,
        page_sizes=sizes,
    )


def load_pdf_page(path: str, page_index: int, dpi: float, crop=None) -> WorkingImage:
    with pikepdf.open(path) as pdf:
        count = len(pdf.pages)
        if page_index < 0 or page_index >= count:
            raise IndexError(f"页码 {page_index} 超出范围（共 {count} 页）")
        page_obj = pdf.pages[page_index].obj
        try:
            width_pt, height_pt, box = _page_geometry(pdf.pages[page_index])
        except Exception:
            width_pt, height_pt, box = (0.0, 0.0, "crop")
        icc = _output_intent_profile(pdf)
        spots: list[str] = []
        try:
            _walk(page_obj, spots, set(), 0, {"n": 0})
        except Exception:
            spots = []
        spot_colors: dict[str, list[int]] = {}
        try:
            _collect_separations(page_obj, spot_colors, set(), 0, {"n": 0})
        except Exception:
            spot_colors = {}
    warnings: list[str] = []
    channels, render, engine, names = _rasterize(
        path,
        page_index,
        dpi,
        width_pt,
        height_pt,
        box,
        warnings,
        crop=crop,
        output_profile=icc,
        spot_names=spots,
    )
    if render != "cmyk":
        icc = None
    color_mode = "cmyk" if render == "cmyk" else "rgb"
    if not names:
        names = ["C", "M", "Y", "K"] if color_mode == "cmyk" else ["R", "G", "B"]
    dpi_pair = pair_dpi(None, dpi) or (float(dpi), float(dpi))
    info = {
        "format": "PDF",
        "bits": 8,
        "width": int(channels.shape[1]),
        "height": int(channels.shape[0]),
        "photometric": "Separated" if color_mode == "cmyk" else "RGB",
        "render": render,
        "engine": engine,
        "warnings": warnings,
    }
    if spot_colors:
        info["spot_colors"] = spot_colors
    return WorkingImage(
        channels=np.ascontiguousarray(channels, dtype=np.uint8),
        channel_names=list(names),
        color_mode=color_mode,
        dpi=dpi_pair,
        icc_profile=icc,
        source_path=path,
        page_index=page_index,
        page_count=count,
        info=info,
    )


def _error_tail(exc: Exception) -> str:
    detail = str(exc).strip().splitlines()
    return detail[-1] if detail else "未知错误"


def _rasterize(
    path,
    page_index,
    dpi,
    width_pt,
    height_pt,
    box: str,
    warnings: list[str],
    crop=None,
    output_profile=None,
    spot_names=None,
):
    gs = find_ghostscript()
    spots = [str(name) for name in (spot_names or []) if str(name).strip()]
    if gs:
        if spots:
            try:
                array, names, missing = _render_gs_separations(
                    gs,
                    path,
                    page_index,
                    dpi,
                    box,
                    crop=crop,
                    output_profile=output_profile,
                    spot_names=spots,
                )
                if missing:
                    warnings.append(
                        "以下专色未生成独立印版，已按替代色并入四色：" + "、".join(missing)
                    )
                return array, "cmyk", "ghostscript-tiffsep", names
            except Exception as exc:
                warnings.append(f"Ghostscript 专色分色失败，专色已并入四色：{_error_tail(exc)}")
        try:
            if crop is None:
                array = _render_gs(gs, path, page_index, dpi, box, output_profile=output_profile)
            else:
                array = _render_gs_crop(gs, path, page_index, dpi, box, crop, output_profile=output_profile)
            if spots:
                warnings.append(
                    "以下专色未单独分版，已按替代色并入四色：" + "、".join(spots)
                )
            return array, "cmyk", "ghostscript", ["C", "M", "Y", "K"]
        except Exception as exc:
            warnings.append(f"Ghostscript 未能渲染此页：{_error_tail(exc)}")
    quartz = _quartz_cmyk_settings()
    cmyk_array = None
    if quartz:
        try:
            cmyk_array = _render_quartz_cmyk(
                path, page_index, dpi, width_pt, height_pt, quartz["flip"], box, crop=crop
            )
            # A crop of blank paper is still a valid plate. Only a full page
            # that comes back empty falls through to RGB.
            if crop is not None or not _blank_cmyk(cmyk_array):
                if spots:
                    warnings.append(
                        "以下专色未单独分版，已按替代色并入四色（安装 Ghostscript 后可分出专色版）："
                        + "、".join(spots)
                    )
                return cmyk_array, "cmyk", "quartz-cmyk", ["C", "M", "Y", "K"]
            warnings.append("四色渲染结果是空白，改用 RGB 显示这一页")
        except Exception as exc:
            warnings.append(f"Quartz CMYK 渲染失败：{exc}")
    try:
        array = _render_quartz_rgb(path, page_index, dpi, width_pt, height_pt, box, crop=crop)
    except Exception:
        if cmyk_array is not None:
            return cmyk_array, "cmyk", "quartz-cmyk", ["C", "M", "Y", "K"]
        raise
    warnings.append(RGB_FALLBACK_WARNING)
    return array, "rgb-fallback", "quartz-rgb", ["R", "G", "B"]


def _write_cropped_pdf(path: str, page_index: int, box: str, crop, destination: str) -> None:
    """Save one page with its crop box tightened to the requested window."""

    fx0, fy0, fx1, fy1 = (float(crop[0]), float(crop[1]), float(crop[2]), float(crop[3]))
    with pikepdf.open(path) as pdf:
        if page_index < 0 or page_index >= len(pdf.pages):
            raise IndexError(f"页码 {page_index} 超出范围")
        page = pdf.pages[page_index]
        source = page.mediabox if box == "media" else page.cropbox
        llx, lly, urx, ury = (float(source[0]), float(source[1]), float(source[2]), float(source[3]))
        x0, x1 = (llx, urx) if llx <= urx else (urx, llx)
        y0, y1 = (lly, ury) if lly <= ury else (ury, lly)
        width = x1 - x0
        height = y1 - y0
        page.CropBox = pikepdf.Array(
            [
                x0 + fx0 * width,
                y1 - fy1 * height,
                x0 + fx1 * width,
                y1 - fy0 * height,
            ]
        )
        single = pikepdf.new()
        single.pages.append(page)
        single.save(destination)


def _profile_args(tmp: str, output_profile) -> list[str]:
    if not output_profile:
        return []
    try:
        from moheng.engine.convert import inspect_icc

        info = inspect_icc(output_profile)
        if info["valid"] and info["space"] == "CMYK":
            profile_file = os.path.join(tmp, "output.icc")
            with open(profile_file, "wb") as handle:
                handle.write(bytes(output_profile))
            return [f"-sOutputICCProfile={profile_file}", "-dRenderIntent=1"]
    except Exception:
        pass
    return []


def _plate_name_from_file(filename: str) -> str | None:
    base = filename[:-4] if filename.lower().endswith(".tif") else filename
    if base == "page":
        return None
    if base.startswith("page(") and base.endswith(")"):
        return base[5:-1].strip()
    if base.startswith("page."):
        return base[5:].strip()
    return None


def _render_gs_separations(
    gs: str,
    path: str,
    page_index: int,
    dpi: float,
    box: str = "crop",
    crop=None,
    output_profile=None,
    spot_names=None,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Render with tiffsep so each spot becomes its own plate.

    ``tiffsep`` writes a composite CMYK ``page.tif`` plus one grayscale TIFF
    per separation named ``page(Cyan).tif`` … ``page(Spot).tif`` whose values
    are inverted relative to ``WorkingImage`` (0 = solid ink there, so the
    plate is flipped to 0 = paper, 255 = solid). Plates are appended after
    K in the order the PDF declares them.
    """

    resolution = max(1, int(round(float(dpi))))
    with tempfile.TemporaryDirectory(prefix="moheng-sep-") as tmp:
        source_path, source_page, source_box = path, page_index, box
        if crop is not None:
            clipped = os.path.join(tmp, "crop.pdf")
            _write_cropped_pdf(path, page_index, box, crop, clipped)
            source_path, source_page, source_box = clipped, 0, "crop"
        output = os.path.join(tmp, "page.tif")
        command = [
            gs,
            "-q",
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-sDEVICE=tiffsep",
            f"-r{resolution}",
            "-dUseCropBox" if source_box != "media" else "-dUseMediaBox",
            "-dTextAlphaBits=1",
            "-dGraphicsAlphaBits=1",
            "-dOverprint=/enable",
            "-dOverrideICC",
            "-dProcessColorModel=/DeviceCMYK",
            "-dColorConversionStrategy=/LeaveColorUnchanged",
            *_profile_args(tmp, output_profile),
            f"-dFirstPage={source_page + 1}",
            f"-dLastPage={source_page + 1}",
            f"-sOutputFile={output}",
            os.path.abspath(source_path),
        ]
        proc = subprocess.run(command, capture_output=True, timeout=300)
        if proc.returncode != 0 or not os.path.exists(output) or os.path.getsize(output) == 0:
            error = proc.stderr.decode("utf-8", "replace").strip()
            raise RuntimeError(error[-400:] if error else f"gs exit {proc.returncode}")
        with Image.open(output) as composite_image:
            composite_image.load()
            composite = np.ascontiguousarray(np.asarray(composite_image.convert("CMYK")), dtype=np.uint8)

        plates: dict[str, np.ndarray] = {}
        for filename in sorted(os.listdir(tmp)):
            if not filename.lower().endswith(".tif"):
                continue
            name = _plate_name_from_file(filename)
            if not name or name.lower() in {"cyan", "magenta", "yellow", "black"}:
                continue
            with Image.open(os.path.join(tmp, filename)) as plate_image:
                plate_image.load()
                gray = np.asarray(plate_image.convert("L"), dtype=np.uint8)
            if gray.shape != composite.shape[:2]:
                continue
            plates[name] = (255 - gray).astype(np.uint8)

        channels = [composite[..., index] for index in range(4)]
        names = ["C", "M", "Y", "K"]
        used: set[str] = set()
        missing: list[str] = []
        for wanted in [str(item) for item in (spot_names or [])]:
            match = next((key for key in plates if key not in used and key.lower() == wanted.lower()), None)
            if match is None:
                match = next(
                    (
                        key
                        for key in plates
                        if key not in used and (wanted.lower() in key.lower() or key.lower() in wanted.lower())
                    ),
                    None,
                )
            if match is None:
                missing.append(wanted)
                continue
            used.add(match)
            channels.append(plates[match])
            names.append(match)
        for key in sorted(plates):
            if key not in used:
                channels.append(plates[key])
                names.append(key)
                used.add(key)
        array = np.stack(channels, axis=-1) if len(channels) > 1 else channels[0][..., np.newaxis]
        return np.ascontiguousarray(array, dtype=np.uint8), names, missing


def _blank_cmyk(array: np.ndarray) -> bool:
    """True when a CMYK raster is empty paper (no ink in any channel)."""

    if array.size == 0:
        return True
    return int(array.max()) <= 2


def _render_gs(
    gs: str, path: str, page_index: int, dpi: float, box: str = "crop", output_profile=None
) -> np.ndarray:
    resolution = max(1, int(round(float(dpi))))
    page = page_index + 1
    with tempfile.TemporaryDirectory(prefix="moheng-gs-") as tmp:
        output = os.path.join(tmp, "page.tif")
        # DeviceCMYK numbers stay untouched (OverrideICC + LeaveColorUnchanged);
        # RGB and other device spaces are separated through the PDF's own
        # output intent when it carries a usable CMYK profile, instead of an
        # arbitrary built-in conversion. Overprint is honoured explicitly so
        # knockouts do not get flattened into the wrong plates.
        profile_args: list[str] = []
        if output_profile:
            try:
                from moheng.engine.convert import inspect_icc

                info = inspect_icc(output_profile)
                if info["valid"] and info["space"] == "CMYK":
                    profile_file = os.path.join(tmp, "output.icc")
                    with open(profile_file, "wb") as handle:
                        handle.write(bytes(output_profile))
                    profile_args = [f"-sOutputICCProfile={profile_file}", "-dRenderIntent=1"]
            except Exception:
                profile_args = []
        common = [
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-sDEVICE=tiff32nc",
            f"-r{resolution}",
            "-dUseCropBox" if box != "media" else "-dUseMediaBox",
            "-dTextAlphaBits=1",
            "-dGraphicsAlphaBits=1",
            "-dOverprint=/enable",
            f"-dFirstPage={page}",
            f"-dLastPage={page}",
            f"-sOutputFile={output}",
            os.path.abspath(path),
        ]
        attempts = [
            [
                gs,
                "-q",
                "-dOverrideICC",
                "-dProcessColorModel=/DeviceCMYK",
                "-dColorConversionStrategy=/LeaveColorUnchanged",
                *profile_args,
                *common,
            ],
            [gs, "-q", *common],
        ]
        last_error = "gs failed"
        for command in attempts:
            proc = subprocess.run(command, capture_output=True, timeout=180)
            if proc.returncode == 0 and os.path.exists(output) and os.path.getsize(output) > 0:
                with Image.open(output) as image:
                    image.load()
                    if image.mode != "CMYK":
                        last_error = f"gs 输出模式为 {image.mode}"
                        continue
                    return np.ascontiguousarray(np.asarray(image), dtype=np.uint8)
            err = proc.stderr.decode("utf-8", "replace").strip()
            last_error = err[-400:] if err else f"gs exit {proc.returncode}"
        raise RuntimeError(last_error)


def _quartz_cmyk_settings():
    global _QUARTZ_CMYK
    if _QUARTZ_CMYK is None:
        try:
            _QUARTZ_CMYK = _probe_quartz_cmyk() or False
        except Exception:
            _QUARTZ_CMYK = False
    return _QUARTZ_CMYK or None


def _probe_quartz_cmyk():
    """Return ``{"flip": bool}`` when a DeviceCMYK bitmap preserves ink values."""

    quartz = _import_quartz()
    ctx, _width, _height = _cmyk_context(quartz, 8, 8)
    if ctx is None:
        return None
    _set_cmyk_fill(quartz, ctx, 0.1, 0.2, 0.3, 0.4)
    quartz.CGContextFillRect(ctx, quartz.CGRectMake(0, 0, 8, 8))
    quartz.CGContextFlush(ctx)
    patch = _read_context(quartz, ctx, 8, 8, 4)
    expected = np.array([0.1, 0.2, 0.3, 0.4]) * 255.0
    if np.max(np.abs(patch[4, 4].astype(np.float64) - expected)) > 5:
        return None

    with tempfile.TemporaryDirectory(prefix="moheng-cmyk-probe-") as tmp:
        sample = os.path.join(tmp, "probe.pdf")
        _write_probe_pdf(sample)
        drawn = _render_quartz_cmyk(sample, 0, 72, 72, 72, flip=False)
    top = drawn[8, drawn.shape[1] // 2].astype(np.float64)
    bottom = drawn[-9, drawn.shape[1] // 2].astype(np.float64)
    top_err = np.max(np.abs(top - expected))
    bottom_err = np.max(np.abs(bottom - expected))
    if top_err <= 15 and bottom_err > 30:
        return {"flip": False}
    if bottom_err <= 15 and top_err > 30:
        return {"flip": True}
    return None


def _crop_window(full_w: int, full_h: int, crop) -> tuple[int, int, int, int] | None:
    """Pixel window ``(x, y, w, h)`` in top-left image space, or None for the full page."""

    if crop is None:
        return None
    try:
        fx0, fy0, fx1, fy1 = (float(crop[0]), float(crop[1]), float(crop[2]), float(crop[3]))
    except (TypeError, ValueError, IndexError):
        return None
    if fx1 - fx0 >= 0.999 and fy1 - fy0 >= 0.999 and fx0 <= 0.001 and fy0 <= 0.001:
        return None
    fx0 = min(1.0, max(0.0, fx0))
    fy0 = min(1.0, max(0.0, fy0))
    fx1 = min(1.0, max(fx0, fx1))
    fy1 = min(1.0, max(fy0, fy1))
    x0 = int(np.clip(round(fx0 * full_w), 0, max(0, full_w - 1)))
    y0 = int(np.clip(round(fy0 * full_h), 0, max(0, full_h - 1)))
    x1 = int(np.clip(round(fx1 * full_w), x0 + 1, full_w))
    y1 = int(np.clip(round(fy1 * full_h), y0 + 1, full_h))
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def _draw_pdf_window(quartz, ctx, path, page_index, full_w, full_h, origin_x, origin_y, box: str) -> None:
    """Draw the page so a crop window lands on the context origin.

    The destination rect is the full page in pixels, shifted by ``origin``.
    On this Quartz, context y grows upward and the buffer's first row is the
    top of the page when the probe's flip flag is false. ``origin_y`` uses
    that convention; the caller flips the buffer when the probe says to.
    """

    from Foundation import NSURL

    url = NSURL.fileURLWithPath_(os.path.abspath(path))
    document = quartz.CGPDFDocumentCreateWithURL(url)
    if document is None:
        raise RuntimeError("无法打开 PDF")
    page = quartz.CGPDFDocumentGetPage(document, page_index + 1)
    if page is None:
        raise IndexError("PDF 页不存在")
    box_id = quartz.kCGPDFMediaBox if box == "media" else quartz.kCGPDFCropBox
    rect = quartz.CGRectMake(float(origin_x), float(origin_y), float(full_w), float(full_h))
    transform = quartz.CGPDFPageGetDrawingTransform(page, box_id, rect, 0, True)
    quartz.CGContextSaveGState(ctx)
    try:
        quartz.CGContextConcatCTM(ctx, transform)
        quartz.CGContextClipToRect(ctx, quartz.CGPDFPageGetBoxRect(page, box_id))
        quartz.CGContextDrawPDFPage(ctx, page)
        quartz.CGContextFlush(ctx)
    finally:
        quartz.CGContextRestoreGState(ctx)


def _render_quartz_cmyk(
    path, page_index, dpi, width_pt, height_pt, flip: bool, box: str = "crop", crop=None
) -> np.ndarray:
    quartz = _import_quartz()
    full_w, full_h, box = _pixel_size(dpi, width_pt, height_pt, path, page_index, quartz, box)
    window = _crop_window(full_w, full_h, crop)
    if window is None:
        width, height = full_w, full_h
        origin_x, origin_y = 0.0, 0.0
    else:
        x0, y0, width, height = window
        origin_x = -float(x0)
        origin_y = -float(full_h - height - y0)
    ctx, width, height = _cmyk_context(quartz, width, height)
    if ctx is None:
        raise RuntimeError("无法创建 DeviceCMYK 位图")
    _prepare_context(quartz, ctx)
    _set_cmyk_fill(quartz, ctx, 0, 0, 0, 0)
    quartz.CGContextFillRect(ctx, quartz.CGRectMake(0, 0, width, height))
    if window is None:
        _draw_pdf(quartz, ctx, path, page_index, width, height, box)
    else:
        _draw_pdf_window(quartz, ctx, path, page_index, full_w, full_h, origin_x, origin_y, box)
    array = _read_context(quartz, ctx, width, height, 4)
    if flip:
        array = np.flipud(array)
    return array


def _render_quartz_rgb(
    path, page_index, dpi, width_pt, height_pt, box: str = "crop", crop=None
) -> np.ndarray:
    quartz = _import_quartz()
    full_w, full_h, box = _pixel_size(dpi, width_pt, height_pt, path, page_index, quartz, box)
    window = _crop_window(full_w, full_h, crop)
    flip = bool((_quartz_cmyk_settings() or {}).get("flip"))
    if window is None:
        width, height = full_w, full_h
        origin_x, origin_y = 0.0, 0.0
    else:
        x0, y0, width, height = window
        origin_x = -float(x0)
        origin_y = -float(full_h - height - y0)
    space = quartz.CGColorSpaceCreateDeviceRGB()
    row_bytes = width * 4
    bitmap_info = quartz.kCGImageAlphaNoneSkipLast | quartz.kCGBitmapByteOrder32Big
    ctx = quartz.CGBitmapContextCreate(None, width, height, 8, row_bytes, space, bitmap_info)
    if ctx is None:
        ctx = quartz.CGBitmapContextCreate(
            None,
            width,
            height,
            8,
            row_bytes,
            space,
            quartz.kCGImageAlphaPremultipliedLast,
        )
    if ctx is None:
        raise RuntimeError("无法创建 RGB 位图")
    _prepare_context(quartz, ctx)
    quartz.CGContextSetRGBFillColor(ctx, 1, 1, 1, 1)
    quartz.CGContextFillRect(ctx, quartz.CGRectMake(0, 0, width, height))
    if window is None:
        _draw_pdf(quartz, ctx, path, page_index, width, height, box)
    else:
        _draw_pdf_window(quartz, ctx, path, page_index, full_w, full_h, origin_x, origin_y, box)
    raw = _read_context(quartz, ctx, width, height, 4)
    if window is not None and flip:
        raw = np.flipud(raw)
    return np.ascontiguousarray(raw[:, :, :3])


def _render_gs_crop(gs: str, path: str, page_index: int, dpi: float, box: str, crop, output_profile=None) -> np.ndarray:
    """Rasterize one page rectangle by tightening that page's crop box."""

    fx0, fy0, fx1, fy1 = (float(crop[0]), float(crop[1]), float(crop[2]), float(crop[3]))
    with pikepdf.open(path) as pdf:
        if page_index < 0 or page_index >= len(pdf.pages):
            raise IndexError(f"页码 {page_index} 超出范围")
        page = pdf.pages[page_index]
        source = page.mediabox if box == "media" else page.cropbox
        llx, lly, urx, ury = (float(source[0]), float(source[1]), float(source[2]), float(source[3]))
        x0, x1 = (llx, urx) if llx <= urx else (urx, llx)
        y0, y1 = (lly, ury) if lly <= ury else (ury, lly)
        width = x1 - x0
        height = y1 - y0
        page.CropBox = pikepdf.Array(
            [
                x0 + fx0 * width,
                y1 - fy1 * height,
                x0 + fx1 * width,
                y1 - fy0 * height,
            ]
        )
        single = pikepdf.new()
        single.pages.append(page)
        with tempfile.TemporaryDirectory(prefix="moheng-crop-") as tmp:
            clipped = os.path.join(tmp, "crop.pdf")
            single.save(clipped)
            return _render_gs(gs, clipped, 0, dpi, "crop", output_profile=output_profile)


def _cmyk_context(quartz, width: int, height: int):
    space = quartz.CGColorSpaceCreateDeviceCMYK()
    if space is None:
        return None, width, height
    row_bytes = width * 4
    ctx = quartz.CGBitmapContextCreate(None, width, height, 8, row_bytes, space, quartz.kCGImageAlphaNone)
    if ctx is None:
        return None, width, height
    return ctx, width, height


def _draw_pdf(quartz, ctx, path: str, page_index: int, width: int, height: int, box: str = "crop") -> None:
    from Foundation import NSURL

    url = NSURL.fileURLWithPath_(os.path.abspath(path))
    document = quartz.CGPDFDocumentCreateWithURL(url)
    if document is None:
        raise RuntimeError("无法打开 PDF")
    page = quartz.CGPDFDocumentGetPage(document, page_index + 1)
    if page is None:
        raise IndexError("PDF 页不存在")
    box_id = quartz.kCGPDFMediaBox if box == "media" else quartz.kCGPDFCropBox
    rect = quartz.CGRectMake(0, 0, width, height)
    transform = quartz.CGPDFPageGetDrawingTransform(page, box_id, rect, 0, True)
    quartz.CGContextSaveGState(ctx)
    try:
        quartz.CGContextConcatCTM(ctx, transform)
        quartz.CGContextClipToRect(ctx, quartz.CGPDFPageGetBoxRect(page, box_id))
        quartz.CGContextDrawPDFPage(ctx, page)
        quartz.CGContextFlush(ctx)
    finally:
        quartz.CGContextRestoreGState(ctx)


def _prepare_context(quartz, ctx) -> None:
    quartz.CGContextSetInterpolationQuality(ctx, quartz.kCGInterpolationNone)
    quartz.CGContextSetShouldAntialias(ctx, False)
    quartz.CGContextSetAllowsAntialiasing(ctx, False)


def _set_cmyk_fill(quartz, ctx, cyan: float, magenta: float, yellow: float, black: float) -> None:
    # This SDK's binding takes a trailing alpha. Older bindings take four inks.
    try:
        quartz.CGContextSetCMYKFillColor(ctx, cyan, magenta, yellow, black, 1.0)
    except TypeError:
        quartz.CGContextSetCMYKFillColor(ctx, cyan, magenta, yellow, black)


def _read_context(quartz, ctx, width: int, height: int, channels: int) -> np.ndarray:
    pointer = quartz.CGBitmapContextGetData(ctx)
    raw = bytes(pointer.as_buffer(width * height * channels))
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, channels).copy()


def _pixel_size(dpi, width_pt, height_pt, path, page_index, quartz, box: str) -> tuple[int, int, str]:
    if width_pt <= 0 or height_pt <= 0:
        width_pt, height_pt, box = _quartz_page_points(quartz, path, page_index)
    scale = float(dpi) / 72.0
    return max(1, int(round(width_pt * scale))), max(1, int(round(height_pt * scale))), box


def _quartz_page_points(quartz, path: str, page_index: int) -> tuple[float, float, str]:
    from Foundation import NSURL

    url = NSURL.fileURLWithPath_(os.path.abspath(path))
    document = quartz.CGPDFDocumentCreateWithURL(url)
    page = quartz.CGPDFDocumentGetPage(document, page_index + 1)
    crop_w, crop_h = _quartz_box_size(quartz, page, quartz.kCGPDFCropBox)
    media_w, media_h = _quartz_box_size(quartz, page, quartz.kCGPDFMediaBox)
    box = _prefer_box(crop_w, crop_h, media_w, media_h)
    width, height = (media_w, media_h) if box == "media" else (crop_w, crop_h)
    rotation = int(quartz.CGPDFPageGetRotationAngle(page)) % 360
    if rotation in (90, 270):
        width, height = height, width
    return width, height, box


def _quartz_box_size(quartz, page, box_id) -> tuple[float, float]:
    box = quartz.CGPDFPageGetBoxRect(page, box_id)
    return float(box.size.width), float(box.size.height)


def _write_probe_pdf(path: str) -> None:
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(72, 72))
    # DeviceCMYK: paper, then the top half (PDF y grows upward) at 10/20/30/40%.
    page.Contents = pikepdf.Stream(
        pdf, b"0 0 0 0 k 0 0 72 72 re f 0.1 0.2 0.3 0.4 k 0 36 72 36 re f"
    )
    pdf.save(path)


def _import_quartz():
    import Quartz

    return Quartz


def _page_size_points(page) -> tuple[float, float]:
    width, height, _box = _page_geometry(page)
    return (width, height)


def _page_geometry(page) -> tuple[float, float, str]:
    """Page size in points, and whether to draw the crop box or the media box.

    A CropBox of a couple of points (or a sliver of the media box) is not the
    page the user expects. Drawing that box scales the art into a tiny bitmap.
    Use the media box instead, and keep the Quartz CTM on the same box.
    """

    crop = _pdf_box_size(getattr(page, "cropbox", None))
    media = _pdf_box_size(getattr(page, "mediabox", None))
    box = _prefer_box(
        crop[0] if crop else 0.0,
        crop[1] if crop else 0.0,
        media[0] if media else 0.0,
        media[1] if media else 0.0,
    )
    chosen = media if box == "media" else crop
    if chosen is None:
        chosen = media or crop
        box = "media" if chosen is media and media is not None else "crop"
    if chosen is None:
        return (0.0, 0.0, "crop")
    width, height = chosen
    rotation = 0
    try:
        rotation = int(page.obj.get("/Rotate", 0) or 0) % 360
    except Exception:
        rotation = 0
    if rotation in (90, 270):
        width, height = height, width
    return (width, height, box)


def _pdf_box_size(box) -> tuple[float, float] | None:
    if box is None:
        return None
    try:
        width = abs(float(box[2]) - float(box[0]))
        height = abs(float(box[3]) - float(box[1]))
    except Exception:
        return None
    if width <= 0 or height <= 0:
        return None
    return (width, height)


def _prefer_box(crop_w: float, crop_h: float, media_w: float, media_h: float) -> str:
    """Return ``media`` when the crop box is missing or too small to be the page."""

    if crop_w <= 0 or crop_h <= 0:
        return "media" if media_w > 0 and media_h > 0 else "crop"
    if media_w <= 0 or media_h <= 0:
        return "crop"
    crop_area = crop_w * crop_h
    media_area = media_w * media_h
    tiny_side = min(crop_w, crop_h) < 18.0
    tiny_area = crop_area < media_area * 0.02
    if (tiny_side or tiny_area) and media_area > crop_area:
        return "media"
    return "crop"


def _output_intent_name(pdf) -> str | None:
    intents = pdf.Root.get("/OutputIntents")
    if not intents:
        return None
    first = intents[0]
    for key in ("/OutputConditionIdentifier", "/OutputCondition", "/Info"):
        if key not in first:
            continue
        text = _pdf_text(first[key])
        if text:
            return text
    return None


def _output_intent_profile(pdf) -> bytes | None:
    try:
        intents = pdf.Root.get("/OutputIntents")
        if not intents:
            return None
        profile = intents[0].get("/DestOutputProfile")
        if profile is None:
            return None
        return coerce_icc(profile.read_bytes())
    except Exception:
        return None


def _solid_alternate(alt, fn) -> list[int] | None:
    """Approximate display RGB of a Separation at 100% tint.

    A PostScript type-2 function evaluated at t=1 is exactly its ``C1``
    values, so common spot definitions can be shown in the composite preview
    without a full colour engine. ICCBased alternates and type-4 functions
    are skipped and fall back to the generic darkening.
    """

    try:
        if isinstance(fn, pikepdf.Stream) or not isinstance(fn, pikepdf.Dictionary):
            return None
        if int(fn.get("/FunctionType", -1)) != 2:
            return None
        c1 = fn.get("/C1")
        if c1 is None:
            return None
        values = [max(0.0, min(1.0, float(item))) for item in c1]
        if not isinstance(alt, pikepdf.Name):
            return None
        key = str(alt)
        if key == "/DeviceRGB" and len(values) >= 3:
            return [int(round(value * 255.0)) for value in values[:3]]
        if key == "/DeviceCMYK" and len(values) >= 4:
            c, m, y, k = values[:4]
            return [
                int(round((1.0 - c) * (1.0 - k) * 255.0)),
                int(round((1.0 - m) * (1.0 - k) * 255.0)),
                int(round((1.0 - y) * (1.0 - k) * 255.0)),
            ]
        if key == "/DeviceGray" and values:
            level = int(round(values[0] * 255.0))
            return [level, level, level]
    except Exception:
        return None
    return None


def _collect_separations(obj, out: dict, seen: set, depth: int, state: dict) -> None:
    """Find ``/Separation`` colour spaces and their solid display colours."""

    if obj is None or depth > 30 or state["n"] > 6000:
        return
    state["n"] += 1
    try:
        if isinstance(obj, pikepdf.Object) and obj.is_indirect:
            ident = obj.objgen
            if ident in seen:
                return
            seen.add(ident)
        if isinstance(obj, pikepdf.Stream):
            _collect_separations(getattr(obj, "stream_dict", None), out, seen, depth + 1, state)
            return
        if isinstance(obj, pikepdf.Dictionary):
            for key, value in obj.items():
                if str(key) in _SKIP_KEYS:
                    continue
                _collect_separations(value, out, seen, depth + 1, state)
            return
        if isinstance(obj, pikepdf.Array):
            try:
                if len(obj) >= 4 and str(obj[0]) in {"/Separation", "Separation"}:
                    name = _pdf_name(obj[1])
                    rgb = _solid_alternate(obj[2], obj[3])
                    if name and rgb and name not in out:
                        out[name] = rgb
            except Exception:
                pass
            for value in obj:
                _collect_separations(value, out, seen, depth + 1, state)
    except Exception:
        return


def _walk(obj, names: list[str], seen: set, depth: int, state: dict) -> None:
    if obj is None or depth > 40 or state["n"] > 8000:
        return
    state["n"] += 1
    try:
        if isinstance(obj, pikepdf.Object) and obj.is_indirect:
            ident = obj.objgen
            if ident in seen:
                return
            seen.add(ident)
    except Exception:
        return
    try:
        if isinstance(obj, pikepdf.Stream):
            _walk(getattr(obj, "stream_dict", None), names, seen, depth + 1, state)
            return
        if isinstance(obj, pikepdf.Dictionary):
            for key, value in obj.items():
                if str(key) in _SKIP_KEYS:
                    continue
                _walk(value, names, seen, depth + 1, state)
            return
        if isinstance(obj, pikepdf.Array):
            _consider_colorspace(obj, names)
            for value in obj:
                _walk(value, names, seen, depth + 1, state)
    except Exception:
        return


def _consider_colorspace(array, names: list[str]) -> None:
    try:
        if len(array) < 2:
            return
        head = str(array[0])
    except Exception:
        return
    if head in {"/Separation", "Separation"}:
        _add_name(names, array[1])
        return
    if head not in {"/DeviceN", "DeviceN"}:
        return
    try:
        for item in array[1]:
            _add_name(names, item)
    except Exception:
        pass
    if len(array) < 5:
        return
    try:
        colorants = array[4].get("/Colorants")
    except Exception:
        return
    if not colorants:
        return
    try:
        for key in colorants.keys():
            _add_name(names, key)
    except Exception:
        return


def _add_name(names: list[str], value) -> None:
    text = _pdf_name(value)
    if text and text not in names and text not in {"Separation", "DeviceN", "DeviceCMYK", "DeviceRGB", "DeviceGray"}:
        names.append(text)


def _pdf_name(value) -> str:
    text = _pdf_text(value)
    if text.startswith("/"):
        text = text[1:]
    return text.strip()


def _pdf_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        for encoding in ("utf-8", "utf-16-be", "pdfdoc", "latin-1"):
            try:
                return value.decode(encoding).strip().strip("\x00")
            except Exception:
                continue
        return ""
    try:
        text = str(value).strip()
    except Exception:
        return ""
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    return text.strip()


def outline_pdf_fonts(path: str, output_path: str) -> tuple[bool, str]:
    """Convert text in a PDF to vector outlines with Ghostscript.

    Uses ``-dNoOutputFonts`` (Ghostscript 9.15+): glyphs become vector paths
    and no font dictionaries remain in the output. IMPORTANT: if a font is
    neither embedded in the source nor installed on this Mac, Ghostscript
    substitutes a different font, so the glyph shapes may change. The caller
    must warn the operator and verify the result.

    Returns ``(ok, message)``. The output file is only written on success.
    """

    gs = find_ghostscript()
    if not gs:
        return False, "未找到 Ghostscript。请先运行 install-ghostscript.sh 安装。"
    source = os.path.abspath(path)
    target = os.path.abspath(output_path)
    if not os.path.isfile(source):
        return False, "源文件不存在。"
    if os.path.exists(target) and os.path.samefile(source, target):
        return False, "不能覆盖源文件。"
    command = [
        gs,
        "-dNOPAUSE",
        "-dBATCH",
        "-dSAFER",
        "-sDEVICE=pdfwrite",
        "-dNoOutputFonts",
        "-dCompatibilityLevel=1.4",
        "-dAutoRotatePages=/None",
        "-dColorConversionStrategy=/LeaveColorUnchanged",
        "-dPreserveOverprintSettings=true",
        f"-sOutputFile={target}",
        source,
    ]
    try:
        import subprocess

        result = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180
        )
    except Exception as exc:
        return False, f"Ghostscript 调用失败：{exc}"
    if result.returncode != 0 or not os.path.isfile(target):
        detail = result.stderr.decode("utf-8", "replace")[-400:]
        return False, f"转曲失败：{detail or '未知错误'}"
    return True, "已生成转曲 PDF。请核对文字形状是否正确（缺失字体可能被替换）。"
