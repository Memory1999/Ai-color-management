"""JPEG, PNG, and other Pillow RGB or gray images."""

from __future__ import annotations

import numpy as np
from PIL import Image

from moheng.io._util import as_uint8_hwc, coerce_icc, page_points, pair_dpi, pillow_unlimited
from moheng.model import DocumentInfo, WorkingImage


def inspect_raster(path: str, kind: str) -> DocumentInfo:
    warnings: list[str] = []
    sizes: list[tuple[float, float]] = []
    with pillow_unlimited():
        with Image.open(path) as image:
            count = int(getattr(image, "n_frames", 1) or 1)
            for index in range(count):
                if count > 1:
                    image.seek(index)
                dpi = _dpi(image, fallback=None)
                if dpi is None:
                    dpi = (72.0, 72.0)
                    message = "文件没有分辨率信息，页面尺寸按 72 dpi 计算"
                    if message not in warnings:
                        warnings.append(message)
                sizes.append(page_points(image.width, image.height, dpi))
    return DocumentInfo(
        path=path,
        kind=kind,
        page_count=len(sizes) or 1,
        warnings=warnings,
        output_intent=None,
        spot_names=[],
        page_sizes=sizes,
    )


def load_raster_page(path: str, page_index: int, fallback_dpi: float) -> WorkingImage:
    warnings: list[str] = []
    with pillow_unlimited():
        with Image.open(path) as image:
            count = int(getattr(image, "n_frames", 1) or 1)
            if page_index < 0 or page_index >= count:
                raise IndexError(f"页码 {page_index} 超出范围（共 {count} 页）")
            if count > 1:
                image.seek(page_index)
            image.load()
            channels, color_mode, names, mode_warnings, bits = _channels_from_image(image)
            warnings.extend(mode_warnings)
            dpi = _dpi(image, fallback=None)
            icc = coerce_icc(image.info.get("icc_profile"))
            width, height = image.width, image.height
            fmt = _format_name(image, path)
    if dpi is None:
        dpi = pair_dpi(None, fallback_dpi) or (float(fallback_dpi), float(fallback_dpi))
        warnings.append(f"文件没有分辨率信息，已按 {dpi[0]:g} dpi 继续")
    photometric = {"cmyk": "Separated", "rgb": "RGB", "gray": "BlackIsZero"}[color_mode]
    return WorkingImage(
        channels=channels,
        channel_names=names,
        color_mode=color_mode,
        dpi=dpi,
        icc_profile=icc,
        source_path=path,
        page_index=page_index,
        page_count=count,
        info={
            "format": fmt,
            "bits": bits,
            "width": width,
            "height": height,
            "photometric": photometric,
            "render": color_mode,
            "warnings": warnings,
        },
    )


def _channels_from_image(image: Image.Image):
    mode = image.mode
    warnings: list[str] = []
    bits = 8
    if mode == "CMYK":
        channels = as_uint8_hwc(np.asarray(image))
        return channels, "cmyk", ["C", "M", "Y", "K"], warnings, bits
    if mode == "RGB":
        return as_uint8_hwc(np.asarray(image)), "rgb", ["R", "G", "B"], warnings, bits
    if mode == "RGBA":
        warnings.append("已忽略 Alpha 通道")
        return as_uint8_hwc(np.asarray(image)[:, :, :3]), "rgb", ["R", "G", "B"], warnings, bits
    if mode == "L":
        return as_uint8_hwc(np.asarray(image)), "gray", ["Gray"], warnings, bits
    if mode == "LA":
        warnings.append("已忽略 Alpha 通道")
        return as_uint8_hwc(np.asarray(image)[:, :, 0]), "gray", ["Gray"], warnings, bits
    if mode == "1":
        return as_uint8_hwc(np.asarray(image.convert("L"))), "gray", ["Gray"], warnings, 1
    if mode in {"I;16", "I;16B", "I;16L", "I;16N"}:
        raw = np.asarray(image)
        reduced = (raw.astype(np.uint16) >> 8).astype(np.uint8)
        return as_uint8_hwc(reduced), "gray", ["Gray"], warnings, 16
    if mode == "P":
        rgb = image.convert("RGBA") if "transparency" in image.info else image.convert("RGB")
        if rgb.mode == "RGBA":
            warnings.append("已忽略 Alpha 通道")
            rgb_arr = np.asarray(rgb)[:, :, :3]
        else:
            rgb_arr = np.asarray(rgb)
        return as_uint8_hwc(rgb_arr), "rgb", ["R", "G", "B"], warnings, bits
    converted = image.convert("RGB")
    warnings.append(f"已将 {mode} 转为 RGB")
    return as_uint8_hwc(np.asarray(converted)), "rgb", ["R", "G", "B"], warnings, bits


def _dpi(image: Image.Image, fallback: float | None) -> tuple[float, float] | None:
    dpi = pair_dpi(image.info.get("dpi"))
    if dpi is not None:
        return dpi
    density = image.info.get("jfif_density")
    unit = image.info.get("jfif_unit")
    if density and unit == 1:
        return pair_dpi(density)
    if density and unit == 2:
        try:
            return (float(density[0]) * 2.54, float(density[1]) * 2.54)
        except Exception:
            return pair_dpi(None, fallback)
    return pair_dpi(None, fallback)


def _format_name(image: Image.Image, path: str) -> str:
    fmt = (image.format or "").upper()
    if fmt:
        return fmt
    suffix = path.rsplit(".", 1)[-1].upper() if "." in path else "IMAGE"
    return suffix
