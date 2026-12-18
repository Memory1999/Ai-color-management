"""TIFF reader, including separated CMYK and extra spot plates."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import numpy as np
from PIL import Image

from moheng.io._util import as_uint8_hwc, coerce_icc, page_points, pair_dpi, pillow_unlimited
from moheng.model import DocumentInfo, WorkingImage

_TYPE_SIZE = {
    1: 1,
    2: 1,
    3: 2,
    4: 4,
    5: 8,
    6: 1,
    7: 1,
    8: 2,
    9: 4,
    10: 8,
    11: 4,
    12: 8,
}

_PHOTO_NAME = {
    0: "WhiteIsZero",
    1: "BlackIsZero",
    2: "RGB",
    3: "Palette",
    5: "Separated",
    6: "YCbCr",
    8: "CIELab",
    9: "ICCLab",
}


@dataclass
class _TiffPage:
    width: int
    height: int
    photometric: int
    spp: int
    bps: list[int]
    compression: int
    predictor: int
    planar: int
    sample_format: list[int]
    fill_order: int
    dpi: tuple[float, float] | None
    icc: bytes | None
    photoshop: bytes | None
    extra_samples: list[int]
    ink_names: list[str]
    strips: list[tuple[int, int]]
    rows_per_strip: int
    tiled: bool

    @property
    def can_raw(self) -> bool:
        if self.tiled or self.width <= 0 or self.height <= 0:
            return False
        if self.compression not in (1, 32773):
            return False
        if self.predictor not in (1, 2):
            return False
        # TIFF horizontal differencing runs per component. The raw decoder
        # only undoes it for a single sample per pixel, so multi-channel
        # predictor-2 data must go through Pillow (or be reported).
        if self.predictor == 2 and self.spp > 1:
            return False
        if self.planar not in (1, 2):
            return False
        if self.fill_order not in (1, 0):
            return False
        if self.sample_format and any(fmt not in (1, 0) for fmt in self.sample_format):
            return False
        if not self.bps or any(bits != 8 for bits in self.bps):
            return False
        return bool(self.strips)


def parse_photoshop_channel_names(blob: bytes | None) -> list[str]:
    """Read alpha names from TIFF tag 34377 / Photoshop image resources.

    Resource 1045 is a list of UTF-16BE strings. Resource 1006 is a list of
    Mac Roman Pascal strings. Unicode names win when both are present.
    """

    if not blob:
        return []
    data = bytes(blob)
    pascal: list[str] | None = None
    unicode_names: list[str] | None = None
    index = 0
    size = len(data)
    while index + 8 <= size:
        if data[index : index + 4] != b"8BIM":
            index += 1
            continue
        key = struct.unpack_from(">H", data, index + 4)[0]
        pos = index + 6
        if pos >= size:
            break
        name_len = data[pos]
        pos += 1 + name_len
        if (1 + name_len) % 2 == 1:
            pos += 1
        if pos + 4 > size:
            break
        payload_size = struct.unpack_from(">I", data, pos)[0]
        pos += 4
        if payload_size > size - pos:
            break
        payload = data[pos : pos + payload_size]
        nxt = pos + payload_size + (payload_size % 2)
        if key == 1006:
            pascal = _pascal_names(payload)
        elif key == 1045:
            unicode_names = _unicode_names(payload)
        index = nxt
    if unicode_names:
        return unicode_names
    if pascal:
        return pascal
    return []


def inspect_tiff(path: str) -> DocumentInfo:
    pages = _try_parse(path)
    warnings: list[str] = []
    sizes: list[tuple[float, float]] = []
    spots: list[str] = []
    seen: set[str] = set()
    missing_dpi = "文件没有分辨率信息，页面尺寸按 72 dpi 计算"
    try:
        with pillow_unlimited():
            with Image.open(path) as image:
                count = int(getattr(image, "n_frames", 1) or 1)
                for index in range(count):
                    image.seek(index)
                    page = pages[index] if pages and index < len(pages) else None
                    dpi = pair_dpi(image.info.get("dpi"))
                    if dpi is None and page is not None:
                        dpi = page.dpi
                    if dpi is None:
                        dpi = (72.0, 72.0)
                        if missing_dpi not in warnings:
                            warnings.append(missing_dpi)
                    sizes.append(page_points(image.width, image.height, dpi))
                    if page is not None:
                        for name in _page_spot_names(page):
                            if name not in seen:
                                seen.add(name)
                                spots.append(name)
        return DocumentInfo(
            path=path,
            kind="tiff",
            page_count=len(sizes) or 1,
            warnings=warnings,
            output_intent=None,
            spot_names=spots,
            page_sizes=sizes,
        )
    except Exception:
        if not pages:
            raise
    for page in pages:
        dpi = page.dpi or (72.0, 72.0)
        if page.dpi is None and missing_dpi not in warnings:
            warnings.append(missing_dpi)
        sizes.append(page_points(page.width, page.height, dpi))
        for name in _page_spot_names(page):
            if name not in seen:
                seen.add(name)
                spots.append(name)
    return DocumentInfo(
        path=path,
        kind="tiff",
        page_count=len(sizes) or 1,
        warnings=warnings,
        output_intent=None,
        spot_names=spots,
        page_sizes=sizes,
    )


def load_tiff_page(path: str, page_index: int, fallback_dpi: float) -> WorkingImage:
    pages = _try_parse(path)
    warnings: list[str] = []
    pil = None
    pil_error: Exception | None = None
    try:
        with pillow_unlimited():
            pil = Image.open(path)
            count = int(getattr(pil, "n_frames", 1) or 1)
    except Exception as exc:
        pil = None
        pil_error = exc
        count = len(pages) if pages else 0
    if pil is None and not pages:
        raise ValueError(f"无法读取 TIFF：{pil_error}")
    if page_index < 0 or page_index >= count:
        if pil is not None:
            pil.close()
        raise IndexError(f"页码 {page_index} 超出范围（共 {count} 页）")
    page = pages[page_index] if pages and page_index < len(pages) else None

    base = None
    pil_mode = None
    icc = None
    pil_dpi = None
    bits = 8
    width = page.width if page else 0
    height = page.height if page else 0
    if pil is not None:
        try:
            with pillow_unlimited():
                pil.seek(page_index)
                pil.load()
                base = _array_from_pil(pil)
                pil_mode = pil.mode
                icc = coerce_icc(pil.info.get("icc_profile"))
                pil_dpi = pair_dpi(pil.info.get("dpi"))
                width, height = pil.width, pil.height
                if pil.mode.startswith("I;16"):
                    bits = 16
        except Exception as exc:
            base = None
            warnings.append(f"Pillow 未能解码该页：{exc}")
        finally:
            pil.close()

    raw = None
    if page is not None and page.can_raw and (base is None or page.spp != base.shape[2]):
        try:
            raw = _read_raw(path, page)
        except Exception:
            raw = None

    if raw is not None and (base is None or (page is not None and page.spp != base.shape[2])):
        channels = raw
    elif base is not None:
        channels = base
    elif raw is not None:
        channels = raw
    else:
        raise ValueError("无法解码 TIFF 像素")
    channels = as_uint8_hwc(channels)
    if page is not None and page.bps and all(bit == page.bps[0] for bit in page.bps):
        bits = int(page.bps[0]) if channels.dtype == np.uint8 and page.bps[0] == 8 else bits
        if page.bps[0] != 8 and raw is None:
            bits = int(page.bps[0])

    channels, color_mode, names, photometric = _classify(channels, page, pil_mode, warnings)
    if page is not None and page.spp > channels.shape[2] and color_mode == "cmyk":
        warnings.append("额外专色通道使用了当前读取器未支持的压缩，未能分离")

    if icc is None and page is not None:
        icc = page.icc
    dpi = pil_dpi or (page.dpi if page is not None else None)
    if dpi is None:
        dpi = pair_dpi(None, fallback_dpi) or (float(fallback_dpi), float(fallback_dpi))
        warnings.append(f"文件没有分辨率信息，已按 {dpi[0]:g} dpi 继续")

    return WorkingImage(
        channels=as_uint8_hwc(channels),
        channel_names=names,
        color_mode=color_mode,
        dpi=dpi,
        icc_profile=icc,
        source_path=path,
        page_index=page_index,
        page_count=count,
        info={
            "format": "TIFF",
            "bits": bits,
            "width": int(channels.shape[1]),
            "height": int(channels.shape[0]),
            "photometric": photometric,
            "render": color_mode,
            "warnings": warnings,
        },
    )


def _classify(channels, page: _TiffPage | None, pil_mode: str | None, warnings: list[str]):
    photo = page.photometric if page is not None else None
    ps_names = parse_photoshop_channel_names(page.photoshop) if page and page.photoshop else []
    ink_names = page.ink_names if page is not None else []
    extra_kinds = page.extra_samples if page is not None else []
    spp = channels.shape[2]
    separated = photo == 5 or pil_mode == "CMYK"
    if separated:
        n_color = min(4, spp)
        names = ["C", "M", "Y", "K"][:n_color]
        n_extra = spp - n_color
        if n_extra:
            names.extend(_spot_names(n_extra, ps_names, ink_names, n_color))
        if n_color < 4:
            warnings.append("分色 TIFF 的通道少于 4")
        return channels, "cmyk", names, "Separated"

    rgbish = photo in (2, 6) or pil_mode in {"RGB", "RGBA", "P", "YCbCr"}
    if rgbish or (photo is None and spp >= 3):
        n_extra = max(0, spp - 3)
        keep_extra: list[int] = []
        dropped = False
        for offset in range(n_extra):
            kind = extra_kinds[offset] if offset < len(extra_kinds) else None
            unnamed_alpha = pil_mode == "RGBA" and n_extra == 1 and not ps_names
            if kind in (1, 2) or unnamed_alpha or kind is None and pil_mode == "RGBA":
                dropped = True
                continue
            keep_extra.append(3 + offset)
        if dropped:
            warnings.append("已忽略 Alpha 通道")
        if spp >= 3:
            if keep_extra:
                channels = np.dstack([channels[:, :, :3], channels[:, :, keep_extra]])
                names = ["R", "G", "B"] + _spot_names(len(keep_extra), ps_names, ink_names, 3)
            else:
                channels = channels[:, :, :3]
                names = ["R", "G", "B"]
        else:
            names = ["R", "G", "B"][:spp]
        return as_uint8_hwc(channels), "rgb", names, "RGB"

    if spp > 1 and extra_kinds and len(extra_kinds) == spp - 1 and all(kind in (1, 2) for kind in extra_kinds):
        warnings.append("已忽略 Alpha 通道")
        channels = channels[:, :, :1]
        spp = 1
    if spp == 1:
        photo_name = _PHOTO_NAME.get(photo if photo is not None else 1, "BlackIsZero")
        return channels, "gray", ["Gray"], photo_name
    names = ["Gray"] + _spot_names(spp - 1, ps_names, ink_names, 1)
    return channels, "gray", names, _PHOTO_NAME.get(photo if photo is not None else 1, "BlackIsZero")


def _spot_names(n_extra: int, ps_names: list[str], ink_names: list[str], n_color: int) -> list[str]:
    source: list[str] = []
    if ps_names:
        source = list(ps_names)
    elif ink_names and len(ink_names) > n_color:
        source = list(ink_names[n_color:])
    names: list[str] = []
    for index in range(n_extra):
        if index < len(source) and str(source[index]).strip():
            names.append(str(source[index]).replace("\x00", "").strip())
        else:
            names.append(f"专色 {index + 1}")
    return names


def _page_spot_names(page: _TiffPage) -> list[str]:
    if page.photometric != 5 or page.spp <= 4:
        return []
    ps_names = parse_photoshop_channel_names(page.photoshop)
    return _spot_names(page.spp - 4, ps_names, page.ink_names, 4)


def _array_from_pil(image: Image.Image) -> np.ndarray:
    mode = image.mode
    if mode in {"CMYK", "RGB", "RGBA"}:
        return as_uint8_hwc(np.asarray(image))
    if mode == "L":
        return as_uint8_hwc(np.asarray(image))
    if mode == "LA":
        return as_uint8_hwc(np.asarray(image))
    if mode == "1":
        return as_uint8_hwc(np.asarray(image.convert("L")))
    if mode.startswith("I;16"):
        raw = np.asarray(image)
        reduced = (raw.astype(np.uint16) >> 8).astype(np.uint8)
        return as_uint8_hwc(reduced)
    if mode == "P":
        converted = image.convert("RGBA") if "transparency" in image.info else image.convert("RGB")
        return as_uint8_hwc(np.asarray(converted))
    return as_uint8_hwc(np.asarray(image.convert("RGB")))


def _try_parse(path: str) -> list[_TiffPage] | None:
    try:
        return _parse_tiff(path)
    except Exception:
        return None


def _parse_tiff(path: str) -> list[_TiffPage]:
    with open(path, "rb") as handle:
        bom = handle.read(2)
        if bom == b"II":
            endian = "<"
        elif bom == b"MM":
            endian = ">"
        else:
            raise ValueError("不是 TIFF")
        magic = struct.unpack(endian + "H", handle.read(2))[0]
        if magic != 42:
            raise ValueError("不是经典 TIFF")
        offset = struct.unpack(endian + "I", handle.read(4))[0]
        pages: list[_TiffPage] = []
        seen: set[int] = set()
        while offset and offset not in seen and len(pages) < 10000:
            seen.add(offset)
            handle.seek(offset)
            count_raw = handle.read(2)
            if len(count_raw) < 2:
                break
            count = struct.unpack(endian + "H", count_raw)[0]
            tags: dict[int, object] = {}
            entry = offset + 2
            for index in range(count):
                handle.seek(entry + index * 12)
                header = handle.read(8)
                value_field = handle.read(4)
                if len(header) < 8 or len(value_field) < 4:
                    break
                tag, typ, number = struct.unpack(endian + "HHI", header)
                tags[tag] = _read_tag_value(handle, endian, typ, number, value_field)
            handle.seek(entry + count * 12)
            next_raw = handle.read(4)
            next_offset = struct.unpack(endian + "I", next_raw)[0] if len(next_raw) == 4 else 0
            page = _page_from_tags(tags)
            if page is not None:
                pages.append(page)
            offset = next_offset
    if not pages:
        raise ValueError("TIFF 没有图像页")
    return pages


def _read_tag_value(handle, endian: str, typ: int, count: int, value_field: bytes):
    if typ not in _TYPE_SIZE or count < 0:
        return None
    size = _TYPE_SIZE[typ] * count
    if size <= 4:
        raw = value_field[:size]
    else:
        offset = struct.unpack(endian + "I", value_field)[0]
        handle.seek(offset)
        raw = handle.read(size)
        if len(raw) < size:
            return None
    if typ in (1, 2, 6, 7):
        return raw
    if typ == 3:
        values = list(struct.unpack(endian + f"{count}H", raw)) if count else []
        return values[0] if count == 1 else values
    if typ == 4:
        values = list(struct.unpack(endian + f"{count}I", raw)) if count else []
        return values[0] if count == 1 else values
    if typ == 5:
        values = []
        for index in range(count):
            num, den = struct.unpack_from(endian + "II", raw, index * 8)
            values.append(float(num) / float(den) if den else 0.0)
        return values[0] if count == 1 else values
    if typ == 8:
        values = list(struct.unpack(endian + f"{count}h", raw)) if count else []
        return values[0] if count == 1 else values
    if typ == 9:
        values = list(struct.unpack(endian + f"{count}i", raw)) if count else []
        return values[0] if count == 1 else values
    return raw


def _page_from_tags(tags: dict[int, object]) -> _TiffPage | None:
    width = _first_int(tags.get(256))
    height = _first_int(tags.get(257))
    if width is None or height is None or width <= 0 or height <= 0:
        return None
    spp = _first_int(tags.get(277)) or 1
    bps_raw = tags.get(258, 1)
    bps = _int_list(bps_raw) or [1]
    if len(bps) == 1 and spp > 1:
        bps = bps * spp
    extra = _int_list(tags.get(338))
    sample_format = _int_list(tags.get(339))
    photometric = _first_int(tags.get(262))
    if photometric is None:
        photometric = 1
    compression = _first_int(tags.get(259)) or 1
    predictor = _first_int(tags.get(317)) or 1
    planar = _first_int(tags.get(284)) or 1
    fill_order = _first_int(tags.get(266)) or 1
    unit = _first_int(tags.get(296)) or 2
    dpi = _dpi_from_resolution(tags.get(282), tags.get(283), unit)
    rows = _first_int(tags.get(278)) or height
    if rows <= 0 or rows > height:
        rows = height
    strips = _pair_strips(tags.get(273), tags.get(279))
    icc = tags.get(34675)
    photoshop = tags.get(34377)
    return _TiffPage(
        width=width,
        height=height,
        photometric=photometric,
        spp=spp,
        bps=bps,
        compression=compression,
        predictor=predictor,
        planar=planar,
        sample_format=sample_format,
        fill_order=fill_order,
        dpi=dpi,
        icc=icc if isinstance(icc, (bytes, bytearray)) else None,
        photoshop=photoshop if isinstance(photoshop, (bytes, bytearray)) else None,
        extra_samples=extra,
        ink_names=_ink_names(tags.get(333)),
        strips=strips,
        rows_per_strip=rows,
        tiled=322 in tags and 323 in tags,
    )


def _dpi_from_resolution(xres, yres, unit: int) -> tuple[float, float] | None:
    x = _first_float(xres)
    y = _first_float(yres)
    if x is None or y is None or x <= 0 or y <= 0:
        return None
    if unit == 3:
        x *= 2.54
        y *= 2.54
    elif unit == 1:
        return None
    return (x, y)


def _pair_strips(offsets, counts) -> list[tuple[int, int]]:
    offs = _int_list(offsets)
    cnts = _int_list(counts)
    if not offs:
        return []
    if len(cnts) == 1 and len(offs) > 1:
        cnts = cnts * len(offs)
    if len(cnts) < len(offs):
        return []
    return [(int(off), int(cnt)) for off, cnt in zip(offs, cnts)]


def _read_raw(path: str, page: _TiffPage) -> np.ndarray:
    strips_per_plane = int(math.ceil(page.height / float(page.rows_per_strip)))
    with open(path, "rb") as handle:
        if page.planar == 2:
            if len(page.strips) < strips_per_plane * page.spp:
                raise ValueError("平面条带数量不足")
            planes = []
            for plane_index in range(page.spp):
                group = page.strips[
                    plane_index * strips_per_plane : (plane_index + 1) * strips_per_plane
                ]
                blob = _read_rows(handle, group, page.compression, page.width, page.height, page.rows_per_strip)
                plane = np.frombuffer(blob, dtype=np.uint8).reshape(page.height, page.width)
                if page.predictor == 2:
                    plane = _undo_predictor(plane)
                planes.append(plane)
            return np.ascontiguousarray(np.stack(planes, axis=-1))
        row_bytes = page.width * page.spp
        blob = _read_rows(handle, page.strips, page.compression, row_bytes, page.height, page.rows_per_strip)
        arr = np.frombuffer(blob, dtype=np.uint8).reshape(page.height, row_bytes)
        if page.predictor == 2:
            arr = _undo_predictor(arr)
        return np.ascontiguousarray(arr.reshape(page.height, page.width, page.spp))


def _read_rows(handle, strips, compression: int, row_bytes: int, height: int, rows_per_strip: int) -> bytes:
    need = height * row_bytes
    if compression == 1 and len(strips) == 1:
        offset, count = strips[0]
        handle.seek(offset)
        blob = handle.read(count)
        if len(blob) < need:
            raise ValueError("条带数据不足")
        return blob[:need]
    out = bytearray()
    rows_left = height
    for offset, count in strips:
        if rows_left <= 0:
            break
        rows = min(rows_per_strip, rows_left)
        handle.seek(offset)
        blob = handle.read(count)
        if compression == 1:
            row_need = rows * row_bytes
            if len(blob) < row_need:
                raise ValueError("条带数据不足")
            out += blob[:row_need]
        elif compression == 32773:
            out += _decode_packbits(blob, row_bytes, rows)
        else:
            raise ValueError(f"不支持的压缩 {compression}")
        rows_left -= rows
    if rows_left > 0 or len(out) < need:
        raise ValueError("TIFF 条带没有覆盖整幅图像")
    return bytes(out[:need])


def _decode_packbits(data: bytes, row_bytes: int, nrows: int) -> bytes:
    out = bytearray()
    index = 0
    length = len(data)
    for _ in range(nrows):
        row = bytearray()
        while len(row) < row_bytes:
            if index >= length:
                raise ValueError("PackBits 数据不完整")
            control = data[index]
            index += 1
            if control == 128:
                continue
            if control < 128:
                take = control + 1
                row += data[index : index + take]
                index += take
            else:
                repeat = 257 - control
                if index >= length:
                    raise ValueError("PackBits 数据不完整")
                row += bytes((data[index],)) * repeat
                index += 1
        if len(row) != row_bytes:
            raise ValueError("PackBits 行长度不对")
        out += row
    return bytes(out)


def _undo_predictor(rows: np.ndarray) -> np.ndarray:
    acc = np.cumsum(rows, axis=1, dtype=np.uint16)
    return np.ascontiguousarray(acc & 0xFF, dtype=np.uint8)


def _pascal_names(payload: bytes) -> list[str]:
    names: list[str] = []
    index = 0
    size = len(payload)
    while index < size:
        length = payload[index]
        index += 1
        if index + length > size:
            break
        raw = payload[index : index + length]
        index += length
        try:
            names.append(raw.decode("mac_roman"))
        except Exception:
            names.append(raw.decode("latin-1", "replace"))
    return names


def _unicode_names(payload: bytes) -> list[str]:
    names: list[str] = []
    index = 0
    size = len(payload)
    while index + 4 <= size:
        nchars = struct.unpack_from(">I", payload, index)[0]
        index += 4
        nbytes = nchars * 2
        if nchars > 1_000_000 or index + nbytes > size:
            break
        raw = payload[index : index + nbytes]
        index += nbytes
        if nchars:
            units = struct.unpack(">" + "H" * nchars, raw)
            names.append("".join(chr(unit) for unit in units).replace("\x00", ""))
        else:
            names.append("")
    return names


def _ink_names(raw) -> list[str]:
    if not isinstance(raw, (bytes, bytearray)):
        return []
    names = []
    for part in bytes(raw).split(b"\x00"):
        if not part:
            continue
        try:
            names.append(part.decode("utf-8"))
        except Exception:
            names.append(part.decode("latin-1", "replace"))
    return names


def _int_list(value) -> list[int]:
    if value is None or isinstance(value, (bytes, bytearray, str)):
        return []
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            if isinstance(item, bool) or isinstance(item, (bytes, bytearray)):
                continue
            try:
                out.append(int(item))
            except Exception:
                continue
        return out
    return []


def _first_int(value) -> int | None:
    values = _int_list(value)
    return values[0] if values else None


def _first_float(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, (list, tuple)) and value:
        try:
            return float(value[0])
        except Exception:
            return None
    return None
