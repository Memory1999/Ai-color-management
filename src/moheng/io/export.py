"""Write CMYK and CMYK+spot separated TIFF files.

Pillow can only author four-channel CMYK TIFFs. For images with spot plates
``export_cmyk_tiff`` writes a standard separated TIFF itself: Photometric 5,
SamplesPerPixel = N, ExtraSamples for the spot plates, InkSet = CMYK and the
``InkNames`` tag (333) carrying every plate name. Photoshop, Acrobat and our
own reader can then recover the spot names and plates without a sidecar file.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np
from PIL import Image

_TYPE_BYTES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1}


def _atomic_save(image: Image.Image, destination: Path, **kwargs) -> None:
    """Save to a sibling temp file and rename, so a failure leaves no half TIFF."""

    temp = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        image.save(temp, **kwargs)
        os.replace(temp, destination)
    except Exception:
        try:
            temp.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _atomic_write(destination: Path, payload: bytes) -> None:
    temp = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        temp.write_bytes(payload)
        os.replace(temp, destination)
    except Exception:
        try:
            temp.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _pack_values(typ: int, values) -> bytes:
    if typ == 2:
        return bytes(values)
    if typ == 3:
        return struct.pack("<" + "H" * len(values), *values)
    if typ == 4:
        return struct.pack("<" + "I" * len(values), *values)
    if typ == 5:
        out = bytearray()
        for numerator, denominator in values:
            out += struct.pack("<II", int(numerator), int(denominator))
        return bytes(out)
    return bytes(values)


def _encode_separated_tiff(data: np.ndarray, dpi: tuple[float, float], icc: bytes | None, ink_names: list[str]) -> bytes:
    height, width, spp = data.shape
    pixels = np.ascontiguousarray(data, dtype=np.uint8).tobytes()
    tags: list[tuple[int, int, int, bytes]] = []

    def add(tag: int, typ: int, values, count: int | None = None) -> None:
        blob = _pack_values(typ, values)
        n = count if count is not None else len(blob) // _TYPE_BYTES[typ]
        tags.append((tag, typ, n, blob))

    def reason(value: float) -> tuple[int, int]:
        denominator = 10000
        numerator = int(round(float(value) * denominator))
        divisor = 1
        a, b = abs(numerator), denominator
        while b:
            a, b = b, a % b
        divisor = max(a, 1)
        return numerator // divisor, denominator // divisor

    # InkNames carries one name per sample (including the four process inks),
    # NUL-terminated, in sample order.
    names = [str(name).replace("\x00", "").strip() or f"Spot{index + 1}" for index, name in enumerate(ink_names)]
    names += [f"Spot{index + 1}" for index in range(len(names), spp)]
    ink_blob = ("\x00".join(names[:spp]) + "\x00").encode("utf-8", "replace") if spp > 4 else b""

    add(256, 4, [width])
    add(257, 4, [height])
    add(258, 3, [8] * spp)
    add(259, 3, [1])  # uncompressed
    add(262, 3, [5])  # separated
    add(273, 4, [8])  # single strip right after the header
    add(277, 3, [spp])
    add(278, 4, [height])
    add(279, 4, [len(pixels)])
    add(282, 5, [reason(dpi[0])])
    add(283, 5, [reason(dpi[1])])
    add(284, 3, [1])
    add(296, 3, [2])  # inch
    add(305, 2, b"Moheng\x00")
    add(332, 3, [1])  # InkSet: CMYK
    if spp > 4:
        add(333, 2, ink_blob)
        add(338, 3, [0] * (spp - 4))  # unspecified extra samples
    if icc:
        add(34675, 7, bytes(icc))

    tags.sort(key=lambda item: item[0])
    cursor = 8 + len(pixels)
    if cursor % 2:
        cursor += 1
    external: dict[int, int] = {}
    blobs = bytearray(8 + len(pixels) + (cursor - (8 + len(pixels))))
    body = bytearray()
    for index, (_tag, _typ, _count, blob) in enumerate(tags):
        if len(blob) > 4:
            if len(body) % 2:
                body.append(0)
            external[index] = cursor + len(body)
            body += blob
    if len(body) % 2:
        body.append(0)
    ifd_offset = cursor + len(body)
    header = struct.pack("<2sHI", b"II", 42, ifd_offset) + pixels
    if len(header) % 2:
        header += b"\x00"
    chunks = [header, bytes(body)]
    ifd = bytearray(struct.pack("<H", len(tags)))
    for index, (tag, typ, count, blob) in enumerate(tags):
        if index in external:
            value = struct.pack("<I", external[index])
        else:
            value = blob + b"\x00" * (4 - len(blob))
        ifd += struct.pack("<HHI", tag, typ, count) + value
    ifd += struct.pack("<I", 0)
    chunks.append(bytes(ifd))
    return b"".join(chunks)


def export_cmyk_tiff(
    channels: np.ndarray,
    path: str,
    dpi: tuple[float, float],
    icc_profile: bytes | None,
    channel_names: list[str],
) -> None:
    """Write the channels as a separated CMYK TIFF.

    ``channels`` is uint8 ``(H, W, N)`` with 0 = no ink and 255 = solid.
    Resolution and, when given, the ICC profile are embedded. With ``N <= 4``
    the file is a plain CMYK TIFF. With ``N > 4`` the file is a standard
    separated TIFF carrying every plate (CMYK plus spot) and an ``InkNames``
    tag so the spot names survive; no sidecar is written.
    """

    data = np.asarray(channels)
    if data.ndim != 3 or data.shape[2] < 4:
        raise ValueError("导出 CMYK TIFF 至少需要 4 个通道")
    if data.dtype != np.uint8:
        data = np.clip(data, 0, 255).astype(np.uint8)
    dpi_pair = (float(dpi[0]), float(dpi[1]))
    profile = bytes(icc_profile) if icc_profile else None
    destination = Path(path)

    if data.shape[2] > 4:
        names = list(channel_names or [])
        payload = _encode_separated_tiff(np.ascontiguousarray(data), dpi_pair, profile, names)
        _atomic_write(destination, payload)
        return

    cmyk = np.ascontiguousarray(data[:, :, :4])
    height, width = cmyk.shape[:2]
    image = Image.frombytes("CMYK", (width, height), cmyk.tobytes())
    save_kwargs: dict = {"format": "TIFF", "dpi": dpi_pair, "compression": "raw"}
    if profile:
        save_kwargs["icc_profile"] = profile
    _atomic_save(image, destination, **save_kwargs)
