"""Readers and CMYK TIFF export. Fixtures are generated in tmp_path."""

from __future__ import annotations

import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pikepdf
from psd_tools import PSDImage
from psd_tools.constants import Compression

from moheng.io.export import export_cmyk_tiff
from moheng.io.load import inspect_document, load_page
from moheng.io.psd import channels_from_planes
from moheng.io.sniff import detect
from moheng.io.tiff import parse_photoshop_channel_names

RGB_FALLBACK = "PDF 已按 RGB 渲染后再转四色，油墨数值是转换结果，不是文件内原始分色"


def test_sniff_magic_bytes(tmp_path):
    samples = {
        "jpeg": b"\xff\xd8\xff\xe0" + b"\x00" * 8,
        "png": b"\x89PNG\r\n\x1a\n" + b"\x00" * 8,
        "tiff": b"II*\x00" + b"\x00" * 8,
        "psd": b"8BPS" + b"\x00" * 16,
        "pdf": b"%PDF-1.4\n",
    }
    for kind, blob in samples.items():
        path = tmp_path / f"sample.{kind}.bin"
        path.write_bytes(blob)
        assert detect(str(path)) == kind
    big = tmp_path / "be.tif"
    big.write_bytes(b"MM\x00*" + b"\x00" * 8)
    assert detect(str(big)) == "tiff"
    unknown = tmp_path / "notes.txt"
    unknown.write_bytes(b"hello")
    assert detect(str(unknown)) == "unknown"
    disguised = tmp_path / "photo.pdf"
    disguised.write_bytes(b"\xff\xd8\xff\xe0rest")
    assert detect(str(disguised)) == "jpeg"


def test_cmyk_tiff_roundtrip(tmp_path):
    pixels = np.zeros((6, 8, 4), dtype=np.uint8)
    pixels[0, 0] = (10, 20, 30, 40)
    pixels[1, 2] = (255, 0, 128, 1)
    pixels[5, 7] = (1, 2, 3, 4)
    icc = b"MOHENGICC\x00\x01\x02"
    path = tmp_path / "plate.tif"
    image = Image.frombytes("CMYK", (8, 6), np.ascontiguousarray(pixels).tobytes())
    image.save(path, format="TIFF", dpi=(300, 150), icc_profile=icc)

    loaded = load_page(str(path), dpi=36)
    assert loaded.color_mode == "cmyk"
    assert loaded.channel_names[:4] == ["C", "M", "Y", "K"]
    assert loaded.channels.shape == pixels.shape
    np.testing.assert_array_equal(loaded.channels, pixels)
    assert loaded.dpi[0] == pytest.approx(300)
    assert loaded.dpi[1] == pytest.approx(150)
    assert loaded.icc_profile == icc
    assert loaded.info["format"] == "TIFF"
    assert loaded.info["render"] == "cmyk"
    assert loaded.info["width"] == 8
    assert loaded.info["height"] == 6

    info = inspect_document(str(path))
    assert info.kind == "tiff"
    assert info.page_count == 1
    assert info.page_sizes[0][0] == pytest.approx(8 / 300 * 72)
    assert info.page_sizes[0][1] == pytest.approx(6 / 150 * 72)
    assert detect(str(path)) == "tiff"


def test_multipage_tiff(tmp_path):
    first = np.full((4, 4, 4), 10, dtype=np.uint8)
    second = np.full((4, 5, 4), 200, dtype=np.uint8)
    path = tmp_path / "pages.tif"
    image_a = Image.frombytes("CMYK", (4, 4), first.tobytes())
    image_b = Image.frombytes("CMYK", (5, 4), second.tobytes())
    image_a.save(path, format="TIFF", save_all=True, append_images=[image_b], dpi=(72, 72))
    info = inspect_document(str(path))
    assert info.page_count == 2
    page0 = load_page(str(path), 0)
    page1 = load_page(str(path), 1)
    np.testing.assert_array_equal(page0.channels, first)
    np.testing.assert_array_equal(page1.channels, second)
    with pytest.raises(IndexError):
        load_page(str(path), 2)


def test_tiff_extra_channel_default_spot_name(tmp_path):
    channels = np.zeros((2, 3, 5), dtype=np.uint8)
    channels[..., 0] = 11
    channels[..., 1] = 22
    channels[..., 2] = 33
    channels[..., 3] = 44
    channels[..., 4] = 55
    path = tmp_path / "spots.tif"
    _write_separated_tiff(path, channels, dpi=(144, 72))
    loaded = load_page(str(path))
    assert loaded.color_mode == "cmyk"
    assert loaded.channels.shape == (2, 3, 5)
    np.testing.assert_array_equal(loaded.channels, channels)
    assert loaded.channel_names[:4] == ["C", "M", "Y", "K"]
    # No Photoshop image-resource names were written into the TIFF.
    assert loaded.channel_names[4] == "专色 1"
    assert loaded.dpi[0] == pytest.approx(144)
    assert loaded.dpi[1] == pytest.approx(72)
    info = inspect_document(str(path))
    assert info.spot_names == ["专色 1"]


def test_tiff_photoshop_spot_name(tmp_path):
    channels = np.zeros((2, 2, 5), dtype=np.uint8)
    channels[..., 4] = 80
    path = tmp_path / "named.tif"
    _write_separated_tiff(path, channels, spot_names=["Gold"])
    loaded = load_page(str(path))
    assert loaded.channel_names[4] == "Gold"
    assert loaded.channels[0, 0, 4] == 80


def test_photoshop_alpha_name_resources():
    pascal = b"\x04Gold\x06Silver"
    block = _bim_block(1006, pascal)
    assert parse_photoshop_channel_names(block) == ["Gold", "Silver"]
    unicode_payload = _utf16_name("烫金") + _utf16_name("光油")
    both = _bim_block(1006, pascal) + _bim_block(1045, unicode_payload)
    assert parse_photoshop_channel_names(both) == ["烫金", "光油"]


def test_jpeg_rgb_ignores_fallback_dpi(tmp_path):
    rgb = np.zeros((10, 16, 3), dtype=np.uint8)
    rgb[..., 0] = 180
    rgb[0, 0] = (10, 20, 30)
    path = tmp_path / "photo.jpg"
    Image.frombytes("RGB", (16, 10), rgb.tobytes()).save(path, format="JPEG", quality=95, dpi=(120, 120))
    assert detect(str(path)) == "jpeg"
    loaded = load_page(str(path), dpi=50)
    assert loaded.color_mode == "rgb"
    assert loaded.channel_names[:3] == ["R", "G", "B"]
    assert loaded.channels.shape == (10, 16, 3)
    assert loaded.dpi[0] == pytest.approx(120)
    assert loaded.dpi[1] == pytest.approx(120)
    assert loaded.info["format"] == "JPEG"
    info = inspect_document(str(path))
    assert info.kind == "jpeg"
    assert info.page_count == 1
    assert info.page_sizes[0][0] == pytest.approx(16 / 120 * 72)


def test_png_file_dpi_beats_argument(tmp_path):
    rgb = np.full((4, 8, 3), 40, dtype=np.uint8)
    path = tmp_path / "flat.png"
    Image.frombytes("RGB", (8, 4), rgb.tobytes()).save(path, format="PNG", dpi=(200, 100))
    loaded = load_page(str(path), dpi=36)
    assert loaded.color_mode == "rgb"
    np.testing.assert_array_equal(loaded.channels, rgb)
    assert loaded.dpi[0] == pytest.approx(200)
    assert loaded.dpi[1] == pytest.approx(100)


def test_raster_fallback_dpi_when_missing(tmp_path):
    rgb = np.zeros((3, 3, 3), dtype=np.uint8)
    path = tmp_path / "nodpi.png"
    Image.frombytes("RGB", (3, 3), rgb.tobytes()).save(path, format="PNG")
    with Image.open(path) as image:
        has_dpi = "dpi" in image.info and image.info["dpi"][0] > 0
    loaded = load_page(str(path), dpi=123)
    if has_dpi:
        assert loaded.dpi[0] == pytest.approx(float(Image.open(path).info["dpi"][0]))
    else:
        assert loaded.dpi == pytest.approx((123.0, 123.0))


def test_pdf_cmyk_rect_and_metadata(tmp_path):
    path = tmp_path / "ink.pdf"
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(72, 72))
    tint = pikepdf.Dictionary(
        FunctionType=2,
        Domain=pikepdf.Array([0, 1]),
        C0=pikepdf.Array([0, 0, 0, 0]),
        C1=pikepdf.Array([0, 0.8, 0.9, 0]),
        N=1,
    )
    separation = pikepdf.Array(
        [pikepdf.Name.Separation, pikepdf.Name("/Gold"), pikepdf.Name.DeviceCMYK, tint]
    )
    form = pikepdf.Stream(pdf, b"")
    form.Type = pikepdf.Name.XObject
    form.Subtype = pikepdf.Name.Form
    form.BBox = pikepdf.Array([0, 0, 10, 10])
    form.Resources = pikepdf.Dictionary(ColorSpace=pikepdf.Dictionary(CS1=separation))
    page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Fm1=form))
    page.Contents = pikepdf.Stream(pdf, b"0.1 0.2 0.3 0.4 k 0 0 72 72 re f")
    pdf.Root.OutputIntents = pikepdf.Array(
        [
            pikepdf.Dictionary(
                Type=pikepdf.Name.OutputIntent,
                S=pikepdf.Name("/GTS_PDFX"),
                OutputConditionIdentifier="FOGRA39",
                Info="ISO Coated v2",
            )
        ]
    )
    pdf.save(path)

    info = inspect_document(str(path))
    assert info.kind == "pdf"
    assert info.page_count == 1
    assert info.page_sizes[0][0] == pytest.approx(72)
    assert info.page_sizes[0][1] == pytest.approx(72)
    assert info.output_intent == "FOGRA39"
    assert "Gold" in info.spot_names

    loaded = load_page(str(path), dpi=72)
    assert loaded.channels.ndim == 3
    assert loaded.channels.shape[2] in (3, 4)
    assert loaded.page_count == 1
    center = loaded.channels[loaded.channels.shape[0] // 2, loaded.channels.shape[1] // 2]
    if loaded.color_mode == "cmyk":
        assert loaded.info.get("render") == "cmyk"
        assert loaded.channel_names[:4] == ["C", "M", "Y", "K"]
        expected = np.array([0.1, 0.2, 0.3, 0.4]) * 255.0
        assert np.max(np.abs(center.astype(np.float64) - expected)) <= 15
        if shutil.which("gs"):
            # tiffsep 分版路径返回 "ghostscript-tiffsep"，旧渲染路径返回
            # "ghostscript"；两者都表明真实走的是 gs 引擎而非 Quartz 回退。
            assert (loaded.info.get("engine") or "").startswith("ghostscript")
    else:
        assert loaded.color_mode == "rgb"
        assert loaded.info.get("render") == "rgb-fallback"
        assert RGB_FALLBACK in loaded.info["warnings"]
        assert not shutil.which("gs")


def test_pdf_normal_stream_and_tiny_crop(tmp_path):
    normal = tmp_path / "normal.pdf"
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(216, 144))
    page.Contents = pikepdf.Stream(
        pdf, b"q 0.9 0.1 0.0 0 k 20 20 80 40 re f Q q 0 0 0 1 k 120 30 40 40 re f Q"
    )
    pdf.save(normal)
    info = inspect_document(str(normal))
    loaded = load_page(str(normal), dpi=72)
    assert info.page_sizes[0][0] == pytest.approx(216)
    assert info.page_sizes[0][1] == pytest.approx(144)
    assert loaded.channels.shape[0] >= 140
    assert loaded.channels.shape[1] >= 200
    assert int(loaded.channels.max()) > 10
    flat = loaded.channels.reshape(-1, loaded.channels.shape[-1])
    assert len(np.unique(flat, axis=0)) >= 2

    tiny = tmp_path / "tinycrop.pdf"
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(360, 240))
    page.CropBox = pikepdf.Array([0, 0, 2, 2])
    page.Contents = pikepdf.Stream(pdf, b"0.2 0.4 0.6 0.0 k 0 0 360 240 re f")
    pdf.save(tiny)
    info = inspect_document(str(tiny))
    loaded = load_page(str(tiny), dpi=36)
    assert info.page_sizes[0][0] == pytest.approx(360)
    assert info.page_sizes[0][1] == pytest.approx(240)
    assert loaded.channels.shape[1] >= 150
    assert loaded.channels.shape[0] >= 100
    assert int(loaded.channels.max()) > 10


def test_sniff_pdf_with_leading_bom(tmp_path):
    path = tmp_path / "bom.pdf"
    path.write_bytes(b"\xef\xbb\xbf\n%PDF-1.7\n")
    assert detect(str(path)) == "pdf"


def test_ensure_readable_local_file(tmp_path):
    import os

    from moheng.io.localfile import ensure_readable, needs_download

    path = tmp_path / "local.pdf"
    path.write_bytes(b"%PDF-1.4\n")
    assert needs_download(str(path)) is False
    assert ensure_readable(str(path)) == os.path.abspath(str(path))
    with pytest.raises(FileNotFoundError):
        ensure_readable(str(tmp_path / "missing.pdf"))


def test_psd_cmyk_merged_channels(tmp_path):
    ink = np.array(
        [
            [[10, 20, 30, 40], [50, 60, 70, 80]],
            [[90, 100, 110, 120], [130, 140, 150, 160]],
        ],
        dtype=np.uint8,
    )
    # PSD CMYK plates are stored with 0 = solid. psd-tools frompil writes the
    # PIL bytes unchanged, so the fixture is saved already inverted.
    stored = Image.frombytes("CMYK", (2, 2), np.bitwise_not(ink).tobytes())
    path = tmp_path / "mini.psd"
    try:
        document = PSDImage.frompil(stored, compression=Compression.RAW)
        document.save(path)
        PSDImage.open(path)
    except Exception as exc:
        pytest.skip(f"无法生成可被 psd-tools 读取的 PSD：{exc}")

    assert detect(str(path)) == "psd"
    loaded = load_page(str(path), dpi=96)
    assert loaded.color_mode == "cmyk"
    assert loaded.channel_names == ["C", "M", "Y", "K"]
    assert loaded.channels.shape == ink.shape
    np.testing.assert_array_equal(loaded.channels, ink)
    reference = np.asarray(PSDImage.open(path).topil(apply_icc=False))
    np.testing.assert_array_equal(loaded.channels, reference)
    info = inspect_document(str(path))
    assert info.kind == "psd"
    assert info.page_count == 1


def test_channels_from_planes_shuffle():
    planes = np.zeros((2, 2, 3), dtype=np.uint8)
    planes[0, 0, 0] = 1
    planes[0, 0, 2] = 4
    planes[1, 1, 1] = 9
    stacked = channels_from_planes(planes, invert=False)
    assert stacked.shape == (2, 3, 2)
    assert stacked[0, 0, 0] == 1
    assert stacked[0, 2, 0] == 4
    assert stacked[1, 1, 1] == 9
    inverted = channels_from_planes(planes, invert=True)
    assert inverted[0, 0, 0] == 254
    assert inverted[1, 1, 1] == 246


def test_export_cmyk_tiff_roundtrip(tmp_path):
    pixels = np.zeros((5, 6, 4), dtype=np.uint8)
    pixels[2, 3] = (1, 2, 3, 4)
    pixels[0, 0] = (255, 128, 64, 0)
    icc = b"MOHENGICC\x00\x01\x02"
    path = tmp_path / "out.tif"
    export_cmyk_tiff(pixels, str(path), (180.0, 240.0), icc, ["C", "M", "Y", "K"])
    with Image.open(path) as image:
        assert image.mode == "CMYK"
        assert image.info["dpi"][0] == pytest.approx(180)
        assert image.info["dpi"][1] == pytest.approx(240)
        assert image.info.get("icc_profile") == icc
        np.testing.assert_array_equal(np.asarray(image), pixels)
    assert not (tmp_path / "out_spots.tif").exists()


def test_export_spot_sidecar(tmp_path):
    pixels = np.zeros((3, 4, 6), dtype=np.uint8)
    pixels[..., 0] = 9
    pixels[..., 3] = 12
    pixels[..., 4] = 70
    pixels[..., 5] = 90
    path = tmp_path / "job.tiff"
    export_cmyk_tiff(pixels, str(path), (96.0, 96.0), None, ["C", "M", "Y", "K", "Gold", "Silver"])
    # No unnamed sidecar any more: the file itself is a separated TIFF.
    assert not (tmp_path / "job_spots.tif").exists()
    doc = inspect_document(str(path))
    assert doc.kind == "tiff"
    assert doc.spot_names == ["Gold", "Silver"]
    loaded = load_page(str(path), 0, dpi=96)
    assert loaded.color_mode == "cmyk"
    assert loaded.channel_names == ["C", "M", "Y", "K", "Gold", "Silver"]
    assert loaded.channels.shape == (3, 4, 6)
    np.testing.assert_array_equal(loaded.channels, pixels)


def _bim_block(resource_id: int, payload: bytes) -> bytes:
    block = b"8BIM" + struct.pack(">H", resource_id) + b"\x00\x00" + struct.pack(">I", len(payload)) + payload
    if len(payload) % 2:
        block += b"\x00"
    return block


def _utf16_name(text: str) -> bytes:
    return struct.pack(">I", len(text)) + text.encode("utf-16-be")


def _write_separated_tiff(path: Path, channels: np.ndarray, dpi=(72, 72), icc=None, spot_names=None) -> None:
    """Uncompressed chunky separated TIFF, including extra samples Pillow may not write."""

    data = np.ascontiguousarray(channels, dtype=np.uint8)
    height, width, spp = data.shape
    pixels = data.tobytes()
    buf = bytearray(b"II*\x00\x00\x00\x00\x00")

    def align() -> None:
        if len(buf) % 2:
            buf.append(0)

    def add(blob: bytes) -> int:
        align()
        offset = len(buf)
        buf.extend(blob)
        return offset

    strip_off = add(pixels)
    bps_off = add(struct.pack("<" + "H" * spp, *([8] * spp)))
    align()
    xres_off = len(buf)
    buf += struct.pack("<II", int(round(dpi[0])), 1)
    yres_off = len(buf)
    buf += struct.pack("<II", int(round(dpi[1])), 1)
    icc_off = add(icc) if icc else None
    ps_off = None
    ps_len = 0
    if spot_names:
        payload = b"".join(bytes([len(name.encode("mac_roman"))]) + name.encode("mac_roman") for name in spot_names)
        block = _bim_block(1006, payload)
        ps_len = len(block)
        ps_off = add(block)
    n_extra = spp - 4
    extra_off = None
    if n_extra > 1:
        extra_off = add(struct.pack("<" + "H" * n_extra, *([0] * n_extra)))

    align()
    ifd_off = len(buf)
    tags = []

    def tag(number, typ, count, value):
        if len(value) != 4:
            raise AssertionError("TIFF value field must be 4 bytes")
        tags.append((number, typ, count, value))

    def short(number, value):
        tag(number, 3, 1, struct.pack("<H", int(value)) + b"\x00\x00")

    def long(number, value):
        tag(number, 4, 1, struct.pack("<I", int(value)))

    long(256, width)
    long(257, height)
    if spp * 2 <= 4:
        raw = struct.pack("<" + "H" * spp, *([8] * spp)).ljust(4, b"\x00")
        tag(258, 3, spp, raw)
    else:
        tag(258, 3, spp, struct.pack("<I", bps_off))
    short(259, 1)
    short(262, 5)
    long(273, strip_off)
    short(277, spp)
    long(278, height)
    long(279, len(pixels))
    tag(282, 5, 1, struct.pack("<I", xres_off))
    tag(283, 5, 1, struct.pack("<I", yres_off))
    short(284, 1)
    short(296, 2)
    short(332, 1)
    if n_extra == 1:
        short(338, 0)
    elif n_extra > 1:
        tag(338, 3, n_extra, struct.pack("<I", extra_off))
    if ps_off is not None:
        tag(34377, 7, ps_len, struct.pack("<I", ps_off))
    if icc_off is not None:
        tag(34675, 7, len(icc), struct.pack("<I", icc_off))

    tags.sort()
    buf += struct.pack("<H", len(tags))
    for number, typ, count, value in tags:
        buf += struct.pack("<HHI", number, typ, count)
        buf += value
    buf += struct.pack("<I", 0)
    struct.pack_into("<I", buf, 4, ifd_off)
    path.write_bytes(buf)


def test_pdf_crop_matches_full_page_slice(tmp_path):
    path = tmp_path / "quad.pdf"
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(72, 72))
    page.Contents = pikepdf.Stream(
        pdf,
        b"1 0 0 0 k 0 0 36 36 re f "
        b"0 1 0 0 k 36 0 36 36 re f "
        b"0 0 1 0 k 0 36 36 36 re f "
        b"0 0 0 1 k 36 36 36 36 re f",
    )
    pdf.save(path)

    full = load_page(str(path), 0, dpi=72)
    assert full.channels.shape[0] == 72
    assert full.channels.shape[1] == 72
    top = load_page(str(path), 0, dpi=72, crop=(0.0, 0.0, 0.5, 0.5))
    assert top.channels.shape[:2] == (36, 36)
    bottom = load_page(str(path), 0, dpi=72, crop=(0.5, 0.5, 1.0, 1.0))
    assert bottom.channels.shape[:2] == (36, 36)

    def _close(crop, window):
        if np.array_equal(crop, window):
            return
        delta = np.abs(crop[2:-2, 2:-2].astype(np.int16) - window[2:-2, 2:-2].astype(np.int16))
        assert int(delta.max()) <= 2

    _close(top.channels, full.channels[:36, :36])
    _close(bottom.channels, full.channels[36:, 36:])
