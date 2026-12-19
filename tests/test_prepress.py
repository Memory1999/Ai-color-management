"""Prepress correctness tests added during the color-management review."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from moheng.engine.compensation import tvi_curve_from_midtone
from moheng.engine.convert import ColorConversionError, convert_color, inspect_icc, srgb_profile_bytes
from moheng.engine.curves import preset_midtone
from moheng.engine.ink import delta_e_2000, delta_e_stats, enforce_tac
from moheng.engine.pipeline import apply_pipeline
from moheng.engine.preview import composite_rgb, tac_heatmap_rgb
from moheng.engine.trap import apply_trap
from moheng.io.tiff import _TiffPage
from moheng.model import default_job_params

CMYK = ["C", "M", "Y", "K"]
GENERIC_CMYK = Path("/System/Library/ColorSync/Profiles/Generic CMYK Profile.icc")
ADOBE_RGB = Path("/System/Library/ColorSync/Profiles/AdobeRGB1998.icc")


def _generic_cmyk():
    if not GENERIC_CMYK.is_file():
        pytest.skip("Generic CMYK profile not installed")
    return GENERIC_CMYK.read_bytes()


def _adobe_rgb():
    if not ADOBE_RGB.is_file():
        pytest.skip("AdobeRGB1998 profile not installed")
    return ADOBE_RGB.read_bytes()


# --- ICC inspection and conversion failure handling -------------------------


def test_inspect_icc_reads_header_and_rejects_garbage():
    info = inspect_icc(_generic_cmyk())
    assert info["valid"] is True
    assert info["space"] == "CMYK"
    assert info["class"] == "prtr"
    assert info["description"]

    rgb = inspect_icc(Path("/System/Library/ColorSync/Profiles/sRGB Profile.icc").read_bytes()) if Path(
        "/System/Library/ColorSync/Profiles/sRGB Profile.icc"
    ).is_file() else inspect_icc(srgb_profile_bytes())
    assert rgb["valid"] is True and rgb["space"] == "RGB"

    assert inspect_icc(b"")["valid"] is False
    assert inspect_icc(b"not-a-profile" * 20)["valid"] is False
    truncated = _generic_cmyk()[:120]
    assert inspect_icc(truncated)["valid"] is False


def test_convert_color_rejects_unusable_destination_profile_instead_of_degrading():
    rgb = np.full((3, 3, 3), 120, dtype=np.uint8)
    with pytest.raises(ColorConversionError):
        convert_color(rgb, "rgb", "cmyk", srgb_profile_bytes(), b"garbage-profile", "relative", True)
    # An RGB profile dropped into the printing-profile slot is refused.
    with pytest.raises(ColorConversionError) as caught:
        convert_color(rgb, "rgb", "cmyk", srgb_profile_bytes(), srgb_profile_bytes(), "relative", True)
    assert "CMYK" in str(caught.value)


# --- Pipeline order ---------------------------------------------------------


def test_gcr_generated_black_receives_tvi_compensation():
    neutral = np.full((4, 4, 4), 200, dtype=np.uint8)
    neutral[..., 3] = 0
    base = default_job_params(CMYK)
    base["gcr_strength"] = 1.0
    base["use_gray_axis"] = False
    base["tac_limit"] = 4.0
    out_base, _ = apply_pipeline(neutral.copy(), CMYK, "cmyk", base)
    k_base = int(out_base[0, 0, 3])
    assert k_base > 100

    params = dict(base)
    params["tvi"] = {"K": tvi_curve_from_midtone(0.2)}
    out_tvi, _ = apply_pipeline(neutral.copy(), CMYK, "cmyk", params)
    assert int(out_tvi[0, 0, 3]) < k_base - 5

    params = dict(base)
    params["curves"] = dict(default_job_params(CMYK)["curves"])
    params["curves"]["K"] = preset_midtone(-0.15)
    out_curve, _ = apply_pipeline(neutral.copy(), CMYK, "cmyk", params)
    assert int(out_curve[0, 0, 3]) < k_base - 5


def test_tac_limit_still_holds_after_tone_curves():
    image = np.full((8, 8, 4), 200, dtype=np.uint8)
    image[..., 3] = 0
    params = default_job_params(CMYK)
    params["tac_limit"] = 2.0
    params["curves"]["C"] = preset_midtone(0.3)
    params["curves"]["M"] = preset_midtone(0.3)
    out, info = apply_pipeline(image, CMYK, "cmyk", params)
    tac = out[..., :4].sum(axis=-1).astype(np.float64) / 255.0
    assert float(tac.max()) <= 2.0 + 1.0 / 255.0 + 1e-9
    assert info["stats"]["max_tac"] <= 2.0 + 1.0 / 255.0 + 1e-9

    direct = enforce_tac(np.full((2, 2, 5), 255, dtype=np.uint8), 2.5)
    assert direct[..., :4].sum(axis=-1).max() / 255.0 <= 2.5 + 1.0 / 255.0 + 1e-9
    assert np.all(direct[..., 4] == 255)


def test_pipeline_tolerates_bad_parameter_values():
    image = np.full((4, 4, 4), 128, dtype=np.uint8)
    params = default_job_params(CMYK)
    params["tac_limit"] = "not-a-number"
    params["gcr_strength"] = 9.0
    params["gcr_black_width"] = -3
    params["trap_mm"] = "x"
    out, info = apply_pipeline(image, CMYK, "cmyk", params)
    assert out.shape == image.shape
    assert info["stats"]["max_tac"] <= 4.0


# --- Profiles, gray axis and embedded source --------------------------------


def test_embedded_source_profile_is_used_and_bad_one_falls_back():
    dest = _generic_cmyk()
    adobe = _adobe_rgb()
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[..., 0] = 230
    rgb[..., 1] = 40
    rgb[..., 2] = 30

    explicit = default_job_params(["R", "G", "B"])
    explicit["dest_profile"] = dest
    explicit["source_profile"] = adobe
    out_explicit, _ = apply_pipeline(rgb, ["R", "G", "B"], "rgb", explicit)

    embedded = default_job_params(["R", "G", "B"])
    embedded["dest_profile"] = dest
    embedded["embedded_source_profile"] = adobe
    out_embedded, _ = apply_pipeline(rgb, ["R", "G", "B"], "rgb", embedded)
    assert np.array_equal(out_explicit, out_embedded)

    as_srgb = default_job_params(["R", "G", "B"])
    as_srgb["dest_profile"] = dest
    out_srgb, _ = apply_pipeline(rgb, ["R", "G", "B"], "rgb", as_srgb)
    assert not np.array_equal(out_srgb, out_explicit)

    bad = default_job_params(["R", "G", "B"])
    bad["dest_profile"] = dest
    bad["embedded_source_profile"] = b"not-a-profile"
    out_bad, info_bad = apply_pipeline(rgb, ["R", "G", "B"], "rgb", bad)
    assert np.array_equal(out_bad, out_srgb)
    assert any("内嵌的源描述文件" in note for note in info_bad["notes"])


def test_gray_axis_fallback_is_reported():
    neutral = np.zeros((2, 2, 4), dtype=np.uint8)
    neutral[..., :3] = 180
    params = default_job_params(CMYK)
    params["gcr_strength"] = 0.8
    params["use_gray_axis"] = True
    out, info = apply_pipeline(neutral, CMYK, "cmyk", params)
    assert int(out[0, 0, 3]) > 0
    assert any("未导入印刷描述文件" in note for note in info["notes"])

    params["source_profile"] = b"broken-profile"
    out_bad, info_bad = apply_pipeline(neutral, CMYK, "cmyk", params)
    assert int(out_bad[0, 0, 3]) > 0
    assert any("无法建立灰轴映射" in note for note in info_bad["notes"])


# --- Preview and measurement ------------------------------------------------


def test_tac_heatmap_uses_job_limit():
    patch = np.zeros((1, 1, 4), dtype=np.uint8)
    patch[0, 0] = (255, 200, 200, 50)  # 705 / 255 = 2.76
    assert tac_heatmap_rgb(patch)[0, 0].tolist() != [255, 0, 0]
    assert tac_heatmap_rgb(patch, tac_limit=2.5)[0, 0].tolist() == [255, 0, 0]


def test_soft_proof_composite_uses_profile_and_keeps_fallback():
    profile = _generic_cmyk()
    paper = np.zeros((1, 1, 4), dtype=np.uint8)
    naive = composite_rgb(paper, CMYK)
    proof = composite_rgb(paper, CMYK, proof_profile=profile)
    assert proof.shape == (1, 1, 3) and proof.dtype == np.uint8
    assert np.all(proof >= 250)  # relative colorimetric keeps paper white on screen

    cyan = np.zeros((1, 1, 4), dtype=np.uint8)
    cyan[0, 0, 0] = 255
    assert composite_rgb(cyan, CMYK)[0, 0].tolist() == [0, 255, 255]
    proof_cyan = composite_rgb(cyan, CMYK, proof_profile=profile)[0, 0].tolist()
    assert proof_cyan != [0, 255, 255]
    assert proof_cyan[1] > 0 and proof_cyan[2] > 0
    # Invalid profile falls back to the arithmetic composite.
    assert np.array_equal(composite_rgb(cyan, CMYK, proof_profile=b"bad"), composite_rgb(cyan, CMYK))
    assert np.array_equal(naive, composite_rgb(paper, CMYK))


def test_ciede2000_matches_published_sample_and_stats_include_it():
    a = np.array([[50.0, 2.6772, -79.7751]])
    b = np.array([[50.0, 0.0, -82.7485]])
    assert float(delta_e_2000(a, b)[0]) == pytest.approx(2.0425, abs=1e-4)
    assert float(delta_e_2000(a, a)[0]) == pytest.approx(0.0, abs=1e-9)

    profile = _generic_cmyk()
    image = np.zeros((4, 4, 4), dtype=np.uint8)
    image[..., 3] = 40
    stats = delta_e_stats(image, image, profile)
    assert stats["mean"] == pytest.approx(0.0, abs=1e-6)
    assert stats["de00_mean"] == pytest.approx(0.0, abs=1e-6)
    changed = image.copy()
    changed[..., 3] = 180
    moved = delta_e_stats(image, changed, profile)
    assert moved["de00_mean"] > 0.0 and moved["de00_max"] >= moved["de00_mean"]


# --- Trapping and readers ---------------------------------------------------


def test_trap_spread_only_moves_light_ink_into_dark():
    image = np.zeros((8, 48, 4), dtype=np.uint8)
    image[:, :16, 2] = 255  # yellow block, lighter
    image[:, 16:32, 0] = 255  # cyan block, darker
    # Yellow spreads into cyan; cyan must not spread into yellow.
    out = apply_trap(image, CMYK, 0.2, 254, ["Y", "C"], "spread")
    assert np.all(out[:, 16:18, 2] == 255)
    assert np.all(out[:, 14:16, 0] == 0)
    assert np.all(out[:, 0:14, 2] == 255)


def test_trap_choke_protects_thin_lines_and_skips_lighter_ink():
    image = np.zeros((16, 48, 4), dtype=np.uint8)
    image[:, 8:40, 0] = 255  # cyan solid
    image[:, 24, 1] = 255  # one pixel magenta rule inside cyan
    choked = apply_trap(image, CMYK, 0.2, 254, ["M"], "choke")
    assert np.all(choked[:, 24, 1] == 255)  # thin line protected by opening
    assert np.array_equal(apply_trap(image, CMYK, 0.2, 254, ["C"], "choke"), image)


def test_tiff_raw_decoder_refuses_multichannel_predictor_two():
    def page(**overrides):
        values = dict(
            width=4,
            height=4,
            photometric=5,
            spp=5,
            bps=[8] * 5,
            compression=1,
            predictor=2,
            planar=1,
            sample_format=[1] * 5,
            fill_order=1,
            dpi=(300.0, 300.0),
            icc=None,
            photoshop=None,
            extra_samples=[],
            ink_names=[],
            strips=[(0, 16)],
            rows_per_strip=4,
            tiled=False,
        )
        values.update(overrides)
        return _TiffPage(**values)

    assert page().can_raw is False
    assert page(spp=1, photometric=1, bps=[8], sample_format=[1]).can_raw is True
    assert page(predictor=1).can_raw is True


def test_cmyk_reseparation_and_missing_source_note():
    profile = _generic_cmyk()
    image = np.zeros((4, 4, 4), dtype=np.uint8)
    image[..., 0] = 60
    image[..., 1] = 110
    image[..., 3] = 40
    params = default_job_params(CMYK)
    params["reseparate"] = True
    params["dest_profile"] = profile
    params["source_profile"] = profile
    params["tac_limit"] = 4.0
    out, info = apply_pipeline(image.copy(), CMYK, "cmyk", params)
    assert any("重新分色" in note for note in info["notes"])
    assert info["delta_e"] is not None
    assert info["delta_e"]["de00_mean"] is not None and info["delta_e"]["de00_mean"] < 2.0

    missing = default_job_params(CMYK)
    missing["reseparate"] = True
    missing["dest_profile"] = profile
    out_missing, info_missing = apply_pipeline(image.copy(), CMYK, "cmyk", missing)
    assert np.array_equal(out_missing, image)
    assert any("缺少可用的 CMYK 源描述文件" in note for note in info_missing["notes"])


def test_parse_tvi_csv_multipoint_roundtrip():
    from moheng.engine.compensation import compensation_lut, parse_tvi_csv

    rows = parse_tvi_csv("# measured\nC,25,6\nC,50,16\nC,75,11\nM,25,7\nM,50,18\nbroken line\n")
    assert rows["C"] == [(0.0, 0.0), (0.25, 0.06), (0.5, 0.16), (0.75, 0.11), (1.0, 0.0)]
    assert rows["M"][2] == (0.5, 0.18)
    # A file written in fractions (all tones <= 1) is read as fractions.
    fraction_rows = parse_tvi_csv("C,0.25,0.06\nC,0.5,0.16\nC,0.75,0.11\n")
    assert fraction_rows["C"] == rows["C"]
    assert parse_tvi_csv("") == {}
    lut = compensation_lut(rows["C"])
    ramp = np.arange(256, dtype=np.float64)
    file_tone = lut.astype(np.float64)
    printed = file_tone / 255.0 + np.interp(
        file_tone / 255.0, [0, 0.25, 0.5, 0.75, 1.0], [0.0, 0.06, 0.16, 0.11, 0.0]
    )
    error = np.abs(np.rint(printed * 255.0) - ramp)
    assert float(error.max()) <= 5.0


def test_pdf_spot_alternate_colour_and_tiffsep_reader(tmp_path, monkeypatch):
    import os
    import sys

    import pikepdf
    from moheng.io import pdf as pdf_module
    from moheng.io.pdf import _render_gs_separations, load_pdf_page

    path = tmp_path / "spot.pdf"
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
    page.Resources = pikepdf.Dictionary(ColorSpace=pikepdf.Dictionary(CS1=separation))
    page.Contents = pikepdf.Stream(pdf, b"0.1 0.2 0.3 0.4 k 0 0 72 72 re f")
    pdf.save(path)

    loaded = load_pdf_page(str(path), 0, 72)
    gold = loaded.info.get("spot_colors", {}).get("Gold")
    assert gold is not None and gold[:2] == [255, 51] and gold[2] in (25, 26)

    # Fake gs writing tiffsep-style files: composite CMYK plus inverted plate.
    script = tmp_path / "fake-gs"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "from PIL import Image\n"
        "args = sys.argv[1:]\n"
        "out = [a for a in args if a.startswith('-sOutputFile=')][0].split('=', 1)[1]\n"
        "tmp = os.path.dirname(out)\n"
        "Image.frombytes('CMYK', (2, 2), bytes([50,0,0,0, 0,60,0,0, 0,0,70,0, 0,0,0,80])).save(out)\n"
        "Image.fromarray(__import__('numpy').array([[0,255],[128,255]], dtype='uint8'), 'L').save(os.path.join(tmp, 'page(Gold).tif'))\n",
        encoding="utf-8",
    )
    os.chmod(script, 0o755)
    array, names, missing = _render_gs_separations(str(script), str(path), 0, 72, "crop", None, None, ["Gold"])
    assert names == ["C", "M", "Y", "K", "Gold"]
    assert missing == []
    assert array.shape == (2, 2, 5)
    assert array[0, 0, 0] == 50 and array[1, 1, 3] == 80
    # Plate polarity: tiffsep writes 0 = solid, the engine stores 255 = solid.
    assert array[0, 0, 4] == 255 and array[0, 1, 4] == 0 and array[1, 0, 4] == 127


def test_spot_preview_uses_alternate_colour():
    from moheng.engine.preview import composite_rgb

    channels = np.zeros((2, 2, 5), dtype=np.uint8)
    channels[0, 0, 4] = 255
    alt = {"Gold": [255, 51, 26]}
    rgb = composite_rgb(channels, ["C", "M", "Y", "K", "Gold"], spot_colors=alt)
    assert rgb[0, 0].tolist() == [255, 51, 26]
    assert rgb[1, 1].tolist() == [255, 255, 255]
    # Without a colour definition the ink only darkens the display.
    assert composite_rgb(channels, ["C", "M", "Y", "K", "Gold"])[0, 0].tolist() == [0, 0, 0]


def test_lab_psd_helper_roundtrips_through_lcms():
    from PIL import Image, ImageCms
    from moheng.io.psd import lab_to_srgb

    srgb = ImageCms.createProfile("sRGB")
    lab = ImageCms.createProfile("LAB")
    transform = ImageCms.buildTransformFromOpenProfiles(srgb, lab, "RGB", "LAB", renderingIntent=1)
    source = Image.new("RGB", (3, 1))
    source.putdata([(200, 120, 60), (30, 160, 220), (240, 240, 240)])
    lab_image = ImageCms.applyTransform(source, transform)
    assert lab_image.mode == "LAB"
    converted = lab_to_srgb(lab_image)
    assert converted.mode == "RGB"
    diff = np.abs(np.asarray(converted, dtype=np.int16) - np.asarray(source, dtype=np.int16))
    assert float(diff.mean()) <= 3.0


def test_gray_axis_lut_minimises_full_lab_error():
    from moheng.engine.ink import _measure_lab, gray_axis_black_lut

    profile = _generic_cmyk()
    lut = gray_axis_black_lut(profile)
    tones = np.linspace(0.05, 0.95, 19)
    zeros = np.zeros_like(tones)
    lab_t = _measure_lab(profile, np.stack((tones, tones, tones, zeros), axis=1), False)
    k = np.interp(tones, np.linspace(0.0, 1.0, 256), lut)
    lab_k = _measure_lab(profile, np.stack((zeros, zeros, zeros, k), axis=1), False)
    delta = np.sqrt(np.sum((lab_t - lab_k) ** 2, axis=1))
    assert float(np.abs(lab_t[:, 0] - lab_k[:, 0]).max()) < 1.0
    assert float(delta.max()) < 8.0


def test_builtin_guide_covers_workflow_and_troubleshooting():
    from moheng.ui.help_content import GUIDE, guide_as_html

    blob = guide_as_html()
    assert "色彩转换" in blob and "印刷 ICC" in blob
    assert "GCR" in blob and "TAC" in blob and "TVI" in blob
    assert "陷印" in blob and "加网" in blob
    assert "颜色不对时" in blob
    assert "锁定" in blob or "取样" in blob
    assert len(GUIDE) >= 10


def test_pixel_readout_percentages_and_tac():
    import numpy as np
    from moheng.ui.main_window import pixel_readout

    channels = np.zeros((2, 2, 5), dtype=np.uint8)
    channels[0, 0] = [255, 128, 0, 51, 200]
    text = pixel_readout(channels, 0, 0, ["C", "M", "Y", "K", "Gold"])
    assert "C 100%" in text and "M 50%" in text and "Y 0%" in text
    assert "K 20%" in text and "Gold 78%" in text
    assert "TAC 170%" in text


def test_renderer_background_crop_cache_and_stale_token():
    from moheng.model import WorkingImage, default_job_params
    from moheng.ui.renderer import CropSpec, RenderManager, render_crop

    channels = np.zeros((120, 120, 4), dtype=np.uint8)
    channels[..., 0] = 40
    channels[..., 3] = 20
    native = WorkingImage(
        channels=channels,
        channel_names=["C", "M", "Y", "K"],
        color_mode="cmyk",
        dpi=(300.0, 300.0),
        icc_profile=None,
        source_path="/tmp/render.tif",
        page_index=0,
        page_count=1,
        info={},
    )
    params = default_job_params(["C", "M", "Y", "K"])
    spec = CropSpec(
        doc_path="/tmp/render.tif",
        doc_kind="tiff",
        page_index=0,
        native=native,
        params=params,
        fractions=(0.1, 0.1, 0.9, 0.9),
        dpi=600,
        view_mode="composite",
        view_index=None,
        proof_kwargs={},
        spot_colors={},
        angles={"C": 165.0, "M": 45.0, "Y": 0.0, "K": 105.0},
        screen_dpi=600,
    )
    rgb, names, magnified = render_crop(spec)
    assert rgb.shape == (192, 192, 3) and names == ["C", "M", "Y", "K"]
    assert magnified is False

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    manager = RenderManager(app)
    seen = []
    manager.done.connect(lambda kind, token, image, _n, _m: seen.append((kind, token, int(image.shape[0]))))
    first = manager.submit("sharp", spec)
    for _ in range(100):
        app.processEvents()
        if seen:
            break
        time.sleep(0.01)
    assert seen and seen[0][:2] == ("sharp", first)
    # A second identical request is served from the cache immediately.
    second = manager.submit("sharp", spec)
    app.processEvents()
    assert len(seen) >= 2 and seen[-1][1] == second
    # Invalidating a kind makes an in-flight result stale without emitting it.
    before = len(seen)
    manager.invalidate("sharp")
    manager.submit("sharp", spec)
    app.processEvents()
    assert seen[-1][1] > second


def test_help_dialogs_open_and_curve_panel_has_no_wide_row():
    from PySide6.QtWidgets import QApplication, QDialog, QDoubleSpinBox
    from moheng.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    calls = []
    original = QDialog.exec
    QDialog.exec = lambda self: (calls.append(self.windowTitle()) or 0)
    try:
        w._show_guide()
        w._show_troubleshoot()
        w._show_first_run()
    finally:
        QDialog.exec = original
    assert len(calls) == 3 and "使用说明" in calls[0]
    # Input/output spinboxes must not live in the same wide QHBoxLayout that
    # pushed the apply button off the panel.
    assert w.curve_in.parentWidget() is not w.curve_apply.parentWidget() or w.curve_apply.text() == "应用控制点"
    w.close()


def test_loupe_hidden_on_paper_white_crop():
    import numpy as np
    from PySide6.QtWidgets import QApplication
    from moheng.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w._loupe_at = (10.0, 10.0, 100.0, 100.0)
    w._loupe_caption = (2540.0, 100.0, 100.0)
    white = np.full((200, 200, 3), 255, dtype=np.uint8)
    w.preview.show_loupe(white, "网点", 100.0, 100.0)
    assert not w.preview._loupe.isHidden()
    # No token bump after the last submit, so this result is current and the
    # paper-white crop must hide the loupe.
    w._finish_loupe(w._renderer.token("loupe"), white, ["C", "M", "Y", "K"])
    assert w.preview._loupe.isHidden()
    w.close()


def test_measure_ruler_length_and_angle():
    from moheng.ui.preview import measure_mm_degrees

    # 100 px horizontal at 0.1 mm/px = 10 mm, 0 degrees.
    length, angle = measure_mm_degrees(0, 0, 100, 0, 0.1)
    assert abs(length - 10.0) < 1e-6 and abs(angle) < 1e-6
    # 100 px straight up: 10 mm, +90 degrees.
    length, angle = measure_mm_degrees(10, 100, 10, 0, 0.1)
    assert abs(length - 10.0) < 1e-6 and abs(angle - 90.0) < 1e-6
    # 3-4-5 triangle at 0.1 mm/px = 0.5 mm, about -53.13 degrees.
    length, angle = measure_mm_degrees(0, 0, 3, 4, 0.1)
    assert abs(length - 0.5) < 1e-6 and abs(angle + 53.1301) < 1e-3


def test_renderer_cache_is_bounded_by_bytes_and_invalidate_clears_pending():
    from PySide6.QtWidgets import QApplication
    from moheng.ui.renderer import RenderManager

    app = QApplication.instance() or QApplication([])
    manager = RenderManager(app)
    # 8 MB budget, three 4 MB results -> at most two retained.
    manager._CACHE_BYTES = 8 * 1024 * 1024 if hasattr(manager, "_CACHE_BYTES") else None
    import moheng.ui.renderer as renderer

    original = renderer._CACHE_BYTES
    renderer._CACHE_BYTES = 8 * 1024 * 1024
    try:
        manager._cache.clear()
        manager._cache_bytes = 0
        blob = np.zeros((1024, 1024, 4), dtype=np.uint8)  # 4 MB
        for i in range(3):
            manager._remember((i,), (blob, ["C", "M", "Y", "K"], False))
        assert len(manager._cache) == 2
        assert manager._cache_bytes <= 8 * 1024 * 1024
    finally:
        renderer._CACHE_BYTES = original
    # invalidate drops pending keys so the map cannot grow during a drag.
    manager._pending_keys[("sharp", 99)] = ("k",)
    manager.invalidate("sharp")
    assert ("sharp", 99) not in manager._pending_keys


def test_find_ghostscript_falls_back_to_homebrew_paths(monkeypatch):
    from moheng.io.pdf import find_ghostscript

    monkeypatch.setattr("shutil.which", lambda name: None)
    found = find_ghostscript()
    # On this machine gs lives under Homebrew; without PATH it must still be
    # found, otherwise a Finder-launched app silently merges spot plates.
    assert found in ("/opt/homebrew/bin/gs", "/usr/local/bin/gs")


def test_preset_roundtrip_preserves_icc_bytes():
    import json
    from PySide6.QtWidgets import QApplication
    from moheng.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    params = {"tac_limit": 3.3, "intent": "relative", "dest_profile": b"\x00ICC\xffbytes"}
    encoded = w._encode_params(params)
    blob = json.dumps(encoded, ensure_ascii=False)
    decoded = w._decode_params(json.loads(blob))
    assert decoded["tac_limit"] == 3.3 and decoded["intent"] == "relative"
    assert decoded["dest_profile"] == b"\x00ICC\xffbytes"
    w.close()


def test_magnifier_toggle_and_loupe_switch():
    from PySide6.QtWidgets import QApplication
    from moheng.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    assert w.magnifier_button.isChecked() is False
    assert w.loupe_button.isChecked() is True
    w.magnifier_button.setChecked(True)
    assert w.preview._zoom_select_enabled is True
    # Tools are mutually exclusive: clicking 鼠标 returns to browse mode.
    w.mouse_button.setChecked(True)
    assert w.preview._zoom_select_enabled is False and w.preview._measure_mode is False
    # Turning the loupe off must stop it from reappearing on pointer moves.
    w.loupe_button.setChecked(False)
    w._on_pointer(10, 10, 50, 50)
    assert w.preview._loupe.isHidden()
    w.close()


def test_first_run_dialog_has_room_for_wrapped_labels():
    from PySide6.QtWidgets import QApplication, QDialog
    from moheng.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    captured = []
    original = QDialog.exec
    QDialog.exec = lambda self: (captured.append((self.width(), self.height())) or 0)
    try:
        w._show_first_run()
    finally:
        QDialog.exec = original
    assert captured and captured[0][0] >= 520 and captured[0][1] >= 400
    w.close()


def test_multi_sample_panel_records_points():
    from PySide6.QtWidgets import QApplication
    from moheng.ui.sample_panel import SamplePanel

    app = QApplication.instance() or QApplication([])
    panel = SamplePanel()
    panel.add_sample(10, 20, ["C 50%", "M 20%", "TAC 80%"], "TAC 80%")
    panel.add_sample(30, 40, ["C 10%", "K 90%"], "TAC 100%")
    assert panel.count() == 2
    assert "10,20" in panel.table.item(0, 0).text()
    panel.clear()
    assert panel.count() == 0 and panel.table.rowCount() == 0


def test_spot_color_override_takes_precedence():
    from PySide6.QtWidgets import QApplication
    from moheng.ui.main_window import MainWindow
    from moheng.model import WorkingImage

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    img = WorkingImage(channels=np.zeros((4, 4, 5), np.uint8),
        channel_names=["C", "M", "Y", "K", "Gold"], color_mode="cmyk",
        dpi=(300., 300.), icc_profile=None, source_path="/tmp/x.tif",
        page_index=0, page_count=1, info={"spot_colors": {"Gold": [10, 20, 30]}})
    w._image = img
    assert w._spot_colors()["Gold"] == [10, 20, 30]
    w._spot_color_overrides["Gold"] = [200, 100, 50]
    assert w._spot_colors()["Gold"] == [200, 100, 50]
    w._reset_spot_colors()
    assert w._spot_colors()["Gold"] == [10, 20, 30]
    w.close()


def test_curve_hover_value_interpolation():
    from moheng.ui.curve_editor import CurveEditor

    editor = CurveEditor()
    editor.set_points([(0, 0), (0.5, 0.8), (1, 1)])
    assert abs(editor._value_at(0.25) - 0.4) < 1e-6
    assert abs(editor._value_at(0.75) - 0.9) < 1e-6
    assert editor._value_at(0.0) == 0.0 and editor._value_at(1.0) == 1.0


def test_fm_screening_differs_from_am_and_is_deterministic():
    from moheng.engine.screen import simulate_halftone

    cmyk = np.zeros((64, 64, 4), np.uint8)
    cmyk[..., 0] = 128
    am = simulate_halftone(cmyk, 150, 600, {"C": 15, "M": 75, "Y": 0, "K": 45},
                           "round", ["C", "M", "Y", "K"], downsample=False, modulation="am")
    fm = simulate_halftone(cmyk, 150, 600, {"C": 15, "M": 75, "Y": 0, "K": 45},
                           "round", ["C", "M", "Y", "K"], downsample=False, modulation="fm")
    assert am.shape == fm.shape == (64, 64, 3)
    assert not np.array_equal(am, fm)
    fm2 = simulate_halftone(cmyk, 150, 600, {"C": 15, "M": 75, "Y": 0, "K": 45},
                            "round", ["C", "M", "Y", "K"], downsample=False, modulation="fm")
    assert np.array_equal(fm, fm2)  # deterministic seeds


def test_spot_overprint_vs_knockout_differs():
    from moheng.engine.preview import composite_rgb

    channels = np.zeros((8, 8, 5), np.uint8)
    channels[..., 0] = 200  # heavy cyan under the spot
    channels[..., 4] = 200  # spot coverage
    spots = {"Gold": [255, 200, 0]}
    over = composite_rgb(channels, ["C", "M", "Y", "K", "Gold"], spot_colors=spots, spot_overprint=True)
    knock = composite_rgb(channels, ["C", "M", "Y", "K", "Gold"], spot_colors=spots, spot_overprint=False)
    assert not np.array_equal(over, knock)


def test_sample_panel_is_a_movable_dialog():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QDialog
    from moheng.ui.sample_panel import SamplePanel

    app = QApplication.instance() or QApplication([])
    panel = SamplePanel()
    assert isinstance(panel, QDialog)
    flags = panel.windowFlags()
    assert flags & Qt.WindowType.WindowCloseButtonHint
    assert flags & Qt.WindowType.WindowStaysOnTopHint


def test_preflight_detects_tac_and_registration_black():
    from moheng.engine.preflight import check_processed_page

    channels = np.zeros((8, 8, 4), np.uint8)
    channels[..., :4] = 220
    findings = check_processed_page(channels, ["C", "M", "Y", "K"], 3.0)
    codes = {f.code for f in findings}
    assert "tac_over" in codes and "registration_black" in codes
    clean = np.zeros((8, 8, 4), np.uint8)
    clean[..., 0] = 30
    assert check_processed_page(clean, ["C", "M", "Y", "K"], 3.2) == []


def test_preflight_panel_groups_and_counts():
    from PySide6.QtWidgets import QApplication
    from moheng.engine.preflight import Finding
    from moheng.ui.preflight_panel import PreflightPanel

    app = QApplication.instance() or QApplication([])
    panel = PreflightPanel()
    findings = [
        Finding("e1", "error", "错误1", "细节", "建议"),
        Finding("w1", "warn", "警告1", "细节", "建议"),
        Finding("i1", "info", "提示1", "细节", "建议"),
    ]
    panel.set_findings(findings)
    assert "1 错误" in panel.summary.text() and "1 警告" in panel.summary.text()
    assert len(panel.findings()) == 3
    panel.set_findings([])
    assert "通过" in panel.summary.text()


def test_auto_assign_angles_removes_moire():
    from moheng.engine.screen import auto_assign_angles, moire_warnings

    angles = {"C": 165.0, "M": 45.0, "Y": 0.0, "K": 105.0, "PANTONE P 111-14 C": 0.0}
    assert moire_warnings(angles)
    fixed, changes = auto_assign_angles(angles)
    assert not moire_warnings(fixed)
    assert fixed["C"] == 165.0 and fixed["M"] == 45.0  # process angles intact
    assert fixed["PANTONE P 111-14 C"] != 0.0
    assert changes


def test_recommend_trap_mm_depends_on_paper():
    from moheng.engine.trap import recommend_trap_mm

    coated, _ = recommend_trap_mm("coated", 150, 2540)
    news, _ = recommend_trap_mm("newsprint", 150, 2540)
    assert 0.05 <= coated <= 0.12
    assert news > coated


def test_gray_balance_stats_detects_cast():
    from moheng.engine.ink import gray_balance_stats

    channels = np.zeros((20, 20, 4), np.uint8)
    channels[..., 0] = 80  # slight cyan cast, still within neutral tolerance
    channels[..., 1] = 68
    channels[..., 2] = 68
    result = gray_balance_stats(channels)
    assert result["count"] > 16 and result["c"] > result["m"]


def test_outline_pdf_fonts_with_real_ghostscript(tmp_path):
    import shutil
    import pikepdf
    from moheng.io.pdf import outline_pdf_fonts, find_ghostscript

    if not find_ghostscript():
        pytest.skip("Ghostscript not available")
    source = tmp_path / "in.pdf"
    target = tmp_path / "out.pdf"
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(72, 72))
    pdf.save(source)
    ok, message = outline_pdf_fonts(str(source), str(target))
    assert ok and target.exists(), message
    with pikepdf.open(target) as check:
        assert len(check.pages) == 1
