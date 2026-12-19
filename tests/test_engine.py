"""Synthetic-array tests for the 墨衡 color engine. No document IO."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import moheng
from moheng.engine.compensation import compensation_lut, tvi_curve_from_midtone
from moheng.engine.convert import convert_color, image_to_lab, srgb_profile_bytes
from moheng.engine.curves import (
    apply_luts,
    lut_from_points,
    place_curve_point,
    preset_highlight,
    preset_linear,
    preset_midtone,
    preset_shadow,
)
from moheng.engine.ink import (
    apply_gcr,
    coverage_stats,
    delta_e_stats,
    gray_axis_black_lut,
    tac_heatmap,
)
from moheng.engine.pipeline import apply_pipeline, apply_pipeline_tiled, make_proxy
from moheng.engine.preview import composite_rgb, separation_view, tac_heatmap_rgb
from moheng.engine.screen import assign_screen_angles, default_angles, moire_warnings, simulate_halftone
from moheng.engine.trap import apply_trap, trap_radius_px
from moheng.io.resample import resample_channels, resolve_export_dpi, safe_preview_dpi
from moheng.model import DocumentInfo, WorkingImage, default_job_params

GENERIC_CMYK = Path("/System/Library/ColorSync/Profiles/Generic CMYK Profile.icc")
CMYK_NAMES = ["C", "M", "Y", "K"]


def _generic_cmyk_bytes():
    if not GENERIC_CMYK.is_file():
        pytest.skip("Generic CMYK profile not installed")
    try:
        return GENERIC_CMYK.read_bytes()
    except OSError as exc:
        pytest.skip(f"Generic CMYK profile unreadable: {exc}")


def test_package_version():
    assert moheng.version == "0.4.2"


def test_contract_fields():
    import dataclasses

    assert [f.name for f in dataclasses.fields(WorkingImage)] == [
        "channels",
        "channel_names",
        "color_mode",
        "dpi",
        "icc_profile",
        "source_path",
        "page_index",
        "page_count",
        "info",
    ]
    assert [f.name for f in dataclasses.fields(DocumentInfo)] == [
        "path",
        "kind",
        "page_count",
        "warnings",
        "output_intent",
        "spot_names",
        "page_sizes",
    ]
    image = np.zeros((2, 2, 4), dtype=np.uint8)
    doc = WorkingImage(
        channels=image,
        channel_names=CMYK_NAMES,
        color_mode="cmyk",
        dpi=(300.0, 300.0),
        icc_profile=None,
        source_path="",
        page_index=0,
        page_count=1,
        info={},
    )
    assert doc.color_mode == "cmyk"


def test_default_job_params_match_screen_angles():
    names = ["C", "M", "Y", "K", "Spot"]
    params = default_job_params(names)
    assert params["convert"] is True
    assert params["intent"] == "relative"
    assert params["black_point_compensation"] is True
    assert params["source_profile"] is None
    assert params["dest_profile"] is None
    assert params["tvi"] == {}
    assert params["gcr_strength"] == 0.0
    assert params["gcr_black_start"] == 0.0
    assert params["gcr_black_width"] == 1.0
    assert params["tac_limit"] == 3.2
    assert params["use_gray_axis"] is True
    assert params["screen_lpi"] == 150.0
    assert params["screen_dot"] == "round-square"
    assert params["screen_system"] == "classic"
    assert params["screen_plate_dpi"] == 2540
    assert params["curves"]["C"] == [(0.0, 0.0), (1.0, 1.0)]
    assert params["curves"]["Spot"] == [(0.0, 0.0), (1.0, 1.0)]
    assert params["screen_angles"] == assign_screen_angles(names, system="classic", cycle=(165.0, 45.0))
    assert params["screen_angles"]["C"] == 165.0
    assert params["screen_angles"]["M"] == 45.0
    assert params["screen_angles"]["Y"] == 0.0
    assert params["screen_angles"]["K"] == 105.0
    assert params["screen_angles"]["Spot"] == 165.0
    # The older engine helper is unchanged: 方正 / legacy angles.
    assert default_angles(names)["C"] == 15.0
    assert default_angles(names)["K"] == 45.0


def test_default_angles_extras_and_cycle():
    names = CMYK_NAMES + [f"S{i}" for i in range(9)]
    angles = default_angles(names)
    extras = [30.0, 60.0, 22.5, 67.5, 37.5, 52.5, 7.5, 82.5]
    for index, extra in enumerate(extras):
        assert angles[f"S{index}"] == extra
    assert angles["S8"] == 30.0
    assert moire_warnings(default_angles(CMYK_NAMES)) == []


def test_linear_lut_is_identity_and_monotone():
    identity = np.arange(256, dtype=np.uint8)
    assert np.array_equal(lut_from_points([(0, 0), (1, 1)]), identity)
    assert np.array_equal(lut_from_points([(1, 1), (0, 0)]), identity)
    assert np.array_equal(lut_from_points(preset_linear()), identity)
    assert np.array_equal(lut_from_points(preset_midtone(0.0)), identity)

    decreasing = [(0.0, 0.2), (0.25, 0.9), (0.5, 0.3), (0.75, 0.4), (1.0, 0.7)]
    lut = lut_from_points(decreasing)
    assert lut.dtype == np.uint8
    assert lut.shape == (256,)
    assert np.all(np.diff(lut.astype(np.int16)) >= 0)
    # Endpoint x=0 is present, so y is not forced back to 0.
    assert int(lut[0]) == int(np.rint(0.2 * 255))

    forced = lut_from_points([(0.5, 0.5)])
    assert int(forced[0]) == 0
    assert int(forced[-1]) == 255
    assert np.all(np.diff(forced.astype(np.int16)) >= 0)


@pytest.mark.parametrize("preset", [preset_midtone, preset_highlight, preset_shadow])
@pytest.mark.parametrize("amount", [-1.5, -0.2, -0.05, 0.0, 0.05, 0.2, 1.5])
def test_presets_stay_in_unit_interval_with_fixed_endpoints(preset, amount):
    points = preset(amount)
    assert points[0] == (0.0, 0.0)
    assert points[-1] == (1.0, 1.0)
    ys = []
    prev_x = -1.0
    for x, y in points:
        assert 0.0 <= x <= 1.0
        assert 0.0 <= y <= 1.0
        assert x >= prev_x
        prev_x = x
        ys.append(y)
    assert all(ys[i] <= ys[i + 1] + 1e-12 for i in range(len(ys) - 1))


def test_apply_luts_indexes_channels_and_keeps_source():
    image = np.zeros((2, 2, 2), dtype=np.uint8)
    image[..., 0] = 10
    image[..., 1] = 20
    lut = np.arange(256, dtype=np.uint8)
    lut[10] = 99
    out = apply_luts(image, {0: lut})
    assert int(out[0, 0, 0]) == 99
    assert int(out[0, 0, 1]) == 20
    assert int(image[0, 0, 0]) == 10


def test_compensation_cancels_sine_gain():
    gain50 = 0.16
    points = tvi_curve_from_midtone(gain50)
    assert [p[0] for p in points] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert points[0][1] == pytest.approx(0.0)
    assert points[2][1] == pytest.approx(gain50)
    assert points[1][1] == pytest.approx(gain50 * np.sin(np.pi * 0.25))
    assert points[-1][1] == pytest.approx(0.0)

    lut = compensation_lut(points)
    assert lut.dtype == np.uint8 and lut.shape == (256,)
    assert int(lut[0]) == 0 and int(lut[-1]) == 255
    assert int(lut[128]) < 128

    ramp = np.arange(256, dtype=np.uint8)
    file_tone = lut[ramp].astype(np.float64) / 255.0
    printed = file_tone + gain50 * np.sin(np.pi * file_tone)
    printed_u8 = np.clip(np.rint(printed * 255.0), 0, 255)
    err = float(np.max(np.abs(printed_u8 - ramp.astype(np.float64))))
    assert err <= 5.0, f"compensation roundtrip max error {err}"


def test_gcr_neutral_and_chromatic_excess():
    neutral = np.array([[[200, 200, 200, 0]]], dtype=np.uint8)
    out = apply_gcr(neutral, strength=1.0, black_start=0.0, black_width=1.0, tac_limit=4.0)
    assert int(out[0, 0, 0]) == int(out[0, 0, 1]) == int(out[0, 0, 2])
    assert int(out[0, 0, 0]) < 200
    assert int(out[0, 0, 3]) > 0

    chroma = np.array([[[220, 100, 100, 0]]], dtype=np.uint8)
    out = apply_gcr(chroma, strength=1.0, black_start=0.0, black_width=1.0, tac_limit=4.0)
    # Same removal from C and M; uint8 rounding can move the difference by a level.
    assert abs((int(out[0, 0, 0]) - int(out[0, 0, 1])) - (220 - 100)) <= 1
    assert int(out[0, 0, 1]) == int(out[0, 0, 2])
    assert int(out[0, 0, 1]) < 100
    assert int(out[0, 0, 3]) > 0

    light = np.array([[[30, 30, 30, 0]]], dtype=np.uint8)
    held = apply_gcr(light, strength=1.0, black_start=0.5, black_width=0.5, tac_limit=4.0)
    assert np.array_equal(held, light)

    zero_width = np.array([[[100, 80, 60, 10]]], dtype=np.uint8)
    assert np.array_equal(
        apply_gcr(zero_width, strength=1.0, black_start=0.0, black_width=0.0, tac_limit=4.0),
        zero_width,
    )


def test_tac_limit_holds_on_random_image():
    rng = np.random.default_rng(123)
    image = rng.integers(0, 256, size=(32, 36, 5), dtype=np.uint8)
    limit = 2.7
    out = apply_gcr(image, strength=1.0, black_start=0.0, black_width=1.0, tac_limit=limit)
    tac = out[..., :4].sum(axis=-1).astype(np.float64) / 255.0
    assert float(tac.max()) <= limit + 1.0 / 255.0 + 1e-9
    assert np.array_equal(out[..., 4], image[..., 4])

    full = np.full((8, 8, 4), 255, dtype=np.uint8)
    limited = apply_gcr(full, strength=0.0, black_start=0.0, black_width=1.0, tac_limit=2.5)
    assert np.all(limited[..., 3] == 255)
    tac = limited.astype(np.float64).sum(axis=-1) / 255.0
    assert float(tac.max()) <= 2.5 + 1.0 / 255.0 + 1e-9
    assert np.any(limited[..., 0] < 255)


def test_black_lut_changes_k_versus_identity():
    pixel = np.array([[[180, 180, 180, 0]]], dtype=np.uint8)
    identity = np.linspace(0.0, 1.0, 256)
    zeros = np.zeros(256, dtype=np.float64)
    half = np.clip(np.rint(identity * 0.5 * 255.0), 0, 255).astype(np.uint8)
    out_identity = apply_gcr(pixel, 1.0, 0.0, 1.0, 4.0, black_lut=identity)
    out_none = apply_gcr(pixel, 1.0, 0.0, 1.0, 4.0, black_lut=None)
    out_zero = apply_gcr(pixel, 1.0, 0.0, 1.0, 4.0, black_lut=zeros)
    out_half = apply_gcr(pixel, 1.0, 0.0, 1.0, 4.0, black_lut=half)
    assert abs(int(out_identity[0, 0, 3]) - int(out_none[0, 0, 3])) <= 1
    assert int(out_zero[0, 0, 3]) < int(out_identity[0, 0, 3])
    assert int(out_half[0, 0, 3]) < int(out_identity[0, 0, 3])


def test_coverage_and_tac_heatmap():
    image = np.zeros((2, 2, 4), dtype=np.uint8)
    image[..., 0] = 255
    image[0, 0] = (255, 255, 255, 255)
    stats = coverage_stats(image, tac_limit=3.0)
    assert stats["C"] == pytest.approx(1.0)
    assert stats["area_over_300"] == pytest.approx(0.25)
    assert stats["area_over_limit"] == pytest.approx(0.25)
    assert stats["max_tac"] == pytest.approx(4.0)
    heat = tac_heatmap(image)
    assert heat.dtype == np.float32
    assert float(heat[0, 0]) == pytest.approx(4.0)
    assert float(heat[1, 1]) == pytest.approx(1.0)

    on_300 = np.zeros((1, 1, 4), dtype=np.uint8)
    on_300[0, 0] = (255, 255, 255, 0)
    assert coverage_stats(on_300)["area_over_300"] == 0.0
    over = on_300.copy()
    over[0, 0, 3] = 1
    assert coverage_stats(over)["area_over_300"] == pytest.approx(1.0)


def test_naive_rgb_to_cmyk_note_and_ucr():
    rgb = np.zeros((4, 3, 3), dtype=np.uint8)
    rgb[..., 0] = 10
    rgb[..., 1] = 80
    rgb[..., 2] = 200
    rgb[0, 0] = (255, 255, 255)
    rgb[0, 1] = (0, 0, 0)
    out, note = convert_color(rgb, "rgb", "cmyk", None, None, "relative", True)
    assert note == "未按印刷标准"
    assert out.shape == (4, 3, 4)
    assert out.dtype == np.uint8
    assert np.all(out[..., :3].min(axis=-1) == 0)

    same, note = convert_color(rgb, "rgb", "rgb", None, None, "absolute", False)
    assert note == ""
    assert np.array_equal(same, rgb)
    cmyk = np.array([[[1, 2, 3, 4]]], dtype=np.uint8)
    same_c, note = convert_color(cmyk, "cmyk", "cmyk", None, None, "perceptual", True)
    assert note == ""
    assert np.array_equal(same_c, cmyk)


def test_srgb_profile_and_lab_polarity():
    blob = srgb_profile_bytes()
    assert isinstance(blob, (bytes, bytearray)) and len(blob) > 100
    white = image_to_lab(np.array([[[255, 255, 255]]], dtype=np.uint8), "rgb", blob)
    black = image_to_lab(np.array([[[0, 0, 0]]], dtype=np.uint8), "rgb", blob)
    red = image_to_lab(np.array([[[255, 0, 0]]], dtype=np.uint8), "rgb", blob)
    assert float(white[0, 0, 0]) > 90.0
    assert float(black[0, 0, 0]) < 15.0
    assert float(red[0, 0, 1]) > 20.0


def test_moire_warnings_fire_for_close_angles_only():
    close = moire_warnings({"A": 0, "B": 10})
    assert close
    assert "A" in close[0] and "B" in close[0]
    assert any("\u4e00" <= ch <= "\u9fff" for ch in close[0])
    assert moire_warnings({"A": 0, "B": 45}) == []
    assert moire_warnings({"A": 0, "B": 15}) == []
    assert moire_warnings({"A": 0, "B": 14.9})
    assert moire_warnings({"A": 0, "B": 90})
    mixed = moire_warnings({"C": 0, "M": 45, "Y": 10})
    assert len(mixed) == 1
    assert "C" in mixed[0] and "Y" in mixed[0]


def test_halftone_preview_shapes_and_solids():
    names = CMYK_NAMES
    angles = default_angles(names)
    paper = np.zeros((32, 40, 4), dtype=np.uint8)
    white = simulate_halftone(paper, 20, 300, angles, "round", names)
    assert white.dtype == np.uint8 and white.shape == (32, 40, 3)
    assert np.all(white == 255)

    solid_k = paper.copy()
    solid_k[..., 3] = 255
    black = simulate_halftone(solid_k, 20, 300, angles, "round", names)
    assert np.all(black == 0)

    solid_c = paper.copy()
    solid_c[..., 0] = 255
    cyan = simulate_halftone(solid_c, 20, 300, angles, "round", names)
    assert np.all(cyan[..., 0] == 0)
    assert np.all(cyan[..., 1] == 255)
    assert np.all(cyan[..., 2] == 255)

    mid = paper.copy()
    mid[..., 3] = 128
    screened = simulate_halftone(mid, 15, 300, angles, "round", names)
    assert 5.0 < float(screened.mean()) < 250.0

    common = dict(lpi=12, dpi=300, angles={"C": 0, "M": 75, "Y": 0, "K": 45}, channel_names=names)
    tone = np.zeros((48, 48, 4), dtype=np.uint8)
    tone[..., 0] = 140
    round_dot = simulate_halftone(tone, dot="round", **common)
    ellipse = simulate_halftone(tone, dot="ellipse", **common)
    square = simulate_halftone(tone, dot="square", **common)
    assert round_dot.shape == ellipse.shape == square.shape
    assert not (np.array_equal(round_dot, ellipse) and np.array_equal(round_dot, square))
    angled = simulate_halftone(
        tone, 12, 300, {"C": 33, "M": 75, "Y": 0, "K": 45}, "round", names
    )
    assert not np.array_equal(round_dot, angled)

    spot = np.zeros((16, 16, 5), dtype=np.uint8)
    spot[..., 4] = 255
    darkened = simulate_halftone(
        spot, 10, 200, default_angles(names + ["S"]), "round", names + ["S"]
    )
    assert np.all(darkened < 255)
    assert float(darkened.mean()) == pytest.approx((1.0 - 0.35) * 255.0, abs=1.5)

    big = np.zeros((900, 900, 4), dtype=np.uint8)
    preview = simulate_halftone(big, 150, 300, angles, "round", names)
    assert preview.shape[0] * preview.shape[1] <= 800 * 800
    assert preview.shape[2] == 3
    assert np.all(preview == 255)


def test_preview_composite_separation_and_heatmap():
    paper = np.zeros((2, 2, 4), dtype=np.uint8)
    rgb = composite_rgb(paper, CMYK_NAMES)
    assert np.all(rgb == 255)
    black = paper.copy()
    black[..., 3] = 255
    assert np.all(composite_rgb(black, CMYK_NAMES) == 0)
    cyan = paper.copy()
    cyan[..., 0] = 255
    comp = composite_rgb(cyan, CMYK_NAMES)
    assert comp[0, 0].tolist() == [0, 255, 255]

    display = np.array([[[10, 20, 30]]], dtype=np.uint8)
    assert np.array_equal(composite_rgb(display, ["R", "G", "B"]), display)
    gray = np.array([[[0], [128], [255]]], dtype=np.uint8)
    replicated = composite_rgb(gray, ["Gray"])
    assert replicated.shape == (1, 3, 3)
    assert replicated[0, 0].tolist() == [0, 0, 0]
    assert replicated[0, 2].tolist() == [255, 255, 255]

    plate = separation_view(cyan, 0)
    assert plate.shape[-1] == 3
    assert np.all(plate == 0)
    assert np.all(separation_view(paper, 0) == 255)

    cold = tac_heatmap_rgb(paper)
    assert int(cold[0, 0, 2]) > int(cold[0, 0, 0])
    hot = tac_heatmap_rgb(np.full((1, 1, 4), 255, dtype=np.uint8))
    assert hot[0, 0].tolist() == [255, 0, 0]
    at_limit = np.zeros((1, 1, 4), dtype=np.uint8)
    # 3.2 * 255 = 816 exactly. Split across CMYK.
    at_limit[0, 0] = (255, 255, 255, 51)  # 816
    assert tac_heatmap_rgb(at_limit)[0, 0].tolist() == [255, 0, 0]


def test_pipeline_gray_rgb_curves_and_gcr():
    gray = np.full((4, 5), 200, dtype=np.uint8)
    out, info = apply_pipeline(gray, ["Gray"], "gray", default_job_params(["Gray"]))
    assert info["notes"] == ["灰度已放入黑版"]
    assert info["channel_names"] == CMYK_NAMES
    assert info["color_mode"] == "cmyk"
    assert np.all(out[..., 0] == 0) and np.all(out[..., 3] == 200)
    assert info["stats"]["K"] == pytest.approx(200 / 255)
    assert info["delta_e"] is None

    rgb = np.zeros((3, 3, 3), dtype=np.uint8)
    rgb[..., 0] = 40
    rgb[..., 1] = 80
    rgb[..., 2] = 120
    params = default_job_params(["R", "G", "B"])
    out, info = apply_pipeline(rgb, ["R", "G", "B"], "rgb", params)
    assert info["notes"] == ["未按印刷标准"]
    assert info["channel_names"] == CMYK_NAMES
    assert np.all(out[..., :3].min(axis=-1) == 0)

    params = default_job_params(["R", "G", "B"])
    params["convert"] = False
    params["curves"]["G"] = preset_midtone(0.1)
    flat = np.full((4, 4, 3), 128, dtype=np.uint8)
    out, info = apply_pipeline(flat, ["R", "G", "B"], "rgb", params)
    assert info["color_mode"] == "rgb" and info["notes"] == [] and info["stats"] is None
    assert np.all(out[..., 1] > 128)
    assert np.all(out[..., 0] == 128)

    image = np.full((8, 8, 4), 128, dtype=np.uint8)
    params = default_job_params(CMYK_NAMES)
    params["curves"]["C"] = preset_midtone(-0.15)
    out, info = apply_pipeline(image, CMYK_NAMES, "cmyk", params)
    assert np.all(out[..., 0] < 128)
    assert np.all(out[..., 1] == 128)

    params = default_job_params(CMYK_NAMES)
    params["tvi"] = {"M": tvi_curve_from_midtone(0.1)}
    out, _info = apply_pipeline(image, CMYK_NAMES, "cmyk", params)
    assert np.all(out[..., 1] < 128)
    assert np.all(out[..., 0] == 128)

    neutral = np.array([[[200, 200, 200, 0]]], dtype=np.uint8)
    params = default_job_params(CMYK_NAMES)
    params["gcr_strength"] = 1.0
    params["tac_limit"] = 4.0
    out, info = apply_pipeline(neutral, CMYK_NAMES, "cmyk", params)
    assert int(out[0, 0, 0]) == int(out[0, 0, 1]) == int(out[0, 0, 2])
    assert int(out[0, 0, 0]) < 200 and int(out[0, 0, 3]) > 0
    assert "mean_tac" in info["stats"]

    low = np.array([[[10, 20, 30, 40]]], dtype=np.uint8)
    assert np.array_equal(apply_pipeline(low, CMYK_NAMES, "cmyk", default_job_params(CMYK_NAMES))[0], low)


def test_pipeline_tiled_matches_and_gray_axis_is_once(monkeypatch):
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(70, 40, 4), dtype=np.uint8)
    params = default_job_params(CMYK_NAMES)
    params["gcr_strength"] = 0.7
    params["gcr_black_start"] = 0.05
    params["gcr_black_width"] = 0.9
    params["tac_limit"] = 2.8
    params["curves"]["M"] = preset_shadow(0.1)
    params["tvi"] = {"C": tvi_curve_from_midtone(0.08)}
    full, full_info = apply_pipeline(image, CMYK_NAMES, "cmyk", params)
    tiled, tiled_info = apply_pipeline_tiled(image, CMYK_NAMES, "cmyk", params, tile_rows=16)
    assert np.array_equal(full, tiled)
    assert full_info["notes"] == tiled_info["notes"]
    assert full_info["stats"]["mean_tac"] == pytest.approx(tiled_info["stats"]["mean_tac"])
    assert full_info["stats"]["max_tac"] == pytest.approx(tiled_info["stats"]["max_tac"])
    assert full_info["delta_e"] == tiled_info["delta_e"]
    tac = tiled[..., :4].sum(axis=-1).astype(np.float64) / 255.0
    assert float(tac.max()) <= 2.8 + 1.0 / 255.0 + 1e-9

    import moheng.engine.pipeline as pipeline

    calls = {"n": 0}

    def fake(profile, size=256):
        calls["n"] += 1
        return np.linspace(0.0, 1.0, size)

    monkeypatch.setattr(pipeline, "gray_axis_black_lut", fake)
    params = default_job_params(CMYK_NAMES)
    params["gcr_strength"] = 1.0
    params["dest_profile"] = b"not-a-real-profile"
    blob = np.zeros((48, 10, 4), dtype=np.uint8)
    blob[..., :3] = 128
    apply_pipeline_tiled(blob, CMYK_NAMES, "cmyk", params, tile_rows=10)
    assert calls["n"] == 1

    calls["n"] = 0
    params["use_gray_axis"] = False
    apply_pipeline(blob, CMYK_NAMES, "cmyk", params)
    assert calls["n"] == 0

    calls["n"] = 0
    params["use_gray_axis"] = True
    params["gcr_strength"] = 0.0
    apply_pipeline_tiled(blob, CMYK_NAMES, "cmyk", params, tile_rows=8)
    assert calls["n"] == 0


def test_make_proxy_stride():
    image = np.zeros((4, 6), dtype=np.uint8)
    image[0, :] = 255
    proxy = make_proxy(image, max_edge=3)
    assert proxy.shape == (2, 3)
    assert proxy.dtype == np.uint8
    assert np.all(proxy[0] == 255)
    assert np.all(proxy[1] == 0)

    large = np.zeros((3000, 1000, 4), dtype=np.uint8)
    large[..., 0] = 7
    proxy = make_proxy(large, max_edge=1600)
    assert max(proxy.shape[:2]) <= 1600
    assert proxy.shape == (1500, 500, 4)
    assert proxy.dtype == np.uint8
    assert int(proxy[0, 0, 0]) == 7

    small = np.zeros((10, 20, 3), dtype=np.uint8)
    assert make_proxy(small, 1600).shape == (10, 20, 3)


def test_gray_axis_invalid_profile_is_identity_and_delta_e_fails_soft():
    lut = gray_axis_black_lut(b"not-an-icc-profile")
    assert lut.shape == (256,)
    assert lut.dtype == np.float64
    assert np.allclose(lut, np.linspace(0.0, 1.0, 256))
    image = np.zeros((4, 4, 4), dtype=np.uint8)
    stats = delta_e_stats(image, image, b"nope")
    assert stats == {"mean": None, "max": None}


def test_gray_axis_system_cmyk_profile():
    data = _generic_cmyk_bytes()
    lut = gray_axis_black_lut(data)
    assert lut.shape == (256,)
    assert lut.dtype == np.float64
    assert np.all(np.isfinite(lut))
    assert float(lut[0]) == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(lut) >= -1e-8)

    image = np.zeros((8, 8, 4), dtype=np.uint8)
    image[..., 3] = 40
    stats = delta_e_stats(image, image, data)
    if stats["mean"] is None:
        pytest.skip("Generic CMYK profile cannot transform")
    assert stats["mean"] == pytest.approx(0.0, abs=1e-6)
    other = image.copy()
    other[..., 3] = 200
    changed = delta_e_stats(image, other, data)
    assert changed["mean"] is not None and changed["mean"] > 0.0
    assert changed["max"] + 1e-6 >= changed["mean"]


@pytest.mark.parametrize("intent", ["perceptual", "relative", "saturation", "absolute"])
def test_icc_rgb_to_cmyk_when_profile_present(intent):
    data = _generic_cmyk_bytes()
    rgb = np.full((6, 6, 3), 180, dtype=np.uint8)
    rgb[0, 0] = (255, 0, 0)
    rgb[0, 1] = (0, 0, 0)
    rgb[0, 2] = (255, 255, 255)
    out, note = convert_color(rgb, "rgb", "cmyk", srgb_profile_bytes(), data, intent, True)
    assert out.shape == (6, 6, 4)
    assert out.dtype == np.uint8
    assert note == ""
    # Red stays in magenta and yellow; white stays near the paper.
    assert int(out[0, 0, 1]) > int(out[0, 0, 0])
    assert int(out[0, 0, 2]) > int(out[0, 0, 0])
    assert int(out[0, 2].sum()) < 30

    cmyk = np.zeros((5, 5, 4), dtype=np.uint8)
    cmyk[..., 3] = np.linspace(0, 255, 25, dtype=np.uint8).reshape(5, 5)
    roundtrip, note = convert_color(cmyk, "cmyk", "cmyk", data, data, "relative", intent != "absolute")
    assert roundtrip.shape == cmyk.shape
    assert roundtrip.dtype == np.uint8
    assert note == ""


def _screen_flat(tone: int, dot: str) -> np.ndarray:
    image = np.full((80, 80, 1), int(tone), dtype=np.uint8)
    return simulate_halftone(image, 25, 250, {"C": 15.0}, dot, ["C"], downsample=False)


def _mean_abs(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(np.abs(left.astype(np.int16) - right.astype(np.int16))))


def test_round_square_tracks_square_in_midtones_and_round_in_highlights():
    mid_rs = _screen_flat(128, "round-square")
    mid_sq = _screen_flat(128, "square")
    mid_rd = _screen_flat(128, "round")
    assert _mean_abs(mid_rs, mid_sq) < _mean_abs(mid_rs, mid_rd) * 0.25
    assert _mean_abs(mid_rs, mid_rd) > 8.0

    hi_rs = _screen_flat(16, "round-square")
    hi_sq = _screen_flat(16, "square")
    hi_rd = _screen_flat(16, "round")
    assert _mean_abs(hi_rs, hi_rd) < _mean_abs(hi_rs, hi_sq)
    assert not np.array_equal(hi_rs, hi_sq)


def test_line_dot_is_a_single_direction_ruling():
    image = np.full((80, 80, 1), 128, dtype=np.uint8)
    lined = simulate_halftone(image, 25, 250, {"C": 0.0}, "line", ["C"], downsample=False)
    red = lined[:, :, 0]
    assert np.all(red == red[:, :1])
    assert int(red.min()) < 40
    assert int(red.max()) > 200
    rounded = simulate_halftone(image, 25, 250, {"C": 0.0}, "round", ["C"], downsample=False)
    assert not np.all(rounded[:, :, 0] == rounded[:, :1, 0])


def test_assign_screen_angles_classic_founder_and_moire():
    names = ["C", "M", "Y", "K", "Gold", "Silver"]
    classic = assign_screen_angles(names, system="classic", cycle=(165.0, 45.0))
    assert [classic[name] for name in ("C", "M", "Y", "K")] == [165.0, 45.0, 0.0, 105.0]
    assert classic["Gold"] == 165.0
    assert classic["Silver"] == 45.0
    founder = assign_screen_angles(names, system="founder")
    assert [founder[name] for name in ("C", "M", "Y", "K")] == [15.0, 75.0, 0.0, 45.0]
    assert founder["Gold"] == 15.0
    assert founder["Silver"] == 75.0
    swapped = assign_screen_angles(
        names,
        system="classic",
        assignment={"C": "M", "M": "C", "Y": "Y", "K": "K"},
        cycle=(165.0, 45.0),
    )
    assert swapped["C"] == 45.0
    assert swapped["M"] == 165.0
    warnings = moire_warnings(classic)
    assert any("C" in item and "Gold" in item for item in warnings)
    assert moire_warnings({name: classic[name] for name in ("C", "M", "Y", "K")}) == []


def test_export_dpi_450_is_not_clamped_to_300():
    assert resolve_export_dpi(72, 450) == 450
    assert resolve_export_dpi(72, 400) == 400
    assert resolve_export_dpi(150, None) == 300
    assert resolve_export_dpi(600, None) == 600
    assert resolve_export_dpi(None, None) == 300
    assert resolve_export_dpi(300, 50) == 72
    assert resolve_export_dpi(300, 900) == 600
    kept = safe_preview_dpi(595, 842, 450)
    assert kept == pytest.approx(450)
    reduced = safe_preview_dpi(595, 842, 600)
    assert 72 <= reduced < 600
    width = 595 / 72.0 * reduced
    height = 842 / 72.0 * reduced
    assert width * height * 4 <= 80_000_000 * 1.01


def test_resample_does_not_mutate_source():
    source = np.zeros((20, 30, 4), dtype=np.uint8)
    source[4, 6, 0] = 180
    before = source.copy()
    scaled = resample_channels(source, 100, 200)
    assert np.array_equal(source, before)
    assert scaled.shape == (40, 60, 4)
    assert int(scaled[8, 12, 0]) > 0
    cropped = resample_channels(source, 150, 150, (0.0, 0.0, 0.5, 0.5))
    assert cropped.shape == (10, 15, 4)
    assert np.array_equal(source, before)


def _monotonic(points) -> None:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    assert xs[0] == 0.0 and ys[0] == 0.0
    assert xs[-1] == 1.0 and ys[-1] == 1.0
    assert all(right > left for left, right in zip(xs, xs[1:]))
    assert all(right + 1e-9 >= left for left, right in zip(ys, ys[1:]))


def test_place_curve_point_insert_stays_monotonic():
    points, selected = place_curve_point([(0.0, 0.0), (1.0, 1.0)], 0.4, 0.7, None)
    assert selected == 1
    assert points[1][0] == pytest.approx(0.4)
    assert points[1][1] == pytest.approx(0.7)
    _monotonic(points)

    # 80% output is above the following knot, so it is pulled back down.
    raised, index = place_curve_point(points, 0.2, 0.95, None)
    assert index == 1
    assert raised[1][1] == pytest.approx(0.7)
    _monotonic(raised)

    frozen, none_index = place_curve_point(raised, 0.0, 0.4, None)
    assert none_index is None
    assert frozen[0] == (0.0, 0.0)
    assert frozen[-1] == (1.0, 1.0)

    moved, kept = place_curve_point(raised, 0.99, 0.05, 1)
    assert kept == 1
    assert moved[1][0] <= moved[2][0] - 0.009
    _monotonic(moved)


def _adjacent_blocks() -> np.ndarray:
    image = np.zeros((8, 48, 4), dtype=np.uint8)
    image[:, :16, 0] = 255
    image[:, 16:32, 1] = 255
    return image


def test_trap_spread_crosses_the_boundary_by_the_radius():
    assert trap_radius_px(0.2, 254) == 2
    assert trap_radius_px(0.0, 254) == 0
    source = _adjacent_blocks()
    spread = apply_trap(source, CMYK_NAMES, 0.2, 254, ["C"], "spread")
    assert np.array_equal(source[:, 16, 0], np.zeros(8, dtype=np.uint8))
    assert np.all(spread[:, 0, 0] == 255)
    assert np.all(spread[:, 13, 0] == 255)
    assert np.all(spread[:, 16, 0] == 255)
    assert np.all(spread[:, 17, 0] == 255)
    assert np.all(spread[:, 18, 0] == 0)
    assert np.all(spread[:, 31, 1] == 255)
    assert np.all(spread[:, 40, 0] == 0)
    assert np.all(spread[:, 16, 1] == 255)

    # Choke applies to the darker ink (M) retreating from the lighter C block.
    choked = apply_trap(source, CMYK_NAMES, 0.2, 254, ["M"], "内缩")
    assert np.all(choked[:, 16, 1] == 0)
    assert np.all(choked[:, 17, 1] == 0)
    assert np.all(choked[:, 18, 1] == 255)
    assert np.all(choked[:, 0, 0] == 255)
    assert np.all(choked[:, 20, 1] == 255)
    # A lighter ink is not choked next to a darker one.
    assert np.array_equal(apply_trap(source, CMYK_NAMES, 0.2, 254, ["C"], "内缩"), source)

    untouched = apply_trap(source, CMYK_NAMES, 0.0, 254, ["C"], "spread")
    assert np.array_equal(untouched, source)


def test_pipeline_traps_after_tiles_are_joined():
    image = np.zeros((16, 12, 4), dtype=np.uint8)
    image[:8, :, 0] = 255
    image[8:, :, 1] = 255
    params = default_job_params(CMYK_NAMES)
    params["trap_mm"] = 0.2
    params["trap_dpi"] = 254
    params["trap_channels"] = ["C"]
    params["trap_direction"] = "spread"
    params["gcr_strength"] = 0.0
    out, _info = apply_pipeline(image, CMYK_NAMES, "cmyk", params)
    tiled, _tiled_info = apply_pipeline_tiled(image, CMYK_NAMES, "cmyk", params, tile_rows=4)
    assert np.array_equal(out, tiled)
    assert np.all(out[0, :, 0] == 255)
    assert np.all(out[7, :, 0] == 255)
    assert np.all(out[8, :, 0] == 255)
    assert np.all(out[9, :, 0] == 255)
    assert np.all(out[10, :, 0] == 0)
    assert np.all(out[15, :, 1] == 255)
    assert np.all(out[0, :, 1] == 0)
