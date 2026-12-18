"""ICC conversions and the naive RGB→CMYK fallback."""

from __future__ import annotations

import io
import struct

import numpy as np
from PIL import Image, ImageCms

from .curves import _to_u8

NAIVE_CMYK_NOTE = "未按印刷标准"


class ColorConversionError(ValueError):
    """ICC transform failed while a profile was supplied; never degrade silently."""


_ICC_CLASS = {
    "scnr": "输入设备",
    "mntr": "显示设备",
    "prtr": "输出设备",
    "spac": "设备链接",
    "link": "设备链接",
    "abst": "抽象",
    "nmcl": "命名色",
}


def inspect_icc(data: bytes | bytearray | None) -> dict:
    """Check the ICC header and return a plain description.

    A profile is usable only when the 128-byte header is present, the declared
    size fits the buffer, the ``acsp`` signature is there, and the data/PCS
    colour spaces are known. This keeps an RGB display profile from being
    dropped into the CMYK destination slot, where lcms would otherwise fail or
    produce meaningless separations.
    """

    out = {
        "valid": False,
        "class": "",
        "class_name": "",
        "space": "",
        "pcs": "",
        "version": "",
        "description": "",
        "error": "",
    }
    if not isinstance(data, (bytes, bytearray)) or len(data) < 128:
        out["error"] = "描述文件过短，不是有效的 ICC"
        return out
    blob = bytes(data)
    declared = struct.unpack_from(">I", blob, 0)[0]
    if declared < 128 or declared > len(blob) + 3:
        out["error"] = f"ICC 声明长度 {declared} 与文件长度 {len(blob)} 不符"
        return out
    if blob[36:40] != b"acsp":
        out["error"] = "缺少 ICC 的 acsp 标识"
        return out
    klass = blob[12:16].decode("latin-1", "replace")
    space = blob[16:20].decode("latin-1", "replace").strip()
    pcs = blob[20:24].decode("latin-1", "replace").strip()
    if space not in {"RGB", "CMYK", "GRAY", "Lab", "XYZ", "Luv", "YCbr", "Yxy", "HSV", "HLS"}:
        out["error"] = f"无法识别的颜色空间 {space!r}"
        return out
    if pcs not in {"XYZ", "Lab", "Luv"}:
        out["error"] = f"不支持的 PCS {pcs!r}"
        return out
    major = blob[8]
    minor = blob[9] >> 4
    out.update(
        valid=True,
        **{
            "class": klass,
            "class_name": _ICC_CLASS.get(klass, klass or "未知"),
            "space": "RGB" if space == "RGB" else space,
            "pcs": pcs,
            "version": f"{major}.{minor}",
            "description": _icc_description(blob),
        },
    )
    return out


def _icc_description(blob: bytes) -> str:
    """Best-effort profile description from the header tag table."""

    try:
        count = struct.unpack_from(">I", blob, 128)[0]
        if count > 1024:
            return ""
        for index in range(count):
            entry = 132 + index * 12
            if entry + 12 > len(blob):
                break
            sig = blob[entry : entry + 4]
            if sig not in (b"desc", b"dmnd", b"dmdd"):
                continue
            offset, size = struct.unpack_from(">II", blob, entry + 4)
            if offset + size > len(blob) or size < 12:
                continue
            tag = blob[offset : offset + size]
            kind = tag[:4]
            if kind == b"desc":
                length = struct.unpack_from(">I", tag, 8)[0]
                text = tag[12 : 12 + max(0, min(length, size - 12))]
                return text.split(b"\x00", 1)[0].decode("latin-1", "replace").strip()
            if kind == b"mluc":
                records = struct.unpack_from(">I", tag, 8)[0]
                if records < 1 or size < 28:
                    continue
                length, str_offset = struct.unpack_from(">II", tag, 20)
                raw = tag[str_offset : str_offset + length]
                return raw.decode("utf-16-be", "replace").replace("\x00", "").strip()
    except Exception:
        return ""
    return ""

_SRGB_BYTES: bytes | None = None
# Pillow/lcms 8-bit Lab stores a* and b* either as int8 (0 = neutral) or
# offset by 128. Detected once from an sRGB white patch.
_LAB_AB_ZERO: int | None = None

_INTENT_ATTR = {
    "perceptual": "PERCEPTUAL",
    "relative": "RELATIVE_COLORIMETRIC",
    "relative_colorimetric": "RELATIVE_COLORIMETRIC",
    "saturation": "SATURATION",
    "absolute": "ABSOLUTE_COLORIMETRIC",
    "absolute_colorimetric": "ABSOLUTE_COLORIMETRIC",
}
_INTENT_VALUE = {
    "PERCEPTUAL": 0,
    "RELATIVE_COLORIMETRIC": 1,
    "SATURATION": 2,
    "ABSOLUTE_COLORIMETRIC": 3,
}
_PIL_MODE = {"rgb": "RGB", "cmyk": "CMYK", "gray": "L", "lab": "LAB"}


def _profile_to_bytes(profile) -> bytes:
    """ICC bytes from a Pillow profile. ``createProfile`` returns a core object."""

    core = getattr(ImageCms, "core", None)
    if core is not None and hasattr(core, "profile_tobytes"):
        try:
            return bytes(core.profile_tobytes(profile))
        except Exception:
            pass
    if hasattr(profile, "tobytes"):
        try:
            return bytes(profile.tobytes())
        except Exception:
            pass
    wrapped = ImageCms.ImageCmsProfile(profile)
    return bytes(wrapped.tobytes())


def srgb_profile_bytes() -> bytes:
    """Bytes of Pillow's built-in sRGB profile."""

    global _SRGB_BYTES
    if _SRGB_BYTES is None:
        _SRGB_BYTES = _profile_to_bytes(ImageCms.createProfile("sRGB"))
    return _SRGB_BYTES


def _open_profile(data: bytes):
    blob = bytes(data)
    return ImageCms.ImageCmsProfile(io.BytesIO(blob))


def _intent_and_flags(intent: str, bpc: bool):
    key = str(intent or "relative").strip().lower().replace("-", "_")
    attr = _INTENT_ATTR.get(key, "RELATIVE_COLORIMETRIC")
    intent_enum = getattr(ImageCms, "Intent", None)
    if intent_enum is not None and hasattr(intent_enum, attr):
        rendering = getattr(intent_enum, attr)
    else:
        rendering = _INTENT_VALUE[attr]
    flags = 0
    if bpc and attr != "ABSOLUTE_COLORIMETRIC":
        flag_cls = getattr(ImageCms, "Flags", None)
        if flag_cls is not None and hasattr(flag_cls, "BLACKPOINTCOMPENSATION"):
            flags = int(flag_cls.BLACKPOINTCOMPENSATION)
        else:
            named = getattr(ImageCms, "FLAGS", None)
            if isinstance(named, dict) and "BLACKPOINTCOMPENSATION" in named:
                flags = int(named["BLACKPOINTCOMPENSATION"])
            else:
                flags = 0x2000
    return rendering, int(flags)


def _as_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return np.array(arr, copy=True)
    return np.clip(np.rint(arr.astype(np.float64)), 0, 255).astype(np.uint8)


def _naive_rgb_to_cmyk(image: np.ndarray) -> np.ndarray:
    """UCR split with no printing standard: K = min(C, M, Y), then CMY -= K."""

    rgb = image[..., :3].astype(np.float64) / 255.0
    c = 1.0 - rgb[..., 0]
    m = 1.0 - rgb[..., 1]
    y = 1.0 - rgb[..., 2]
    k = np.minimum(np.minimum(c, m), y)
    stacked = np.stack((c - k, m - k, y - k, k), axis=-1)
    return _to_u8(stacked)


def _pil_image(arr: np.ndarray, mode: str) -> Image.Image:
    mode = mode.lower()
    if mode == "rgb":
        data = np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
        pil_mode = "RGB"
    elif mode == "cmyk":
        if arr.shape[-1] < 4:
            raise ValueError("CMYK image needs 4 channels")
        data = np.ascontiguousarray(arr[..., :4], dtype=np.uint8)
        pil_mode = "CMYK"
    elif mode == "gray":
        plane = arr if arr.ndim == 2 else arr[..., 0]
        data = np.ascontiguousarray(plane, dtype=np.uint8)
        pil_mode = "L"
    else:
        raise ValueError(f"unsupported mode {mode}")
    height, width = data.shape[:2]
    return Image.frombytes(pil_mode, (width, height), memoryview(data))


def _icc_convert(image: np.ndarray, src_mode: str, dst_mode: str, src_profile, dst_profile, intent: str, bpc: bool) -> np.ndarray:
    rendering, flags = _intent_and_flags(intent, bpc)
    src = _open_profile(src_profile)
    dst = _open_profile(dst_profile)
    in_mode = _PIL_MODE[src_mode.lower()]
    out_mode = _PIL_MODE[dst_mode.lower()]
    transform = ImageCms.buildTransformFromOpenProfiles(
        src,
        dst,
        in_mode,
        out_mode,
        renderingIntent=rendering,
        flags=flags,
    )
    converted = ImageCms.applyTransform(_pil_image(image, src_mode), transform)
    if converted is None:
        raise RuntimeError("ImageCms.applyTransform returned no image")
    return np.array(np.asarray(converted), dtype=np.uint8, copy=True)


def _detect_lab_ab_zero() -> int:
    """Return 0 if Lab byte 0 is neutral, or 128 if byte 128 is neutral."""

    src = ImageCms.createProfile("sRGB")
    lab_profile = ImageCms.createProfile("LAB")
    rendering, flags = _intent_and_flags("relative", False)
    transform = ImageCms.buildTransformFromOpenProfiles(
        src,
        lab_profile,
        "RGB",
        "LAB",
        renderingIntent=rendering,
        flags=flags,
    )
    white = Image.new("RGB", (1, 1), (255, 255, 255))
    out = np.asarray(ImageCms.applyTransform(white, transform))
    a = int(out.reshape(-1, out.shape[-1])[0, 1])
    b = int(out.reshape(-1, out.shape[-1])[0, 2])
    if abs(a - 128) <= 8 and abs(b - 128) <= 8:
        return 128
    return 0


def _decode_lab(u8: np.ndarray) -> np.ndarray:
    """Pillow LAB image to float64 L*a*b* (L 0..100, a/b about -128..127)."""

    global _LAB_AB_ZERO
    raw = np.asarray(u8)
    if raw.ndim == 2:
        raw = raw[..., np.newaxis]
    if _LAB_AB_ZERO is None:
        _LAB_AB_ZERO = _detect_lab_ab_zero()
    lightness = raw[..., 0].astype(np.float64) * (100.0 / 255.0)
    ab = raw[..., 1:3].astype(np.int16)
    if _LAB_AB_ZERO == 128:
        ab = ab.astype(np.float64) - 128.0
    else:
        ab = np.where(ab >= 128, ab - 256, ab).astype(np.float64)
    return np.stack((lightness, ab[..., 0], ab[..., 1]), axis=-1)


def image_to_lab(image: np.ndarray, mode: str, profile_bytes: bytes) -> np.ndarray:
    """Transform ``image`` to float64 Lab (L 0..100, a/b about -128..127).

    Raises if Pillow cannot build the transform. Used for ΔE and gray-axis
    black generation.
    """

    if not profile_bytes:
        raise ValueError("missing ICC profile")
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    src = _open_profile(profile_bytes)
    lab_profile = ImageCms.createProfile("LAB")
    in_mode = _PIL_MODE[mode.lower()]
    rendering, flags = _intent_and_flags("relative", False)
    transform = ImageCms.buildTransformFromOpenProfiles(
        src,
        lab_profile,
        in_mode,
        "LAB",
        renderingIntent=rendering,
        flags=flags,
    )
    converted = ImageCms.applyTransform(_pil_image(arr, mode), transform)
    if converted is None:
        raise RuntimeError("ImageCms.applyTransform returned no image")
    return _decode_lab(np.asarray(converted))


def convert_color(
    image_uint8: np.ndarray,
    src_mode: str,
    dst_mode: str,
    src_profile,
    dst_profile,
    intent: str,
    bpc: bool,
) -> tuple[np.ndarray, str]:
    """Convert ``image_uint8`` between RGB and CMYK.

    RGB→CMYK with a destination profile uses ImageCms. Black-point compensation
    is enabled when ``bpc`` is true and the intent is not absolute. RGB→CMYK
    without a destination profile uses a naive UCR split and the note
    ``未按印刷标准``. The same mode with nothing useful to apply returns the
    image and an empty note. CMYK results are ordered C, M, Y, K.
    """

    src_mode = str(src_mode).lower()
    dst_mode = str(dst_mode).lower()
    image = _as_uint8(image_uint8)

    if src_mode == dst_mode and not (src_profile and dst_profile):
        return image, ""

    if src_mode == "rgb" and dst_mode == "cmyk" and not dst_profile:
        return _naive_rgb_to_cmyk(image), NAIVE_CMYK_NOTE

    if src_mode == "rgb" and dst_mode == "cmyk":
        source = src_profile or srgb_profile_bytes()
        dst_info = inspect_icc(dst_profile)
        if not dst_info["valid"]:
            raise ColorConversionError(f"印刷描述文件无法使用：{dst_info['error']}")
        if dst_info["space"] != "CMYK":
            raise ColorConversionError(
                f"印刷描述文件必须是 CMYK 输出描述文件，当前颜色空间为 {dst_info['space']}"
            )
        src_info = inspect_icc(source)
        if not src_info["valid"]:
            raise ColorConversionError(f"源描述文件无法使用：{src_info['error']}")
        if src_info["space"] not in {"RGB", "GRAY"}:
            raise ColorConversionError(
                f"源描述文件必须是 RGB 或灰度输入描述文件，当前颜色空间为 {src_info['space']}"
            )
        try:
            return _icc_convert(image, "rgb", "cmyk", source, dst_profile, intent, bpc), ""
        except Exception as exc:
            raise ColorConversionError(f"RGB 到 CMYK 的 ICC 转换失败：{exc}") from exc

    if src_profile and dst_profile and src_mode in _PIL_MODE and dst_mode in _PIL_MODE:
        try:
            return _icc_convert(image, src_mode, dst_mode, src_profile, dst_profile, intent, bpc), ""
        except Exception:
            if src_mode == dst_mode:
                return image, ""
            raise

    if src_mode == dst_mode:
        return image, ""
    raise ValueError(f"unsupported conversion {src_mode} → {dst_mode}")


__all__ = [
    "NAIVE_CMYK_NOTE",
    "ColorConversionError",
    "inspect_icc",
    "srgb_profile_bytes",
    "image_to_lab",
    "convert_color",
]
