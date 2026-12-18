"""Read Photoshop PSD/PSB documents as native channels.

Photoshop stores CMYK (and spot) plates with 0 = solid ink. ``WorkingImage``
uses 0 = no ink, so those plates are inverted. psd-tools' ``topil()`` applies
the same inversion; ``numpy()`` returns the stored values unchanged.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageCms
from psd_tools import PSDImage
from psd_tools.api.numpy_io import get_transparency_index, has_transparency
from psd_tools.constants import ColorMode, Resource

from moheng.io._util import coerce_icc, page_points, pair_dpi
from moheng.model import DocumentInfo, WorkingImage

_COLOR_CHANNELS = {
    ColorMode.BITMAP: (1, "gray", ["Gray"]),
    ColorMode.GRAYSCALE: (1, "gray", ["Gray"]),
    ColorMode.DUOTONE: (1, "gray", ["Gray"]),
    ColorMode.INDEXED: (3, "rgb", ["R", "G", "B"]),
    ColorMode.RGB: (3, "rgb", ["R", "G", "B"]),
    ColorMode.LAB: (3, "rgb", ["R", "G", "B"]),
    ColorMode.CMYK: (4, "cmyk", ["C", "M", "Y", "K"]),
    ColorMode.MULTICHANNEL: (0, "cmyk", []),
}


def channels_from_planes(planes: np.ndarray, invert: bool = False) -> np.ndarray:
    """Stack planar samples ``(N, H, W)`` into interleaved channels ``(H, W, N)``.

    When ``invert`` is true, each sample becomes ``255 - value``. Use that for
    PSD CMYK plates, which are stored with 0 meaning solid ink.
    """

    data = np.asarray(planes)
    if data.ndim != 3:
        raise ValueError("planes 必须是 (N, H, W)")
    moved = np.moveaxis(data, 0, -1)
    if moved.dtype != np.uint8:
        moved = np.clip(moved, 0, 255).astype(np.uint8)
    out = np.ascontiguousarray(moved, dtype=np.uint8)
    if invert:
        out = np.bitwise_not(out)
    return np.ascontiguousarray(out, dtype=np.uint8)


def inspect_psd(path: str) -> DocumentInfo:
    psd = PSDImage.open(path)
    warnings: list[str] = []
    dpi = _resolution(psd)
    if dpi is None:
        dpi = (72.0, 72.0)
        warnings.append("文件没有分辨率信息，页面尺寸按 72 dpi 计算")
    n_color, _mode, _names = _mode_info(psd.color_mode)
    spot_names = _extra_names(psd, max(0, int(psd.channels) - n_color))
    if psd.color_mode == ColorMode.LAB:
        warnings.append("Lab PSD 将按 ICC 转为 sRGB 读取")
    return DocumentInfo(
        path=path,
        kind="psd",
        page_count=1,
        warnings=warnings,
        output_intent=None,
        spot_names=spot_names,
        page_sizes=[page_points(int(psd.width), int(psd.height), dpi)],
    )


def load_psd_page(path: str, page_index: int, fallback_dpi: float) -> WorkingImage:
    if page_index not in (0,):
        raise IndexError(f"页码 {page_index} 超出范围（共 1 页）")
    psd = PSDImage.open(path)
    warnings: list[str] = []
    n_color, color_mode, base_names = _mode_info(psd.color_mode)
    channels, bits = _merged_channels(psd, color_mode, n_color, warnings)
    if color_mode == "cmyk" and channels.shape[2] < 4:
        warnings.append("PSD 的 CMYK 通道不完整")
    extra_count = max(0, channels.shape[2] - len(base_names))
    if int(psd.channels) > channels.shape[2]:
        warnings.append("专色通道未能从 PSD 中分离")
    names = list(base_names[: channels.shape[2]])
    if extra_count:
        names.extend(_extra_names(psd, extra_count))
    if channels.shape[2] > len(names):
        while len(names) < channels.shape[2]:
            names.append(f"专色 {len(names) - 3}")
    dpi = _resolution(psd)
    if dpi is None:
        dpi = pair_dpi(None, fallback_dpi) or (float(fallback_dpi), float(fallback_dpi))
        warnings.append(f"文件没有分辨率信息，已按 {dpi[0]:g} dpi 继续")
    photometric = {"cmyk": "Separated", "rgb": "RGB", "gray": "BlackIsZero"}[color_mode]
    return WorkingImage(
        channels=channels,
        channel_names=names[: channels.shape[2]],
        color_mode=color_mode,
        dpi=dpi,
        icc_profile=_icc(psd),
        source_path=path,
        page_index=0,
        page_count=1,
        info={
            "format": "PSD",
            "bits": bits,
            "width": int(channels.shape[1]),
            "height": int(channels.shape[0]),
            "photometric": photometric,
            "render": color_mode,
            "warnings": warnings,
        },
    )


def _mode_info(mode: ColorMode) -> tuple[int, str, list[str]]:
    count, color_mode, names = _COLOR_CHANNELS.get(mode, (0, "rgb", ["R", "G", "B"]))
    return count, color_mode, list(names)


def _merged_channels(psd: PSDImage, color_mode: str, n_color: int, warnings: list[str]):
    bits = int(getattr(psd, "depth", 8) or 8)
    try:
        planes = _raw_planes(psd)
    except Exception as exc:
        warnings.append(f"未能直接读取 PSD 合并通道：{exc}")
        return _channels_via_topil(psd, color_mode, warnings), bits
    if planes.size == 0:
        warnings.append("PSD 合并图像为空")
        return _channels_via_topil(psd, color_mode, warnings), bits

    if psd.color_mode == ColorMode.INDEXED:
        warnings.append("索引色 PSD 已展开为 RGB")
        return _channels_via_topil(psd, "rgb", warnings), bits
    if psd.color_mode == ColorMode.LAB:
        warnings.append("Lab PSD 已按 ICC 转为 sRGB")
        return _channels_via_topil(psd, "rgb", warnings), bits

    invert_color = color_mode == "cmyk" or psd.color_mode == ColorMode.MULTICHANNEL
    transparency = _transparency_index(psd, planes.shape[0])
    pieces = []
    color_count = n_color if n_color else planes.shape[0]
    if color_count:
        pieces.append(channels_from_planes(planes[:color_count], invert=invert_color))
    for index in range(color_count, planes.shape[0]):
        if index == transparency:
            # A merged transparency plane is an alpha channel, not an ink
            # plate. Keeping it would export it as a phantom spot colour.
            warnings.append("已忽略 Alpha 通道")
            continue
        # Spot plates are stored inverted, like CMYK.
        pieces.append(channels_from_planes(planes[index : index + 1], invert=invert_color))
    if not pieces:
        return _channels_via_topil(psd, color_mode, warnings), bits
    channels = pieces[0] if len(pieces) == 1 else np.concatenate(pieces, axis=2)
    if psd.color_mode == ColorMode.MULTICHANNEL and channels.shape[2] >= 4:
        warnings.append("多通道 PSD 按专色分色读取")
    elif psd.color_mode == ColorMode.DUOTONE:
        warnings.append("双色调 PSD 按灰度读取")
    return np.ascontiguousarray(channels, dtype=np.uint8), bits


def _raw_planes(psd: PSDImage) -> np.ndarray:
    header = psd._record.header
    data = psd._record.image_data.get_data(header, split=True)
    if not isinstance(data, list):
        raise TypeError("合并图像不是分通道数据")
    height = int(psd.height)
    width = int(psd.width)
    depth = int(psd.depth)
    planes = []
    for raw in data:
        blob = bytes(raw)
        if depth == 8:
            need = height * width
            if len(blob) < need:
                raise ValueError("通道数据短于图像尺寸")
            plane = np.frombuffer(blob[:need], dtype=np.uint8).reshape(height, width)
        elif depth == 16:
            need = height * width * 2
            if len(blob) < need:
                raise ValueError("16 位通道数据不完整")
            plane16 = np.frombuffer(blob[:need], dtype=">u2").reshape(height, width)
            plane = (plane16 >> 8).astype(np.uint8)
        elif depth == 1:
            unpacked = np.unpackbits(np.frombuffer(blob, dtype=np.uint8))
            need = height * width
            if unpacked.size < need:
                raise ValueError("位图通道数据不完整")
            plane = (unpacked[:need].reshape(height, width) * np.uint8(255)).astype(np.uint8)
        else:
            raise ValueError(f"不支持的 PSD 位深 {depth}")
        planes.append(np.array(plane, dtype=np.uint8, copy=True))
    if not planes:
        raise ValueError("PSD 没有合并通道")
    return np.stack(planes, axis=0)


def _channels_via_topil(psd: PSDImage, color_mode: str, warnings: list[str]) -> np.ndarray:
    image = psd.topil(apply_icc=False)
    if image is None:
        raise ValueError("PSD 没有可用的合并图像")
    if color_mode == "cmyk" and image.mode != "CMYK":
        warnings.append("未能读取 PSD 的原始 CMYK 通道，已改用合成图像")
    if image.mode == "CMYK":
        return np.ascontiguousarray(np.asarray(image), dtype=np.uint8)
    if image.mode == "L":
        return np.ascontiguousarray(np.asarray(image)[:, :, None], dtype=np.uint8)
    if image.mode == "RGBA":
        warnings.append("已忽略 Alpha 通道")
        return np.ascontiguousarray(np.asarray(image)[:, :, :3], dtype=np.uint8)
    if image.mode == "LAB":
        image = lab_to_srgb(image)
    elif image.mode != "RGB":
        image = image.convert("RGB")
    return np.ascontiguousarray(np.asarray(image), dtype=np.uint8)


def lab_to_srgb(image: Image.Image) -> Image.Image:
    """Convert a Pillow LAB image through lcms instead of Pillow's approximation."""

    try:
        from moheng.engine.convert import srgb_profile_bytes

        source = ImageCms.createProfile("LAB")
        target = ImageCms.ImageCmsProfile(io.BytesIO(srgb_profile_bytes()))
        flags = int(getattr(ImageCms.Flags, "BLACKPOINTCOMPENSATION", 0x2000))
        transform = ImageCms.buildTransformFromOpenProfiles(
            source,
            target,
            "LAB",
            "RGB",
            renderingIntent=1,
            flags=flags,
        )
        converted = ImageCms.applyTransform(image, transform)
        if converted is not None and converted.mode == "RGB":
            return converted
    except Exception:
        pass
    return image.convert("RGB")


def _transparency_index(psd: PSDImage, channel_count: int) -> int | None:
    try:
        if not has_transparency(psd):
            return None
        index = int(get_transparency_index(psd))
    except Exception:
        return None
    if index < 0:
        index = channel_count + index
    if 0 <= index < channel_count:
        return index
    return None


def _extra_names(psd: PSDImage, count: int) -> list[str]:
    found = _resource_names(psd)
    names: list[str] = []
    for index in range(count):
        if index < len(found) and found[index].strip():
            names.append(found[index].strip())
        else:
            names.append(f"专色 {index + 1}")
    return names


def _resource_names(psd: PSDImage) -> list[str]:
    resources = psd.image_resources
    for key in (Resource.ALPHA_NAMES_UNICODE, Resource.ALPHA_NAMES_PASCAL):
        if key not in resources:
            continue
        try:
            data = resources.get_data(key)
        except Exception:
            continue
        if not data:
            continue
        names = [str(item).replace("\x00", "").strip() for item in data]
        if any(names):
            return names
    return []


def _resolution(psd: PSDImage) -> tuple[float, float] | None:
    resources = psd.image_resources
    if Resource.RESOLUTION_INFO not in resources:
        return None
    try:
        info = resources.get_data(Resource.RESOLUTION_INFO)
    except Exception:
        return None
    if info is None:
        return None
    horizontal = float(info.horizontal) / 65536.0
    vertical = float(info.vertical) / 65536.0
    if int(info.horizontal_unit) == 2:
        horizontal *= 2.54
    if int(info.vertical_unit) == 2:
        vertical *= 2.54
    return pair_dpi((horizontal, vertical))


def _icc(psd: PSDImage) -> bytes | None:
    resources = psd.image_resources
    if Resource.ICC_PROFILE not in resources:
        return None
    try:
        data = resources.get_data(Resource.ICC_PROFILE)
    except Exception:
        return None
    return coerce_icc(data)
