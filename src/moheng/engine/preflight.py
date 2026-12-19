"""Prepress preflight checks for the current document and processed page.

The checks are deliberately conservative: they never modify the file and they
report findings with a severity, a short explanation and a suggested action.
Document-level checks use pikepdf on a fresh read; page-level checks use the
already-processed ink array so they stay in sync with the current parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_SEVERITY_ORDER = {"error": 0, "warn": 1, "info": 2}


@dataclass
class Finding:
    """One preflight result."""

    code: str
    severity: str  # error | warn | info
    title: str
    detail: str
    suggestion: str

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
            "suggestion": self.suggestion,
        }


def sort_findings(findings: list[Finding]) -> list[Finding]:
    return sorted(findings, key=lambda item: (_SEVERITY_ORDER.get(item.severity, 9), item.code))


def check_processed_page(
    channels, channel_names, tac_limit: float = 3.2
) -> list[Finding]:
    """Page-level checks on the processed ink array (0 = paper, 255 = solid)."""

    out: list[Finding] = []
    arr = np.asarray(channels)
    if arr.ndim != 3 or arr.shape[-1] < 4:
        return out
    names = [str(name).upper() for name in (channel_names or [])]
    cmyk = arr[..., :4].astype(np.float64) / 255.0

    # Total area coverage over the configured limit.
    tac = np.sum(cmyk, axis=-1)
    limit = max(0.5, float(tac_limit))
    over = float(np.mean(tac > limit))
    if over > 0:
        out.append(
            Finding(
                "tac_over",
                "warn",
                "总墨量超限",
                f"超限面积 {over * 100:.2f}%（上限 {limit * 100:.0f}%）",
                "在「③ 分色 · GCR/TAC」降低上限或增加 GCR 强度",
            )
        )

    # Four-colour build (registration black): all four plates heavily inked.
    four_colour = np.all(cmyk >= 0.75, axis=-1)
    ratio = float(np.mean(four_colour))
    if ratio > 0.0005:
        out.append(
            Finding(
                "registration_black",
                "warn",
                "四色黑（套印黑）",
                f"四色同时 ≥75% 的面积 {ratio * 100:.2f}%，通常是文字或细线被误设成套印黑",
                "改为单色黑（K100），避免套印不准导致糊字",
            )
        )

    # Spot channels without a usable alternate colour are display-only.
    for index in range(4, arr.shape[-1]):
        name = names[index] if index < len(names) else f"专色{index - 3}"
        out.append(
            Finding(
                f"spot_{index}",
                "info",
                f"专色 {name}",
                "该版以独立油墨输出；屏幕颜色仅为模拟",
                "在「② 色彩转换 · ICC」确认专色显示色，并让印厂按 InkNames 出版",
            )
        )
    return out


def check_resolution(image, min_dpi: float = 300.0) -> list[Finding]:
    """Effective resolution of the loaded page."""

    out: list[Finding] = []
    if image is None:
        return out
    try:
        dpi = float(image.dpi[0])
    except (TypeError, ValueError, IndexError):
        return out
    if dpi <= 0:
        return out
    if dpi < min_dpi:
        out.append(
            Finding(
                "low_resolution",
                "warn",
                "预览分辨率偏低",
                f"当前预览 {dpi:.0f} dpi，低于 {min_dpi:.0f} dpi；放大观察网点时可能发虚",
                "在工具栏「查看分辨率」提高 dpi；导出分辨率单独设置",
            )
        )
    return out


def check_pdf_document(path: str) -> list[Finding]:
    """PDF structure checks: fonts, RGB objects, spot alternates, marks."""

    out: list[Finding] = []
    try:
        import pikepdf
    except ImportError:
        return out
    if not path or Path(path).suffix.lower() != ".pdf":
        return out
    try:
        with pikepdf.open(path) as pdf:
            fonts: dict[str, bool] = {}
            rgb_pages: set[int] = set()
            spot_without_alt: dict[str, str] = {}
            marks_pages: set[int] = set()

            for page_no, page in enumerate(pdf.pages, start=1):
                resources = page.get("/Resources", None)
                if resources is None:
                    continue
                font_dict = resources.get("/Font", None)
                if font_dict is not None:
                    for _alias, font in font_dict.items():
                        try:
                            base = str(font.get("/BaseFont", "unknown"))
                            embedded = _font_embedded(font)
                            fonts[base] = fonts.get(base, False) or embedded
                        except Exception:
                            continue
                # Colour spaces declared at page resources level.
                color = resources.get("/ColorSpace", None)
                if color is not None:
                    _scan_color_spaces(color, page_no, rgb_pages, spot_without_alt)
                # Trim/crop marks: /TrimBox differing from /CropBox is a hint
                # that bleed and trim information exists.
                try:
                    if "/TrimBox" in page.obj:
                        marks_pages.add(page_no)
                except Exception:
                    pass
    except Exception as exc:
        out.append(
            Finding(
                "pdf_read",
                "info",
                "PDF 结构未能读取",
                str(exc),
                "不影响已渲染的页面预览，但无法做字体/对象级预检",
            )
        )
        return out

    missing = [name for name, embedded in fonts.items() if not embedded]
    if missing:
        out.append(
            Finding(
                "font_not_embedded",
                "warn",
                "字体可能未嵌入",
                f"{len(missing)} 个字体未找到嵌入数据：{', '.join(missing[:6])}",
                "首选回排版端嵌入字体；应急可用「工具 → PDF 字体转曲」，但缺字体会被替换，需核对字形",
            )
        )
    if rgb_pages:
        pages = ", ".join(str(p) for p in sorted(rgb_pages)[:10])
        out.append(
            Finding(
                "rgb_object",
                "warn",
                "PDF 含 RGB 对象",
                f"第 {pages} 页存在 DeviceRGB 色彩空间；转四色后色值依赖 ICC",
                "确认印刷 ICC 正确；如需保持原始分色，请在排版端改用 CMYK",
            )
        )
    if spot_without_alt:
        out.append(
            Finding(
                "spot_no_alternate",
                "warn",
                "专色缺少替代色",
                f"{len(spot_without_alt)} 个专色没有可解析的替代色：{', '.join(list(spot_without_alt)[:6])}",
                "在墨衡里手动指定专色显示色，或让排版端补全 Separation 替代色",
            )
        )
    if marks_pages:
        out.append(
            Finding(
                "trim_box",
                "info",
                "检测到裁切框",
                f"第 {', '.join(str(p) for p in sorted(marks_pages)[:6])} 页含 /TrimBox",
                "出血以印厂要求为准；墨衡不修改页面几何",
            )
        )
    return out


def check_pdf_optimization(path: str) -> list[Finding]:
    """File-optimization findings: image count, colour space, oversized pages."""

    out: list[Finding] = []
    try:
        import pikepdf
    except ImportError:
        return out
    if not path or Path(path).suffix.lower() != ".pdf":
        return out
    try:
        with pikepdf.open(path) as pdf:
            images: list[tuple[str, int, int, str]] = []
            seen = set()
            for page in pdf.pages:
                resources = page.get("/Resources", None)
                if resources is None:
                    continue
                xobjects = resources.get("/XObject", None)
                if xobjects is None:
                    continue
                for _alias, obj in xobjects.items():
                    try:
                        if str(obj.get("/Subtype", "")) != "/Image":
                            continue
                        ident = obj.objgen
                        if ident in seen:
                            continue
                        seen.add(ident)
                        width = int(obj.get("/Width", 0))
                        height = int(obj.get("/Height", 0))
                        space = str(obj.get("/ColorSpace", ""))
                        images.append((str(_alias), width, height, space))
                    except Exception:
                        continue
    except Exception as exc:
        return out
    rgb = [item for item in images if "RGB" in item[3]]
    huge = [item for item in images if item[1] * item[2] > 40_000_000]
    if rgb:
        out.append(
            Finding(
                "optimize_rgb_images",
                "info",
                f"{len(rgb)} 张 RGB 图像",
                "RGB 图像会在输出时按印刷 ICC 转换；如需保留原图数据请确认色彩设置",
                "在排版端转 CMYK 可避免输出时的色值漂移",
            )
        )
    if huge:
        out.append(
            Finding(
                "optimize_large_images",
                "info",
                f"{len(huge)} 张超大图像",
                f"最大 {max(item[1] * item[2] for item in huge) / 1e6:.1f} MP，可能拖慢 RIP 与预览",
                "在排版端按实际输出尺寸重采样（通常 300 dpi 足够）",
            )
        )
    return out


def _font_embedded(font) -> bool:
    """True when a font dictionary carries embedded font file data."""

    try:
        descriptor = font.get("/FontDescriptor", None)
        if descriptor is not None:
            for key in ("/FontFile", "/FontFile2", "/FontFile3"):
                if key in descriptor:
                    return True
        # Type0 descendant fonts carry the descriptor on the CID descendant.
        descendants = font.get("/DescendantFonts", None)
        if descendants is not None:
            for descendant in descendants:
                descriptor = descendant.get("/FontDescriptor", None)
                if descriptor is not None:
                    for key in ("/FontFile", "/FontFile2", "/FontFile3"):
                        if key in descriptor:
                            return True
        # Standard 14 fonts are not embedded by design but are widely available.
        base = str(font.get("/BaseFont", "")).lstrip("/")
        if base in {
            "Helvetica",
            "Helvetica-Bold",
            "Helvetica-Oblique",
            "Helvetica-BoldOblique",
            "Times-Roman",
            "Times-Bold",
            "Times-Italic",
            "Times-BoldItalic",
            "Courier",
            "Courier-Bold",
            "Courier-Oblique",
            "Courier-BoldOblique",
            "Symbol",
            "ZapfDingbats",
        }:
            return True
    except Exception:
        return False
    return False


def _scan_color_spaces(color, page_no: int, rgb_pages: set, spot_no_alt: dict) -> None:
    """Look for DeviceRGB and Separation spaces without alternates."""

    seen = set()

    def walk(obj, depth: int) -> None:
        if depth > 12 or len(seen) > 4000:
            return
        try:
            if obj is None:
                return
            if getattr(obj, "is_indirect", False):
                ident = obj.objgen
                if ident in seen:
                    return
                seen.add(ident)
            if isinstance(obj, pikepdf.Array) and len(obj) >= 4 and str(obj[0]) in {"/Separation", "Separation"}:
                name = str(obj[1]).lstrip("/")
                try:
                    alt = str(obj[2])
                except Exception:
                    alt = ""
                if alt in {"/DeviceRGB", "DeviceRGB"}:
                    rgb_pages.add(page_no)
                # A tint transform function is required for a usable alternate.
                try:
                    if obj[3] is None:
                        spot_no_alt[name] = "missing function"
                except Exception:
                    spot_no_alt[name] = "unreadable function"
            if isinstance(obj, pikepdf.Name):
                if str(obj) in {"/DeviceRGB", "DeviceRGB"}:
                    rgb_pages.add(page_no)
            if isinstance(obj, pikepdf.Dictionary):
                for value in obj.values():
                    walk(value, depth + 1)
            elif isinstance(obj, pikepdf.Array):
                for value in obj:
                    walk(value, depth + 1)
        except Exception:
            return

    try:
        import pikepdf
    except ImportError:
        return
    walk(color, 0)


def run_preflight(
    doc_path: str = "",
    image=None,
    channels=None,
    channel_names=None,
    tac_limit: float = 3.2,
    min_dpi: float = 300.0,
    include_pdf: bool = True,
) -> list[Finding]:
    """Run every applicable check and return findings sorted by severity."""

    findings: list[Finding] = []
    if include_pdf and doc_path:
        findings.extend(check_pdf_document(doc_path))
        findings.extend(check_pdf_optimization(doc_path))
    findings.extend(check_resolution(image, min_dpi))
    findings.extend(check_processed_page(channels, channel_names, tac_limit))
    return sort_findings(findings)


__all__ = ["Finding", "run_preflight", "sort_findings", "check_pdf_document", "check_pdf_optimization", "check_processed_page", "check_resolution"]
