"""墨衡主窗口。

预览按查看分辨率（72–600，默认 150）读取整页。放大超过 100%，或整页被内存上限缩小
时，可见区域按更高分辨率重绘，像素按 1:1 显示。导出用导出分辨率，默认跟随文件且至少
300；用户指定 450 时不会再夹回 300。印版分辨率是加网面板里的另一项。
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import numbers
import os
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QFontDatabase, QKeySequence, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QColorDialog,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QInputDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QTextBrowser,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QToolBox,
    QVBoxLayout,
    QWidget,
)

from moheng.engine.compensation import parse_tvi_csv, tvi_curve_from_midtone
from moheng.engine.convert import inspect_icc
from moheng.engine.curves import preset_highlight, preset_linear, preset_midtone, preset_shadow
from moheng.engine.ink import coverage_stats, gray_balance_stats
from moheng.engine.pipeline import apply_pipeline
from moheng.engine.preflight import Finding, run_preflight
from moheng.engine.preview import composite_rgb, separation_view, tac_heatmap_rgb
from moheng.engine.screen import moire_warnings, simulate_halftone
from moheng.engine.trap import recommend_trap_mm
from moheng.io.export import export_cmyk_tiff
from moheng.io.localfile import needs_download
from moheng.io.load import inspect_document, load_page
from moheng.io.pdf import outline_pdf_fonts
from moheng.io.resample import clamp_view_dpi, resample_working, resolve_export_dpi, safe_preview_dpi
from moheng.model import DocumentInfo, WorkingImage, default_job_params
from moheng.ui.curve_editor import CurveEditor
from moheng.ui.help_content import guide_as_html
from moheng.ui.preview import PreviewView
from moheng.ui.preflight_panel import PreflightPanel
from moheng.ui.sample_panel import SamplePanel
from moheng.ui.renderer import (
    CropSpec,
    RenderManager,
    angles_for,
    cache_key,
    params_digest,
    run_pipeline_job,
)
from moheng.ui.screening import ScreeningPanel

def pixel_sample(channels, row: int, col: int, names) -> tuple[list[str], str]:
    """Return (ink value strings, TAC string) at one processed pixel."""

    arr = np.asarray(channels)
    sample = arr[max(0, int(row)), max(0, int(col))]
    parts: list[str] = []
    for index, name in enumerate(names or []):
        if index >= int(sample.shape[0]):
            break
        parts.append(f"{name} {int(sample[index]) / 255.0 * 100.0:.0f}%")
    tac_text = "—"
    if sample.shape[0] >= 4:
        tac = float(np.sum(sample[:4], dtype=np.float64)) / 255.0 * 100.0
        tac_text = f"TAC {tac:.0f}%"
        parts.append(tac_text)
    return parts, tac_text


def pixel_readout(channels, row: int, col: int, names) -> str:
    """Format the ink values at one processed pixel as percentages plus TAC."""

    parts, _tac = pixel_sample(channels, row, col, names)
    return "  ".join(parts)


_PROCESS = ("C", "M", "Y", "K")
_TVI_PRESETS = (
    ("不补偿", 0.0),
    ("涂布纸胶印（50% 约 14%）", 14.0),
    ("铜版纸胶印（50% 约 16%）", 16.0),
    ("商业轮转/胶印（50% 约 18%）", 18.0),
    ("非涂布纸（50% 约 20%）", 20.0),
    ("新闻纸（50% 约 26%）", 26.0),
    ("自定义", None),
)
_VIEW_DPI_CHOICES = (72, 100, 150, 200, 300, 450, 600)
_OPEN_FILTERS = (
    "印前文件 (*.pdf *.PDF *.tif *.tiff *.TIF *.TIFF *.psd *.PSD *.jpg *.jpeg *.JPG *.JPEG *.png *.PNG)",
    "PDF (*.pdf *.PDF)",
    "TIFF (*.tif *.tiff *.TIF *.TIFF)",
    "PSD (*.psd *.PSD)",
    "图像 (*.jpg *.jpeg *.JPG *.JPEG *.png *.PNG)",
)
_CHANNEL_LABELS = {
    "C": "青",
    "M": "品红",
    "Y": "黄",
    "K": "黑",
    "Cyan": "青",
    "Magenta": "品红",
    "Yellow": "黄",
    "Black": "黑",
    "R": "红",
    "G": "绿",
    "B": "蓝",
    "Gray": "灰",
    "Grey": "灰",
}
_STYLESHEET = """
QWidget { font-size: 13px; color: #e7e4de; }
QToolTip {
    color: #f4f2ed; background: #2b2b2e; border: 1px solid #55545a;
    padding: 3px 5px;
}
QMainWindow, QDialog { background: #232326; }
QToolBar {
    spacing: 10px; padding: 4px 8px; background: #2b2b2e;
    border: none; border-bottom: 1px solid #3a3a3e;
}
QStatusBar { background: #2b2b2e; color: #b9b5ad; }
QStatusBar QLabel { padding: 0 6px; }
QMenuBar { background: #2b2b2e; color: #e7e4de; }
QMenuBar::item:selected { background: #3d5a72; }
QMenu { background: #2b2b2e; border: 1px solid #45454a; }
QMenu::item:selected { background: #3d5a72; }
QToolBox { background: #232326; }
QToolBox::tab {
    background: #2f2f33; border: 1px solid #3a3a3e;
    border-radius: 3px; padding: 7px 9px; margin: 1px;
}
QToolBox::tab:selected { background: #38536a; font-weight: 600; color: #ffffff; }
QToolBox > QScrollArea, QScrollArea { background: #232326; border: none; }
QListWidget {
    background: #1b1b1e; border: 1px solid #3a3a3e;
    alternate-background-color: #242428;
}
QListWidget::item:selected { background: #3d5a72; color: #ffffff; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background: #1b1b1e; border: 1px solid #45454a;
    border-radius: 3px; padding: 3px 5px; min-height: 20px;
    selection-background-color: #3d5a72;
}
QComboBox QAbstractItemView { background: #26262a; border: 1px solid #45454a; }
QPushButton {
    background: #35353a; border: 1px solid #4a4a50;
    border-radius: 3px; padding: 5px 10px;
}
QPushButton:hover { background: #414149; }
QPushButton:pressed { background: #2b2b2e; }
QPushButton:disabled { color: #6d6a66; }
QCheckBox, QRadioButton { spacing: 6px; }
QGroupBox {
    border: 1px solid #3a3a3e; border-radius: 4px;
    margin-top: 10px; padding-top: 6px;
}
QGroupBox::title { subcontrol-origin: margin; left: 8px; color: #9fc4e0; }
QSlider::groove:horizontal { height: 4px; background: #45454a; border-radius: 2px; }
QSlider::handle:horizontal {
    width: 13px; margin: -5px 0; background: #5b9bd5; border-radius: 6px;
}
QFrame { border-color: #3a3a3e; }
QFrame#infoField { background: #26262a; border: 1px solid #35353a; border-radius: 3px; }
QLabel#hint { color: #9a958c; }
QLabel#warn { color: #f08c8c; }
QLabel#fileName { font-weight: 600; color: #f4f2ed; }
QLabel#pixelProbe { color: #8fd0a8; font-family: Menlo, Monaco, Consolas; }
"""


def apply_theme(app: QApplication | None = None) -> None:
    app = app or QApplication.instance()
    if app is None:
        return
    app.setStyle("Fusion")
    app.setPalette(_palette())
    families = set(QFontDatabase.families())
    for name in ("PingFang SC", "Helvetica Neue", "Helvetica", "Arial"):
        if name in families:
            font = app.font()
            font.setFamily(name)
            font.setPointSize(12)
            app.setFont(font)
            break
    app.setStyleSheet(_STYLESHEET)


def _palette() -> QPalette:
    palette = QPalette()
    text = QColor("#e7e4de")
    disabled = QColor("#6d6a66")
    palette.setColor(QPalette.ColorRole.Window, QColor("#232326"))
    palette.setColor(QPalette.ColorRole.WindowText, text)
    palette.setColor(QPalette.ColorRole.Base, QColor("#1b1b1e"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#242428"))
    palette.setColor(QPalette.ColorRole.Text, text)
    palette.setColor(QPalette.ColorRole.Button, QColor("#35353a"))
    palette.setColor(QPalette.ColorRole.ButtonText, text)
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#3d5a72"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#2b2b2e"))
    palette.setColor(QPalette.ColorRole.ToolTipText, text)
    palette.setColor(QPalette.ColorRole.PlaceholderText, disabled)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, disabled)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, disabled)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, disabled)
    return palette


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setObjectName("hint")
    return label


def _form() -> QFormLayout:
    form = QFormLayout()
    form.setSpacing(6)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    form.setFormAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
    return form


def _value_label() -> QLabel:
    label = QLabel("—")
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
    return label


def _channel_label(name: str) -> str:
    return _CHANNEL_LABELS.get(str(name), str(name))


def _err(exc: BaseException) -> str:
    text = str(exc).strip()
    if text:
        return text
    return exc.__class__.__name__


def _dpi_tuple(dpi) -> tuple[float, float]:
    if isinstance(dpi, (int, float)):
        value = float(dpi)
        return (value if value > 0 else 300.0, value if value > 0 else 300.0)
    try:
        x = float(dpi[0])
        y = float(dpi[1])
    except Exception:
        return (300.0, 300.0)
    if x <= 0:
        x = 300.0
    if y <= 0:
        y = 300.0
    return (x, y)


def _dpi_text(dpi) -> str:
    x, y = _dpi_tuple(dpi)
    return f"{x:.1f} × {y:.1f} dpi"


def _percent(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.{digits}f}%"


def _as_points(points) -> list[tuple[float, float]]:
    cleaned = []
    for pair in points or []:
        try:
            cleaned.append((float(pair[0]), float(pair[1])))
        except (TypeError, ValueError, IndexError):
            continue
    return cleaned or [(0.0, 0.0), (1.0, 1.0)]


def _note_lines(info) -> list[str]:
    if not isinstance(info, dict):
        return []
    raw = info.get("notes", [])
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    return [str(item) for item in raw if str(item).strip()]


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _plain(item())
        except Exception:
            return str(value)
    return value


def _is_cmyk_array(channels) -> bool:
    shape = getattr(channels, "shape", None)
    if not shape or len(shape) != 3:
        return False
    return int(shape[0]) > 0 and int(shape[1]) > 0 and int(shape[-1]) >= 4


def _stat(stats: dict, *keys: str) -> float | None:
    for key in keys:
        if key in stats and stats[key] is not None:
            try:
                return float(stats[key])
            except (TypeError, ValueError):
                continue
    return None


def _means_from_stats(stats: dict) -> dict[str, float] | None:
    if all(key in stats for key in ("C", "M", "Y", "K")):
        try:
            return {key: float(stats[key]) for key in "CMYK"}
        except (TypeError, ValueError):
            return None
    for nest in ("mean", "means", "coverage", "average", "channels"):
        block = stats.get(nest)
        if isinstance(block, dict):
            found = {}
            for key in "CMYK":
                if key in block:
                    found[key] = float(block[key])
                elif key.lower() in block:
                    found[key] = float(block[key.lower()])
            if len(found) == 4:
                return found
        if isinstance(block, (list, tuple)) and len(block) >= 4:
            return dict(zip("CMYK", (float(item) for item in block[:4])))
    lowered = {str(key).lower(): item for key, item in stats.items()}
    if all(key in lowered for key in ("c", "m", "y", "k")):
        return {key: float(lowered[key.lower()]) for key in "CMYK"}
    prefixed = {}
    for key, short in (("mean_c", "C"), ("mean_m", "M"), ("mean_y", "Y"), ("mean_k", "K")):
        if key in stats:
            prefixed[short] = float(stats[key])
    if len(prefixed) == 4:
        return prefixed
    return None


class _PanelScroll(QScrollArea):
    def __init__(self, widget: QWidget) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setWidget(widget)

    def minimumSizeHint(self):
        from PySide6.QtCore import QSize

        return QSize(240, 100)

    def sizeHint(self):
        from PySide6.QtCore import QSize

        return QSize(320, 480)


@contextmanager
def _wait_cursor():
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        apply_theme()
        self.setWindowTitle("墨衡")
        self.resize(1280, 840)
        self.setMinimumSize(960, 640)
        self.setUnifiedTitleAndToolBarOnMac(True)
        self.source_profile_path: str | None = None
        self.dest_profile_path: str | None = None
        self._profile_meta: dict[str, dict | None] = {"source": None, "dest": None}
        self._doc: DocumentInfo | None = None
        self._image: WorkingImage | None = None
        self._params: dict | None = None
        self._proxy_channels = None
        self._processed = None
        self._processed_names: list[str] = []
        self._result_mode: str | None = None
        self._notes: dict = {}
        self._last_stats: dict | None = None
        self._control_names: list[str] = []
        self._tvi_percent: dict[str, float] = {}
        self._tvi_spins: dict[str, QDoubleSpinBox] = {}
        self._trap_boxes: dict[str, QCheckBox] = {}
        self._info_values: dict[str, QLabel] = {}
        self._ink_values: dict[str, QLabel] = {}
        self._loading = False
        self._refreshing = False
        self._busy = False
        self._fit_next = False
        self._view_dpi = 150.0
        self._base_dpi = 150.0
        self._file_dpi: float | None = None
        self._export_dpi_choice: float | None = None
        self._native: WorkingImage | None = None
        self._page_points: tuple[float, float] | None = None
        self._sharp_token = 0
        self._loupe_token = 0
        self._loupe_at: tuple[float, float, float, float] | None = None
        self._renderer = RenderManager(self)
        self._renderer.done.connect(self._on_render_done)
        self._renderer.failed.connect(self._on_render_failed)
        self._renderer.job_done.connect(self._on_pipeline_done)
        self._renderer.result.connect(self._on_preflight_done)
        self._proxy_token = 0
        self._slider_held = False
        # Pixel probe: (scene_x, scene_y) locked by Ctrl+click, else follows pointer.
        self._probe_lock: tuple[float, float] | None = None
        self._sample_panel: SamplePanel | None = None
        self._spot_color_overrides: dict[str, list[int]] = {}
        self._findings: list[Finding] = []
        self._preflight_token = 0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._refresh_preview)
        self._sharp_timer = QTimer(self)
        self._sharp_timer.setSingleShot(True)
        self._sharp_timer.setInterval(90)
        self._sharp_timer.timeout.connect(self._queue_sharp)
        self._loupe_timer = QTimer(self)
        self._loupe_timer.setSingleShot(True)
        self._loupe_timer.setInterval(70)
        self._loupe_timer.timeout.connect(self._queue_loupe)
        self._build_ui()
        self._connect()
        self.setAcceptDrops(True)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self.preview.set_message("打开文件以开始")
        self._set_active(False, False)
        self._update_moire()
        self._update_status_mode()
        self.zoom_label.setText("缩放 —")

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self._sharp_timer.stop()
        self._loupe_timer.stop()
        self._renderer.invalidate()
        self._renderer.wait(1500)
        super().closeEvent(event)

    def keyPressEvent(self, event) -> None:
        # Single-key view switching (F5): 0 composite, 1-4 plates, T total ink,
        # H halftone. Ignored while typing in a spinbox or combo editor.
        focus = self.focusWidget()
        # Only suppress shortcuts while actually typing text/numbers. A
        # combobox with a non-editable line edit should still allow them.
        typing = isinstance(focus, QDoubleSpinBox) or isinstance(focus, QSpinBox)
        if isinstance(focus, QComboBox):
            line_edit = focus.lineEdit()
            typing = bool(line_edit is not None and line_edit.isReadOnly() is False and focus.isEditable())
        if typing:
            super().keyPressEvent(event)
            return
        text = event.text().lower()
        code = event.key()
        # Use the key code so shortcuts work regardless of how the event was
        # synthesized; text() is empty for some modifier-only events.
        key = text
        if not key and Qt.Key.Key_0 <= code <= Qt.Key.Key_4:
            key = chr(ord("0") + (code - Qt.Key.Key_0))
        if not key and code == Qt.Key.Key_T:
            key = "t"
        if not key and code == Qt.Key.Key_H:
            key = "h"
        target = None
        if key == "0":
            target = "composite"
        elif key in ("1", "2", "3", "4"):
            target = f"sep:{int(key) - 1}"
        elif key == "t":
            target = "tac"
        elif key == "h":
            target = "halftone"
        if target is not None:
            index = self.view_combo.findData(target)
            if index >= 0:
                self.view_combo.setCurrentIndex(index)
                event.accept()
                return
        super().keyPressEvent(event)

    def _build_ui(self) -> None:
        self._build_menu()
        self._build_toolbar()
        self.preview = PreviewView()
        self.toolbox = QToolBox()
        self.toolbox.setObjectName("sideToolbox")
        self.toolbox.setMinimumWidth(300)
        # Pages follow the prepress workflow: source → separation → plates →
        # proof → output. See the 使用说明 dialog for the intended order.
        self._build_preflight_page()
        self._build_info_page()
        self._build_color_page()
        self._build_gcr_page()
        self._build_comp_page()
        self._build_curve_page()
        self._build_trap_page()
        self._build_screen_page()
        self._build_ink_page()

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(6)
        self.file_name = QLabel("未打开文件")
        self.file_name.setObjectName("fileName")
        self.file_name.setWordWrap(True)
        self.file_meta = QLabel("")
        self.file_meta.setObjectName("hint")
        self.page_list = QListWidget()
        self.page_list.setUniformItemSizes(True)
        self.doc_warning = QLabel("")
        self.doc_warning.setObjectName("warn")
        self.doc_warning.setWordWrap(True)

        # Tools panel, modelled on BitmapViewer: the common inspection actions
        # live next to the page navigator instead of being scattered in menus.
        tools_box = QGroupBox("工具")
        tools = QVBoxLayout(tools_box)
        tools.setSpacing(4)
        nav_row = QHBoxLayout()
        nav_row.addWidget(self.fit_button)
        tools.addLayout(nav_row)
        # Mutually exclusive tool modes: 鼠标 = plain pan/select, 测量 = ruler,
        # 框选放大 = drag a rectangle to zoom. Fix for the old bug where two
        # tools could stay on at once and swallow each other's mouse events.
        self.mouse_button = QPushButton("鼠标")
        self.mouse_button.setCheckable(True)
        self.mouse_button.setChecked(True)
        self.mouse_button.setToolTip("普通模式：拖拽平移、滚轮缩放。点击可退出其他工具。")
        tool_row = QHBoxLayout()
        tool_row.addWidget(self.mouse_button)
        tool_row.addWidget(self.measure_button)
        tools.addLayout(tool_row)
        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)
        for button in (self.mouse_button, self.measure_button, self.magnifier_button):
            self._tool_group.addButton(button)
        view_row = QHBoxLayout()
        view_row.addWidget(self.magnifier_button)
        view_row.addWidget(self.loupe_button)
        tools.addLayout(view_row)
        self.sample_button = QPushButton("取样点窗口")
        self.sample_button.setCheckable(True)
        self.sample_button.setToolTip("打开悬浮取样窗；Command+左键在图上取样，可记录多个点。")
        tools.addWidget(self.sample_button)
        probe_hint = _hint(
            "工具三选一：鼠标（平移）/ 测量（拖尺）/ 框选放大（拖框）。"
            "Command+点击取样到取样窗。网点窗口：实时看该处网点。"
        )
        probe_hint.setMinimumHeight(80)  # wrapped text needs room or it clips
        tools.addWidget(probe_hint)
        left_layout.addWidget(self.file_name)
        left_layout.addWidget(self.file_meta)
        left_layout.addWidget(tools_box)
        left_layout.addWidget(QLabel("页面"))
        left_layout.addWidget(self.page_list, 1)
        left_layout.addWidget(self.doc_warning)
        left.setMinimumWidth(200)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self.preview)
        splitter.addWidget(self.toolbox)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([220, 740, 330])
        splitter.setChildrenCollapsible(False)
        self.setCentralWidget(splitter)
        for widget in (self.preview, self.preview.viewport(), self.page_list, self.toolbox, splitter):
            widget.setAcceptDrops(True)
            widget.installEventFilter(self)

        self.zoom_label = QLabel("缩放 —")
        self.mode_label = QLabel("色彩 —")
        self.tac_label = QLabel("最大总墨量 —")
        self.pixel_label = QLabel("取样：Ctrl+点击锁定")
        self.pixel_label.setObjectName("pixelProbe")
        self.pixel_label.setToolTip("光标处的分色值。Ctrl+点击锁定/解锁；文字可选中复制。")
        self.pixel_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.measure_label = QLabel("测量 —")
        self.measure_label.setToolTip("用工具栏「测量」拖出标尺后，这里显示距离与角度。")
        self.preflight_label = QLabel("预检 —")
        self.preflight_label.setToolTip("预检发现的错误/警告数。点击右侧「⓪ 预检」查看明细。")
        for label in (self.preflight_label, self.zoom_label, self.mode_label, self.tac_label, self.measure_label, self.pixel_label):
            self.statusBar().addPermanentWidget(label)

    def _build_menu(self) -> None:
        menu = self.menuBar().addMenu("文件")
        self.act_open = menu.addAction("打开…")
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_export_tiff = menu.addAction("导出 TIFF…")
        self.act_export_tiff.setShortcut(QKeySequence("Ctrl+E"))
        self.act_export_params = menu.addAction("导出参数…")
        self.act_export_params.setShortcut(QKeySequence("Ctrl+Shift+E"))
        menu.addSeparator()
        self.act_quit = menu.addAction("退出")
        self.act_quit.setShortcut(QKeySequence.StandardKey.Quit)

        tools_menu = self.menuBar().addMenu("工具")
        self.act_preflight = tools_menu.addAction("运行预检…")
        self.act_preflight.setShortcut(QKeySequence("F9"))
        self.act_history = tools_menu.addAction("作业历史…")
        self.act_outline = tools_menu.addAction("PDF 字体转曲…")

        help_menu = self.menuBar().addMenu("帮助")
        self.act_guide = help_menu.addAction("使用说明…")
        self.act_guide.setShortcut(QKeySequence("F1"))
        help_menu.addSeparator()
        self.act_first_run = help_menu.addAction("首次设置向导…")
        self.act_intro = help_menu.addAction("颜色不对？排查顺序…")

    def _show_guide(self, _checked: bool = False) -> None:
        """Open the built-in, searchable usage guide."""

        dialog = QDialog(self)
        dialog.setWindowTitle("墨衡 · 使用说明")
        dialog.resize(760, 620)
        layout = QVBoxLayout(dialog)
        browser = QTextBrowser()
        browser.setHtml(guide_as_html())
        browser.setOpenExternalLinks(False)
        layout.addWidget(browser)
        close = QPushButton("关闭")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
        dialog.exec()

    def _show_preflight(self, _checked: bool = False) -> None:
        """Jump to the preflight page and refresh its findings."""

        for index in range(self.toolbox.count()):
            if "预检" in self.toolbox.itemText(index):
                self.toolbox.setCurrentIndex(index)
                break
        self._run_preflight()

    def _show_job_history(self, _checked: bool = False) -> None:
        """Show the local export history (last 20 jobs)."""

        settings = self._preset_settings()
        jobs = list(settings.value("moheng/job_history", []) or [])
        dialog = QDialog(self)
        dialog.setWindowTitle("作业历史（最近 20 次导出）")
        dialog.resize(720, 460)
        layout = QVBoxLayout(dialog)
        browser = QTextBrowser()
        if not jobs:
            browser.setHtml("<p>还没有导出记录。导出 TIFF 或参数 JSON 后会自动记录。</p>")
        else:
            rows = ["<h3>作业历史</h3><ul>"]
            for job in jobs:
                if not isinstance(job, dict):
                    continue
                tac = job.get("max_tac")
                tac_text = f"{float(tac) * 100:.0f}%" if tac is not None else "—"
                rows.append(
                    f"<li><b>{job.get('time', '')}</b> {Path(str(job.get('file', ''))).name}<br>"
                    f"<span style='color:#9a958c'>源文件：{Path(str(job.get('source', ''))).name} · "
                    f"最大 TAC {tac_text} · 预检警告 {job.get('preflight_warnings', 0)}</span></li>"
                )
            rows.append("</ul>")
            browser.setHtml("".join(rows))
        layout.addWidget(browser)
        close = QPushButton("关闭")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
        dialog.exec()

    def _outline_fonts(self, _checked: bool = False) -> None:
        """Convert the current PDF's text to outlines via Ghostscript."""

        doc = self._doc
        if doc is None or (doc.kind or "").lower() != "pdf":
            QMessageBox.information(self, "PDF 字体转曲", "请先打开一个 PDF 文件。")
            return
        answer = QMessageBox.warning(
            self,
            "PDF 字体转曲",
            "转曲后文字变成矢量图形，不能再搜索或编辑。\n\n"
            "重要：如果字体既未嵌入 PDF、本机也没有安装，Ghostscript 会用替代字体，"
            "字形可能改变。请务必在输出前核对转曲后的文字形状。\n\n"
            "继续吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        source = str(doc.path)
        suggestion = str(Path(source).with_name(Path(source).stem + "_转曲.pdf"))
        target, _selected = QFileDialog.getSaveFileName(self, "转曲 PDF 另存为", suggestion, "PDF (*.pdf)")
        if not target:
            return
        if Path(target).suffix.lower() != ".pdf":
            target += ".pdf"
        self.statusBar().showMessage("正在转曲，请稍候…")
        QApplication.processEvents()
        ok, message = outline_pdf_fonts(source, target)
        if ok:
            QMessageBox.information(self, "转曲完成", message)
            self.statusBar().showMessage(f"已生成 {Path(target).name}", 6000)
        else:
            QMessageBox.warning(self, "转曲失败", message)
            self.statusBar().clearMessage()

    def _show_troubleshoot(self, _checked: bool = False) -> None:
        """Show only the troubleshooting section of the guide."""

        dialog = QDialog(self)
        dialog.setWindowTitle("颜色不对？按这个顺序排查")
        dialog.resize(680, 420)
        layout = QVBoxLayout(dialog)
        browser = QTextBrowser()
        rows = guide_as_html()
        index = rows.find("<h3>颜色不对时，按顺序排查</h3>")
        browser.setHtml(rows[index:] if index >= 0 else rows)
        layout.addWidget(browser)
        close = QPushButton("知道了")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
        dialog.exec()

    def _preset_settings(self) -> QSettings:
        return QSettings()

    def _encode_params(self, params: dict) -> dict:
        """Make ICC bytes JSON-safe for preset storage."""

        out = {}
        for key, value in (params or {}).items():
            if isinstance(value, (bytes, bytearray)):
                out[key] = {"__b64__": base64.b64encode(bytes(value)).decode("ascii")}
            else:
                out[key] = value
        return out

    def _decode_params(self, data: dict) -> dict:
        out = {}
        for key, value in (data or {}).items():
            if isinstance(value, dict) and "__b64__" in value:
                try:
                    out[key] = base64.b64decode(value["__b64__"])
                except Exception:
                    continue
            else:
                out[key] = value
        return out

    def _save_preset(self, _checked: bool = False) -> None:
        if not self._params:
            QMessageBox.information(self, "保存预设", "请先打开一个文件。")
            return
        settings = self._preset_settings()
        names = [str(n) for n in (settings.value("moheng/preset_names", []) or [])]
        name, ok = QInputDialog.getItem(
            self, "保存预设", "预设名称：", names, 0, True
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        payload = json.dumps(self._encode_params(self._params), ensure_ascii=False)
        settings.setValue(f"moheng/preset/{name}", payload)
        if name not in names:
            names.append(name)
            settings.setValue("moheng/preset_names", names)
        self.statusBar().showMessage(f"预设「{name}」已保存", 3000)

    def _load_preset(self, _checked: bool = False) -> None:
        settings = self._preset_settings()
        names = [str(n) for n in (settings.value("moheng/preset_names", []) or [])]
        if not names:
            QMessageBox.information(self, "套用预设", "还没有保存过预设。")
            return
        name, ok = QInputDialog.getItem(self, "套用预设", "选择预设：", names, 0, False)
        if not ok:
            return
        raw = settings.value(f"moheng/preset/{name}", "")
        try:
            decoded = self._decode_params(json.loads(str(raw)))
        except Exception as exc:
            QMessageBox.warning(self, "套用预设", f"预设读取失败：{_err(exc)}")
            return
        if self._params is None:
            self._params = decoded
        else:
            self._params.update(decoded)
        self._sync_job_widgets()
        self._schedule()
        self.statusBar().showMessage(f"已套用预设「{name}」", 3000)

    def _show_first_run(self, _checked: bool = False) -> None:
        """Three questions that set sane defaults for a common paper stock."""

        if not self._params:
            self._params = default_job_params(list(self._control_names or _PROCESS))
        dialog = QDialog(self)
        dialog.setWindowTitle("首次设置向导")
        dialog.resize(540, 420)  # enough height for wrapped labels; no clipping
        layout = QVBoxLayout(dialog)
        layout.setSpacing(10)
        layout.addWidget(_hint("三步设定常用起点。所有参数都可以在右侧面板里再改。"))
        form = _form()
        paper = QComboBox()
        paper.addItem("涂布纸 / 铜版纸", "coated")
        paper.addItem("非涂布纸 / 胶版纸", "uncoated")
        paper.addItem("新闻纸", "newsprint")
        paper.addItem("先不设置，我自己调", "none")
        form.addRow("纸张类型", paper)
        intent = QComboBox()
        intent.addItem("相对比色（推荐核对色值）", "relative")
        intent.addItem("可感知（推荐照片）", "perceptual")
        intent.addItem("饱和度", "saturation")
        form.addRow("再现意图", intent)
        layout.addLayout(form)
        # Put the ICC note on its own row so a wrapped two-line label cannot
        # be squeezed by QFormLayout into the next row.
        icc_note = _hint("印刷 ICC 请向印刷厂索取，然后在「② 色彩转换 · ICC」里导入。")
        icc_note.setMinimumHeight(40)
        layout.addWidget(icc_note)
        layout.addStretch(1)
        buttons = QHBoxLayout()
        apply = QPushButton("应用这些起点")
        cancel = QPushButton("取消")
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(apply)
        layout.addLayout(buttons)

        def apply_defaults() -> None:
            key = paper.currentData()
            presets = {
                "coated": (3.3, 16.0, 0.08, 0.05),
                "uncoated": (3.1, 20.0, 0.10, 0.15),
                "newsprint": (2.5, 26.0, 0.12, 0.20),
            }
            if key in presets:
                tac, tvi_gain, gcr, trap_mm = presets[key]
                self._params["tac_limit"] = tac
                self._params["tvi"] = {
                    name: tvi_curve_from_midtone(tvi_gain) for name in ("C", "M", "Y", "K")
                }
                self._params["gcr_strength"] = gcr
                self._params["trap_mm"] = trap_mm
                self._sync_job_widgets()
                self._schedule()
            self._params["intent"] = intent.currentData()
            index = self.intent_combo.findData(self._params["intent"])
            if index >= 0:
                self.intent_combo.setCurrentIndex(index)
            self.statusBar().showMessage("已套用纸张起点，请再导入印刷 ICC", 5000)
            dialog.accept()

        apply.clicked.connect(apply_defaults)
        cancel.clicked.connect(dialog.reject)
        dialog.exec()

    def _build_toolbar(self) -> None:
        toolbar = self.addToolBar("视图")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        label = QLabel("视图")
        label.setContentsMargins(6, 0, 0, 0)
        toolbar.addWidget(label)
        self.view_combo = QComboBox()
        self.view_combo.setMinimumWidth(140)
        self.view_combo.addItem("合成", "composite")
        self.view_combo.addItem("总墨量", "tac")
        self.view_combo.addItem("加网模拟", "halftone")
        toolbar.addWidget(self.view_combo)
        view_dpi_label = QLabel("查看分辨率")
        view_dpi_label.setContentsMargins(10, 0, 0, 0)
        toolbar.addWidget(view_dpi_label)
        self.view_dpi_combo = QComboBox()
        self.view_dpi_combo.setEditable(True)
        self.view_dpi_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.view_dpi_combo.setMinimumWidth(72)
        for value in _VIEW_DPI_CHOICES:
            self.view_dpi_combo.addItem(str(value), value)
        self.view_dpi_combo.setCurrentIndex(_VIEW_DPI_CHOICES.index(150))
        self.view_dpi_combo.setToolTip("整页预览分辨率，72–600 dpi。放大后可见区域会按更高分辨率重绘。")
        toolbar.addWidget(self.view_dpi_combo)
        export_dpi_label = QLabel("导出分辨率")
        export_dpi_label.setContentsMargins(10, 0, 0, 0)
        toolbar.addWidget(export_dpi_label)
        self.export_dpi_combo = QComboBox()
        self.export_dpi_combo.setEditable(True)
        self.export_dpi_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.export_dpi_combo.setMinimumWidth(150)
        self.export_dpi_combo.addItem("跟随文件（至少 300）", None)
        for value in (150, 300, 450, 600):
            self.export_dpi_combo.addItem(str(value), value)
        self.export_dpi_combo.setToolTip("指定 400 或 450 时按该分辨率导出，不会再改回 300。")
        toolbar.addWidget(self.export_dpi_combo)
        # Navigation tools are created here but placed in the left Tools panel
        # by _build_ui, next to the page navigator (BitmapViewer-style layout).
        self.fit_button = QPushButton("适合窗口")
        self.measure_button = QPushButton("测量")
        self.measure_button.setCheckable(True)
        self.measure_button.setToolTip("标尺：在图上按住拖动测量距离与角度（毫米）。再点一次退出。")
        self.magnifier_button = QPushButton("框选放大")
        self.magnifier_button.setCheckable(True)
        self.magnifier_button.setToolTip("框选放大：按住拖出一个框，松开后主画面放大到该区域。再点一次退出。")
        self.loupe_button = QPushButton("网点窗口")
        self.loupe_button.setCheckable(True)
        self.loupe_button.setChecked(True)
        self.loupe_button.setToolTip("鼠标处的实时网点窗口（按印版分辨率）。关掉后不再弹出。")
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        # Persistent ICC warning: a missing output profile is the single most
        # common cause of wrong color. Clicking it jumps to the import dialog.
        self.icc_status = QPushButton("⚠ 未导入印刷 ICC")
        self.icc_status.setObjectName("iccWarn")
        self.icc_status.setToolTip("未导入印刷描述文件，分色不代表目标印刷条件。点击导入。")
        self.icc_status.clicked.connect(lambda: self._import_profile("dest"))
        toolbar.addWidget(self.icc_status)
        self.preset_button = QPushButton("保存预设")
        self.preset_button.setToolTip("把当前参数存成命名预设，换文件后可一键套用")
        self.preset_button.clicked.connect(self._save_preset)
        toolbar.addWidget(self.preset_button)
        self.load_preset_button = QPushButton("套用预设")
        self.load_preset_button.setToolTip("载入之前保存的参数预设")
        self.load_preset_button.clicked.connect(self._load_preset)
        toolbar.addWidget(self.load_preset_button)
        self.guide_button = QPushButton("使用说明")
        self.guide_button.setToolTip("按工作流整理的使用说明与推荐参数（F1）")
        toolbar.addWidget(self.guide_button)

    def _add_page(self, title: str) -> QVBoxLayout:
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(10, 10, 10, 12)
        layout.setSpacing(8)
        self.toolbox.addItem(_PanelScroll(inner), title)
        return layout

    def _build_preflight_page(self) -> None:
        layout = self._add_page("⓪ 预检")
        self.preflight_panel = PreflightPanel()
        self.preflight_panel.rerun.clicked.connect(self._run_preflight)
        self.preflight_panel.summary_changed.connect(self._on_preflight_summary)
        layout.addWidget(self.preflight_panel)

    def _run_preflight(self, _checked: bool = False) -> None:
        """Run preflight off the GUI thread using the current processed page."""

        if self._image is None:
            self.preflight_panel.set_findings([])
            return
        doc_path = self._doc.path if self._doc else ""
        image = self._image
        channels = self._processed
        names = list(self._processed_names or [])
        params = dict(self._params or {})
        limit = float(params.get("tac_limit", 3.2))

        def job():
            return run_preflight(
                doc_path=doc_path,
                image=image,
                channels=channels,
                channel_names=names,
                tac_limit=limit,
                min_dpi=300.0,
            )

        self._preflight_token = self._renderer.submit_callable(job)

    def _on_preflight_done(self, token: int, findings) -> None:
        if token != self._preflight_token:
            return
        self._findings = list(findings or [])
        self.preflight_panel.set_findings(self._findings)

    def _on_preflight_summary(self, text: str) -> None:
        self.statusBar().showMessage(f"预检：{text}", 4000)
        self._update_preflight_status()

    def _update_preflight_status(self) -> None:
        label = getattr(self, "preflight_label", None)
        if label is None:
            return
        errors = sum(1 for f in self._findings if f.severity == "error")
        warns = sum(1 for f in self._findings if f.severity == "warn")
        if not self._findings:
            label.setText("预检 —")
            label.setStyleSheet("")
        elif errors:
            label.setText(f"预检 {errors} 错误")
            label.setStyleSheet("color: #f08c8c; font-weight: 600;")
        else:
            label.setText(f"预检 {warns} 警告")
            label.setStyleSheet("color: #f0c674;")

    def _build_info_page(self) -> None:
        layout = self._add_page("① 文件信息")
        # Each field is a tight title/value pair inside its own frame, with a
        # larger gap between fields. A flat list of alternating labels looked
        # like stacked text; grouping makes each field readable.
        for key, title in (
            ("path", "路径"),
            ("kind", "类型"),
            ("pixels", "像素"),
            ("page_size", "页面尺寸"),
            ("dpi", "分辨率"),
            ("mode", "色彩模式"),
            ("icc", "描述文件"),
            ("intent", "输出意图"),
            ("render", "渲染方式"),
            ("spots", "专色"),
            ("warnings", "警告"),
        ):
            field = QFrame()
            field.setObjectName("infoField")
            field_layout = QVBoxLayout(field)
            field_layout.setContentsMargins(6, 5, 6, 6)
            field_layout.setSpacing(2)
            caption = QLabel(title)
            caption.setObjectName("hint")
            field_layout.addWidget(caption)
            value = _value_label()
            field_layout.addWidget(value)
            layout.addWidget(field)
            self._info_values[key] = value
        layout.addStretch(1)

    def _build_ink_page(self) -> None:
        layout = self._add_page("⑧ 油墨统计")
        self.ink_hint = _hint("打开文件后显示油墨覆盖。")
        layout.addWidget(self.ink_hint)
        self.ink_numbers = QWidget()
        form = QFormLayout(self.ink_numbers)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(6)
        for key, title in (
            ("C", "青"),
            ("M", "品红"),
            ("Y", "黄"),
            ("K", "黑"),
            ("mean_tac", "平均总墨量"),
            ("max_tac", "最大总墨量"),
            ("over", "超限面积"),
        ):
            value = _value_label()
            form.addRow(title, value)
            self._ink_values[key] = value
        self.ink_numbers.setVisible(False)
        layout.addWidget(self.ink_numbers)
        self.gray_balance_label = _hint("灰平衡：—")
        self.gray_balance_label.setWordWrap(True)
        layout.addWidget(self.gray_balance_label)
        layout.addStretch(1)

    def _build_curve_page(self) -> None:
        layout = self._add_page("⑤ 分通道曲线")
        self.curve_channel = QComboBox()
        layout.addWidget(self.curve_channel)
        self.curve_editor = CurveEditor()
        layout.addWidget(self.curve_editor, 1)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        presets = (
            ("线性", "linear", "恢复为直线"),
            ("中调加", "mid_up", "中调增加 0.08"),
            ("中调减", "mid_down", "中调减少 0.08"),
            ("高光", "highlight", "套用高光预设，幅度 0.08"),
            ("暗调", "shadow", "套用暗调预设，幅度 0.08"),
        )
        for index, (text, key, tip) in enumerate(presets):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(lambda _checked=False, name=key: self._apply_preset(name))
            grid.addWidget(button, index // 3, index % 3)
        layout.addLayout(grid)
        # Two compact rows plus a full-width button. A single row of two
        # spinboxes, labels and a button overflowed the narrow toolbox panel
        # and produced a horizontal scrollbar that hid the 应用 button.
        number_form = _form()
        self.curve_in = QDoubleSpinBox()
        self.curve_out = QDoubleSpinBox()
        for spin in (self.curve_in, self.curve_out):
            spin.setRange(0.0, 100.0)
            spin.setDecimals(1)
            spin.setSingleStep(0.1)
            spin.setSuffix(" %")
            spin.setMinimumWidth(80)
        self.curve_in.setValue(50.0)
        self.curve_out.setValue(50.0)
        number_form.addRow("输入", self.curve_in)
        number_form.addRow("输出", self.curve_out)
        layout.addLayout(number_form)
        self.curve_apply = QPushButton("应用控制点")
        self.curve_apply.setToolTip("改选中的点；没有选中时，在这个输入处插入一个点。两端保持 0 和 100。")
        layout.addWidget(self.curve_apply)

    def _build_comp_page(self) -> None:
        layout = self._add_page("④ 印刷补偿 · TVI")
        layout.addWidget(_hint("推荐起点，不是认证的印刷曲线。套用到青、品红、黄、黑之后仍可逐通道修改。"))
        self.tvi_preset = QComboBox()
        for label, gain in _TVI_PRESETS:
            self.tvi_preset.addItem(label, gain)
        self.tvi_preset.setToolTip("按 50% 网点扩大生成一条平滑曲线，填入每个印刷色。")
        layout.addWidget(self.tvi_preset)
        self.tvi_import = QPushButton("导入实测 TVI 曲线（CSV）")
        self.tvi_import.setToolTip("每行：通道,网点%,扩大%。例如 C,25,6；C,50,16；C,75,11。可含 25/50/75 多点。")
        layout.addWidget(self.tvi_import)
        self.tvi_form = _form()
        layout.addLayout(self.tvi_form)
        layout.addStretch(1)

    def _build_gcr_page(self) -> None:
        layout = self._add_page("③ 分色 · GCR/TAC")
        layout.addWidget(_hint("替代把灰成分转入黑版，并按总墨量上限收回青、品红、黄。"))
        form = _form()
        self.gcr_strength, self.gcr_strength_value = self._make_slider(0, 100, 0)
        self.gcr_start, self.gcr_start_value = self._make_slider(0, 100, 0)
        self.gcr_width, self.gcr_width_value = self._make_slider(0, 100, 100)
        form.addRow("替代强度", self._slider_box(self.gcr_strength, self.gcr_strength_value))
        form.addRow("黑版起点", self._slider_box(self.gcr_start, self.gcr_start_value))
        form.addRow("黑版宽度", self._slider_box(self.gcr_width, self.gcr_width_value))
        self.tac_spin = QSpinBox()
        self.tac_spin.setRange(200, 400)
        self.tac_spin.setValue(320)
        self.tac_spin.setSuffix(" %")
        self.tac_spin.setToolTip("四色合计上限。320 表示 320%。")
        form.addRow("总墨量上限", self.tac_spin)
        layout.addLayout(form)
        self.gray_axis = QCheckBox("按灰轴匹配黑版")
        self.gray_axis.setChecked(True)
        self.gray_axis.setToolTip("导入印刷描述文件后，黑版增量按灰轴匹配。")
        layout.addWidget(self.gray_axis)
        layout.addStretch(1)

    def _build_color_page(self) -> None:
        layout = self._add_page("② 色彩转换 · ICC")
        layout.addWidget(_hint("源描述文件和印刷描述文件需要自行导入。这里显示最近一次转换说明。"))
        source_row = QHBoxLayout()
        self.source_button = QPushButton("导入源描述文件")
        self.source_clear = QPushButton("清除")
        source_row.addWidget(self.source_button, 1)
        source_row.addWidget(self.source_clear)
        layout.addLayout(source_row)
        self.source_profile_label = _hint("未导入")
        layout.addWidget(self.source_profile_label)
        dest_row = QHBoxLayout()
        self.dest_button = QPushButton("导入印刷描述文件")
        self.dest_clear = QPushButton("清除")
        dest_row.addWidget(self.dest_button, 1)
        dest_row.addWidget(self.dest_clear)
        layout.addLayout(dest_row)
        self.dest_profile_label = _hint("未导入")
        layout.addWidget(self.dest_profile_label)
        form = _form()
        self.intent_combo = QComboBox()
        self.intent_combo.addItem("可感知", "perceptual")
        self.intent_combo.addItem("相对比色", "relative")
        self.intent_combo.addItem("饱和度", "saturation")
        self.intent_combo.addItem("绝对比色", "absolute")
        self.intent_combo.setCurrentIndex(1)
        self.intent_combo.setToolTip("RGB 转到印刷色域时使用的再现意图。")
        form.addRow("再现意图", self.intent_combo)
        layout.addLayout(form)
        self.bpc = QCheckBox("黑场补偿")
        self.bpc.setChecked(True)
        self.bpc.setToolTip("绝对比色时，引擎不启用黑场补偿。")
        layout.addWidget(self.bpc)
        self.soft_proof = QCheckBox("按印刷描述文件软打样")
        self.soft_proof.setChecked(True)
        self.soft_proof.setToolTip(
            "合成视图用印刷描述文件把四色转为屏幕 sRGB，模拟该印刷条件下的颜色；"
            "未导入印刷描述文件时自动退回快速合成。"
        )
        layout.addWidget(self.soft_proof)
        self.paper_sim = QCheckBox("软打样模拟纸张颜色（绝对比色）")
        self.paper_sim.setChecked(False)
        self.paper_sim.setToolTip("按印刷描述文件把纸白与实地按绝对比色显示，模拟纸张底色；只影响屏幕合成视图。")
        layout.addWidget(self.paper_sim)
        self.reseparate = QCheckBox("按印刷描述文件重新分色（CMYK→CMYK）")
        self.reseparate.setChecked(False)
        self.reseparate.setToolTip(
            "已有 CMYK 稿件改用另一印刷条件时，用源（或文件内嵌）CMYK 描述文件与印刷描述文件经 PCS 重新分色。"
        )
        layout.addWidget(self.reseparate)
        self.convert_note = QLabel("打开文件后显示转换说明。")
        self.convert_note.setWordWrap(True)
        self.convert_note.setObjectName("hint")
        self.convert_note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.convert_note)
        # Spot colour overrides: edit the display colour of each spot ink.
        self.spot_group = QGroupBox("专色显示色（可改）")
        self.spot_group.setToolTip("改专色的屏幕模拟色，仅影响预览，不改分色数据。")
        self.spot_layout = QVBoxLayout(self.spot_group)
        self.spot_layout.setContentsMargins(8, 8, 8, 8)
        self.spot_layout.setSpacing(6)
        self.spot_layout.addWidget(
            _hint("点色块改颜色；「恢复」回到 PDF 里的替代色。修改只影响预览。")
        )
        self.spot_overprint = QCheckBox("专色叠印（关掉则挖空底色）")
        self.spot_overprint.setChecked(True)
        self.spot_overprint.setToolTip("叠印：专色叠在下面油墨上；挖空：专色处先挖掉底色。只影响屏幕预览。")
        self.spot_overprint.toggled.connect(self._on_spot_overprint)
        self.spot_layout.addWidget(self.spot_overprint)
        self.spot_buttons: dict[str, QPushButton] = {}
        self.spot_reset_button = QPushButton("全部恢复默认")
        self.spot_reset_button.clicked.connect(self._reset_spot_colors)
        self.spot_layout.addWidget(self.spot_reset_button)
        layout.addWidget(self.spot_group)
        layout.addStretch(1)
        self.source_button.clicked.connect(lambda: self._import_profile("source"))
        self.dest_button.clicked.connect(lambda: self._import_profile("dest"))
        self.source_clear.clicked.connect(lambda: self._clear_profile("source"))
        self.dest_clear.clicked.connect(lambda: self._clear_profile("dest"))

    def _build_trap_page(self) -> None:
        layout = self._add_page("⑥ 陷印")
        layout.addWidget(_hint("在灰成分替代之后做陷印。0 表示关闭。外扩只铺进相邻的另一种油墨，实地内部不变。"))
        form = _form()
        self.trap_width = QDoubleSpinBox()
        self.trap_width.setRange(0.0, 2.0)
        self.trap_width.setDecimals(2)
        self.trap_width.setSingleStep(0.01)
        self.trap_width.setSuffix(" mm")
        self.trap_width.setValue(0.0)
        self.trap_um = QLabel("0 μm")
        self.trap_um.setObjectName("hint")
        width_row = QWidget()
        width_layout = QHBoxLayout(width_row)
        width_layout.setContentsMargins(0, 0, 0, 0)
        width_layout.addWidget(self.trap_width, 1)
        width_layout.addWidget(self.trap_um)
        form.addRow("陷印宽度", width_row)
        layout.addLayout(form)
        self.trap_paper = QComboBox()
        self.trap_paper.addItem("涂布纸 / 铜版纸", "coated")
        self.trap_paper.addItem("非涂布纸 / 胶版纸", "uncoated")
        self.trap_paper.addItem("新闻纸", "newsprint")
        self.trap_recommend = QPushButton("按纸张自动推荐陷印量")
        self.trap_recommend.setToolTip("按纸张类型与加网线数给出陷印起点，仅作参考，以印厂实测为准。")
        self.trap_recommend.clicked.connect(self._auto_trap)
        layout.addWidget(self.trap_paper)
        layout.addWidget(self.trap_recommend)
        self.trap_note = _hint("陷印量仅为起点。最终值请按印厂要求与打样实测确定。")
        layout.addWidget(self.trap_note)
        layout.addWidget(QLabel("参与陷印的颜色"))
        self.trap_colors = QWidget()
        self.trap_color_layout = QVBoxLayout(self.trap_colors)
        self.trap_color_layout.setContentsMargins(0, 0, 0, 0)
        self.trap_color_layout.setSpacing(2)
        layout.addWidget(self.trap_colors)
        layout.addWidget(QLabel("方向"))
        self.trap_spread = QRadioButton("外扩（浅色铺进深色）")
        self.trap_choke = QRadioButton("内缩")
        self.trap_spread.setChecked(True)
        self._trap_direction = QButtonGroup(self)
        self._trap_direction.addButton(self.trap_spread)
        self._trap_direction.addButton(self.trap_choke)
        layout.addWidget(self.trap_spread)
        layout.addWidget(self.trap_choke)
        layout.addStretch(1)

    def _build_screen_page(self) -> None:
        layout = self._add_page("⑦ 加网模拟")
        self.screen_panel = ScreeningPanel()
        self.halftone_hint = self.screen_panel.hint_label
        self.moire_label = self.screen_panel.moire_label
        layout.addWidget(self.screen_panel)
        layout.addStretch(1)

    def _make_slider(self, low: int, high: int, value: int) -> tuple[QSlider, QLabel]:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setValue(value)
        slider.setSingleStep(1)
        slider.setPageStep(5)
        caption = QLabel(str(value))
        caption.setMinimumWidth(32)
        caption.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return slider, caption

    def _slider_box(self, slider: QSlider, caption: QLabel) -> QWidget:
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(slider, 1)
        row.addWidget(caption)
        return box

    def _connect(self) -> None:
        self.act_open.triggered.connect(self._open)
        self.act_export_tiff.triggered.connect(self._export_tiff)
        self.act_export_params.triggered.connect(self._export_params)
        self.act_quit.triggered.connect(self.close)
        self.act_preflight.triggered.connect(self._show_preflight)
        self.act_history.triggered.connect(self._show_job_history)
        self.act_outline.triggered.connect(self._outline_fonts)
        self.act_guide.triggered.connect(self._show_guide)
        self.act_first_run.triggered.connect(self._show_first_run)
        self.act_intro.triggered.connect(self._show_troubleshoot)
        self.fit_button.clicked.connect(lambda _checked=False: self.preview.fit_image())
        self.mouse_button.toggled.connect(self._on_mouse_mode)
        self.measure_button.toggled.connect(self._on_measure)
        self.magnifier_button.toggled.connect(self._on_magnifier)
        self.loupe_button.toggled.connect(self._on_loupe_toggle)
        self.sample_button.toggled.connect(self._on_sample_toggle)
        self.preview.measured.connect(self._on_measured)
        self.guide_button.clicked.connect(self._show_guide)
        self.preview.zoom_changed.connect(self._on_zoom)
        self.view_combo.currentIndexChanged.connect(self._on_view_changed)
        self.page_list.currentRowChanged.connect(self._on_page_changed)
        self.curve_channel.currentIndexChanged.connect(self._on_curve_channel)
        self.curve_editor.points_changed.connect(self._on_curve_points)
        for slider in (self.gcr_strength, self.gcr_start, self.gcr_width):
            slider.sliderPressed.connect(self._on_slider_pressed)
            slider.sliderReleased.connect(self._on_slider_released)
        self.gcr_strength.valueChanged.connect(
            lambda value: self._on_unit("gcr_strength", value, self.gcr_strength_value)
        )
        self.gcr_start.valueChanged.connect(
            lambda value: self._on_unit("gcr_black_start", value, self.gcr_start_value)
        )
        self.gcr_width.valueChanged.connect(
            lambda value: self._on_unit("gcr_black_width", value, self.gcr_width_value)
        )
        self.tac_spin.valueChanged.connect(self._on_tac)
        self.gray_axis.toggled.connect(self._on_gray_axis)
        self.intent_combo.currentIndexChanged.connect(self._on_intent)
        self.bpc.toggled.connect(self._on_bpc)
        self.soft_proof.toggled.connect(self._on_soft_proof)
        self.paper_sim.toggled.connect(self._on_paper_sim)
        self.reseparate.toggled.connect(self._on_reseparate)
        self.curve_apply.clicked.connect(self._apply_curve_numbers)
        self.curve_in.editingFinished.connect(self._apply_curve_numbers)
        self.curve_out.editingFinished.connect(self._apply_curve_numbers)
        self.curve_editor.selection_changed.connect(self._on_curve_selection)
        self.tvi_preset.currentIndexChanged.connect(self._on_tvi_preset)
        if hasattr(self, "tvi_import"):
            self.tvi_import.clicked.connect(self._import_tvi_csv)
        self.trap_width.valueChanged.connect(self._on_trap_width)
        self.trap_spread.toggled.connect(self._on_trap_direction)
        self.trap_choke.toggled.connect(self._on_trap_direction)
        self.screen_panel.changed.connect(self._on_screen_changed)
        self.view_dpi_combo.activated.connect(self._on_view_dpi_chosen)
        view_edit = self.view_dpi_combo.lineEdit()
        if view_edit is not None:
            view_edit.editingFinished.connect(self._on_view_dpi_edited)
        self.export_dpi_combo.activated.connect(self._on_export_dpi_chosen)
        export_edit = self.export_dpi_combo.lineEdit()
        if export_edit is not None:
            export_edit.editingFinished.connect(self._on_export_dpi_edited)
        self.preview.view_changed.connect(self._schedule_sharp)
        self.preview.pointer_moved.connect(self._on_pointer)
        self.preview.pointer_left.connect(self._on_pointer_left)
        self.preview.probe_clicked.connect(self._on_probe_click)

    def _set_active(self, has_doc: bool, has_image: bool) -> None:
        self.page_list.setEnabled(has_doc)
        self.toolbox.setEnabled(has_image)
        self.view_combo.setEnabled(has_image)
        self.fit_button.setEnabled(has_image)
        self.act_export_tiff.setEnabled(has_image)
        self.act_export_params.setEnabled(has_image)

    def open_external(self, path: str) -> None:
        if path:
            self._open_path(path)

    def eventFilter(self, obj, event):
        etype = event.type()
        if etype in (QEvent.Type.DragEnter, QEvent.Type.DragMove, QEvent.Type.Drop):
            if QApplication.activeModalWidget() is not None:
                return super().eventFilter(obj, event)
            if not self._event_is_ours(obj) or not self._has_local_file(event):
                return super().eventFilter(obj, event)
            if etype == QEvent.Type.Drop:
                self._drop_urls(event.mimeData().urls())
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return True
        return super().eventFilter(obj, event)

    def _event_is_ours(self, obj) -> bool:
        widget = obj if isinstance(obj, QWidget) else None
        while widget is not None:
            if widget is self:
                return True
            widget = widget.parentWidget()
        return False

    def _has_local_file(self, event) -> bool:
        mime = event.mimeData() if hasattr(event, "mimeData") else None
        if mime is None or not mime.hasUrls():
            return False
        for url in mime.urls():
            if url.isLocalFile() and url.toLocalFile():
                return True
        return False

    def dragEnterEvent(self, event) -> None:
        if self._has_local_file(event):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if self._has_local_file(event):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        if self._has_local_file(event):
            self._drop_urls(event.mimeData().urls())
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return
        super().dropEvent(event)

    def _drop_urls(self, urls) -> None:
        for url in urls:
            if not url.isLocalFile():
                continue
            path = url.toLocalFile()
            if path and Path(path).is_file():
                self._open_path(path)
                return

    def _open(self, _checked: bool = False) -> None:
        if self._busy:
            return
        dialog = QFileDialog(self, "打开", self._dialog_dir())
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setNameFilters(list(_OPEN_FILTERS))
        dialog.selectNameFilter(_OPEN_FILTERS[0])
        if not dialog.exec():
            return
        chosen = dialog.selectedFiles()
        if chosen:
            self._open_path(chosen[0])

    def _dialog_dir(self) -> str:
        if self._image is not None and self._image.source_path:
            return str(Path(self._image.source_path).parent)
        if self._doc is not None and self._doc.path:
            return str(Path(self._doc.path).parent)
        return ""

    def _open_path(self, path: str) -> None:
        try:
            if needs_download(path):
                self.statusBar().showMessage("正在从 iCloud 下载…")
                self.preview.set_message("正在从 iCloud 下载…")
                QApplication.processEvents()
            info = inspect_document(path)
        except Exception as exc:
            traceback.print_exc()
            QMessageBox.critical(self, "无法打开", f"无法读取文件。\n{_err(exc)}")
            return
        self._doc = info
        self._image = None
        self._native = None
        self._probe_lock = None
        self._spot_color_overrides.clear()
        self._renderer.invalidate()
        self._renderer.clear_cache()
        self._page_points = None
        self._file_dpi = None
        self._params = None
        self._proxy_channels = None
        self._processed = None
        self._processed_names = []
        self._result_mode = None
        self._notes = {}
        self._last_stats = None
        self._control_names = []
        self._tvi_percent = {}
        self.source_profile_path = None
        self.dest_profile_path = None
        self._profile_meta = {"source": None, "dest": None}
        self._update_profile_labels()
        self.file_name.setText(Path(path).name)
        self.file_name.setToolTip(path)
        pages = max(0, int(info.page_count or 0))
        self.file_meta.setText(f"{info.kind or '文件'} · {pages} 页")
        self._fill_pages(info)
        warnings = [str(item) for item in (info.warnings or []) if str(item).strip()]
        self.doc_warning.setText("\n".join(warnings))
        self.view_combo.blockSignals(True)
        composite = self.view_combo.findData("composite")
        if composite >= 0:
            self.view_combo.setCurrentIndex(composite)
        self.view_combo.blockSignals(False)
        self._set_active(True, False)
        self._update_file_info()
        self.toolbox.setCurrentIndex(0)
        if pages < 1:
            self.preview.set_message("这个文件没有可预览的页面")
            QMessageBox.warning(self, "无法打开", "这个文件没有可读取的页面。")
            return
        self._load_page(0)

    def _fill_pages(self, info: DocumentInfo) -> None:
        self.page_list.blockSignals(True)
        self.page_list.clear()
        count = max(0, int(info.page_count or 0))
        for index in range(count):
            self.page_list.addItem(self._page_label(info, index))
        if count:
            self.page_list.setCurrentRow(0)
        self.page_list.blockSignals(False)

    def _page_label(self, info: DocumentInfo, index: int) -> str:
        text = f"第 {index + 1} 页"
        sizes = info.page_sizes or []
        if index < len(sizes) and sizes[index] is not None:
            try:
                width, height = sizes[index]
                text += f"    {float(width):.1f} × {float(height):.1f} pt"
            except (TypeError, ValueError):
                pass
        return text

    def _on_page_changed(self, row: int) -> None:
        if self._loading or self._busy or row < 0:
            return
        self._load_page(row)

    def _load_page(self, index: int) -> None:
        if self._busy or self._doc is None:
            return
        self._busy = True
        loaded = False
        try:
            loaded = self._load_page_work(index)
        finally:
            self._busy = False
        if loaded:
            self._refresh_preview()

    def _load_page_work(self, index: int) -> bool:
        assert self._doc is not None
        self.statusBar().showMessage(f"正在读取第 {index + 1} 页…")
        self.preview.set_message("正在读取…")
        QApplication.processEvents()
        try:
            with _wait_cursor():
                image = self._load_base_image(index)
        except Exception as exc:
            traceback.print_exc()
            QMessageBox.critical(self, "无法打开页面", f"读不到第 {index + 1} 页。\n{_err(exc)}")
            self.statusBar().clearMessage()
            return False
        self._image = image
        self._proxy_channels = image.channels
        self._processed = None
        self._fit_next = True
        names = self._predicted_names(image)
        created = self._params is None
        if created:
            self._params = default_job_params(list(names))
        self._ensure_channels(names)
        need_sync = created or list(names) != list(self._control_names)
        self._control_names = list(names)
        if need_sync:
            self._sync_job_widgets()
        self._set_active(True, True)
        self._sync_measure_scale()
        self._update_file_info()
        self._update_profile_labels()
        self.statusBar().clearMessage()
        return True

    def _sync_measure_scale(self) -> None:
        """Convert scene pixels to millimetres from the page's physical size."""

        if self._image is None or self._page_points is None:
            return
        width_px = int(self._image.channels.shape[1])
        if width_px <= 0:
            return
        width_mm = float(self._page_points[0]) / 72.0 * 25.4
        if width_mm > 0:
            self.preview.set_mm_per_pixel(width_mm / width_px)

    def _predicted_names(self, image: WorkingImage) -> list[str]:
        convert = True
        if self._params is not None:
            convert = bool(self._params.get("convert", True))
        mode = (image.color_mode or "").lower()
        if mode == "gray":
            return ["C", "M", "Y", "K"]
        if mode == "rgb" and convert:
            return ["C", "M", "Y", "K"]
        names = [str(name) for name in (image.channel_names or [])]
        if names:
            return names
        if mode == "cmyk":
            return ["C", "M", "Y", "K"]
        if mode == "rgb":
            return ["R", "G", "B"]
        return ["Gray"]

    def _result_names(self, image: WorkingImage, channels, info) -> list[str]:
        if isinstance(info, dict):
            names = info.get("channel_names")
            if names is not None and len(list(names)) == int(channels.shape[-1]):
                return [str(name) for name in names]
        return self._names_for(image, channels)

    def _names_for(self, image: WorkingImage, channels) -> list[str]:
        count = int(channels.shape[-1])
        predicted = self._predicted_names(image)
        if len(predicted) == count:
            return list(predicted)
        if count >= 4 and (image.color_mode or "").lower() in {"rgb", "gray"}:
            names = ["C", "M", "Y", "K"]
        elif (image.color_mode or "").lower() == "cmyk":
            names = [str(name) for name in image.channel_names]
        else:
            names = []
        if len(names) >= count:
            return names[:count]
        while len(names) < count:
            names.append(f"专色 {len(names) - 3}")
        return names

    def _load_base_image(self, index: int) -> WorkingImage:
        """Full page at the view dpi, or a safer dpi when the page would be huge."""

        assert self._doc is not None
        view_dpi = clamp_view_dpi(self._view_dpi)
        self._view_dpi = view_dpi
        points = self._points_for_page(index)
        kind = (self._doc.kind or "").lower()
        if kind == "pdf":
            self._native = None
            self._file_dpi = None
            self._page_points = points
            base_dpi = safe_preview_dpi(points[0], points[1], view_dpi) if points else view_dpi
            image = load_page(self._doc.path, page_index=index, dpi=base_dpi)
            self._base_dpi = float(image.dpi[0]) if image.dpi else base_dpi
            return image
        native = load_page(self._doc.path, page_index=index, dpi=view_dpi)
        self._native = native
        self._file_dpi = _dpi_tuple(native.dpi)[0]
        if points is None:
            width = int(native.channels.shape[1])
            height = int(native.channels.shape[0])
            points = (width / self._file_dpi * 72.0, height / self._file_dpi * 72.0)
        self._page_points = points
        base_dpi = safe_preview_dpi(points[0], points[1], view_dpi, channels=4)
        self._base_dpi = base_dpi
        if abs(base_dpi - self._file_dpi) < 0.51:
            return native
        return resample_working(native, base_dpi)

    def _points_for_page(self, index: int) -> tuple[float, float] | None:
        doc = self._doc
        if doc is None:
            return None
        sizes = doc.page_sizes or []
        if 0 <= index < len(sizes) and sizes[index] is not None:
            try:
                width, height = sizes[index]
                if float(width) > 1 and float(height) > 1:
                    return float(width), float(height)
            except (TypeError, ValueError):
                return None
        return None

    def _load_export_image(self, source: str, page_index: int, dpi: float) -> WorkingImage:
        """Raster at the export dpi. A chosen 450 is not replaced with 300."""

        kind = (self._doc.kind or "").lower() if self._doc is not None else ""
        if kind == "pdf":
            return load_page(source, page_index=page_index, dpi=float(dpi))
        native = load_page(source, page_index=page_index, dpi=float(dpi))
        file_dpi = _dpi_tuple(native.dpi)[0]
        if abs(file_dpi - float(dpi)) < 0.51:
            return native
        return resample_working(native, float(dpi))

    def _ensure_channels(self, names: list[str]) -> None:
        assert self._params is not None
        curves = self._params.setdefault("curves", {})
        missing = [name for name in names if name not in curves]
        if missing:
            fresh = default_job_params(list(names))
            fresh_curves = fresh.get("curves") or {}
            for name in missing:
                curves[name] = _as_points(fresh_curves.get(name, [(0.0, 0.0), (1.0, 1.0)]))
            fresh_trap = fresh.get("trap_channels") or []
            current = list(self._params.get("trap_channels") or [])
            for name in fresh_trap:
                if name not in current and name in names:
                    current.append(name)
            self._params["trap_channels"] = current
        self._params.setdefault("convert", True)
        self._params.setdefault("tvi", {})
        self._params.setdefault("trap_mm", 0.0)
        self._params.setdefault("trap_direction", "spread")
        self._params.setdefault("trap_channels", [name for name in names if name in {"C", "M", "Y"}])

    def _sync_job_widgets(self) -> None:
        params = self._params
        if not params:
            return
        self._loading = True
        try:
            self._set_slider(self.gcr_strength, int(round(float(params.get("gcr_strength", 0.0)) * 100)))
            self._set_slider(self.gcr_start, int(round(float(params.get("gcr_black_start", 0.0)) * 100)))
            self._set_slider(self.gcr_width, int(round(float(params.get("gcr_black_width", 1.0)) * 100)))
            self._set_spin(self.tac_spin, int(round(float(params.get("tac_limit", 3.2)) * 100)))
            self._set_check(self.gray_axis, bool(params.get("use_gray_axis", True)))
            self._set_combo_data(self.intent_combo, params.get("intent", "relative"))
            self._set_check(self.bpc, bool(params.get("black_point_compensation", True)))
            if hasattr(self, "reseparate"):
                self._set_check(self.reseparate, bool(params.get("reseparate", False)))
            self.screen_panel.set_channels(self._control_names)
            self.screen_panel.read(params)
            self.screen_panel.write(params)
            self._set_trap_widgets(params)
            self._rebuild_curve_combo(self._control_names)
            self._rebuild_tvi(self._control_names)
            if self._tvi_spins and all(abs(float(spin.value())) < 1e-6 for spin in self._tvi_spins.values()):
                self.tvi_preset.blockSignals(True)
                self.tvi_preset.setCurrentIndex(0)
                self.tvi_preset.blockSignals(False)
            self._rebuild_trap_colors(self._control_names)
            self._load_curve_into_editor()
            self._update_slider_captions()
            self._update_profile_labels()
            self._update_moire()
        finally:
            self._loading = False

    def _set_slider(self, slider: QSlider, value: int) -> None:
        slider.blockSignals(True)
        slider.setValue(max(slider.minimum(), min(slider.maximum(), int(value))))
        slider.blockSignals(False)

    def _set_spin(self, spin, value: int) -> None:
        spin.blockSignals(True)
        spin.setValue(int(value))
        spin.blockSignals(False)

    def _set_check(self, box: QCheckBox, checked: bool) -> None:
        box.blockSignals(True)
        box.setChecked(bool(checked))
        box.blockSignals(False)

    def _set_combo_data(self, combo: QComboBox, data) -> None:
        combo.blockSignals(True)
        index = combo.findData(data)
        if index >= 0:
            combo.setCurrentIndex(index)
        combo.blockSignals(False)

    def _update_slider_captions(self) -> None:
        self.gcr_strength_value.setText(str(self.gcr_strength.value()))
        self.gcr_start_value.setText(str(self.gcr_start.value()))
        self.gcr_width_value.setText(str(self.gcr_width.value()))

    def _clear_form(self, form: QFormLayout) -> None:
        while form.count():
            item = form.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.blockSignals(True)
                widget.setParent(None)
                widget.deleteLater()

    def _rebuild_curve_combo(self, names: list[str]) -> None:
        current = self.curve_channel.currentData()
        self.curve_channel.blockSignals(True)
        self.curve_channel.clear()
        for name in names:
            self.curve_channel.addItem(_channel_label(name), name)
        index = names.index(current) if current in names else 0
        if self.curve_channel.count():
            self.curve_channel.setCurrentIndex(index)
        self.curve_channel.blockSignals(False)

    def _rebuild_tvi(self, names: list[str]) -> None:
        self._clear_form(self.tvi_form)
        self._tvi_spins.clear()
        for name in names:
            spin = QDoubleSpinBox()
            spin.setRange(-30.0, 50.0)
            spin.setDecimals(1)
            spin.setSingleStep(1.0)
            spin.setSuffix(" %")
            spin.setValue(float(self._tvi_percent.get(name, 0.0)))
            spin.valueChanged.connect(lambda value, channel=name: self._on_tvi(channel, value))
            self.tvi_form.addRow(f"{_channel_label(name)} 50% 网点扩大", spin)
            self._tvi_spins[name] = spin

    def _load_curve_into_editor(self) -> None:
        name = self.curve_channel.currentData()
        if not name or not self._params:
            self.curve_editor.set_points([(0.0, 0.0), (1.0, 1.0)])
            return
        points = (self._params.get("curves") or {}).get(name) or [(0.0, 0.0), (1.0, 1.0)]
        self.curve_editor.set_points(points)

    def _on_curve_channel(self, _index: int) -> None:
        if self._loading:
            return
        self._load_curve_into_editor()

    def _on_curve_points(self, points) -> None:
        if self._loading or not self._params:
            return
        name = self.curve_channel.currentData()
        if not name:
            return
        self._params.setdefault("curves", {})[str(name)] = _as_points(points)
        self._schedule()

    def _on_curve_selection(self, payload) -> None:
        if self._loading or not payload:
            return
        if self.curve_in.hasFocus() or self.curve_out.hasFocus():
            return
        self.curve_in.blockSignals(True)
        self.curve_out.blockSignals(True)
        self.curve_in.setValue(float(payload[0]))
        self.curve_out.setValue(float(payload[1]))
        self.curve_in.blockSignals(False)
        self.curve_out.blockSignals(False)

    def _apply_curve_numbers(self, *_args) -> None:
        if self._loading or not self._params:
            return
        focus = QApplication.focusWidget()
        if focus in (self.curve_in, self.curve_out):
            focus.clearFocus()
        self.curve_editor.apply_percent(self.curve_in.value(), self.curve_out.value())

    def _apply_preset(self, kind: str) -> None:
        name = self.curve_channel.currentData()
        if not name or not self._params or self._loading:
            return
        try:
            if kind == "linear":
                raw = preset_linear()
            elif kind == "mid_up":
                raw = preset_midtone(0.08)
            elif kind == "mid_down":
                raw = preset_midtone(-0.08)
            elif kind == "highlight":
                raw = preset_highlight(0.08)
            elif kind == "shadow":
                raw = preset_shadow(0.08)
            else:
                return
        except Exception as exc:
            traceback.print_exc()
            QMessageBox.warning(self, "曲线", f"无法套用预设。\n{_err(exc)}")
            return
        self.curve_editor.set_points(raw)
        self._params.setdefault("curves", {})[str(name)] = self.curve_editor.points()
        self._schedule()

    def _on_tvi(self, name: str, value: float) -> None:
        if self._loading or not self._params:
            return
        self._mark_tvi_custom()
        self._tvi_percent[name] = float(value)
        curve = _as_points(tvi_curve_from_midtone(float(value) / 100.0))
        self._params.setdefault("tvi", {})[name] = curve
        self._schedule()

    def _import_tvi_csv(self) -> None:
        if self._busy or self._image is None or self._params is None:
            return
        path, _selected = QFileDialog.getOpenFileName(
            self, "导入实测 TVI 曲线", "", "TVI 曲线 (*.csv *.txt);;所有文件 (*)"
        )
        if not path:
            return
        try:
            raw = Path(path).read_bytes()
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("gbk", "replace")
            curves = parse_tvi_csv(text)
        except Exception as exc:
            traceback.print_exc()
            QMessageBox.warning(self, "无法导入", f"读取 TVI 曲线失败。\n{_err(exc)}")
            return
        if not curves:
            QMessageBox.warning(
                self, "无法导入", "没有找到可用的曲线行。格式：通道,网点%,扩大%，例如 C,50,16。"
            )
            return
        applied: list[str] = []
        self._loading = True
        try:
            for name, points in curves.items():
                spin = self._tvi_spins.get(name)
                if spin is None:
                    continue
                self._params.setdefault("tvi", {})[name] = points
                tones = [point[0] for point in points]
                gains = [point[1] for point in points]
                mid = float(np.interp(0.5, tones, gains))
                self._tvi_percent[name] = mid * 100.0
                spin.blockSignals(True)
                spin.setValue(mid * 100.0)
                spin.blockSignals(False)
                applied.append(name)
        finally:
            self._loading = False
        if not applied:
            QMessageBox.warning(
                self, "无法导入", "曲线里的通道名与当前图像不匹配（可用：C、M、Y、K 或专色名）。"
            )
            return
        self._mark_tvi_custom()
        self._schedule()

    def _mark_tvi_custom(self) -> None:
        index = self.tvi_preset.findData(None)
        if index < 0 or self.tvi_preset.currentIndex() == index:
            return
        self.tvi_preset.blockSignals(True)
        self.tvi_preset.setCurrentIndex(index)
        self.tvi_preset.blockSignals(False)

    def _on_tvi_preset(self, _index: int = 0) -> None:
        if self._loading or not self._params:
            return
        gain = self.tvi_preset.currentData()
        if gain is None:
            return
        value = float(gain)
        self._loading = True
        try:
            for name, spin in self._tvi_spins.items():
                if name not in _PROCESS:
                    continue
                spin.setValue(value)
                self._tvi_percent[name] = value
                self._params.setdefault("tvi", {})[name] = _as_points(tvi_curve_from_midtone(value / 100.0))
        finally:
            self._loading = False
        self._schedule()

    def _on_unit(self, key: str, value: int, label: QLabel) -> None:
        label.setText(str(int(value)))
        if self._loading or not self._params:
            return
        self._params[key] = float(value) / 100.0
        self._schedule()

    def _on_tac(self, value: int) -> None:
        if self._loading or not self._params:
            return
        self._params["tac_limit"] = float(value) / 100.0
        self._schedule()

    def _on_screen_changed(self) -> None:
        if self._loading or not self._params:
            return
        self.screen_panel.write(self._params)
        self._update_moire()
        self._schedule()
        self._schedule_sharp()
        if self._loupe_at is not None and (
            getattr(self, "loupe_button", None) is None or self.loupe_button.isChecked()
        ):
            self._loupe_timer.start()

    def _set_trap_widgets(self, params: dict) -> None:
        mm = float(params.get("trap_mm") or 0.0)
        self.trap_width.blockSignals(True)
        self.trap_width.setValue(min(2.0, max(0.0, mm)))
        self.trap_width.blockSignals(False)
        self._refresh_trap_um(self.trap_width.value())
        spread = str(params.get("trap_direction") or "spread") != "choke"
        self.trap_spread.blockSignals(True)
        self.trap_choke.blockSignals(True)
        self.trap_spread.setChecked(spread)
        self.trap_choke.setChecked(not spread)
        self.trap_spread.blockSignals(False)
        self.trap_choke.blockSignals(False)

    def _refresh_trap_um(self, mm: float) -> None:
        self.trap_um.setText(f"{float(mm) * 1000.0:.0f} μm")

    def _auto_trap(self, _checked: bool = False) -> None:
        paper = self.trap_paper.currentData() or "coated"
        lpi = float((self._params or {}).get("screen_lpi") or 150.0)
        dpi = float((self._params or {}).get("screen_plate_dpi") or 2540)
        value, note = recommend_trap_mm(paper, lpi, dpi)
        self.trap_width.setValue(value)
        if self._params is not None:
            self._params["trap_mm"] = value
        self.trap_note.setText(note)
        self._schedule()
        self.statusBar().showMessage(f"已套用陷印推荐 {value:.2f} mm", 4000)

    def _on_trap_width(self, value: float) -> None:
        self._refresh_trap_um(value)
        if self._loading or not self._params:
            return
        self._params["trap_mm"] = float(value)
        self._schedule()

    def _on_trap_direction(self, _checked: bool = False) -> None:
        if self._loading or not self._params:
            return
        self._params["trap_direction"] = "choke" if self.trap_choke.isChecked() else "spread"
        self._schedule()

    def _rebuild_trap_colors(self, names: list[str]) -> None:
        while self.trap_color_layout.count():
            item = self.trap_color_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        selected = set()
        if self._params is not None:
            selected = {str(name) for name in (self._params.get("trap_channels") or [])}
        elif not self._trap_boxes:
            selected = {"C", "M", "Y"}
        self._trap_boxes = {}
        seen = selected if self._params is not None else {"C", "M", "Y"}
        for name in names:
            box = QCheckBox(_channel_label(name))
            box.setChecked(name in seen)
            box.toggled.connect(lambda _checked, channel=name: self._on_trap_channel(channel))
            self.trap_color_layout.addWidget(box)
            self._trap_boxes[name] = box

    def _on_trap_channel(self, _name: str) -> None:
        if self._loading or not self._params:
            return
        self._params["trap_channels"] = [name for name, box in self._trap_boxes.items() if box.isChecked()]
        self._schedule()

    def _on_view_dpi_chosen(self, _index: int = 0) -> None:
        self._apply_view_dpi_text(self.view_dpi_combo.currentText())

    def _on_view_dpi_edited(self) -> None:
        self._apply_view_dpi_text(self.view_dpi_combo.currentText())

    def _apply_view_dpi_text(self, text: str) -> None:
        try:
            value = clamp_view_dpi(float(str(text).strip()))
        except (TypeError, ValueError):
            value = self._view_dpi
        if abs(value - self._view_dpi) < 0.1 and self._image is not None:
            self._show_view_dpi(value)
            return
        self._view_dpi = value
        self._show_view_dpi(value)
        if self._doc is None or self._image is None:
            return
        self._load_page(int(self._image.page_index))

    def _show_view_dpi(self, value: float) -> None:
        text = str(int(round(value)))
        self.view_dpi_combo.blockSignals(True)
        index = self.view_dpi_combo.findData(int(round(value)))
        if index >= 0:
            self.view_dpi_combo.setCurrentIndex(index)
        else:
            self.view_dpi_combo.setEditText(text)
        self.view_dpi_combo.blockSignals(False)

    def _on_export_dpi_chosen(self, _index: int = 0) -> None:
        self._apply_export_dpi_text(self.export_dpi_combo.currentText())

    def _on_export_dpi_edited(self) -> None:
        self._apply_export_dpi_text(self.export_dpi_combo.currentText())

    def _apply_export_dpi_text(self, text: str) -> None:
        raw = str(text).strip()
        follow = self.export_dpi_combo.itemText(0)
        if raw == follow or raw == "":
            self._export_dpi_choice = None
            return
        index = self.export_dpi_combo.findText(raw)
        if index >= 0:
            data = self.export_dpi_combo.itemData(index)
            self._export_dpi_choice = None if data is None else float(data)
            return
        try:
            value = float(raw)
        except ValueError:
            self._export_dpi_choice = None
            self.export_dpi_combo.setCurrentIndex(0)
            return
        value = min(600.0, max(72.0, value))
        self._export_dpi_choice = value
        self.export_dpi_combo.blockSignals(True)
        found = self.export_dpi_combo.findData(int(value) if float(value).is_integer() else value)
        if found >= 0:
            self.export_dpi_combo.setCurrentIndex(found)
        else:
            self.export_dpi_combo.setEditText(str(int(value)) if float(value).is_integer() else f"{value:g}")
        self.export_dpi_combo.blockSignals(False)

    def _chosen_export_dpi(self) -> float:
        return resolve_export_dpi(self._file_dpi, self._export_dpi_choice)

    def _on_intent(self, _index: int = 0) -> None:
        if self._loading or not self._params:
            return
        self._params["intent"] = self.intent_combo.currentData()
        self._schedule()

    def _on_bpc(self, checked: bool) -> None:
        if self._loading or not self._params:
            return
        self._params["black_point_compensation"] = bool(checked)
        self._schedule()

    def _on_gray_axis(self, checked: bool) -> None:
        if self._loading or not self._params:
            return
        self._params["use_gray_axis"] = bool(checked)
        self._schedule()

    def _on_view_changed(self, _index: int = 0) -> None:
        if self._loading or self._image is None:
            return
        mode, _sep = self._view_mode()
        if mode == "halftone":
            self.statusBar().showMessage("加网模拟只供屏幕观察，不能用于制版", 5000)
        if self._processed is None:
            self._schedule()
            return
        if not self._refreshing:
            self._render_view()

    def _on_zoom(self, scale: float) -> None:
        if scale <= 0:
            self.zoom_label.setText("缩放 —")
            return
        self.zoom_label.setText(f"缩放 {scale * 100:.0f}%")
        self._schedule_sharp()

    def _on_slider_pressed(self) -> None:
        self._slider_held = True

    def _on_slider_released(self) -> None:
        self._slider_held = False
        self._schedule()  # full recompute as soon as the drag ends

    def _schedule(self) -> None:
        if self._image is None or self._params is None or self._loading:
            return
        # Settings changed: cached crops are stale and in-flight renders are
        # obsolete. Drop both so the next preview reflects the new params.
        self._renderer.invalidate()
        self._renderer.clear_cache()
        # While a slider is held, debounce longer so dragging does not fire a
        # full pipeline on every intermediate value; release triggers a fresh
        # schedule immediately.
        self._timer.start(450 if self._slider_held else 150)

    def _refresh_preview(self) -> None:
        if self._busy:
            self._timer.start(150)
            return
        if self._refreshing or self._image is None or self._params is None:
            return
        self._refreshing = True
        try:
            self._refresh_body()
        except Exception as exc:
            traceback.print_exc()
            self.statusBar().showMessage(f"预览失败：{_err(exc)}")
            if self._processed is None:
                self.preview.set_message(f"预览失败：{_err(exc)}")
        finally:
            self._refreshing = False

    def _refresh_body(self) -> None:
        """Run the ink pipeline off the GUI thread so sliders stay responsive."""

        assert self._image is not None and self._params is not None
        if self._proxy_channels is None:
            self._proxy_channels = self._image.channels
        # Snapshot everything the worker needs; it never touches a widget.
        channels = self._proxy_channels
        names = list(self._image.channel_names)
        mode = self._image.color_mode
        params = self._params_for_engine(self._base_dpi)
        self.statusBar().showMessage("正在计算预览…", 800)
        self._proxy_token = self._renderer.submit_job(
            lambda: run_pipeline_job(channels, names, mode, params)
        )

    def _on_pipeline_done(self, token: int, channels, info) -> None:
        """Apply a finished pipeline result on the GUI thread."""

        if token != self._proxy_token or self._image is None:
            return
        self._processed = channels
        self._notes = info
        self._result_mode = None
        if isinstance(info, dict) and info.get("color_mode"):
            self._result_mode = str(info.get("color_mode")).lower()
        self._processed_names = self._result_names(self._image, channels, info)
        self._ensure_view_items(self._processed_names)
        self._refresh_spot_buttons()
        self._update_ink()
        self._update_convert_note()
        self._update_moire()
        self._render_view()
        self._update_status_mode()
        self._schedule_sharp()
        self._run_preflight()

    def _params_for_engine(self, dpi: float | None = None) -> dict:
        try:
            params = copy.deepcopy(self._params)
        except Exception:
            params = dict(self._params or {})
        image = self._image
        if image is not None and image.icc_profile and not params.get("source_profile"):
            # The file's own profile wins over the sRGB assumption for RGB and
            # serves as the CMYK source for re-separation. The pipeline checks
            # the colour space before using it.
            params["embedded_source_profile"] = bytes(image.icc_profile)
        if dpi is not None:
            params["trap_dpi"] = float(dpi)
        return params

    def _proof_profile(self) -> bytes | None:
        """CMYK profile for the screen soft proof, or None for fast composite."""

        if not getattr(self, "soft_proof", None) or not self.soft_proof.isChecked():
            return None
        if not self._params:
            return None
        profile = self._params.get("dest_profile")
        if isinstance(profile, (bytes, bytearray)) and profile:
            return bytes(profile)
        return None

    def _spot_colors(self) -> dict:
        """Display colours for spot inks, from the PDF Separation alternate."""

        image = self._image
        if image is None:
            return {}
        info = image.info or {}
        colors = info.get("spot_colors")
        result = dict(colors) if isinstance(colors, dict) else {}
        # Operator overrides take precedence over PDF alternate colours.
        result.update(self._spot_color_overrides)
        return result

    def _on_spot_overprint(self, _checked: bool = False) -> None:
        self._schedule()
        self._schedule_sharp()

    def _refresh_spot_buttons(self) -> None:
        """Build one colour swatch per spot ink in the current document."""

        names = [
            str(name)
            for name in (self._processed_names or self._control_names or [])
            if str(name).upper() not in {"C", "M", "Y", "K", "R", "G", "B", "GRAY", "GREY"}
        ]
        colors = self._spot_colors()
        for name, button in list(self.spot_buttons.items()):
            if name not in names:
                self.spot_layout.removeWidget(button)
                button.deleteLater()
                self.spot_buttons.pop(name, None)
        for name in names:
            rgb = colors.get(name) or colors.get(name.upper()) or [200, 200, 200]
            button = self.spot_buttons.get(name)
            if button is None:
                button = QPushButton(name)
                button.clicked.connect(lambda _checked=False, n=name: self._edit_spot_color(n))
                self.spot_layout.insertWidget(self.spot_layout.count() - 1, button)
                self.spot_buttons[name] = button
            r, g, b = (int(rgb[0]), int(rgb[1]), int(rgb[2])) if len(rgb) >= 3 else (200, 200, 200)
            button.setText(f"{name}  ■ rgb({r},{g},{b})")
            button.setStyleSheet(
                f"background: rgb({r},{g},{b}); color: {'#ffffff' if r + g + b < 380 else '#1f1d1a'};"
            )
        self.spot_group.setVisible(bool(names))

    def _edit_spot_color(self, name: str) -> None:
        colors = self._spot_colors()
        current = colors.get(name) or colors.get(name.upper()) or [200, 200, 200]
        initial = QColor(int(current[0]), int(current[1]), int(current[2]))
        chosen = QColorDialog.getColor(initial, self, f"设置专色 {name} 的显示色")
        if not chosen.isValid():
            return
        self._spot_color_overrides[name] = [chosen.red(), chosen.green(), chosen.blue()]
        self._refresh_spot_buttons()
        self._schedule()
        self._schedule_sharp()

    def _reset_spot_colors(self) -> None:
        self._spot_color_overrides.clear()
        self._refresh_spot_buttons()
        self._schedule()
        self._schedule_sharp()

    def _proof_kwargs(self) -> dict:
        """Soft-proof arguments for ``composite_rgb`` plus spot display colours."""

        kwargs: dict = {
            "spot_colors": self._spot_colors(),
            "spot_overprint": (
                self.spot_overprint.isChecked() if getattr(self, "spot_overprint", None) else True
            ),
        }
        profile = self._proof_profile()
        if not profile:
            return kwargs
        params = self._params or {}
        if getattr(self, "paper_sim", None) is not None and self.paper_sim.isChecked():
            intent, bpc = "absolute", False
        else:
            intent = str(params.get("intent") or "relative")
            bpc = bool(params.get("black_point_compensation", True))
        kwargs.update({"proof_profile": profile, "intent": intent, "bpc": bpc})
        return kwargs

    def _on_paper_sim(self, _checked: bool = False) -> None:
        if self._loading or self._params is None:
            return
        self._schedule()
        self._schedule_sharp()

    def _on_reseparate(self, checked: bool = False) -> None:
        if self._loading or self._params is None:
            return
        self._params["reseparate"] = bool(checked)
        self._schedule()
        self._schedule_sharp()

    def _on_soft_proof(self, _checked: bool = False) -> None:
        if self._loading or self._params is None:
            return
        self._schedule()
        self._schedule_sharp()

    def _ensure_view_items(self, names: list[str]) -> None:
        desired = [("合成", "composite")]
        for index, name in enumerate(names):
            desired.append((_channel_label(name), f"sep:{index}"))
        desired.extend([("总墨量", "tac"), ("加网模拟", "halftone")])
        actual = [
            (self.view_combo.itemText(index), self.view_combo.itemData(index))
            for index in range(self.view_combo.count())
        ]
        if actual == desired:
            return
        token = self.view_combo.currentData()
        self.view_combo.blockSignals(True)
        self.view_combo.clear()
        for text, data in desired:
            self.view_combo.addItem(text, data)
        restore = self.view_combo.findData(token)
        self.view_combo.setCurrentIndex(restore if restore >= 0 else 0)
        self.view_combo.blockSignals(False)

    def _view_mode(self) -> tuple[str, int | None]:
        data = self.view_combo.currentData()
        if data is None:
            return "composite", None
        text = str(data)
        if text.startswith("sep:"):
            try:
                return "separation", int(text.split(":", 1)[1])
            except ValueError:
                return "composite", None
        return text, None

    def _render_view(self) -> None:
        if self._processed is None:
            self.preview.set_message("打开文件以开始")
            return
        mode, index = self._view_mode()
        image = self._processed
        names = self._processed_names
        magnified = False
        try:
            if mode == "composite":
                rgb = composite_rgb(image, names, **self._proof_kwargs())
            elif mode == "separation":
                if index is None or int(index) < 0 or int(index) >= int(image.shape[-1]):
                    self.preview.set_message("没有这个通道")
                    return
                rgb = separation_view(image, int(index))
            elif mode == "tac":
                if int(image.shape[-1]) < 4:
                    self.preview.set_message("请先转换为 CMYK")
                    self._set_halftone_hint(False)
                    return
                tac_limit = float((self._params or {}).get("tac_limit", 3.2))
                rgb = tac_heatmap_rgb(np.ascontiguousarray(image[:, :, :4]), tac_limit=tac_limit)
            elif mode == "halftone":
                if int(image.shape[-1]) < 4:
                    self.preview.set_message("请先转换为 CMYK")
                    self._set_halftone_hint(False)
                    return
                dpi, magnified = self._screen_dpi()
                rgb = simulate_halftone(
                    image,
                    float(self._params["screen_lpi"]),
                    float(dpi),
                    self._angles_for(names),
                    str(self._params["screen_dot"]),
                    names,
                    spot_colors=self._spot_colors(),
                    modulation=str(self._params.get("screen_modulation") or "am"),
                )
            else:
                return
        except Exception as exc:
            traceback.print_exc()
            self.preview.set_message(f"无法生成预览：{_err(exc)}")
            self.statusBar().showMessage(f"预览失败：{_err(exc)}")
            return
        self._set_halftone_hint(magnified)
        self.preview.set_image(rgb, fit=self._fit_next)
        self._fit_next = False
        self._schedule_sharp()

    def _compose_rgb(self, image, names: list[str], *, screen_dpi: float | None = None):
        mode, index = self._view_mode()
        if mode == "composite":
            return composite_rgb(image, names, **self._proof_kwargs()), False
        if mode == "separation":
            if index is None or int(index) < 0 or int(index) >= int(image.shape[-1]):
                raise ValueError("没有这个通道")
            return separation_view(image, int(index)), False
        if mode == "tac":
            if int(image.shape[-1]) < 4:
                raise ValueError("请先转换为 CMYK")
            tac_limit = float((self._params or {}).get("tac_limit", 3.2))
            return tac_heatmap_rgb(np.ascontiguousarray(image[:, :, :4]), tac_limit=tac_limit), False
        if mode == "halftone":
            if int(image.shape[-1]) < 4:
                raise ValueError("请先转换为 CMYK")
            if screen_dpi is None:
                dpi, magnified = self._screen_dpi()
            else:
                dpi, magnified = float(screen_dpi), False
            rgb = simulate_halftone(
                image,
                float((self._params or {}).get("screen_lpi") or 150.0),
                float(dpi),
                self._angles_for(names),
                str((self._params or {}).get("screen_dot") or "round-square"),
                names,
                downsample=screen_dpi is None,
                spot_colors=self._spot_colors(),
                modulation=str((self._params or {}).get("screen_modulation") or "am"),
            )
            return rgb, magnified
        raise ValueError("未知视图")

    def _set_halftone_hint(self, magnified: bool) -> None:
        text = "这是墨衡自己的加网预览，只按网角和点形模拟，并不复现专有加网算法，也不能当作制版网点。"
        if magnified:
            text += "整页分辨率较低，网点已放大，只供检查点形和网角。鼠标下的放大镜按印版分辨率显示该处网点。"
        self.halftone_hint.setText(text)

    def _angles_for(self, names: list[str]) -> dict[str, float]:
        stored = {}
        if self._params is not None:
            stored = self._params.get("screen_angles") or {}
        angles: dict[str, float] = {}
        for name in names:
            if name in stored:
                try:
                    angles[name] = float(stored[name])
                    continue
                except (TypeError, ValueError):
                    pass
            angles[name] = 45.0
        return angles

    def _proxy_dpi(self) -> float:
        if self._base_dpi and self._base_dpi > 0:
            return float(self._base_dpi)
        if self._image is None:
            return float(self._view_dpi or 150.0)
        return _dpi_tuple(self._image.dpi)[0]

    def _screen_dpi(self) -> tuple[float, bool]:
        native = self._proxy_dpi()
        lpi = float((self._params or {}).get("screen_lpi") or 150.0)
        if lpi <= 0:
            return native, False
        if native / lpi < 4.0:
            return lpi * 8.0, True
        return native, False

    def _on_mouse_mode(self, checked: bool) -> None:
        """Plain browse mode: cancel every other tool and restore panning."""

        if not checked:
            return
        self.preview.set_measure_mode(False)
        self.preview.set_zoom_select_enabled(False)
        self.measure_label.setText("测量 —")
        self.statusBar().showMessage("鼠标模式：拖拽平移、滚轮缩放", 3000)

    def _on_measure(self, checked: bool) -> None:
        self.preview.set_measure_mode(bool(checked))
        if checked:
            self.preview.set_zoom_select_enabled(False)
            self.statusBar().showMessage("测量：在图上按住并拖动，读出距离与角度", 5000)
        else:
            self.measure_label.setText("测量 —")

    def _on_magnifier(self, checked: bool) -> None:
        # The button now means drag-to-zoom a region (Acrobat style).
        self.preview.set_zoom_select_enabled(bool(checked))
        if checked:
            self.preview.set_measure_mode(False)
            self.statusBar().showMessage("框选放大：在画面上按住拖出一个框，松开后放大该区域", 5000)
        else:
            self.preview.set_zoom_select_enabled(False)

    def _on_loupe_toggle(self, checked: bool) -> None:
        if not checked:
            self._loupe_timer.stop()
            self._loupe_token += 1
            self.preview.hide_loupe()
        elif self._loupe_at is not None:
            self._loupe_timer.start()

    def _on_measured(self, length_mm: float, angle_deg: float) -> None:
        self.measure_label.setText(f"测量 {length_mm:.2f} mm · {angle_deg:.1f}°")

    def _schedule_sharp(self) -> None:
        if self._image is None or self._loading:
            return
        self._sharp_timer.start()

    def _on_pointer(self, scene_x: float, scene_y: float, view_x: float, view_y: float) -> None:
        self._update_pixel_readout(scene_x, scene_y)
        if self._image is None:
            self.preview.hide_loupe()
            return
        self._loupe_at = (float(scene_x), float(scene_y), float(view_x), float(view_y))
        if getattr(self, "loupe_button", None) is None or self.loupe_button.isChecked():
            self._loupe_timer.start()
        else:
            self.preview.hide_loupe()

    def _on_pointer_left(self) -> None:
        self._loupe_at = None
        self._loupe_timer.stop()
        self._loupe_token += 1
        self.preview.hide_loupe()
        if self._probe_lock is None:
            self.pixel_label.setText("取样：Ctrl+点击锁定")

    def _on_sample_panel_closed(self, _result: int = 0) -> None:
        """Keep the toolbar button in sync when the user closes the window."""

        if self.sample_button.isChecked():
            self.sample_button.blockSignals(True)
            self.sample_button.setChecked(False)
            self.sample_button.blockSignals(False)

    def _on_sample_toggle(self, checked: bool) -> None:
        """Show/hide the floating multi-point sample window."""

        if checked:
            if self._sample_panel is None:
                self._sample_panel = SamplePanel(self)
                self._sample_panel.finished.connect(self._on_sample_panel_closed)
            self._sample_panel.show()
            self._sample_panel.raise_()
            self.statusBar().showMessage("取样窗已打开：Command+左键在图上逐个取样", 5000)
        elif self._sample_panel is not None:
            self._sample_panel.hide()

    def _on_probe_click(self, scene_x: float, scene_y: float) -> None:
        """Command+click records a sample in the floating panel, or locks readout."""

        if self._sample_panel is not None and self._sample_panel.isVisible():
            processed = self._processed
            size = self.preview.image_pixel_size()
            if processed is not None and getattr(processed, "ndim", 0) == 3 and size is not None:
                w = min(size[0] - 1, max(0, int(scene_x)))
                h = min(size[1] - 1, max(0, int(scene_y)))
                h = min(h, int(processed.shape[0]) - 1)
                w = min(w, int(processed.shape[1]) - 1)
                parts, tac = pixel_sample(processed, h, w, self._processed_names)
                self._sample_panel.add_sample(w, h, parts, tac)
                self.statusBar().showMessage(f"已记录取样点 {self._sample_panel.count()}", 2000)
            return
        # No panel: keep the original single-point lock behaviour.
        if self._probe_lock is not None:
            self._probe_lock = None
            self.statusBar().showMessage("取样已解锁", 2000)
        else:
            self._probe_lock = (float(scene_x), float(scene_y))
            self.statusBar().showMessage("取样已锁定；再按 Command+点击解锁", 3000)
        self._update_pixel_readout(scene_x, scene_y)

    def _update_pixel_readout(self, scene_x: float, scene_y: float) -> None:
        """Show C/M/Y/K (+ spots) percentages and TAC at a scene position."""

        if self._probe_lock is not None:
            scene_x, scene_y = self._probe_lock
        processed = self._processed
        if processed is None or getattr(processed, "ndim", 0) != 3:
            self.pixel_label.setText("取样：请先打开 CMYK 图像")
            return
        size = self.preview.image_pixel_size()
        if size is None:
            self.pixel_label.setText("取样：—")
            return
        width, height = size
        if not (0 <= scene_x <= width and 0 <= scene_y <= height):
            self.pixel_label.setText("取样：—")
            return
        px = min(width - 1, max(0, int(scene_x)))
        py = min(height - 1, max(0, int(scene_y)))
        h = min(py, int(processed.shape[0]) - 1)
        w = min(px, int(processed.shape[1]) - 1)
        prefix = "锁定" if self._probe_lock is not None else "取样"
        self.pixel_label.setText(f"{prefix} ({w},{h})  " + pixel_readout(processed, h, w, self._processed_names))

    def _queue_sharp(self) -> None:
        """Build a crop request and hand it to the background renderer.

        The old version rasterised and ran the pipeline inline on the GUI thread
        on every wheel step, so dragging a slider or zooming froze the window.
        Heavy work now happens in ``RenderManager``; this method only computes
        the visible fraction and submits an immutable spec.
        """

        if self._busy or self._refreshing or self._image is None or self._params is None:
            return
        zoom = self.preview.zoom()
        base = float(self._base_dpi or self._view_dpi or 150.0)
        view = float(self._view_dpi or base)
        try:
            dpr = float(self.preview.devicePixelRatioF() or 1.0)
        except Exception:
            dpr = 1.0
        if zoom < 0.98 and base + 0.5 >= view:
            self.preview.clear_sharp_overlay()
            return
        if zoom <= 1.02 and base + 0.5 >= view and dpr < 1.2:
            self.preview.clear_sharp_overlay()
            return
        rect = self.preview.visible_image_rect()
        size = self.preview.image_pixel_size()
        if rect is None or size is None:
            self.preview.clear_sharp_overlay()
            return
        image_w, image_h = size
        if image_w < 2 or image_h < 2:
            self.preview.clear_sharp_overlay()
            return
        fx0 = max(0.0, rect.left() / image_w)
        fy0 = max(0.0, rect.top() / image_h)
        fx1 = min(1.0, rect.right() / image_w)
        fy1 = min(1.0, rect.bottom() / image_h)
        if fx1 - fx0 < 0.002 or fy1 - fy0 < 0.002:
            self.preview.clear_sharp_overlay()
            return
        target = max(view, base * max(zoom, 1.0) * max(dpr, 1.0))
        target = min(9600.0, target)
        crop_w = max(1, int(round(rect.width() / base * target)))
        crop_h = max(1, int(round(rect.height() / base * target)))
        if crop_w * crop_h > 24_000_000:
            scale = (24_000_000 / float(crop_w * crop_h)) ** 0.5
            target *= scale
        self._sharp_rect = rect
        mode, index = self._view_mode()
        # The loupe is the plate-resolution view; the page crop stays on screen.
        screen_dpi = None if mode == "halftone" else target
        spec = self._make_spec((fx0, fy0, fx1, fy1), target, mode, index, screen_dpi)
        if spec is None:
            return
        self._sharp_token = self._renderer.submit("sharp", spec)

    def _make_spec(self, fractions, dpi: float, mode: str, index, screen_dpi) -> CropSpec | None:
        """Capture the GUI state a worker needs, so it never touches a widget."""

        if self._doc is None or self._image is None or self._params is None:
            return None
        params = self._params_for_engine(dpi)
        proof = self._proof_kwargs()
        spot = self._spot_colors()
        angles = self._angles_for(self._processed_names or list(self._image.channel_names))
        try:
            digest = hashlib.sha256(
                repr((sorted(proof.items(), key=lambda item: str(item[0])), sorted(spot.items()))).encode(
                    "utf-8", "replace"
                )
            ).hexdigest()[:16]
        except Exception:
            digest = params_digest(self._params)
        return CropSpec(
            doc_path=str(self._doc.path),
            doc_kind=str(self._doc.kind or ""),
            page_index=int(self._image.page_index),
            native=self._native,
            params=params,
            fractions=tuple(float(value) for value in fractions),
            dpi=float(dpi),
            view_mode=mode,
            view_index=index,
            proof_kwargs=proof,
            spot_colors=spot,
            angles=angles,
            screen_dpi=None if screen_dpi is None else float(screen_dpi),
            proof_digest=digest,
            angles_digest=params_digest({"screen_angles": angles}),
        )

    def _on_render_done(self, kind: str, token: int, rgb, names, magnified: bool) -> None:
        if kind == "sharp":
            if token != self._renderer.token("sharp") or self._busy or self._refreshing:
                return
            rect = getattr(self, "_sharp_rect", None)
            if rect is None:
                return
            mode, _index = self._view_mode()
            self.preview.set_sharp_overlay(rgb, rect, nearest=(mode == "halftone"))
        elif kind == "loupe":
            self._finish_loupe(token, rgb, names)

    def _on_render_failed(self, kind: str, token: int, message: str) -> None:
        if message:
            self.statusBar().showMessage(f"局部预览失败：{message}", 4000)
        if kind == "sharp":
            self.preview.clear_sharp_overlay()
        else:
            self.preview.hide_loupe()

    def _queue_loupe(self) -> None:
        """Submit the dot loupe crop to the background renderer."""

        if self._loupe_at is None or self._image is None or self._params is None:
            self.preview.hide_loupe()
            return
        scene_x, scene_y, view_x, view_y = self._loupe_at
        size = self.preview.image_pixel_size()
        if size is None:
            self.preview.hide_loupe()
            return
        image_w, image_h = size
        if not (0 <= scene_x <= image_w and 0 <= scene_y <= image_h):
            self.preview.hide_loupe()
            return
        points = self._page_points
        if points is None:
            self.preview.hide_loupe()
            return
        width_mm = float(points[0]) / 72.0 * 25.4
        height_mm = float(points[1]) / 72.0 * 25.4
        if width_mm <= 0 or height_mm <= 0:
            self.preview.hide_loupe()
            return
        plate = float((self._params or {}).get("screen_plate_dpi") or 2540)
        plate = max(300.0, min(plate, 4000.0))
        span_px = 220.0
        half_mm_x = (span_px / plate * 25.4) / 2.0
        half_mm_y = half_mm_x
        fx = scene_x / float(image_w)
        fy = scene_y / float(image_h)
        fx0 = max(0.0, fx - half_mm_x / width_mm)
        fy0 = max(0.0, fy - half_mm_y / height_mm)
        fx1 = min(1.0, fx + half_mm_x / width_mm)
        fy1 = min(1.0, fy + half_mm_y / height_mm)
        spec = self._make_spec((fx0, fy0, fx1, fy1), plate, "halftone", None, plate)
        if spec is None:
            return
        self._loupe_caption = (plate, view_x, view_y)
        self._loupe_token = self._renderer.submit("loupe", spec)

    def _finish_loupe(self, token: int, rgb, names) -> None:
        if token != self._renderer.token("loupe") or self._loupe_at is None:
            return
        caption = getattr(self, "_loupe_caption", None)
        if caption is None:
            return
        plate, view_x, view_y = caption
        # A paper-white crop has no dots to inspect. Showing an empty white
        # loupe looks like a bug, so hide it instead.
        sample = np.asarray(rgb)
        if sample.size and float(np.min(sample)) >= 250:
            self.preview.hide_loupe()
            return
        view = rgb
        if view.shape[0] > 200 or view.shape[1] > 200:
            y0 = max(0, (view.shape[0] - 200) // 2)
            x0 = max(0, (view.shape[1] - 200) // 2)
            view = view[y0 : y0 + 200, x0 : x0 + 200]
        feature = int(round(float((self._params or {}).get("screen_feature_um") or 14)))
        lpi = float((self._params or {}).get("screen_lpi") or 150.0)
        text = f"网点  {lpi:.0f} lpi · {plate:.0f} dpi · {feature} μm"
        self.preview.show_loupe(view, text, view_x, view_y)

    def _render_source_crop(self, fractions, dpi: float):
        """Return processed channels for a page fraction at ``dpi``."""

        assert self._doc is not None and self._image is not None and self._params is not None
        fx0, fy0, fx1, fy1 = fractions
        dpi = float(dpi)
        kind = (self._doc.kind or "").lower()
        if kind == "pdf":
            image = load_page(
                self._doc.path,
                page_index=int(self._image.page_index),
                dpi=dpi,
                crop=(fx0, fy0, fx1, fy1),
            )
            source = image
        else:
            native = self._native if self._native is not None else self._image
            source = resample_working(native, dpi, (fx0, fy0, fx1, fy1))
        channels, info = apply_pipeline(
            source.channels,
            list(source.channel_names),
            source.color_mode,
            self._params_for_engine(dpi),
        )
        names = self._result_names(source, channels, info if isinstance(info, dict) else {})
        mode = ""
        if isinstance(info, dict) and info.get("color_mode"):
            mode = str(info.get("color_mode"))
        return channels, names, mode

    def _update_ink(self) -> None:
        self._last_stats = None
        image = self._processed
        not_cmyk = self._result_mode not in (None, "cmyk")
        if image is None or getattr(image, "ndim", 0) != 3 or int(image.shape[-1]) < 4 or not_cmyk:
            self.ink_numbers.setVisible(False)
            self.ink_hint.setText("请先转换为 CMYK")
            self.ink_hint.setStyleSheet("color: #f08c8c;")
            return
        try:
            # The pipeline already computed coverage with the current TAC
            # limit; recomputing here walks the whole image a second time.
            stats = None
            if isinstance(self._notes, dict) and isinstance(self._notes.get("stats"), dict):
                stats = self._notes["stats"]
            if stats is None:
                cmyk = np.ascontiguousarray(image[:, :, :4])
                limit = float((self._params or {}).get("tac_limit", 3.2))
                stats = coverage_stats(cmyk, tac_limit=limit)
        except Exception as exc:
            traceback.print_exc()
            self.ink_numbers.setVisible(False)
            self.ink_hint.setText(f"无法统计油墨：{_err(exc)}")
            self.ink_hint.setStyleSheet("color: #f08c8c;")
            return
        if not isinstance(stats, dict):
            self.ink_numbers.setVisible(False)
            self.ink_hint.setText("无法统计油墨。")
            self.ink_hint.setStyleSheet("color: #f08c8c;")
            return
        means = _means_from_stats(stats)
        if means is None:
            self.ink_numbers.setVisible(False)
            keys = ", ".join(str(key) for key in stats.keys())
            self.ink_hint.setText(f"油墨统计里没有青品黄黑平均值。键：{keys}")
            self.ink_hint.setStyleSheet("color: #f08c8c;")
            return
        self._last_stats = stats
        for key in "CMYK":
            self._ink_values[key].setText(_percent(means.get(key)))
        self._ink_values["mean_tac"].setText(_percent(_stat(stats, "mean_tac", "tac_mean")))
        self._ink_values["max_tac"].setText(_percent(_stat(stats, "max_tac", "tac_max")))
        area = _stat(stats, "area_over_limit", "over_limit_area", "frac_over_limit")
        self._ink_values["over"].setText("—" if area is None else f"{area * 100:.2f}%")
        limit_pct = float((self._params or {}).get("tac_limit", 3.2)) * 100.0
        self.ink_hint.setText(f"以下为当前预览图的油墨覆盖。超限按总墨量 {limit_pct:.0f}% 计算。")
        self.ink_hint.setStyleSheet("color: #9a958c;")
        self.ink_numbers.setVisible(True)
        # Grey-axis balance (P1): CMY equality on near-neutral pixels.
        try:
            gb = gray_balance_stats(np.ascontiguousarray(image[:, :, :4]))
            if gb["count"]:
                spread = (gb["spread"] or 0.0) * 100.0
                self.gray_balance_label.setText(
                    f"灰平衡（{gb['count']} 个中性像素）：C {gb['c'] * 100:.1f}% · "
                    f"M {gb['m'] * 100:.1f}% · Y {gb['y'] * 100:.1f}% · 平均偏差 {spread:.1f}%"
                )
            else:
                self.gray_balance_label.setText("灰平衡：没有足够的中性灰像素可统计")
        except Exception:
            self.gray_balance_label.setText("灰平衡：统计失败")

    def _update_convert_note(self) -> None:
        lines = _note_lines(self._notes)
        if not lines:
            self.convert_note.setText("暂无色彩转换说明。")
            self.convert_note.setStyleSheet("color: #9a958c;")
            return
        self.convert_note.setText("\n".join(lines))
        if any("未按印刷标准" in line for line in lines):
            self.convert_note.setStyleSheet("color: #f08c8c;")
        else:
            self.convert_note.setStyleSheet("color: #e7e4de;")

    def _update_moire(self) -> None:
        if not self._params:
            self.moire_label.setText("打开文件后检查网角。")
            self.moire_label.setStyleSheet("color: #9a958c;")
            return
        names = self._processed_names or self._control_names
        try:
            warnings = moire_warnings(self._angles_for(list(names)))
        except Exception as exc:
            self.moire_label.setText(f"网角检查失败：{_err(exc)}")
            self.moire_label.setStyleSheet("color: #f08c8c;")
            return
        if warnings:
            self.moire_label.setText("\n".join(str(item) for item in warnings))
            self.moire_label.setStyleSheet("color: #f08c8c;")
        else:
            self.moire_label.setText("各通道网角间距足够，未发现明显撞网。")
            self.moire_label.setStyleSheet("color: #8fd0a8;")

    def _update_file_info(self) -> None:
        doc = self._doc
        image = self._image
        if doc is None:
            for label in self._info_values.values():
                label.setText("—")
            return
        self._info_values["path"].setText(doc.path or "—")
        self._info_values["path"].setToolTip(doc.path or "")
        if image is None:
            pages = max(0, int(doc.page_count or 0))
            self._info_values["kind"].setText(f"{doc.kind or '—'} · {pages} 页")
            for key in ("pixels", "page_size", "dpi", "mode", "icc", "render"):
                self._info_values[key].setText("—")
        else:
            page_no = int(image.page_index) + 1
            page_count = int(image.page_count or doc.page_count or 1)
            self._info_values["kind"].setText(f"{doc.kind or '—'} · 第 {page_no} / {page_count} 页")
            height, width = image.channels.shape[:2]
            pixel_text = f"{int(width)} × {int(height)}"
            if (doc.kind or "") == "pdf":
                pixel_text += "（预览）"
            self._info_values["pixels"].setText(pixel_text)
            sizes = doc.page_sizes or []
            if 0 <= int(image.page_index) < len(sizes) and sizes[int(image.page_index)] is not None:
                try:
                    box_w, box_h = sizes[int(image.page_index)]
                    self._info_values["page_size"].setText(f"{float(box_w):.1f} × {float(box_h):.1f} pt")
                except (TypeError, ValueError):
                    self._info_values["page_size"].setText("—")
            else:
                self._info_values["page_size"].setText("—")
            self._info_values["dpi"].setText(_dpi_text(image.dpi))
            mode = {"cmyk": "CMYK", "rgb": "RGB", "gray": "灰度"}.get(
                (image.color_mode or "").lower(), image.color_mode or "—"
            )
            self._info_values["mode"].setText(mode)
            self._info_values["icc"].setText("文件内有描述文件" if image.icc_profile else "未嵌入")
            meta = image.info if isinstance(image.info, dict) else {}
            render = meta.get("render")
            self._info_values["render"].setText(str(render) if render else "—")
        intent = doc.output_intent or "无"
        self._info_values["intent"].setText(str(intent))
        spots = [str(name) for name in (doc.spot_names or []) if str(name).strip()]
        if not spots and image is not None:
            spots = [
                str(name)
                for name in image.channel_names
                if str(name) not in {"C", "M", "Y", "K", "R", "G", "B", "Gray", "Grey"}
            ]
        self._info_values["spots"].setText("、".join(spots) if spots else "无")
        warnings = [str(item) for item in (doc.warnings or []) if str(item).strip()]
        if image is not None and isinstance(image.info, dict):
            extra = image.info.get("warnings") or []
            if isinstance(extra, str):
                extra = [extra]
            for item in extra:
                text = str(item).strip()
                if text and text not in warnings:
                    warnings.append(text)
        self._info_values["warnings"].setText("\n".join(warnings) if warnings else "无")

    def _update_profile_labels(self) -> None:
        self.source_profile_label.setText(self._profile_caption(self.source_profile_path))
        self.source_profile_label.setToolTip(self.source_profile_path or "")
        self.dest_profile_label.setText(self._profile_caption(self.dest_profile_path))
        self.dest_profile_label.setToolTip(self.dest_profile_path or "")
        # Persistent ICC warning in the toolbar (F4).
        has_dest = bool(self.dest_profile_path)
        self.icc_status.setText("✓ 印刷 ICC 已就绪" if has_dest else "⚠ 未导入印刷 ICC")
        self.icc_status.setObjectName("iccOk" if has_dest else "iccWarn")
        self.icc_status.setStyleSheet(
            "color: #8fd0a8;" if has_dest else "color: #f08c8c; font-weight: 600;"
        )

    def _profile_caption(self, path: str | None) -> str:
        if not path:
            return "未导入"
        for meta in self._profile_meta.values():
            if meta and meta.get("path") == path:
                text = Path(path).name
                if meta.get("description"):
                    text += f" · {meta['description']}"
                if meta.get("space"):
                    text += f"（{meta['space']} / {meta.get('class_name', '')}）"
                return text
        return Path(path).name

    def _update_status_mode(self) -> None:
        self.mode_label.setText(f"色彩 {self._status_mode()}")
        stats = self._last_stats or {}
        max_tac = _stat(stats, "max_tac", "tac_max") if stats else None
        over = _stat(stats, "area_over_limit") or 0.0
        if max_tac is None:
            self.tac_label.setText("最大总墨量 —")
            self.tac_label.setStyleSheet("")
        else:
            limit = float((self._params or {}).get("tac_limit", 3.2))
            flag = " ⚠超限" if over > 0 else ""
            self.tac_label.setText(f"最大总墨量 {max_tac * 100:.0f}% / 上限 {limit * 100:.0f}%{flag}")
            self.tac_label.setStyleSheet("color: #f08c8c;" if over > 0 else "")

    def _status_mode(self) -> str:
        mode = self._result_mode
        if mode == "cmyk" or (mode is None and self._processed is not None and int(self._processed.shape[-1]) >= 4):
            extra = 0
            if self._processed is not None and int(self._processed.shape[-1]) > 4:
                extra = int(self._processed.shape[-1]) - 4
            return "CMYK" if extra <= 0 else f"CMYK+{extra}"
        if mode == "rgb":
            return "RGB"
        if mode == "gray":
            return "灰度"
        if self._image is None:
            return "—"
        return {"cmyk": "CMYK", "rgb": "RGB", "gray": "灰度"}.get(
            (self._image.color_mode or "").lower(), self._image.color_mode or "—"
        )

    def _import_profile(self, kind: str) -> None:
        if not self._params:
            return
        title = "导入源描述文件" if kind == "source" else "导入印刷描述文件"
        path, _selected = QFileDialog.getOpenFileName(
            self, title, self._dialog_dir(), "ICC 描述文件 (*.icc *.icm)"
        )
        if not path:
            return
        try:
            data = Path(path).read_bytes()
        except OSError as exc:
            QMessageBox.critical(self, "无法导入", f"读不到描述文件。\n{_err(exc)}")
            return
        if not data:
            QMessageBox.warning(self, "无法导入", "这个描述文件是空的。")
            return
        info = inspect_icc(data)
        if not info["valid"]:
            QMessageBox.warning(self, "无法导入", f"这不是可用的 ICC 描述文件。\n{info['error']}")
            return
        if kind == "source":
            if info["space"] not in {"RGB", "GRAY", "CMYK"}:
                QMessageBox.warning(
                    self,
                    "无法导入",
                    f"源描述文件应为 RGB/灰度输入描述文件，或用于重新分色的 CMYK 描述文件；当前颜色空间为 {info['space']}（{info['class_name']}）。",
                )
                return
            self._params["source_profile"] = data
            self.source_profile_path = path
        else:
            if info["space"] != "CMYK":
                QMessageBox.warning(
                    self,
                    "无法导入",
                    f"印刷描述文件应为 CMYK 输出描述文件，当前颜色空间为 {info['space']}（{info['class_name']}）。",
                )
                return
            self._params["dest_profile"] = data
            self.dest_profile_path = path
        self._profile_meta[kind] = {
            "path": path,
            "file": Path(path).name,
            "md5": hashlib.md5(data).hexdigest(),
            "description": info["description"],
            "class": info["class"],
            "class_name": info["class_name"],
            "space": info["space"],
            "pcs": info["pcs"],
            "version": info["version"],
        }
        self._update_profile_labels()
        self._schedule()
        self._schedule_sharp()

    def _clear_profile(self, kind: str) -> None:
        if not self._params:
            return
        if kind == "source":
            self._params["source_profile"] = None
            self.source_profile_path = None
        else:
            self._params["dest_profile"] = None
            self.dest_profile_path = None
        self._profile_meta[kind] = None
        self._update_profile_labels()
        self._schedule()
        self._schedule_sharp()

    def _preflight_export(self) -> bool:
        """Check the common prepress blockers before writing a plate file.

        Returns False when the operator cancels after seeing the findings.
        Findings are advisory except for a missing CMYK result, which the
        export step itself already blocks.
        """

        issues: list[str] = []
        # Include preflight findings that would produce a bad plate.
        for finding in self._findings:
            if finding.severity in {"error", "warn"}:
                issues.append(f"[{finding.title}] {finding.detail} — {finding.suggestion}")
        params = self._params or {}
        dest = params.get("dest_profile")
        if not (isinstance(dest, (bytes, bytearray)) and dest):
            issues.append("未导入印刷 ICC：导出的 CMYK 数值不代表目标印刷条件（导出时会再次确认）")
        # TAC overflow is already reported by the preflight findings above.
        names = list(self._processed_names or [])
        if len(names) > 4:
            issues.append(f"含 {len(names) - 4} 个专色：确认导出为多通道 TIFF，并让印厂按 InkNames 出专色版")
        dpi = self._chosen_export_dpi()
        if dpi < 300:
            issues.append(f"导出分辨率 {dpi:.0f} dpi 低于常用的 300 dpi：细线和文字可能发虚")
        if not issues:
            return True
        text = "导出前检查发现以下情况：\n\n" + "\n".join(f"• {item}" for item in issues)
        text += "\n\n仍要继续导出吗？"
        answer = QMessageBox.question(
            self,
            "导出前检查",
            text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _can_export(self, image: WorkingImage, channels, info=None) -> bool:
        if not _is_cmyk_array(channels):
            return False
        if isinstance(info, dict) and info.get("color_mode"):
            return str(info.get("color_mode")).lower() == "cmyk"
        mode = (image.color_mode or "").lower()
        convert = True if self._params is None else bool(self._params.get("convert", True))
        if mode in {"cmyk", "gray"} or (mode == "rgb" and convert):
            return True
        names = [str(name).upper() for name in self._names_for(image, channels)[:4]]
        return names == ["C", "M", "Y", "K"]

    def _export_icc(self, image: WorkingImage) -> bytes | None:
        dest = None if self._params is None else self._params.get("dest_profile")
        if isinstance(dest, (bytes, bytearray)) and dest:
            return bytes(dest)
        if (image.color_mode or "").lower() == "cmyk" and image.icc_profile:
            return image.icc_profile
        return None

    def _export_tiff(self, _checked: bool = False) -> None:
        if self._busy or self._image is None or self._params is None:
            return
        source = self._image.source_path or (self._doc.path if self._doc else "")
        if not source:
            QMessageBox.warning(self, "无法导出", "当前图像没有源文件路径。")
            return
        suggestion = str(Path(source).with_suffix(".tif"))
        path, _selected = QFileDialog.getSaveFileName(self, "导出 TIFF", suggestion, "TIFF (*.tif *.tiff)")
        if not path:
            return
        if Path(path).suffix.lower() not in {".tif", ".tiff"}:
            path += ".tif"
        if Path(path).resolve() == Path(source).resolve():
            QMessageBox.warning(
                self,
                "无法导出",
                "导出路径与源文件相同。请换一个文件名，避免覆盖唯一的原始文件。",
            )
            return
        if not self._preflight_export():
            return
        self._busy = True
        wrote = False
        sidecar = str(Path(path).with_suffix(".json"))
        notes: list[str] = []
        try:
            self.statusBar().showMessage("正在按输出分辨率导出…")
            QApplication.processEvents()
            with _wait_cursor():
                export_dpi = self._chosen_export_dpi()
                full = self._load_export_image(source, int(self._image.page_index), export_dpi)
                channels, info = apply_pipeline(
                    full.channels,
                    list(full.channel_names),
                    full.color_mode,
                    self._params_for_engine(export_dpi),
                )
            if not self._can_export(full, channels, info):
                lines = ["当前结果不是四色以上的 CMYK，未写出文件。"]
                notes = _note_lines(info)
                if notes:
                    lines.append("")
                    lines.extend(notes)
                QMessageBox.warning(self, "无法导出", "\n".join(lines))
                return
            notes = _note_lines(info)
            if any("未按印刷标准" in line for line in notes):
                answer = QMessageBox.question(
                    self,
                    "未按印刷标准",
                    "当前转换没有使用印刷描述文件（未按印刷标准），导出的 CMYK 数值不代表目标印刷条件，也不会嵌入印刷描述文件。\n\n仍要导出吗？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            export_icc = self._export_icc(full)
            if export_icc is None:
                warning = "导出文件未嵌入 CMYK 描述文件，下游软件无法确定印刷条件"
                if warning not in notes:
                    notes.append(warning)
            names = self._result_names(full, channels, info if isinstance(info, dict) else {})
            with _wait_cursor():
                export_cmyk_tiff(channels, path, _dpi_tuple(full.dpi), export_icc, names)
            wrote = True
            if isinstance(info, dict):
                self._notes = info
                self._update_convert_note()
            verification = self._export_verification(path, full, channels, info, export_icc, notes)
            self._write_json(sidecar, notes, extra={"verification": verification})
        except Exception as exc:
            traceback.print_exc()
            if wrote:
                QMessageBox.warning(self, "参数未写出", f"TIFF 已保存，参数文件失败。\n{_err(exc)}")
            else:
                QMessageBox.critical(self, "无法导出", f"写出 TIFF 失败。\n{_err(exc)}")
            return
        finally:
            self._busy = False
            self.statusBar().clearMessage()
        self.statusBar().showMessage(f"已导出 {Path(path).name} 和 {Path(sidecar).name}", 8000)

    def _export_verification(self, path, full, channels, info, export_icc, notes) -> dict:
        """Facts about the written plate that can be checked after the fact."""

        result = {
            "file": Path(path).name,
            "dpi": list(_dpi_tuple(full.dpi)),
            "pixels": [int(channels.shape[1]), int(channels.shape[0])],
            "channels": int(channels.shape[-1]) if channels.ndim == 3 else 1,
            "icc_embedded": bool(export_icc),
            "notes": list(notes),
        }
        if export_icc:
            icc_info = inspect_icc(export_icc)
            result["icc_description"] = icc_info.get("description") or ""
            result["icc_space"] = icc_info.get("space") or ""
            result["icc_md5"] = hashlib.md5(bytes(export_icc)).hexdigest()
        stats = info.get("stats") if isinstance(info, dict) else None
        if isinstance(stats, dict):
            for key in ("mean_tac", "max_tac", "area_over_limit", "area_over_300"):
                if stats.get(key) is not None:
                    result[key] = float(stats[key])
            result["ink_coverage"] = {
                key: float(stats[key]) for key in "CMYK" if stats.get(key) is not None
            }
        delta = info.get("delta_e") if isinstance(info, dict) else None
        if isinstance(delta, dict):
            result["delta_e"] = {key: value for key, value in delta.items() if value is not None}
        result["preflight"] = {
            "errors": sum(1 for f in self._findings if f.severity == "error"),
            "warnings": sum(1 for f in self._findings if f.severity == "warn"),
            "findings": [f.as_dict() for f in self._findings],
        }
        return _plain(result)

    def _embedded_profile_record(self) -> dict | None:
        image = self._image
        if image is None or not image.icc_profile:
            return None
        info = inspect_icc(image.icc_profile)
        return {
            "md5": hashlib.md5(bytes(image.icc_profile)).hexdigest(),
            "description": info.get("description") or "",
            "space": info.get("space") or "",
            "class_name": info.get("class_name") or "",
            "version": info.get("version") or "",
            "valid": bool(info.get("valid")),
            "error": info.get("error") or "",
            "role": "source" if (image.color_mode or "").lower() == "rgb" else "output",
        }

    def _export_params(self, _checked: bool = False) -> None:
        if self._busy or self._image is None or self._params is None:
            return
        suggestion = "moheng.json"
        if self._image.source_path:
            suggestion = str(Path(self._image.source_path).with_suffix(".json"))
        path, _selected = QFileDialog.getSaveFileName(self, "导出参数", suggestion, "JSON (*.json)")
        if not path:
            return
        if Path(path).suffix.lower() != ".json":
            path += ".json"
        try:
            self._write_json(path, _note_lines(self._notes))
        except Exception as exc:
            traceback.print_exc()
            QMessageBox.critical(self, "无法导出参数", f"写出参数失败。\n{_err(exc)}")
            return
        self.statusBar().showMessage(f"已导出参数 {Path(path).name}", 8000)

    def _job_record(self, notes: list[str] | None = None, extra: dict | None = None) -> dict:
        params = self._params or {}
        image = self._image
        record = {
            "source_path": image.source_path if image is not None else (self._doc.path if self._doc else None),
            "page_index": int(image.page_index) if image is not None else None,
            "source_profile_path": self.source_profile_path,
            "dest_profile_path": self.dest_profile_path,
            "profiles": {
                "source": self._profile_meta.get("source"),
                "dest": self._profile_meta.get("dest"),
                "embedded_in_file": self._embedded_profile_record(),
            },
            "soft_proof": bool(self.soft_proof.isChecked()) if hasattr(self, "soft_proof") else None,
            "paper_simulation": bool(self.paper_sim.isChecked()) if hasattr(self, "paper_sim") else None,
            "reseparate": bool(params.get("reseparate", False)),
            "convert": bool(params.get("convert", True)),
            "intent": params.get("intent"),
            "black_point_compensation": bool(params.get("black_point_compensation", True)),
            "curves": params.get("curves") or {},
            "tvi": params.get("tvi") or {},
            "gcr_strength": float(params.get("gcr_strength", 0.0)),
            "gcr_black_start": float(params.get("gcr_black_start", 0.0)),
            "gcr_black_width": float(params.get("gcr_black_width", 1.0)),
            "tac_limit": float(params.get("tac_limit", 3.2)),
            "use_gray_axis": bool(params.get("use_gray_axis", True)),
            "screen_system": params.get("screen_system") or "classic",
            "screen_lpi": float(params.get("screen_lpi", 150.0)),
            "screen_dot": params.get("screen_dot"),
            "screen_plate_dpi": params.get("screen_plate_dpi"),
            "screen_feature_um": params.get("screen_feature_um"),
            "screen_angles": params.get("screen_angles") or {},
            "screen_assignment": params.get("screen_assignment") or {},
            "spot_angle_cycle": params.get("spot_angle_cycle") or [],
            "screen_object_policy": params.get("screen_object_policy") or "ignore",
            "screen_optimize_step": bool(params.get("screen_optimize_step", True)),
            "screen_frequency_policy": params.get("screen_frequency_policy") or "override",
            "trap_mm": float(params.get("trap_mm") or 0.0),
            "trap_direction": params.get("trap_direction") or "spread",
            "trap_channels": list(params.get("trap_channels") or []),
            "view_dpi": float(self._view_dpi),
            "export_dpi": self._export_dpi_choice,
        }
        if image is not None:
            dx, dy = _dpi_tuple(image.dpi)
            record["dpi"] = [dx, dy]
        if notes is not None:
            record["pipeline_notes"] = list(notes)
        record["preflight"] = [f.as_dict() for f in self._findings]
        if isinstance(extra, dict):
            record.update(extra)
        return _plain(record)

    def _archive_job(self, path: str, record: dict) -> None:
        """Keep a lightweight local history of exported jobs (P1)."""

        try:
            settings = self._preset_settings()
            jobs = list(settings.value("moheng/job_history", []) or [])
            verification = record.get("verification") if isinstance(record.get("verification"), dict) else {}
            stats = verification or record
            jobs.insert(
                0,
                {
                    "time": time.strftime("%Y-%m-%d %H:%M"),
                    "file": path,
                    "source": str(self._image.source_path) if self._image else "",
                    "dpi": record.get("dpi") or stats.get("dpi"),
                    "max_tac": stats.get("max_tac"),
                    "preflight_warnings": sum(1 for f in self._findings if f.severity == "warn"),
                },
            )
            settings.setValue("moheng/job_history", jobs[:20])
        except Exception:
            pass

    def _write_json(self, path: str, notes: list[str] | None = None, extra: dict | None = None) -> None:
        record = self._job_record(notes, extra)
        payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        destination = Path(path)
        temp = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
        try:
            temp.write_text(payload, encoding="utf-8")
            os.replace(temp, destination)
            self._archive_job(str(destination), record)
        except Exception:
            try:
                temp.unlink(missing_ok=True)
            except Exception:
                pass
            raise
