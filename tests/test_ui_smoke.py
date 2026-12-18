"""Offscreen smoke test for the 墨衡 main window."""

import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from PySide6.QtWidgets import QApplication, QTabWidget, QToolBox

from moheng.ui.main_window import MainWindow, _OPEN_FILTERS


def _panel_titles(window) -> list[str]:
    titles: list[str] = []
    for box in window.findChildren(QToolBox):
        titles.extend(box.itemText(index) for index in range(box.count()))
    for tabs in window.findChildren(QTabWidget):
        titles.extend(tabs.tabText(index) for index in range(tabs.count()))
    return titles


def test_main_window_smoke():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        assert "墨衡" in window.windowTitle()
        titles = _panel_titles(window)
        blob = "\n".join(titles)
        assert "油墨" in blob
        assert "曲线" in blob
        assert "陷印" in blob
        assert "加网" in blob
        assert "印刷补偿" in blob
        window._file_dpi = 72.0
        window._apply_export_dpi_text("450")
        assert window._chosen_export_dpi() == 450
        window._apply_export_dpi_text("400")
        assert window._chosen_export_dpi() == 400
        window._apply_export_dpi_text(window.export_dpi_combo.itemText(0))
        assert window._chosen_export_dpi() == 300
        params = {}
        window.screen_panel.write(params)
        assert params["screen_system"] == "classic"
        assert params["screen_dot"] == "round-square"
        assert params["screen_plate_dpi"] == 2540
        assert params["screen_lpi"] == 150
        assert params["screen_feature_um"] == 14
        assert params["screen_angles"]["C"] == 165
        assert params["screen_angles"]["M"] == 45
        assert params["screen_angles"]["Y"] == 0
        assert params["screen_angles"]["K"] == 105
        assert params["spot_angle_cycle"] == [165.0, 45.0]
        assert params["screen_object_policy"] == "ignore"
        assert params["screen_frequency_policy"] == "override"
        assert params["screen_optimize_step"] is True
        assert "165.0" in window.screen_panel._rows["C"]["degree"].text()
        window.curve_editor.set_points([(0.0, 0.0), (1.0, 1.0)])
        window.curve_editor.apply_percent(25.0, 90.0)
        curve = window.curve_editor.points()
        assert curve[0] == (0.0, 0.0)
        assert curve[-1] == (1.0, 1.0)
        assert all(right[1] + 1e-9 >= left[1] for left, right in zip(curve, curve[1:]))
        filters = " ".join(_OPEN_FILTERS).lower()
        for ext in (".pdf", ".tif", ".tiff", ".psd", ".jpg", ".jpeg", ".png"):
            assert ext in filters
    finally:
        window.close()
        app.processEvents()
