"""Floating panel that records multiple CMYK/spot colour samples.

Command+click on the preview (ControlModifier on macOS) adds a sample. The
panel stays on top so the operator can compare several points against a
contract proof, then clear them for the next set.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)


class SamplePanel(QDialog):
    """Non-modal, movable, closable, always-on-top list of sampled ink values."""

    def __init__(self, parent=None) -> None:
        # A QDialog gets a real title bar, dragging and a close button. The
        # previous QWidget child had none and sat glued to the main window.
        super().__init__(parent)
        self.setWindowTitle("取样点")
        self.setObjectName("samplePanel")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.resize(560, 300)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["# / 坐标", "分色值", "总墨量"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table)
        self.clear_button = QPushButton("清空全部")
        self.clear_button.clicked.connect(self.clear)
        layout.addWidget(self.clear_button, alignment=Qt.AlignmentFlag.AlignRight)
        self._samples: list[tuple[int, int, list[str], str]] = []

    def add_sample(self, col: int, row: int, parts: list[str], tac: str) -> None:
        self._samples.append((int(col), int(row), list(parts), str(tac)))
        index = len(self._samples) - 1
        self.table.insertRow(index)
        self.table.setItem(index, 0, QTableWidgetItem(f"{index + 1} · ({col},{row})"))
        self.table.setItem(index, 1, QTableWidgetItem("  ".join(parts)))
        self.table.setItem(index, 2, QTableWidgetItem(tac))
        self.table.scrollToBottom()

    def clear(self) -> None:
        self._samples.clear()
        self.table.setRowCount(0)

    def count(self) -> int:
        return len(self._samples)


__all__ = ["SamplePanel"]
