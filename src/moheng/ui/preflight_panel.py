"""Preflight results panel: grouped findings with a summary line."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from moheng.engine.preflight import Finding, sort_findings

_SEVERITY_LABEL = {"error": "错误", "warn": "警告", "info": "提示"}
_SEVERITY_COLOR = {"error": "#f08c8c", "warn": "#f0c674", "info": "#9a958c"}


class _FindingCard(QFrame):
    def __init__(self, finding: Finding, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("findingCard")
        self.finding = finding
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 7)
        layout.setSpacing(3)
        head = QLabel(f"{_SEVERITY_LABEL.get(finding.severity, finding.severity)} · {finding.title}")
        head.setStyleSheet(f"color: {_SEVERITY_COLOR.get(finding.severity, '#9a958c')}; font-weight: 600;")
        head.setWordWrap(True)
        detail = QLabel(finding.detail)
        detail.setWordWrap(True)
        detail.setObjectName("hint")
        suggestion = QLabel(f"建议：{finding.suggestion}")
        suggestion.setWordWrap(True)
        suggestion.setObjectName("hint")
        layout.addWidget(head)
        layout.addWidget(detail)
        layout.addWidget(suggestion)


class PreflightPanel(QWidget):
    """Shows preflight findings and emits a summary string."""

    summary_changed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._findings: list[Finding] = []
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)
        self.summary = QLabel("尚未预检")
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        self.rerun = QPushButton("重新预检")
        root.addWidget(self.rerun)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.container = QWidget()
        self.list_layout = QVBoxLayout(self.container)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(6)
        self.list_layout.addStretch(1)
        self.scroll.setWidget(self.container)
        root.addWidget(self.scroll, 1)

    def set_findings(self, findings: list[Finding]) -> None:
        self._findings = sort_findings(list(findings))
        while self.list_layout.count() > 1:
            item = self.list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        errors = sum(1 for f in self._findings if f.severity == "error")
        warns = sum(1 for f in self._findings if f.severity == "warn")
        infos = sum(1 for f in self._findings if f.severity == "info")
        if not self._findings:
            self.summary.setText("✓ 预检通过，没有发现问题")
            self.summary.setStyleSheet("color: #8fd0a8; font-weight: 600;")
        else:
            self.summary.setText(f"预检：{errors} 错误 · {warns} 警告 · {infos} 提示")
            self.summary.setStyleSheet(
                f"color: {_SEVERITY_COLOR['error'] if errors else _SEVERITY_COLOR['warn']}; font-weight: 600;"
            )
        for finding in self._findings:
            self.list_layout.insertWidget(self.list_layout.count() - 1, _FindingCard(finding))
        self.summary_changed.emit(self.summary.text())

    def findings(self) -> list[Finding]:
        return list(self._findings)


__all__ = ["PreflightPanel"]
