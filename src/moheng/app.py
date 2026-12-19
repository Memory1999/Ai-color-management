"""Start the 墨衡 desktop application."""

from __future__ import annotations

import sys

from PySide6.QtCore import QEvent, QSettings, QTimer
from PySide6.QtWidgets import QApplication


class MohengApplication(QApplication):
    """Qt application that accepts files opened from Finder."""

    def __init__(self, argv: list[str]) -> None:
        super().__init__(argv)
        self._window = None
        self._pending: list[str] = []

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.FileOpen:
            path = event.file()
            if path:
                window = self._window
                if window is None:
                    self._pending.append(path)
                else:
                    window.open_external(path)
            return True
        return super().event(event)


def run() -> int:
    app = QApplication.instance()
    if app is None:
        app = MohengApplication(sys.argv)
    app.setApplicationName("墨衡")
    app.setApplicationDisplayName("墨衡")
    app.setOrganizationName("Moheng")

    from moheng.ui.main_window import MainWindow

    window = MainWindow()
    if isinstance(app, MohengApplication):
        app._window = window
    window.show()
    _bring_forward(window)
    # First-run wizard (F1): offer the three-question paper setup once.
    settings = QSettings()
    if not settings.value("moheng/first_run_done", False, type=bool):
        def _offer_wizard() -> None:
            window._show_first_run()
            settings.setValue("moheng/first_run_done", True)

        QTimer.singleShot(400, _offer_wizard)
    if isinstance(app, MohengApplication):
        pending = list(app._pending)
        app._pending.clear()
        for path in pending:
            window.open_external(path)
    return int(app.exec())


def _bring_forward(window) -> None:
    window.raise_()
    window.activateWindow()
    if sys.platform != "darwin":
        return
    try:
        from AppKit import NSApplication, NSApplicationActivationPolicyRegular

        native = NSApplication.sharedApplication()
        native.setActivationPolicy_(NSApplicationActivationPolicyRegular)
        native.activateIgnoringOtherApps_(True)
    except Exception:
        return
