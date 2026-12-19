"""Zoomable preview of an RGB uint8 image, with a sharp overlay and a dot loupe."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsTextItem,
    QGraphicsView,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
)


def measure_mm_degrees(x1: float, y1: float, x2: float, y2: float, mm_per_px: float):
    """Length in mm and angle in degrees for a ruler drag in scene pixels.

    The angle follows Qt's convention: 0° to the right, positive
    counter-clockwise, folded into (-180, 180] for a readable readout.
    """

    dx = float(x2) - float(x1)
    dy = float(y2) - float(y1)
    length = (dx * dx + dy * dy) ** 0.5 * float(mm_per_px)
    angle = float(np.degrees(np.arctan2(-dy, dx)))
    if angle > 180.0:
        angle -= 360.0
    return float(length), float(angle)


def ndarray_to_qimage(array) -> QImage:
    """Copy an RGB uint8 array into a QImage that owns its buffer."""
    arr = np.asarray(array)
    if arr.size == 0:
        return QImage()
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[-1] >= 4:
        arr = arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"无法显示形状 {getattr(arr, 'shape', None)}")
    if np.issubdtype(arr.dtype, np.floating):
        peak = float(np.nanmax(arr)) if arr.size else 0.0
        if peak <= 1.5:
            arr = arr * 255.0
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    else:
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    height, width, _channels = arr.shape
    image = QImage(arr.data, width, height, width * 3, QImage.Format.Format_RGB888)
    return image.copy()


class _Loupe(QFrame):
    """Magnifier drawn in viewport coordinates. Mouse events pass through it."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("loupe")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setStyleSheet(
            "QFrame#loupe { background: #1b1b1e; border: 1px solid #5b9bd5; border-radius: 4px; }"
            "QLabel { color: #f4f2ed; background: transparent; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 6)
        layout.setSpacing(4)
        self.caption = QLabel("网点")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.image = QLabel()
        self.image.setFixedSize(200, 200)
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.caption)
        layout.addWidget(self.image)
        self.hide()


class _Magnifier(QFrame):
    """Acrobat-style local magnifier: a crop of the current view, enlarged.

    Unlike the dot loupe this shows the actual on-screen pixels around the
    cursor, so it works in every view mode (composite, separation, TAC).
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("magnifier")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setStyleSheet(
            "QFrame#magnifier { background: #1b1b1e; border: 2px solid #5b9bd5; "
            "border-radius: 4px; }"
            "QLabel { color: #f4f2ed; background: transparent; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 6)
        layout.setSpacing(4)
        self.caption = QLabel("放大镜 4×")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.image = QLabel()
        self.image.setFixedSize(220, 220)
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.caption)
        layout.addWidget(self.image)
        self.hide()


class PreviewView(QGraphicsView):
    """Wheel zooms around the cursor. Drag pans. zoom_changed reports the scale."""

    zoom_changed = Signal(float)
    view_changed = Signal()
    # scene x, scene y, viewport x, viewport y
    pointer_moved = Signal(float, float, float, float)
    pointer_left = Signal()
    # scene x, scene y - fired on Ctrl+click to lock/unlock the pixel probe
    probe_clicked = Signal(float, float)
    # (length_mm, angle_deg) after a measurement drag, for the status bar
    measured = Signal(float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        scene = QGraphicsScene(self)
        self.setScene(scene)
        self._pix = QGraphicsPixmapItem()
        self._pix.setVisible(False)
        # Nearest-neighbour keeps plate pixels crisp when zoomed in; a bicubic
        # upscale made the base image look soft before the sharp overlay arrived.
        self._pix.setTransformationMode(Qt.TransformationMode.FastTransformation)
        scene.addItem(self._pix)
        self._overlay = QGraphicsPixmapItem()
        self._overlay.setVisible(False)
        self._overlay.setZValue(2)
        scene.addItem(self._overlay)
        self._text = scene.addText("")
        self._text.setDefaultTextColor(QColor("#f3f1ec"))
        font = self.font()
        font.setPixelSize(14)
        self._text.setFont(font)
        self._text.setVisible(False)
        self._zoom = 1.0
        self._needs_fit = False
        canvas = QColor("#3a3a3a")
        self.setBackgroundBrush(canvas)
        scene.setBackgroundBrush(canvas)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(240, 240)
        self.setFocusPolicy(Qt.FocusPolicy.WheelFocus)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self._loupe = _Loupe(self.viewport())
        self._magnifier = _Magnifier(self.viewport())
        self._magnifier_enabled = False
        self._magnifier_factor = 4.0
        # Ruler: press to set the first point, drag to the second, release to
        # keep the reading. mm_per_px is set from the page size by the window.
        self._measure_mode = False
        self._mm_per_px = 25.4 / 300.0
        self._measure_start: QPointF | None = None
        self._measure_line = QGraphicsLineItem()
        pen = QPen(QColor("#f0c674"))
        pen.setWidthF(2.0)
        self._measure_line.setPen(pen)
        self._measure_line.setZValue(5)
        self._measure_line.setVisible(False)
        scene.addItem(self._measure_line)
        self._measure_text = QGraphicsTextItem()
        self._measure_text.setDefaultTextColor(QColor("#f0c674"))
        self._measure_text.setZValue(6)
        self._measure_text.setVisible(False)
        scene.addItem(self._measure_text)
        self.horizontalScrollBar().valueChanged.connect(self._emit_view_changed)
        self.verticalScrollBar().valueChanged.connect(self._emit_view_changed)

    def set_measure_mode(self, enabled: bool) -> None:
        """Turn the ruler on. In measure mode drags draw a line instead of panning."""

        self._measure_mode = bool(enabled)
        self.setDragMode(
            QGraphicsView.DragMode.NoDrag if self._measure_mode else QGraphicsView.DragMode.ScrollHandDrag
        )
        if not self._measure_mode:
            self.clear_measurement()

    def set_mm_per_pixel(self, mm_per_px: float) -> None:
        try:
            value = float(mm_per_px)
            if value > 0:
                self._mm_per_px = value
        except (TypeError, ValueError):
            pass

    def clear_measurement(self) -> None:
        self._measure_start = None
        self._measure_line.setVisible(False)
        self._measure_text.setVisible(False)

    def _update_measurement(self, end: QPointF) -> None:
        if self._measure_start is None:
            return
        line = QLineF(self._measure_start, end)
        length_mm, angle = measure_mm_degrees(
            self._measure_start.x(), self._measure_start.y(), end.x(), end.y(), self._mm_per_px
        )
        self._measure_line.setLine(line)
        self._measure_line.setVisible(True)
        text = f"{length_mm:.2f} mm  {angle:.1f}°"
        self._measure_text.setPlainText(text)
        self._measure_text.setPos(end + QPointF(8, -20))
        self._measure_text.setVisible(True)
        self.measured.emit(float(length_mm), float(angle))

    def zoom(self) -> float:
        return float(self.transform().m11() or self._zoom or 1.0)

    def image_pixel_size(self) -> tuple[int, int] | None:
        if not self._pix.isVisible() or self._pix.pixmap().isNull():
            return None
        pix = self._pix.pixmap()
        return int(pix.width()), int(pix.height())

    def visible_image_rect(self) -> QRectF | None:
        """Visible part of the base image, in scene pixels (the base raster)."""

        if not self._pix.isVisible() or self._pix.pixmap().isNull():
            return None
        visible = self.mapToScene(self.viewport().rect()).boundingRect()
        image = self._pix.sceneBoundingRect()
        rect = visible.intersected(image)
        if rect.isEmpty() or rect.width() < 1 or rect.height() < 1:
            return None
        return rect

    def set_message(self, text: str) -> None:
        self.clear_sharp_overlay()
        self.hide_loupe()
        self._pix.setVisible(False)
        self._text.setPlainText(text)
        self._text.setVisible(True)
        bounds = self._text.boundingRect().adjusted(-16, -16, 16, 16)
        self.scene().setSceneRect(bounds)
        self.resetTransform()
        self._zoom = 1.0
        self._needs_fit = False
        self.centerOn(self._text)
        self.zoom_changed.emit(self._zoom)

    def set_image(self, rgb, *, fit: bool = False) -> None:
        image = ndarray_to_qimage(rgb)
        if image.isNull():
            self.set_message("没有可显示的图像")
            return
        self.clear_sharp_overlay()
        self._pix.setPixmap(QPixmap.fromImage(image))
        self._pix.setVisible(True)
        self._refresh_transformation()
        self._text.setVisible(False)
        self.scene().setSceneRect(self._pix.boundingRect())
        if fit:
            self._needs_fit = True
            self._fit_if_possible()

    def clear_sharp_overlay(self) -> None:
        self._overlay.setVisible(False)
        self._overlay.setPixmap(QPixmap())

    def set_sharp_overlay(self, rgb, scene_rect: QRectF, *, nearest: bool = False) -> None:
        """Place a crop so its pixels cover ``scene_rect``.

        The view transform is left alone. The item is scaled by the inverse of
        the extra resolution, which puts those pixels 1:1 on screen when the
        crop was rendered at ``base_dpi * zoom``.
        """

        if scene_rect is None or scene_rect.width() < 1 or scene_rect.height() < 1:
            self.clear_sharp_overlay()
            return
        image = ndarray_to_qimage(rgb)
        if image.isNull():
            self.clear_sharp_overlay()
            return
        # Keep the crop crisp at or above 1:1. Only smooth when shrinking.
        crisp = nearest or self._zoom >= 0.98
        self._overlay.setTransformationMode(
            Qt.TransformationMode.FastTransformation
            if crisp
            else Qt.TransformationMode.SmoothTransformation
        )
        pixmap = QPixmap.fromImage(image)
        self._overlay.setPixmap(pixmap)
        self._overlay.setPos(scene_rect.topLeft())
        sx = scene_rect.width() / max(1, pixmap.width())
        sy = scene_rect.height() / max(1, pixmap.height())
        self._overlay.setTransform(QTransform.fromScale(sx, sy))
        self._overlay.setVisible(True)

    def set_magnifier_enabled(self, enabled: bool) -> None:
        self._magnifier_enabled = bool(enabled)
        if not self._magnifier_enabled:
            self._magnifier.hide()

    def set_magnifier_factor(self, factor: float) -> None:
        try:
            value = float(factor)
            if 2.0 <= value <= 8.0:
                self._magnifier_factor = value
                self._magnifier.caption.setText(f"放大镜 {value:.0f}×")
        except (TypeError, ValueError):
            pass

    def show_magnifier(self, viewport_x: float, viewport_y: float) -> None:
        """Enlarge the pixels around the cursor from the current viewport."""

        if not self._magnifier_enabled or not self._pix.isVisible():
            self._magnifier.hide()
            return
        try:
            shot = self.viewport().grab().toImage()
            if shot.isNull():
                return
            side = int(round(220 / self._magnifier_factor))
            side = max(16, min(side, shot.width(), shot.height()))
            cx = int(viewport_x)
            cy = int(viewport_y)
            x0 = min(max(0, cx - side // 2), max(0, shot.width() - side))
            y0 = min(max(0, cy - side // 2), max(0, shot.height() - side))
            crop = shot.copy(x0, y0, side, side)
            enlarged = crop.scaled(
                220,
                220,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            self._magnifier.image.setPixmap(QPixmap.fromImage(enlarged))
            self._magnifier.adjustSize()
            self._place_widget(self._magnifier, viewport_x, viewport_y)
            self._magnifier.show()
            self._magnifier.raise_()
        except Exception:
            self._magnifier.hide()

    def hide_magnifier(self) -> None:
        self._magnifier.hide()

    def show_loupe(self, rgb, text: str, viewport_x: float, viewport_y: float) -> None:
        image = ndarray_to_qimage(rgb)
        if image.isNull():
            self.hide_loupe()
            return
        pixmap = QPixmap.fromImage(image)
        if pixmap.width() != 200 or pixmap.height() != 200:
            pixmap = pixmap.scaled(
                200,
                200,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        self._loupe.image.setPixmap(pixmap)
        self._loupe.caption.setText(text or "网点")
        self._loupe.adjustSize()
        self._place_loupe(viewport_x, viewport_y)
        self._loupe.show()
        self._loupe.raise_()

    def hide_loupe(self) -> None:
        # Hide unconditionally: isVisible() is False while the parent window
        # is hidden, which used to leave the loupe marked shown and let an
        # empty white loupe reappear on paper-white areas.
        self._loupe.hide()

    def fit_image(self) -> None:
        if not self._pix.isVisible() or self._pix.pixmap().isNull():
            return
        self._needs_fit = True
        self._fit_if_possible()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._needs_fit:
            self._fit_if_possible()
        self._emit_view_changed()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._needs_fit:
            self._fit_if_possible()

    def wheelEvent(self, event) -> None:
        if not self._pix.isVisible() or self._pix.pixmap().isNull():
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        current = self.transform().m11() or 1.0
        target = min(32.0, max(0.05, current * factor))
        applied = target / current
        self.scale(applied, applied)
        self._zoom = self.transform().m11() or target
        self._refresh_transformation()
        self.zoom_changed.emit(self._zoom)
        self._emit_view_changed()
        event.accept()

    def mousePressEvent(self, event) -> None:
        if self._measure_mode and event.button() == Qt.MouseButton.LeftButton:
            self._measure_start = self.mapToScene(event.position().toPoint())
            self._update_measurement(self._measure_start)
            event.accept()
            return
        # Ctrl+click locks the pixel readout; plain drags still pan the view.
        if (
            event.button() == Qt.MouseButton.LeftButton
            and event.modifiers() & Qt.KeyboardModifier.ControlModifier
            and self._pix.isVisible()
        ):
            point = self.mapToScene(event.position().toPoint())
            self.probe_clicked.emit(float(point.x()), float(point.y()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._measure_mode and self._measure_start is not None:
            self._update_measurement(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._measure_mode and event.button() == Qt.MouseButton.LeftButton:
            if self._measure_start is not None:
                self._update_measurement(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _refresh_transformation(self) -> None:
        """Switch to smooth scaling only when shrinking the image."""

        mode = (
            Qt.TransformationMode.SmoothTransformation
            if self._zoom < 0.98
            else Qt.TransformationMode.FastTransformation
        )
        self._pix.setTransformationMode(mode)
        if self._overlay.isVisible():
            self._overlay.setTransformationMode(mode)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.fit_image()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def viewportEvent(self, event):
        etype = event.type()
        if etype == QEvent.Type.MouseMove and self._pix.isVisible():
            pos = event.position()
            point = pos.toPoint()
            scene = self.mapToScene(point)
            self.pointer_moved.emit(float(scene.x()), float(scene.y()), float(point.x()), float(point.y()))
            if self._magnifier_enabled:
                self.show_magnifier(float(point.x()), float(point.y()))
        elif etype == QEvent.Type.Leave:
            self.pointer_left.emit()
            self.hide_magnifier()
        return super().viewportEvent(event)

    def _fit_if_possible(self) -> None:
        if not self._needs_fit or not self._pix.isVisible():
            return
        if self.viewport().width() < 40 or self.viewport().height() < 40:
            return
        self.resetTransform()
        self.fitInView(self._pix, Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom = self.transform().m11() or 1.0
        self._needs_fit = False
        self.zoom_changed.emit(self._zoom)
        self._emit_view_changed()

    def _emit_view_changed(self, *_args) -> None:
        self.view_changed.emit()

    def _place_widget(self, widget, viewport_x: float, viewport_y: float) -> None:
        width = widget.sizeHint().width()
        height = widget.sizeHint().height()
        view_w = self.viewport().width()
        view_h = self.viewport().height()
        x = int(viewport_x) + 18
        y = int(viewport_y) + 18
        if x + width > view_w - 4:
            x = int(viewport_x) - width - 18
        if y + height > view_h - 4:
            y = int(viewport_y) - height - 18
        x = max(4, min(x, max(4, view_w - width - 4)))
        y = max(4, min(y, max(4, view_h - height - 4)))
        widget.move(x, y)
        widget.resize(width, height)

    def _place_loupe(self, viewport_x: float, viewport_y: float) -> None:
        self._place_widget(self._loupe, viewport_x, viewport_y)
