"""Square curve editor. Endpoints stay fixed at (0, 0) and (1, 1)."""

from __future__ import annotations

import math
import time

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal

from moheng.engine.curves import place_curve_point
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget


def _project(pos: QPointF, start: QPointF, end: QPointF) -> tuple[QPointF, float, float]:
    dx = end.x() - start.x()
    dy = end.y() - start.y()
    length2 = dx * dx + dy * dy
    if length2 <= 1e-6:
        return start, math.hypot(pos.x() - start.x(), pos.y() - start.y()), 0.0
    t = ((pos.x() - start.x()) * dx + (pos.y() - start.y()) * dy) / length2
    t = min(1.0, max(0.0, t))
    point = QPointF(start.x() + t * dx, start.y() + t * dy)
    return point, math.hypot(pos.x() - point.x(), pos.y() - point.y()), t


class CurveEditor(QWidget):
    """Plot control points in 0..1 and emit points_changed after an edit."""

    points_changed = Signal(object)
    selection_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(260, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setToolTip("双击曲线添加控制点，右键删除。两端点固定在 0 和 1。")
        self._points: list[tuple[float, float]] = [(0.0, 0.0), (1.0, 1.0)]
        self._drag: int | None = None
        self._selected: int | None = None
        self._grabbed = False
        self._last_delete = 0.0
        self._hover: QPointF | None = None  # PS-style hover readout

    def sizeHint(self) -> QSize:
        return QSize(280, 280)

    def minimumSizeHint(self) -> QSize:
        return QSize(260, 260)

    def points(self) -> list[tuple[float, float]]:
        return [(float(x), float(y)) for x, y in self._points]

    def set_points(self, points) -> None:
        """Replace points without emitting. Endpoints are forced to the corners."""
        cleaned: list[tuple[float, float]] = []
        for pair in points or []:
            try:
                x = float(pair[0])
                y = float(pair[1])
            except (TypeError, ValueError, IndexError):
                continue
            if x <= 0.0 or x >= 1.0:
                continue
            cleaned.append((min(1.0, max(0.0, x)), min(1.0, max(0.0, y))))
        cleaned.sort(key=lambda item: item[0])
        deduped: list[tuple[float, float]] = []
        for x, y in cleaned:
            if deduped and abs(deduped[-1][0] - x) < 1e-4:
                continue
            deduped.append((x, y))
        self._points = [(0.0, 0.0), *deduped, (1.0, 1.0)]
        self._selected = None
        self._end_drag(emit=False)
        self.update()
        self.selection_changed.emit(None)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#faf9f6"))
        rect = self._plot_rect()
        painter.setPen(QPen(QColor("#d9d3c8"), 1))
        painter.setBrush(QColor("#ffffff"))
        painter.drawRect(rect)

        for step in (0.25, 0.5, 0.75):
            color = QColor("#c8c1b6") if abs(step - 0.5) < 1e-6 else QColor("#eeeae4")
            painter.setPen(QPen(color, 1))
            painter.drawLine(self._to_px(step, 0.0), self._to_px(step, 1.0))
            painter.drawLine(self._to_px(0.0, step), self._to_px(1.0, step))

        painter.setPen(QPen(QColor("#e4ddd2"), 1, Qt.PenStyle.DashLine))
        painter.drawLine(self._to_px(0.0, 0.0), self._to_px(1.0, 1.0))

        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        painter.setPen(QColor("#8a847a"))
        for value, label in ((0.0, "0"), (0.5, "50"), (1.0, "100")):
            point = self._to_px(0.0, value)
            painter.drawText(
                QRectF(2, point.y() - 8, max(8.0, rect.left() - 6), 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                label,
            )

        path = QPainterPath()
        path.moveTo(self._to_px(*self._points[0]))
        for point in self._points[1:]:
            path.lineTo(self._to_px(*point))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#1f4b6e"), 2))
        painter.drawPath(path)

        for index, point in enumerate(self._points):
            center = self._to_px(*point)
            endpoint = index == 0 or index == len(self._points) - 1
            if endpoint:
                painter.setBrush(QColor("#8d877e"))
                painter.setPen(QPen(QColor("#ffffff"), 1.2))
                painter.drawRect(QRectF(center.x() - 3.5, center.y() - 3.5, 7, 7))
            else:
                chosen = index == self._drag or index == self._selected
                painter.setBrush(QColor("#c2410c") if chosen else QColor("#1f4b6e"))
                painter.setPen(QPen(QColor("#ffffff"), 1.2))
                painter.drawEllipse(center, 5.0, 5.0)

        # Photoshop-style hover: crosshair at the cursor and a marker on the
        # curve at the same input, with the input/output percentages.
        if self._hover is not None and rect.contains(self._hover):
            hx, _hy = self._from_px(self._hover)
            out = self._value_at(hx)
            on_curve = self._to_px(hx, out)
            top = self._to_px(hx, 1.0)
            bottom = self._to_px(hx, 0.0)
            left = self._to_px(0.0, out)
            right = self._to_px(1.0, out)
            painter.setPen(QPen(QColor(143, 208, 168, 150), 1, Qt.PenStyle.DashLine))
            painter.drawLine(top, bottom)
            painter.drawLine(left, right)
            painter.setBrush(QColor("#f0c674"))
            painter.setPen(QPen(QColor("#ffffff"), 1.2))
            painter.drawEllipse(on_curve, 5.0, 5.0)
            label = f"入 {hx * 100.0:.0f}%  出 {out * 100.0:.0f}%"
            painter.setPen(QColor("#3f6212"))
            painter.drawText(
                QRectF(rect.left() + 6, rect.top() + 6, rect.width() - 12, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label,
            )

    def _value_at(self, x: float) -> float:
        """Curve output at input ``x`` by linear interpolation."""

        if x <= self._points[0][0]:
            return self._points[0][1]
        if x >= self._points[-1][0]:
            return self._points[-1][1]
        for index in range(len(self._points) - 1):
            x0, y0 = self._points[index]
            x1, y1 = self._points[index + 1]
            if x0 <= x <= x1:
                if x1 - x0 <= 1e-9:
                    return y1
                t = (x - x0) / (x1 - x0)
                return y0 + (y1 - y0) * t
        return x

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            index = self._hit(event.position())
            if index is not None and 0 < index < len(self._points) - 1:
                self._drag = index
                self._selected = index
                self.grabMouse()
                self._grabbed = True
                self.update()
                self.selection_changed.emit(self.selected_percent())
                event.accept()
                return
            if index is None or index == 0 or index == len(self._points) - 1:
                self._selected = None
                self.update()
                self.selection_changed.emit(None)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        self._hover = QPointF(event.position())
        if self._drag is not None:
            self._move_drag(event.position())
            event.accept()
            return
        index = self._hit(event.position())
        movable = index is not None and 0 < index < len(self._points) - 1
        self.setCursor(Qt.CursorShape.SizeAllCursor if movable else Qt.CursorShape.ArrowCursor)
        self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self._delete_at(event.position())
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._drag is not None:
            self._end_drag(emit=True)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self._hit(event.position()) is None:
                self._add_on_curve(event.position())
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event) -> None:
        self._delete_at(QPointF(event.pos()))
        event.accept()

    def leaveEvent(self, event) -> None:
        self._hover = None
        self.update()
        if self._drag is None:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        super().leaveEvent(event)

    def selected_percent(self):
        """``(输入 %, 输出 %)`` for the selected interior point, or None."""

        index = self._selected
        if index is None or index <= 0 or index >= len(self._points) - 1:
            return None
        x, y = self._points[index]
        return (round(x * 100.0, 1), round(y * 100.0, 1))

    def apply_percent(self, input_percent: float, output_percent: float) -> None:
        """Set the selected point, or insert one. The curve stays monotonic."""

        points, selected = place_curve_point(
            self._points,
            float(input_percent) / 100.0,
            float(output_percent) / 100.0,
            self._selected,
        )
        self._points = points
        self._selected = selected
        self.update()
        self.points_changed.emit(self.points())
        self.selection_changed.emit(self.selected_percent())

    def _end_drag(self, emit: bool) -> None:
        self._drag = None
        if self._grabbed:
            self.releaseMouse()
            self._grabbed = False
        self.update()
        if emit:
            self.points_changed.emit(self.points())

    def _plot_rect(self) -> QRectF:
        left, top, right, bottom = 36.0, 12.0, 12.0, 16.0
        width = max(40.0, self.width() - left - right)
        height = max(40.0, self.height() - top - bottom)
        side = min(width, height)
        return QRectF(left + (width - side) / 2.0, top + (height - side) / 2.0, side, side)

    def _to_px(self, x: float, y: float) -> QPointF:
        rect = self._plot_rect()
        return QPointF(rect.left() + x * rect.width(), rect.bottom() - y * rect.height())

    def _from_px(self, pos: QPointF) -> tuple[float, float]:
        rect = self._plot_rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return 0.0, 0.0
        x = (pos.x() - rect.left()) / rect.width()
        y = (rect.bottom() - pos.y()) / rect.height()
        return min(1.0, max(0.0, x)), min(1.0, max(0.0, y))

    def _hit(self, pos: QPointF) -> int | None:
        best: int | None = None
        best_dist = 10.0
        for index, point in enumerate(self._points):
            center = self._to_px(*point)
            dist = math.hypot(center.x() - pos.x(), center.y() - pos.y())
            if dist <= best_dist:
                best = index
                best_dist = dist
        return best

    def _move_drag(self, pos: QPointF) -> None:
        index = self._drag
        if index is None or index <= 0 or index >= len(self._points) - 1:
            return
        x, y = self._from_px(pos)
        left_x = self._points[index - 1][0] + 0.01
        right_x = self._points[index + 1][0] - 0.01
        if right_x <= left_x:
            return
        x = min(max(x, left_x), right_x)
        low = self._points[index - 1][1]
        high = self._points[index + 1][1]
        if high < low:
            low, high = high, low
        y = min(high, max(low, y))
        y = min(1.0, max(0.0, y))
        updated = (float(x), float(y))
        if updated == self._points[index]:
            return
        self._points[index] = updated
        self._selected = index
        self.update()
        self.points_changed.emit(self.points())
        self.selection_changed.emit(self.selected_percent())

    def _add_on_curve(self, pos: QPointF) -> None:
        if len(self._points) >= 18:
            return
        best: tuple[tuple[float, float], tuple[float, float], float] | None = None
        best_dist = 14.0
        for index in range(len(self._points) - 1):
            left = self._points[index]
            right = self._points[index + 1]
            _point, dist, t = _project(pos, self._to_px(*left), self._to_px(*right))
            if dist < best_dist:
                best_dist = dist
                best = (left, right, t)
        if best is None:
            return
        left, right, t = best
        if t <= 0.02 or t >= 0.98:
            return
        x = left[0] + (right[0] - left[0]) * t
        y = left[1] + (right[1] - left[1]) * t
        if x <= 0.015 or x >= 0.985:
            return
        for px, _py in self._points:
            if abs(px - x) < 0.015:
                return
        self._points.append((float(x), float(y)))
        self._points.sort(key=lambda item: item[0])
        self._points[0] = (0.0, 0.0)
        self._points[-1] = (1.0, 1.0)
        self.update()
        self.points_changed.emit(self.points())

    def _delete_at(self, pos: QPointF) -> None:
        now = time.monotonic()
        if now - self._last_delete < 0.25:
            return
        index = self._hit(pos)
        if index is None or index <= 0 or index >= len(self._points) - 1:
            return
        del self._points[index]
        self._last_delete = now
        self._points[0] = (0.0, 0.0)
        self._points[-1] = (1.0, 1.0)
        if self._selected == index:
            self._selected = None
        elif self._selected is not None and self._selected > index:
            self._selected -= 1
        self.update()
        self.points_changed.emit(self.points())
        self.selection_changed.emit(self.selected_percent())
