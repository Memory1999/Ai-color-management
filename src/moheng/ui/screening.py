"""Heidelberg-style screening panel. The dot math is 墨衡's own preview."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from moheng.engine.screen import assign_screen_angles, auto_assign_angles, moire_warnings

_ROWS = ("C", "M", "Y", "K")
_ROW_LABELS = {
    "C": "用于青色的系统角度",
    "M": "用于品红的系统角度",
    "Y": "用于黄色的系统角度",
    "K": "用于黑色的系统角度",
}
_INKS = (("青 C", "C"), ("品红 M", "M"), ("黄 Y", "Y"), ("黑 K", "K"))
_CLASSIC = (165.0, 45.0, 0.0, 105.0)
_FOUNDER = (15.0, 75.0, 0.0, 45.0)
_DOTS = (
    ("圆形点", "round"),
    ("方圆点（中间方、两端圆）", "round-square"),
    ("椭圆形点", "ellipse"),
    ("方形点", "square"),
    ("线形网", "line"),
)
_MODULATIONS = (("调幅网 AM", "am"), ("调频网 FM", "fm"))
_PLATES = (1270, 2400, 2540, 4000)
_LPI_PRESETS = (133, 150, 175, 200)
_FEATURES = (10, 14, 20)


def _per_cm(value: float) -> int:
    return int(round(float(value) / 2.54))


class ScreeningPanel(QWidget):
    """加网系统设置 and 角度交换. Emits changed after a user edit."""

    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._names: list[str] = ["C", "M", "Y", "K"]
        self._angle_overrides: dict[str, float] = {}
        self._block = False
        self._last_assignment = {row: row for row in _ROWS}
        self._row_angle = {row: float(angle) for row, angle in zip(_ROWS, _CLASSIC)}
        self._rows: dict[str, dict] = {}
        self._cycle_boxes: list[tuple[float, QCheckBox]] = []
        self._build()
        self._refresh_plate_cm()
        self._refresh_lpcm()
        self._refresh_degrees()
        self._refresh_notes()
        self._refresh_spots()

    def set_channels(self, names: list[str]) -> None:
        self._names = [str(name) for name in names]
        self._refresh_spots()

    def set_hint(self, text: str) -> None:
        self.hint_label.setText(text)

    def set_moire(self, text: str, bad: bool) -> None:
        self.moire_label.setText(text)
        self.moire_label.setStyleSheet("color: #9f1239;" if bad else "color: #3f6212;")

    def read(self, params: dict) -> None:
        """Copy a job dict into the widgets without emitting."""

        self._block = True
        try:
            system = str(params.get("screen_system") or "classic")
            self._set_combo(self.system_combo, system if system in {"classic", "founder", "custom"} else "classic")
            dot = params.get("screen_dot") or "round-square"
            if dot == "elliptical":
                dot = "ellipse"
            self._set_combo(self.dot_combo, dot)
            modulation = str(params.get("screen_modulation") or "am")
            self._set_combo(self.modulation_combo, modulation if modulation in {"am", "fm"} else "am")
            plate = int(round(float(params.get("screen_plate_dpi") or 2540)))
            if self.plate_combo.findData(plate) < 0:
                plate = 2540
            self._set_combo(self.plate_combo, plate)
            lpi = int(round(float(params.get("screen_lpi") or 150)))
            lpi = min(300, max(65, lpi))
            self.lpi_spin.setValue(lpi)
            preset = self.lpi_preset.findData(lpi)
            self.lpi_preset.setCurrentIndex(preset if preset >= 0 else self.lpi_preset.findData(None))
            feature = int(round(float(params.get("screen_feature_um") or 14)))
            if self.feature_combo.findData(feature) < 0:
                feature = 14
            self._set_combo(self.feature_combo, feature)
            assignment = params.get("screen_assignment") or {row: row for row in _ROWS}
            self._angle_overrides = {
                str(name): float(value)
                for name, value in (params.get("spot_angle_overrides") or {}).items()
            }
            angles = params.get("screen_angles") or {}
            spec_angles = _CLASSIC if system != "founder" else _FOUNDER
            for row, fallback in zip(_ROWS, spec_angles):
                ink = str(assignment.get(row, row))
                try:
                    self._row_angle[row] = float(angles.get(ink, fallback))
                except (TypeError, ValueError):
                    self._row_angle[row] = float(fallback)
            self._apply_assignment({row: str(assignment.get(row, row)) for row in _ROWS})
            cycle = params.get("spot_angle_cycle")
            self._rebuild_cycle(cycle if isinstance(cycle, (list, tuple)) else None)
            policy = str(params.get("screen_object_policy") or "ignore")
            self.object_use.setChecked(policy == "use")
            self.object_ignore.setChecked(policy != "use")
            freq = str(params.get("screen_frequency_policy") or "override")
            self.freq_document.setChecked(freq == "document")
            self.freq_override.setChecked(freq != "document")
            self.step_box.setChecked(bool(params.get("screen_optimize_step", True)))
            self._refresh_plate_cm()
            self._refresh_lpcm()
            self._refresh_degrees()
            self._refresh_notes()
            self._refresh_spots()
            self._last_assignment = self._assignment()
        finally:
            self._block = False

    def write(self, params: dict) -> None:
        """Copy the widgets into ``params``, including the assigned angles."""

        system = str(self.system_combo.currentData() or "classic")
        assignment = self._assignment()
        cycle = self._cycle_values()
        names = self._names_for_angles()
        params["screen_system"] = system
        params["screen_dot"] = self.dot_combo.currentData() or "round-square"
        params["screen_modulation"] = self.modulation_combo.currentData() or "am"
        params["screen_plate_dpi"] = int(self.plate_combo.currentData() or 2540)
        params["screen_lpi"] = float(self.lpi_spin.value())
        params["screen_feature_um"] = int(self.feature_combo.currentData() or 14)
        params["screen_assignment"] = assignment
        params["spot_angle_cycle"] = cycle
        params["screen_object_policy"] = "use" if self.object_use.isChecked() else "ignore"
        params["screen_optimize_step"] = bool(self.step_box.isChecked())
        params["screen_frequency_policy"] = "document" if self.freq_document.isChecked() else "override"
        angles = assign_screen_angles(
            names,
            system=system,
            assignment=assignment,
            cycle=cycle,
            angle_set=tuple(self._row_angle[row] for row in _ROWS),
        )
        # Spot angles fixed by the auto-moire command override the cycle.
        for name, value in self._angle_overrides.items():
            if name in angles:
                angles[name] = float(value)
        params["screen_angles"] = angles
        params["spot_angle_overrides"] = dict(self._angle_overrides)
        self._refresh_spots()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        self.hint_label = QLabel(
            "这是墨衡自己的加网预览，只按这里的网角和点形模拟，并不复现专有加网算法，也不能当作制版网点。"
        )
        self.hint_label.setWordWrap(True)
        self.hint_label.setObjectName("hint")
        root.addWidget(self.hint_label)

        system_box = QGroupBox("加网系统设置")
        system_layout = QVBoxLayout(system_box)
        system_layout.setSpacing(6)
        form = QFormLayout()
        form.setSpacing(6)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.system_combo = QComboBox()
        self.system_combo.addItem("IS 经典（165/45/0/105）", "classic")
        self.system_combo.addItem("IS 方正", "founder")
        self.system_combo.addItem("自定义", "custom")
        form.addRow("加网系统", self.system_combo)

        self.modulation_combo = QComboBox()
        for label, data in _MODULATIONS:
            self.modulation_combo.addItem(label, data)
        form.addRow("加网方式", self.modulation_combo)

        self.dot_combo = QComboBox()
        for label, data in _DOTS:
            self.dot_combo.addItem(label, data)
        self.dot_combo.setCurrentIndex(1)
        form.addRow("网点形状", self.dot_combo)

        self.plate_combo = QComboBox()
        for dpi in _PLATES:
            self.plate_combo.addItem(f"{dpi} × {dpi}", dpi)
        self.plate_combo.setCurrentIndex(2)
        self.plate_cm = QLabel()
        self.plate_cm.setObjectName("hint")
        plate_row = QWidget()
        plate_layout = QVBoxLayout(plate_row)
        plate_layout.setContentsMargins(0, 0, 0, 0)
        plate_layout.setSpacing(2)
        plate_layout.addWidget(self.plate_combo)
        plate_layout.addWidget(self.plate_cm)
        form.addRow("分辨率", plate_row)

        self.lpi_preset = QComboBox()
        for value in _LPI_PRESETS:
            self.lpi_preset.addItem(str(value), value)
        self.lpi_preset.addItem("自定义", None)
        self.lpi_preset.setCurrentIndex(1)
        self.lpi_cm = QLabel()
        self.lpi_cm.setObjectName("hint")
        lpi_top = QWidget()
        lpi_top_layout = QHBoxLayout(lpi_top)
        lpi_top_layout.setContentsMargins(0, 0, 0, 0)
        lpi_top_layout.addWidget(self.lpi_preset, 1)
        lpi_unit = QLabel("lpi")
        lpi_top_layout.addWidget(lpi_unit)
        lpi_top_layout.addWidget(self.lpi_cm)
        form.addRow("线频率", lpi_top)

        self.lpi_spin = QSpinBox()
        self.lpi_spin.setRange(65, 300)
        self.lpi_spin.setValue(150)
        self.lpi_spin.setSuffix(" lpi")
        self.lpi_spin.setToolTip("任意线数，大约 65–300 lpi。预览和放大镜都用这个数。")
        form.addRow("线频率", self.lpi_spin)

        self.feature_combo = QComboBox()
        for value in _FEATURES:
            self.feature_combo.addItem(str(value), value)
        self.feature_combo.setCurrentIndex(1)
        self.feature_combo.setToolTip("特性尺寸只记在参数里，放大镜会标出。点形仍由网点形状决定。")
        feature_row = QWidget()
        feature_layout = QHBoxLayout(feature_row)
        feature_layout.setContentsMargins(0, 0, 0, 0)
        feature_layout.addWidget(self.feature_combo, 1)
        feature_layout.addWidget(QLabel("μm"))
        form.addRow("特性尺寸", feature_row)
        system_layout.addLayout(form)

        system_layout.addWidget(QLabel("PDF 工具的对象加网参数"))
        self.object_ignore = QRadioButton("忽略对象加网信息")
        self.object_use = QRadioButton("使用对象加网信息")
        self.object_ignore.setChecked(True)
        self._object_group = QButtonGroup(self)
        self._object_group.addButton(self.object_ignore)
        self._object_group.addButton(self.object_use)
        system_layout.addWidget(self.object_ignore)
        system_layout.addWidget(self.object_use)
        self.object_note = QLabel("本页仍使用上面的系统线频率。当前文件没有逐对象加网记录。")
        self.object_note.setWordWrap(True)
        self.object_note.setObjectName("hint")
        system_layout.addWidget(self.object_note)

        system_layout.addWidget(QLabel("步骤和重复设置"))
        self.step_box = QCheckBox("优化连晒")
        self.step_box.setChecked(True)
        self.step_box.setToolTip("记下这个选择。不会再跑一遍图像。")
        system_layout.addWidget(self.step_box)
        root.addWidget(system_box)

        angle_box = QGroupBox("角度交换")
        angle_layout = QVBoxLayout(angle_box)
        angle_layout.setSpacing(6)
        for row in _ROWS:
            title = QLabel(_ROW_LABELS[row])
            combo = QComboBox()
            for label, data in _INKS:
                combo.addItem(label, data)
            combo.setCurrentIndex(_ROWS.index(row))
            degree = QLabel("0.0 °")
            degree.setMinimumWidth(72)
            degree.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            line = QWidget()
            line_layout = QHBoxLayout(line)
            line_layout.setContentsMargins(0, 0, 0, 0)
            line_layout.addWidget(combo, 1)
            line_layout.addWidget(degree)
            angle_layout.addWidget(title)
            angle_layout.addWidget(line)
            combo.currentIndexChanged.connect(lambda _index, key=row: self._on_row_ink(key))
            self._rows[row] = {"combo": combo, "degree": degree}

        self.spot_label = QLabel("所选角度循环用于所有专色。")
        self.spot_label.setWordWrap(True)
        self.spot_label.setObjectName("hint")
        angle_layout.addWidget(self.spot_label)
        self.cycle_row = QHBoxLayout()
        self.cycle_row.setSpacing(8)
        angle_layout.addLayout(self.cycle_row)
        self._rebuild_cycle([165.0, 45.0])

        angle_layout.addWidget(QLabel("DTP 程序频率"))
        self.freq_override = QRadioButton("覆盖文档频率")
        self.freq_document = QRadioButton("使用文档频率")
        self.freq_override.setChecked(True)
        self._freq_group = QButtonGroup(self)
        self._freq_group.addButton(self.freq_override)
        self._freq_group.addButton(self.freq_document)
        angle_layout.addWidget(self.freq_override)
        angle_layout.addWidget(self.freq_document)
        self.freq_note = QLabel("未能读取文档线频率，预览使用上面填写的线数。")
        self.freq_note.setWordWrap(True)
        self.freq_note.setObjectName("hint")
        angle_layout.addWidget(self.freq_note)

        self.moire_label = QLabel("打开文件后检查网角。")
        self.moire_label.setWordWrap(True)
        self.moire_label.setObjectName("hint")
        angle_layout.addWidget(self.moire_label)
        self.auto_angle_button = QPushButton("自动避开撞网")
        self.auto_angle_button.setToolTip("重新分配专色网角，使各色网角间距至少 15°")
        self.auto_angle_button.clicked.connect(self.auto_fix_moire)
        angle_layout.addWidget(self.auto_angle_button)
        root.addWidget(angle_box)

        self.system_combo.currentIndexChanged.connect(self._on_system)
        self.dot_combo.currentIndexChanged.connect(self._emit)
        self.plate_combo.currentIndexChanged.connect(self._on_plate)
        self.lpi_preset.currentIndexChanged.connect(self._on_lpi_preset)
        self.lpi_spin.valueChanged.connect(self._on_lpi_spin)
        self.feature_combo.currentIndexChanged.connect(self._emit)
        self.object_ignore.toggled.connect(self._on_policy)
        self.object_use.toggled.connect(self._on_policy)
        self.freq_override.toggled.connect(self._on_policy)
        self.freq_document.toggled.connect(self._on_policy)
        self.step_box.toggled.connect(self._emit)

    def _names_for_angles(self) -> list[str]:
        names: list[str] = []
        for name in list(self._names) + list(_ROWS):
            if name not in names:
                names.append(name)
        return names

    def _assignment(self) -> dict[str, str]:
        found = {}
        for row in _ROWS:
            ink = self._rows[row]["combo"].currentData()
            found[row] = str(ink or row)
        return found

    def _apply_assignment(self, assignment: dict) -> None:
        used: set[str] = set()
        resolved: dict[str, str] = {}
        for row in _ROWS:
            ink = str(assignment.get(row, row))
            if ink not in _ROWS or ink in used:
                ink = ""
            resolved[row] = ink
            if ink:
                used.add(ink)
        for row in _ROWS:
            if resolved[row]:
                continue
            for _label, ink in _INKS:
                if ink not in used:
                    resolved[row] = ink
                    used.add(ink)
                    break
        for row in _ROWS:
            combo = self._rows[row]["combo"]
            combo.blockSignals(True)
            index = combo.findData(resolved[row])
            if index >= 0:
                combo.setCurrentIndex(index)
            combo.blockSignals(False)

    def auto_fix_moire(self) -> None:
        """Move spot angles off the process angles to avoid moiré."""

        names = self._names_for_angles()
        angles = assign_screen_angles(
            names,
            system=str(self.system_combo.currentData() or "classic"),
            assignment=self._assignment(),
            cycle=self._cycle_values(),
            angle_set=tuple(self._row_angle[row] for row in _ROWS),
        )
        for name, value in self._angle_overrides.items():
            if name in angles:
                angles[name] = value
        fixed, changes = auto_assign_angles(angles)
        for name in names:
            if name.upper() not in {"C", "M", "Y", "K"}:
                self._angle_overrides[name] = fixed[name]
        remaining = moire_warnings(fixed)
        if remaining:
            self.set_moire("\n".join(remaining) + "\n（专色过多，无法全部避开）", True)
        else:
            detail = "；".join(changes) if changes else "网角已经足够分散"
            self.set_moire(f"✓ 已自动避开撞网。{detail}", False)
        self._emit()

    def _cycle_values(self) -> list[float]:
        return [float(angle) for angle, box in self._cycle_boxes if box.isChecked()]

    def _rebuild_cycle(self, checked) -> None:
        while self.cycle_row.count():
            item = self.cycle_row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._cycle_boxes = []
        wanted = []
        if checked:
            for value in checked:
                try:
                    wanted.append(float(value))
                except (TypeError, ValueError):
                    continue
        else:
            wanted = [self._row_angle["C"], self._row_angle["M"]]
        for row in _ROWS:
            angle = float(self._row_angle[row])
            box = QCheckBox(f"{angle:.1f} °")
            box.setChecked(any(abs(angle - item) < 0.051 for item in wanted))
            box.toggled.connect(self._emit)
            self.cycle_row.addWidget(box)
            self._cycle_boxes.append((angle, box))
        self.cycle_row.addStretch(1)

    def _refresh_degrees(self) -> None:
        for row in _ROWS:
            self._rows[row]["degree"].setText(f"{self._row_angle[row]:.1f} °")

    def _refresh_plate_cm(self) -> None:
        dpi = int(self.plate_combo.currentData() or 2540)
        per_cm = _per_cm(dpi)
        self.plate_cm.setText(f"{per_cm} × {per_cm} 像素/cm")

    def _refresh_lpcm(self) -> None:
        self.lpi_cm.setText(f"{_per_cm(self.lpi_spin.value())} 线条/cm")

    def _refresh_notes(self) -> None:
        self.object_note.setVisible(self.object_use.isChecked())
        self.freq_note.setVisible(self.freq_document.isChecked())

    def _refresh_spots(self) -> None:
        try:
            angles = assign_screen_angles(
                self._names_for_angles(),
                system=str(self.system_combo.currentData() or "classic"),
                assignment=self._assignment(),
                cycle=self._cycle_values(),
                angle_set=tuple(self._row_angle[row] for row in _ROWS),
            )
        except Exception:
            self.spot_label.setText("所选角度循环用于所有专色。")
            return
        spots = [
            name
            for name in self._names
            if name not in {"C", "M", "Y", "K", "R", "G", "B", "Gray", "Grey"}
        ]
        if not spots:
            self.spot_label.setText("所选角度循环用于所有专色。")
            return
        detail = "、".join(f"{name} {angles.get(name, 0.0):.1f}°" for name in spots)
        self.spot_label.setText(f"所选角度循环用于所有专色。\n{detail}")

    def _set_row_angles(self, angles) -> None:
        for row, angle in zip(_ROWS, angles):
            self._row_angle[row] = float(angle)

    def _set_combo(self, combo: QComboBox, data) -> None:
        index = combo.findData(data)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _on_system(self, _index: int = 0) -> None:
        if self._block:
            return
        system = self.system_combo.currentData()
        self._block = True
        try:
            if system == "classic":
                self._set_row_angles(_CLASSIC)
                self._set_combo(self.dot_combo, "round-square")
                self._apply_assignment({row: row for row in _ROWS})
                self._rebuild_cycle([165.0, 45.0])
            elif system == "founder":
                self._set_row_angles(_FOUNDER)
                self._set_combo(self.dot_combo, "round")
                self._apply_assignment({row: row for row in _ROWS})
                self._rebuild_cycle([15.0, 75.0])
            self._refresh_degrees()
            self._last_assignment = self._assignment()
        finally:
            self._block = False
        self._refresh_spots()
        self._emit()

    def _on_row_ink(self, row: str) -> None:
        if self._block:
            return
        ink = str(self._rows[row]["combo"].currentData() or row)
        assignment = dict(self._last_assignment)
        previous = assignment.get(row, row)
        if ink == previous:
            return
        owner = next((key for key, value in assignment.items() if value == ink and key != row), None)
        assignment[row] = ink
        if owner is not None:
            assignment[owner] = previous
        self._block = True
        try:
            self._apply_assignment(assignment)
            self._last_assignment = self._assignment()
        finally:
            self._block = False
        self._refresh_spots()
        self._emit()

    def _on_plate(self, _index: int = 0) -> None:
        self._refresh_plate_cm()
        self._emit()

    def _on_lpi_preset(self, _index: int = 0) -> None:
        if self._block:
            return
        value = self.lpi_preset.currentData()
        if value is not None:
            self._block = True
            self.lpi_spin.setValue(int(value))
            self._block = False
            self._refresh_lpcm()
        self._emit()

    def _on_lpi_spin(self, value: int) -> None:
        if self._block:
            return
        self._block = True
        index = self.lpi_preset.findData(int(value))
        self.lpi_preset.setCurrentIndex(index if index >= 0 else self.lpi_preset.findData(None))
        self._block = False
        self._refresh_lpcm()
        self._emit()

    def _on_policy(self, _checked: bool = False) -> None:
        if self._block:
            return
        self._refresh_notes()
        self._emit()

    def _emit(self, *_args) -> None:
        if self._block:
            return
        self.changed.emit()
