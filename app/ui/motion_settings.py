"""Appearance controls for interface animation speed and reduced motion."""
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QHBoxLayout

from app.settings.motion import SPEEDS
from app.ui.localization import QLabel, QWidget, ui_text
from app.ui.notification_settings import NotificationSwitch
from app.ui.profile_layout import FeedbackLabel
from app.ui.reasoning import EffortSlider
from app.ui.theme_runtime import apply_theme_style


class MotionControls:
    def __init__(self, panel, window, layout):
        self.controller = window.motion_controller
        self._error_notice = ""
        self.speed_control = QWidget(panel)
        self.speed_control.setObjectName("animationSpeedControl")
        self.speed_control.setAccessibleName(ui_text("Animation speed"))
        speed_layout = QHBoxLayout(self.speed_control)
        speed_layout.setContentsMargins(0, 0, 0, 0)
        speed_layout.setSpacing(10)
        self.slider = EffortSlider(self.speed_control)
        self.slider.setObjectName("animationSpeedSlider")
        self.slider.setRange(0, len(SPEEDS) - 1)
        self.slider.setTracking(False)
        self.slider.setAccessibleName(ui_text("Animation speed"))
        self.slider.setToolTip(ui_text("Higher values play animations faster."))
        speed_layout.addWidget(self.slider, 1)
        self.value_label = QLabel(self.speed_control)
        self.value_label.setObjectName("settingsDescription")
        self.value_label.setTextFormat(Qt.TextFormat.PlainText)
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.value_label.setFixedWidth(44)
        self.value_label.setAccessibleName(ui_text("Animation speed value"))
        speed_layout.addWidget(self.value_label)
        window.animation_speed_slider = self.slider
        self.speed_row = panel._row(layout, ui_text("Animation speed"),
            ui_text("Adjust fades and other interface animations"), self.speed_control)
        for label in (self.speed_row.title, self.value_label):
            apply_theme_style(label, "QLabel:disabled { color: #777d8b; }")

        self.toggle = NotificationSwitch(panel)
        self.toggle.setAccessibleName(ui_text("Reduced motion"))
        self.toggle.setAccessibleDescription(ui_text("Turn off interface animations"))
        self.toggle.use_description_as_tooltip()
        window.reduced_motion_toggle = self.toggle
        panel._row(layout, ui_text("Reduced motion"), ui_text("Turn off interface animations"),
                   self.toggle, control_size=(44, 24))
        self.status = FeedbackLabel()
        self.status.setObjectName("settingsDescription")
        self.status.setAccessibleName(ui_text("Motion settings status"))
        layout.addWidget(self.status)
        self.refresh()
        self.slider.sliderMoved.connect(self._preview)
        self.slider.valueChanged.connect(self._speed_changed)
        self.slider.sliderReleased.connect(self._speed_released)
        self.toggle.toggled.connect(self._select_motion)
        self.controller.changed.connect(self.refresh)

    def _preview(self, index):
        if 0 <= index < len(SPEEDS):
            speed = format(SPEEDS[index], "g")
            self.value_label.setText(ui_text("{speed}×", speed=speed))
            self.slider.setAccessibleDescription(ui_text("{speed}× animation speed", speed=speed))

    def refresh(self):
        blockers = (QSignalBlocker(self.slider), QSignalBlocker(self.toggle))
        self.slider.setSliderDown(False)
        index = SPEEDS.index(self.controller.speed)
        self.slider.setValue(index)
        self.slider.setSliderPosition(index)
        self.toggle.setChecked(self.controller.reduced_motion)
        self.toggle._slide.stop()
        self.toggle._move_thumb(float(self.controller.reduced_motion))
        del blockers
        available = not self.controller.settings.load_error and not self.controller.settings.closed
        self.toggle.setEnabled(available)
        self.speed_row.setEnabled(available and not self.controller.reduced_motion)
        self._preview(index)
        notice = self.controller.notice or self._error_notice
        self.status.setText(ui_text(notice))
        self.status.setVisible(bool(notice))

    def _speed_changed(self, index):
        if not self.slider.isSliderDown():
            self._select_speed(index)

    def _speed_released(self):
        self._select_speed(self.slider.sliderPosition())

    def _select_speed(self, index):
        if (self.slider.isEnabled() and 0 <= index < len(SPEEDS)
                and SPEEDS[index] != self.controller.speed):
            self._select(speed=SPEEDS[index])
        else:
            self._preview(index)

    def _select_motion(self, enabled):
        if self.toggle.isEnabled():
            self._select(reduced_motion=enabled)

    def _select(self, **selection):
        self._error_notice = ""
        try:
            self.controller.select(**selection)
        except Exception:
            self._error_notice = ui_text("Could not save the motion settings. Your settings were preserved.")
        self.refresh()
