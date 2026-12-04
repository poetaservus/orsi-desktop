"""Speech and microphone settings in the ordinary Settings panel."""
from PySide6.QtCore import Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QKeySequenceEdit, QLabel, QVBoxLayout, QWidget

from app.security.confidentiality import restricted_local
from app.settings.voice import VoicePreferences
from app.ui.inputs import ScrollSafeComboBox
from app.ui.ptt_shortcut import ptt_shortcut
from app.ui.settings_layout import settings_group, settings_row
from app.ui.settings_style import settings_input_style
from app.ui.theme_runtime import apply_theme_style
from app.voice.audio import input_devices
from app.voice.models import DEFAULT_LIVE_VOICE, GPT_TRANSCRIBE, LIVE_MODELS, LIVE_VOICES, PACKS, model_files


class VoiceSettingsPage(QWidget):
    changed = Signal()

    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        self._settings = getattr(service, "voice_settings", None)
        self._preferences = self._settings.current if self._settings is not None else VoicePreferences()
        self._supported = self._settings is not None and callable(getattr(service, "select_voice_settings", None))
        self.setObjectName("voiceSettings")
        body = QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        controls = settings_group(body, "Speech")

        self.model = ScrollSafeComboBox()
        self.model.setAccessibleName("Speech language and model")
        for key, pack in PACKS.items():
            self.model.addItem(pack.label, key)
        if not restricted_local():
            self.model.addItem("GPT Transcribe · OpenAI cloud", GPT_TRANSCRIBE)
            self.model.addItem("GPT-Live-1.1 · Hands-free conversation", LIVE_MODELS[0])
            self.model.addItem("GPT-Live-1 · Hands-free conversation", LIVE_MODELS[1])
        settings_row(controls, "Speech model", "Vosk runs offline. GPT Transcribe sends recordings on release. GPT-Live streams audio while connected.", self.model)
        self.live_voice = ScrollSafeComboBox()
        self.live_voice.setAccessibleName("Live voice")
        self.live_voice.setMaxVisibleItems(10)
        for voice in LIVE_VOICES:
            label = voice.capitalize()
            if voice == DEFAULT_LIVE_VOICE:
                label += " (default)"
            self.live_voice.addItem(label, voice)
        self._live_voice_row = settings_row(controls, "Live voice", "Applies when you start a new Live session.", self.live_voice)
        self.shortcut = QKeySequenceEdit()
        self.shortcut.setMaximumSequenceLength(1)
        self.shortcut.setFinishingKeyCombinations([])
        self.shortcut.setAccessibleName("Push-to-talk shortcut")
        apply_theme_style(self.shortcut, settings_input_style("QKeySequenceEdit", "QKeySequenceEdit QLineEdit"))
        settings_row(controls, "Push-to-talk shortcut", "Hold to speak in voice mode. Release to send.", self.shortcut)
        self.input_device = ScrollSafeComboBox()
        self.input_device.setAccessibleName("Microphone")
        settings_row(controls, "Microphone", "Live keeps the microphone open during the voice session.", self.input_device)

        self.feedback = QLabel()
        self.feedback.setObjectName("settingsDescription")
        self.feedback.setWordWrap(True)
        body.addWidget(self.feedback)
        self._refresh()
        for control in (self.model, self.live_voice, self.input_device):
            control.currentIndexChanged.connect(self._save)
        self.shortcut.editingFinished.connect(self._save)
        self.setEnabled(self._supported and not getattr(self._settings, "load_error", False))

    def _refresh(self):
        prefs = self._preferences
        controls = (self.model, self.live_voice, self.shortcut, self.input_device)
        for control in controls:
            control.blockSignals(True)
        model_index = self.model.findData(prefs.model)
        self.model.setCurrentIndex(max(0, model_index))
        self.live_voice.setCurrentIndex(self.live_voice.findData(prefs.live_voice))
        self._live_voice_row.setVisible(not restricted_local() and prefs.model in LIVE_MODELS)
        self.shortcut.setKeySequence(QKeySequence(prefs.push_to_talk_shortcut))
        self.input_device.clear()
        self.input_device.addItem("System default microphone", None)
        for label, key in input_devices() if self._supported else ():
            self.input_device.addItem(label, key)
        if prefs.input_device and self.input_device.findData(prefs.input_device) < 0:
            self.input_device.addItem("Selected microphone (unavailable)", prefs.input_device)
        self.input_device.setCurrentIndex(self.input_device.findData(prefs.input_device))
        for control in controls:
            control.blockSignals(False)
        if getattr(self._settings, "load_error", False):
            status = "Saved voice settings could not be read and were preserved."
        elif restricted_local():
            status = "Restricted Local launch. Cloud speech is disabled."
        elif prefs.model == GPT_TRANSCRIBE:
            status = "Uses your existing OpenAI connection. Audio transcription is billed separately."
        elif prefs.model in LIVE_MODELS:
            status = "Works with your selected OpenAI Cloud chat model. OpenAI bills Live and chat requests separately."
        elif all(path.is_file() for path in model_files(prefs.model).values()):
            status = "Speech pack files found."
        else:
            status = "Speech pack missing. See docs/offline-voice.md for setup."
        self.feedback.setText(status)

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        if self.isEnabled():
            self._refresh()

    def _save(self):
        if not self.isEnabled():
            return
        try:
            _, portable = ptt_shortcut(self.shortcut.keySequence().toString(QKeySequence.SequenceFormat.PortableText))
        except ValueError as exc:
            self._refresh()
            self.feedback.setText(str(exc))
            return
        changes = dict(model=self.model.currentData(), live_voice=self.live_voice.currentData(),
                       input_device=self.input_device.currentData(),
                       push_to_talk_shortcut=portable)
        if all(getattr(self._preferences, key) == value for key, value in changes.items()):
            return
        try:
            self.service.select_voice_settings(**changes)
            self._preferences = self._settings.current
        except (ValueError, RuntimeError, OSError):
            self._refresh()
            self.feedback.setText("Could not save voice settings. The previous selection was kept.")
            return
        self._refresh()
        self.changed.emit()

    def revoke(self):
        self.setEnabled(False)
        self._preferences = VoicePreferences()
        self.input_device.clear()
        self.shortcut.clear()
        self.feedback.clear()
