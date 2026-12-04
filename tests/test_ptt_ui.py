"""Exercise PTT through the real composer with synthetic microphone input."""
import os
from io import BytesIO
from struct import pack
from threading import Event
from time import sleep
from types import SimpleNamespace
from unittest.mock import Mock
import wave

import pytest
from PySide6.QtCore import QAbstractAnimation, QEvent, QObject, QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.inference.engine import InferenceUnavailable
from app.ui.motion_runtime import MotionPolicy
from app.ui.voice_orb import paint_wave_circle
from app.voice.audio import microphone_level
from app.voice.ptt import Capture, State
from app.voice.models import GPT_TRANSCRIBE
from tests.test_attachment_composer import wait_for, windows
from tests.test_skill_activation import BODY, skill_payload
from tests.test_voice_skills import installed_voice_skill


class Microphone(QObject):
    audio = Signal(bytes)
    failed = Signal(str)
    format = (16000, 1, "<i2")

    def __init__(self):
        super().__init__()
        self.active = False
        self.starts = 0
        self.missing = False
        self.tail = b""

    def start(self, device):
        if self.missing:
            raise RuntimeError("Missing device")
        assert not self.active
        self.active = True
        self.starts += 1

    def stop(self, *, flush=False):
        self.active = False
        tail, self.tail = self.tail, b""
        return tail if flush else b""


class Recognizer:
    def __init__(self):
        self.fail = False
        self.finalizing = Event()
        self.finish = Event()
        self.finish.set()
        self.unloaded = Event()

    def initialize(self):
        pass

    def start_stream(self):
        self.partial = ""

    def accept_audio(self, pcm, rate, channels, sample_format):
        self.partial = pcm.decode().strip() if pcm.strip() else self.partial

    def get_partial(self):
        return self.partial

    def finalize(self):
        self.finalizing.set()
        assert self.finish.wait(5)
        if self.fail:
            raise RuntimeError("Decode failed")
        return self.partial.upper()

    def cancel(self):
        self.partial = ""

    def shutdown(self):
        self.unloaded.set()


@pytest.fixture
def voice(windows, monkeypatch):
    window = windows()
    microphone = Microphone()
    recognizer = Recognizer()
    ptt = window._ptt
    monkeypatch.setattr(ptt, "microphone", microphone)
    monkeypatch.setattr(ptt, "recognizer_factory", lambda model: recognizer)
    microphone.audio.connect(ptt._audio)
    microphone.failed.connect(ptt._capture_error)
    yield window, microphone, recognizer
    recognizer.finish.set()


def open_voice(window):
    window.microphone_placeholder.click()
    wait_for(lambda: window._ptt.state is State.IDLE)
    assert window.input.isReadOnly() and window.voice_orb.isVisible()


def assert_voice_bottom_centered(window):
    center = window.voice_orb.mapTo(window, window.voice_orb.rect().center())
    assert abs(center.x() - window.rect().center().x()) <= 1
    assert window._content.height() - window.composer.geometry().bottom() - 1 == 42


def press(window, *, key=Qt.Key.Key_Space, modifiers=Qt.KeyboardModifier.NoModifier):
    QTest.keyPress(window.input, key, modifiers)


def release(window, *, key=Qt.Key.Key_Space, modifiers=Qt.KeyboardModifier.NoModifier):
    QTest.keyRelease(window.input, key, modifiers)


@pytest.mark.parametrize("reduced_motion,transcript", [
    (False, "Create a file."),
    (True, "Create a file."),
    (True, "Jó estét, how are you? Minden rendben?"),
], ids=["animated", "reduced-motion", "mixed-language"])
def test_gpt_transcribe_sends_one_complete_wav_after_release(windows, monkeypatch, reduced_motion, transcript):
    window = windows()
    window.motion_controller.use_policy(MotionPolicy(reduced_motion=reduced_motion))
    mic = Microphone()
    monkeypatch.setattr(window._ptt, "microphone", mic)
    mic.audio.connect(window._ptt._audio)
    uploads = []

    def transcribe(payload, *, cancellation):
        assert not cancellation.is_cancelled
        with wave.open(BytesIO(payload), "rb") as source:
            assert (source.getframerate(), source.getnchannels(), source.getsampwidth()) == (16000, 1, 2)
            uploads.append(source.readframes(source.getnframes()))
        return transcript

    window.inference.cloud = SimpleNamespace(transcribe_voice=transcribe)

    def ensure_ready():
        assert window._voice_hint.text() == "Connecting" and window._voice_hint.isVisible()
        return True

    monkeypatch.setattr(window, "_ensure_cloud_ready", ensure_ready)
    page = window.voice_settings_page
    page.model.setCurrentIndex(page.model.findData(GPT_TRANSCRIBE))
    assert window.service.voice_settings.current.model == GPT_TRANSCRIBE
    open_voice(window)
    hint = window._voice_hint
    assert hint.isVisible() and hint.text() == "Ready - Hold Space to talk"
    press(window)
    mic.audio.emit(bytes(320))
    assert hint.isVisible() and window._voice_hint_opacity.opacity() == 1
    mic.audio.emit(b"first ")
    if not reduced_motion:
        fade = window._voice_hint_fade
        assert fade.state() is QAbstractAnimation.State.Running
        fade.setCurrentTime(fade.duration() // 2)
        assert hint.isVisible() and 0 < window._voice_hint_opacity.opacity() < 1
    wait_for(hint.isHidden)
    assert not uploads and not window.service.inference.requests
    QTest.keyClick(window.input, Qt.Key.Key_Escape)
    wait_for(lambda: window._ptt.state is State.IDLE)
    assert hint.isVisible() and hint.text() == "Ready - Hold Space to talk"
    assert window._voice_hint_opacity.opacity() == 1
    assert not uploads

    press(window)
    mic.audio.emit(b"start ")
    mic.tail = b"tail"
    release(window)
    wait_for(lambda: window.thread is None and bool(window.service.inference.requests))
    assert uploads == [b"start tail"]
    assert len(window.service.inference.requests) == 1
    assert window.service.store.messages()[0]["content"] == transcript
    assert window.chat._messages[0].label.text() == transcript


def test_slow_recognizer_drains_many_callbacks_and_release_tail_in_order(voice, monkeypatch):
    window, mic, stt = voice
    entered, resume = Event(), Event()
    received = bytearray()
    batches = []

    def accept(pcm, *_):
        entered.set()
        assert resume.wait(5)
        received.extend(pcm)
        batches.append(len(pcm))
        stt.partial = "complete"

    monkeypatch.setattr(stt, "accept_audio", accept)
    open_voice(window)
    press(window)
    mic.audio.emit(b"start")
    try:
        assert entered.wait(2)
        chunks = [bytes([i]) * 320 for i in range(200)]
        for chunk in chunks:
            mic.audio.emit(chunk)
        assert mic.active and window._ptt.state is State.RECORDING
        mic.tail = b"tail"
        release(window)
        assert not mic.active and window._ptt.state is State.FINALIZING
    finally:
        resume.set()
    wait_for(lambda: window.thread is None and bool(window.service.inference.requests))
    assert received == b"start" + b"".join(chunks) + b"tail"
    assert len(batches) < len(chunks)
    assert len(window.service.inference.requests) == 1


def test_audio_backlog_has_a_duration_limit():
    capture = Capture()
    format = (16000, 1, "<i2")
    assert capture.append(bytes(30 * 16000 * 2), format)
    assert not capture.append(b"\0\0", format)


def test_press_updates_replaceable_partial_and_release_sends_final_through_normal_chat(voice):
    window, mic, stt = voice
    window.input.setPlainText("Preserve this typed draft")
    open_voice(window)
    assert window.send.isHidden() and "Hold Space" in window._voice_hint.text()
    QTest.keyClicks(window.input, "extra")
    QTest.keyClick(window.input, Qt.Key.Key_Return)
    assert not window.service.inference.requests and window.input.toPlainText() == ""

    press(window)
    event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ", True)
    QApplication.sendEvent(window.input, event)
    assert mic.active and mic.starts == 1
    mic.audio.emit(b"first partial")
    wait_for(lambda: window.input.toPlainText() == "first partial")
    wait_for(lambda: "Draft: 20" in window.context_window.toolTip())
    for _ in range(12):
        mic.audio.emit(b" ")
    assert mic.active and not window.service.inference.requests
    mic.audio.emit(b"revised partial")
    wait_for(lambda: window.input.toPlainText() == "revised partial")
    mic.tail = b"flushed final"
    stt.finish.clear()
    release(window)
    assert not mic.active and window._ptt.state is State.FINALIZING
    assert stt.finalizing.wait(2)
    press(window)
    release(window)
    assert mic.starts == 1
    stt.finish.set()
    wait_for(lambda: window.thread is None and bool(window.service.inference.requests))
    assert len(window.service.inference.requests) == 1
    assert window.service.store.messages() == [
        {"role": "user", "content": "FLUSHED FINAL"}, {"role": "assistant", "content": "Reply"}]
    assert window.input.toPlainText() == "" and window.input.isReadOnly()
    assert window.service.store.turns()[0].voice_task is None
    user, assistant = window.chat._message_bands
    assert user.parentWidget().isHidden() and not user.isVisible()
    assert assistant.isVisible()
    window.voice_exit.click()
    assert not window.input.isReadOnly() and window.input.toPlainText() == "Preserve this typed draft"
    assert user.isVisible()
    assert stt.unloaded.wait(2)
    QTest.keyClick(window.input, Qt.Key.Key_Return)
    wait_for(lambda: window.thread is None and len(window.service.inference.requests) == 2)
    assert {"role": "user", "content": "FLUSHED FINAL"} in window.service.inference.requests[-1]


def test_voice_exit_fades_existing_user_bubbles_and_composer_together(voice):
    window, _, _ = voice
    chat = window.chat
    user = chat.add_message("User", "Existing question")
    assistant = chat.add_message("Assistant", "Existing answer")
    QApplication.processEvents()
    assert user.isVisible() and assistant.isVisible()

    window.motion_controller.use_policy(MotionPolicy(speed=0.5))
    open_voice(window)
    assert user.parentWidget().isHidden() and assistant.isVisible()
    earlier = chat.add_message("User", "Earlier question", prepend=True)
    QApplication.processEvents()
    assert earlier.parentWidget().isHidden()
    assert chat._message_bands == [earlier, user, assistant]

    window.voice_exit.click()
    fade = window._voice_exit_fade
    widgets = (earlier, user, window.composer)
    assert fade.duration() == 480 and fade.state() == QAbstractAnimation.State.Running
    assert all(widget.isVisible() and widget.graphicsEffect().opacity() == 0.0 for widget in widgets)
    fade.setCurrentTime(fade.duration() // 2)
    midpoint = window.composer.graphicsEffect().opacity()
    assert 0.0 < midpoint < 1.0
    assert all(widget.graphicsEffect().opacity() == midpoint for widget in widgets)
    assert assistant.isVisible() and assistant.graphicsEffect() is None

    window.motion_controller.use_policy(MotionPolicy(speed=2.0))
    assert fade.duration() == 120 and window.composer.graphicsEffect().opacity() == pytest.approx(midpoint)
    window.microphone_placeholder.click()
    assert fade.state() == QAbstractAnimation.State.Stopped
    assert not user.isVisible() and not earlier.isVisible() and assistant.isVisible()
    assert all(widget.graphicsEffect() is None for widget in widgets)
    wait_for(lambda: window._ptt.state is State.IDLE)

    window.voice_exit.click()
    assert fade.state() == QAbstractAnimation.State.Running
    window.motion_controller.use_policy(MotionPolicy(reduced_motion=True))
    assert fade.state() == QAbstractAnimation.State.Stopped
    assert all(widget.isVisible() and widget.graphicsEffect() is None for widget in widgets)

    open_voice(window)
    assert not user.isVisible() and not earlier.isVisible()
    window.voice_exit.click()
    assert fade.state() == QAbstractAnimation.State.Stopped
    assert all(widget.isVisible() and widget.graphicsEffect() is None for widget in widgets)
    assert chat._message_bands == [earlier, user, assistant]


def test_voice_controls_stay_centered_and_exit_becomes_stop(voice, monkeypatch, tmp_path):
    window, mic, _ = voice
    entered, cancelled = Event(), Event()

    def respond(messages):
        entered.set()
        assert cancelled.wait(5)
        return "Stopped"

    monkeypatch.setattr(window.service.inference, "respond", respond)
    monkeypatch.setattr(window.service.inference, "cancel_current_request", cancelled.set, raising=False)
    window.resize(760, 600)
    open_voice(window)
    wait_for(lambda: window._intro_transition is None)
    widgets = (window.add_placeholder, window.folder_placeholder, window.voice_orb, window.voice_exit,
               window._voice_model_button, window.context_window)
    centers = [widget.mapTo(window.composer, widget.rect().center()) for widget in widgets]
    assert all(widget.isVisible() for widget in widgets)
    assert [center.x() for center in centers] == sorted(center.x() for center in centers)
    assert max(center.y() for center in centers) - min(center.y() for center in centers) <= 1
    button = window._voice_model_button
    assert window.context_window.x() - button.geometry().right() - 1 == window._voice_actions.spacing()
    assert_voice_bottom_centered(window)
    hint = window._voice_hint
    hint_top = hint.mapTo(window.composer, hint.rect().topLeft()).y()
    hint_bottom = hint.mapTo(window.composer, hint.rect().bottomLeft()).y()
    orb_top = window.voice_orb.mapTo(window.composer, window.voice_orb.rect().topLeft()).y()
    orb_bottom = window.voice_orb.mapTo(window.composer, window.voice_orb.rect().bottomLeft()).y()
    assert orb_top < orb_bottom < hint_top < hint_bottom < window.composer.height()
    assert window.composer.grab().toImage().pixelColor(12, 80).alpha() == 0
    glass = window.bottom_glass
    assert glass.isVisible() and glass.y() == window.composer.y() + orb_top - 34
    assert window._voice_hint.isVisible()
    assert not window.microphone_placeholder.isVisible() and not window.stop.isVisible()
    window.add_placeholder.click()
    assert window._attachment_picker is not None
    window._attachment_picker.reject()
    window.folder_placeholder.click()
    assert window._directory_picker is not None
    window._directory_picker.reject()
    project = tmp_path / "Voice project"
    project.mkdir()
    window._select_directory(project)
    QApplication.processEvents()
    badge, plus = window.directory_badge, window.add_placeholder
    assert badge.isVisible() and badge.label.text() == project.name
    gap = plus.mapTo(window, plus.rect().topLeft()).x() - badge.mapTo(window, badge.rect().topRight()).x()
    assert 0 < gap <= 10
    assert abs(badge.mapTo(window, badge.rect().center()).y() - plus.mapTo(window, plus.rect().center()).y()) <= 1
    assert_voice_bottom_centered(window)
    assert "separate chat" in window.attachment_hint.toolTip()
    window.attachment_hint.hide()
    window._refresh_attachment_composer()
    initial_height = window.composer.height()
    window._attachment_notice("Synthetic attachment status")
    assert window.composer.height() > initial_height
    assert_voice_bottom_centered(window)
    assert glass.y() == window.voice_orb.mapTo(window._content, window.voice_orb.rect().topLeft()).y() - 34

    exit_position = window.voice_exit.mapTo(window.composer, window.voice_exit.rect().center())
    press(window)
    mic.audio.emit(b"send and stop")
    release(window)
    wait_for(entered.is_set)
    assert window.stop.isVisible() and window.stop.isEnabled() and window.voice_exit.isHidden()
    assert not window._voice_hint.isVisible()
    assert window.stop.mapTo(window.composer, window.stop.rect().center()) == exit_position
    assert_voice_bottom_centered(window)
    window.resize(1280, 800)
    QApplication.processEvents()
    assert_voice_bottom_centered(window)
    window.stop.click()
    assert cancelled.is_set()
    wait_for(lambda: window.thread is None)
    assert window.voice_exit.isVisible() and window.stop.isHidden() and window._voice_hint.isVisible()
    window.voice_exit.click()
    assert window.microphone_placeholder.isVisible() and window.send.isVisible()
    assert window._composer_toolbar.indexOf(window.context_window) + 1 == window._composer_toolbar.indexOf(window.action_slot)
    assert window.bottom_glass.isVisible()
    assert glass.y() == window.composer.y()
    wait_for(lambda: window._voice_exit_fade.state() == QAbstractAnimation.State.Stopped)
    assert window.composer.grab().toImage().pixelColor(12, 80).alpha() == 255
    assert not window.voice_orb.isVisible()
    assert window.composer_model_selector.isVisible() and window.reasoning_selector.isVisible()
    assert badge.isVisible() and window._composer_toolbar.indexOf(badge) >= 0
    badge.clear_button.click()
    assert badge.isHidden() and window.service.selected_directory is None


def test_voice_controls_fit_at_bottom_center_with_history_open(voice, tmp_path):
    window, _, _ = voice
    window.resize(760, 600)
    open_voice(window)
    wait_for(lambda: window._intro_transition is None)
    window._select_directory(tmp_path)
    assert window._voice_tools_layout.indexOf(window.directory_badge) >= 0
    window.history_button.setChecked(True)
    window.history_dock.finish()
    QApplication.processEvents()
    assert window.history_sidebar.isVisible()
    assert_voice_bottom_centered(window)
    assert window.directory_badge.isVisible() and window._composer_toolbar.indexOf(window.directory_badge) >= 0
    orb_right = window.voice_orb.mapTo(window.composer, window.voice_orb.rect().topRight()).x()
    button = window._voice_model_button
    assert button.mapTo(window.composer, button.rect().topLeft()).x() > orb_right
    assert window.composer.rect().contains(button.mapTo(window.composer, button.rect().bottomRight()))
    gauge = window.context_window
    assert window.composer.rect().contains(gauge.mapTo(window.composer, gauge.rect().bottomRight()))
    assert window.add_placeholder.y() < window.folder_placeholder.y()
    window.resize(1280, 800)
    QApplication.processEvents()
    assert_voice_bottom_centered(window)
    assert window._voice_tools_layout.indexOf(window.directory_badge) >= 0
    window.voice_exit.click()
    assert window.add_placeholder.y() == window.folder_placeholder.y()


def test_voice_model_panel_reuses_selectors_and_follows_animation_settings(voice, monkeypatch, tmp_path):
    from app.settings.openai_cloud import OpenAIModelCatalog, OpenAIModelProfile
    from tests.test_openai_phase1 import config

    window, mic, _ = voice
    profiles = (OpenAIModelProfile(id="gpt-6-luna", reasoning_effort="medium"),
                OpenAIModelProfile(id="gpt-6.1-sol", reasoning_effort="low"))
    catalog = OpenAIModelCatalog(config(profiles=profiles), tmp_path / "model-selection.json")
    monkeypatch.setattr(window.inference, "cloud_model_catalog", catalog, raising=False)
    monkeypatch.setattr(window.service, "select_cloud_model", catalog.select)
    monkeypatch.setattr(window.service, "select_cloud_reasoning", catalog.select_reasoning_effort)
    window.inference.set_mode("cloud")
    window._sync_cloud_model_selector()
    window.motion_controller.use_policy(MotionPolicy(speed=0.5))
    open_voice(window)
    wait_for(lambda: window._intro_transition is None)

    button, panel = window._voice_model_button, window._voice_model_panel
    model, reasoning = window.composer_model_selector, window.reasoning_selector
    assert button.size() == window.voice_exit.size() and panel.isHidden()
    assert not model.isVisible() and not reasoning.isVisible()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    animation = panel.animation
    assert panel.isVisible() and animation.state() is QAbstractAnimation.State.Running
    assert animation.duration() == 400
    opening_y = panel.y()
    animation.setCurrentTime(animation.duration())
    assert panel.y() < opening_y
    assert panel.geometry().bottom() < window._voice_row.mapTo(window._content, QPoint()).y()

    model.showPopup()
    assert model.view().window().isVisible() and panel.isVisible()
    model.hidePopup()
    model.setCurrentIndex(model.findData("cloud:gpt-6.1-sol"))
    assert catalog.current_id == "gpt-6.1-sol" and reasoning.current_effort == "low"
    reasoning.showPopup()
    assert reasoning.popup.isVisible() and panel.isVisible()
    reasoning.slider.setValue(reasoning.slider.maximum())
    changed_effort = catalog.current_profile.reasoning_effort
    assert changed_effort != "low"
    reasoning.popup.hide()
    model.setCurrentIndex(model.findData("cloud:gpt-6-luna"))
    assert catalog.current_id == "gpt-6-luna" and reasoning.current_effort == "medium"
    model.setCurrentIndex(model.findData("cloud:gpt-6.1-sol"))
    assert reasoning.current_effort == changed_effort
    assert not mic.active

    QTest.keyClick(model, Qt.Key.Key_Escape)
    assert panel.isHidden()
    window.motion_controller.use_policy(MotionPolicy(reduced_motion=True))
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert panel.isVisible() and animation.duration() == 0
    assert panel.geometry().bottom() < window._voice_row.mapTo(window._content, QPoint()).y()
    window.resize(760, 600)
    QApplication.processEvents()
    assert window._content.rect().contains(panel.geometry())
    assert panel.geometry().bottom() < window._voice_row.mapTo(window._content, QPoint()).y()
    QTest.mouseClick(window.chat.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(40, 40))
    assert panel.isHidden()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    window.voice_exit.click()
    assert panel.isHidden() and model.isVisible() and reasoning.isVisible()
    assert model.currentData() == "cloud:gpt-6.1-sol" and reasoning.current_effort == changed_effort


def test_voice_particles_grow_with_audio_level():
    painter = Mock()

    def sizes(level):
        painter.reset_mock()
        paint_wave_circle(painter, QRectF(0, 0, 116, 116), 0.0, level)
        return [call.args[0].width() for call in painter.drawRect.call_args_list]

    idle, quiet, loud = sizes(0), sizes(.3), sizes(.8)
    assert len(idle) == len(quiet) == len(loud) > 0
    assert all(base < soft < strong for base, soft, strong in zip(idle, quiet, loud))


def test_orb_brightness_tracks_live_pcm_and_resets_on_cancel(voice, monkeypatch):
    window, mic, stt = voice
    monkeypatch.setattr(stt, "accept_audio", lambda *_: None)
    open_voice(window)
    press(window)
    mic.audio.emit(bytes(640))
    assert window.voice_orb._pending_level == 0
    mic.audio.emit(pack("<h", 4096) * 320)
    wait_for(lambda: window.voice_orb._input_level > .5)
    wait_for(lambda: window.voice_orb._input_level < .25)
    mic.audio.emit(pack("<h", 4096) * 320)
    assert window.voice_orb._pending_level > .5
    QTest.keyClick(window.input, Qt.Key.Key_Escape)
    assert window.voice_orb._input_level == window.voice_orb._pending_level == 0
    assert not mic.active


@pytest.mark.parametrize("sample_format,code,voice_sample", [
    ("<i2", "<h", 2048), ("<i4", "<i", 134217728), ("<f4", "<f", .0625),
])
def test_microphone_level_normalizes_supported_pcm_formats(sample_format, code, voice_sample):
    silence = pack(code, 0) * 320
    quiet = pack(code, voice_sample / 2 if code == "<f" else voice_sample // 2) * 320
    speaking = pack(code, voice_sample) * 320
    assert microphone_level(silence, sample_format) == 0
    assert 0 < microphone_level(quiet, sample_format) < microphone_level(speaking, sample_format) < 1


@pytest.mark.parametrize("action", ["escape", "deactivate", "settings", "text", "new chat"])
def test_cancelled_capture_never_submits_without_keyup(voice, action):
    window, mic, _ = voice
    open_voice(window)
    press(window)
    mic.audio.emit(b"discard me")
    wait_for(lambda: window.input.toPlainText() == "discard me")
    if action == "escape":
        QTest.keyClick(window.input, Qt.Key.Key_Escape)
    elif action == "deactivate":
        QApplication.sendEvent(window, QEvent(QEvent.Type.WindowDeactivate))
    elif action == "settings":
        window._toggle_settings()
    elif action == "text":
        window.voice_exit.click()
        QApplication.sendEvent(window.input, QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ", True))
    else:
        window.create_new_session()
    assert not mic.active
    release(window)
    wait_for(lambda: window._ptt.state is State.IDLE)
    assert window.input.toPlainText() == "" and not window.service.inference.requests


def test_cancel_during_finalization_discards_late_result(voice):
    window, mic, stt = voice
    open_voice(window)
    press(window)
    mic.audio.emit(b"late final")
    stt.finish.clear()
    release(window)
    assert stt.finalizing.wait(2)
    QTest.keyClick(window.input, Qt.Key.Key_Escape)
    stt.finish.set()
    wait_for(lambda: window._ptt.state is State.IDLE)
    assert not mic.active and not window.service.inference.requests


def test_spoken_first_send_materializes_new_chat_once_and_preserves_drafts(voice, tmp_path):
    window, mic, _ = voice
    window.service.inference.supports_local_document_inputs = True
    window.input.setPlainText("First chat draft")
    previous = window.service.store.session_id
    open_voice(window)
    window.create_new_session()
    wait_for(lambda: window._ptt.state is State.IDLE)
    assert window._pending_new_chat and window._voice_view_active
    assert window.service.store.session_id == previous
    window._voice_draft = "Second chat draft"
    attachment = tmp_path / "voice-context.txt"
    attachment.write_text("Synthetic context for the spoken turn", encoding="utf-8")
    window.attachment_tray.add_paths((attachment,))
    wait_for(lambda: window.attachment_tray.ready)
    references = window.attachment_tray.references

    press(window)
    mic.audio.emit(b"new spoken chat")
    release(window)
    wait_for(lambda: window.thread is None and bool(window.service.inference.requests))

    assert window.service.store.session_id != previous
    assert len(window.service.inference.requests) == 1
    assert "Synthetic context for the spoken turn" in window.service.inference.requests[0][-1]["content"]
    assert window.service.store.messages()[0]["content"] == "NEW SPOKEN CHAT"
    assert window.service.store.visible_messages()[0].attachments == references
    assert window.attachment_tray.count == 0
    assert window._conversation_drafts[previous] == "First chat draft"
    window.voice_exit.click()
    assert window.input.toPlainText() == "Second chat draft"


def test_spoken_skill_uses_the_installed_copy_on_first_send(voice, installed_voice_skill):
    window, mic, _ = voice
    window.service.skill_registry = installed_voice_skill
    window.create_new_session()
    window.input.setPlainText("Keep my typed draft")
    open_voice(window)

    spoken = "Use the Brand Kit skill to draft a welcome message."
    press(window)
    mic.audio.emit(spoken.encode())
    release(window)
    model = window.service.inference
    wait_for(lambda: window.thread is None and bool(model.requests))
    assert len(model.requests) == 1
    assert skill_payload(model.requests[0]) == {"name": "brand-kit", "instructions": BODY}
    user = window.service.store.visible_messages()[0]
    assert user.content == spoken.upper() and user.skill_name == "brand-kit"
    assert window.service.active_skill is None
    window.voice_exit.click()
    assert window.input.toPlainText() == "Keep my typed draft"


def test_closing_voice_owner_drains_recognizer_and_microphone(voice):
    window, mic, recognizer = voice
    open_voice(window)
    press(window)
    assert mic.active
    window.close()
    assert not mic.active
    assert recognizer.unloaded.is_set()
    assert not window.service.inference.requests


def test_profile_lock_cancels_and_drains_cloud_transcription(windows, monkeypatch, tmp_path):
    from app.vault.engine import Vault
    from app.vault.session import ProfileSession

    window = windows()
    session = ProfileSession(Vault.create(tmp_path / "voice-profile", b"synthetic test profile"))
    window.bind_profile(session)
    mic = Microphone()
    monkeypatch.setattr(window._ptt, "microphone", mic)
    mic.audio.connect(window._ptt._audio)
    started, finished = Event(), Event()

    def transcribe(payload, *, cancellation):
        started.set()
        assert cancellation.wait(5)
        finished.set()
        return "Discard this result"

    window.inference.cloud = SimpleNamespace(transcribe_voice=transcribe)
    monkeypatch.setattr(window, "_ensure_cloud_ready", lambda: True)
    window.service.select_voice_settings(model=GPT_TRANSCRIBE)
    open_voice(window)
    press(window)
    mic.audio.emit(b"synthetic audio ")
    release(window)
    assert started.wait(2)

    session.lock()
    assert finished.is_set() and not mic.active
    QApplication.processEvents()
    assert not window.service.inference.requests


@pytest.mark.parametrize("failure", ["missing", "disconnect", "decode"])
def test_audio_or_recognition_failure_recovers_without_sending_partial(voice, failure):
    window, mic, stt = voice
    open_voice(window)
    mic.missing = failure == "missing"
    stt.fail = failure == "decode"
    press(window)
    if mic.active:
        mic.audio.emit(b"partial")
        if failure == "disconnect":
            mic.failed.emit("The microphone disconnected.")
    release(window)
    wait_for(lambda: window._ptt.state is State.ERROR and window._ptt.future is None)
    assert not mic.active and not window.service.inference.requests
    mic.missing = stt.fail = False
    press(window)
    release(window)
    wait_for(lambda: window._ptt.state is State.IDLE)
    assert not window.service.inference.requests and "No speech recognized" in window._voice_hint.text()


def test_custom_shortcut_tolerates_modifier_released_before_trigger_key(voice):
    window, mic, _ = voice
    window.service.select_voice_settings(push_to_talk_shortcut="Ctrl+K")
    open_voice(window)
    assert window._voice_hint.text() == "Ready - Hold Ctrl+K to talk"
    press(window)
    release(window)
    assert mic.starts == 0
    QTest.keyPress(window.input, Qt.Key.Key_Control)
    QApplication.sendEvent(window.input, QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier, "k"))
    assert mic.active
    mic.audio.emit(b"custom")
    QTest.keyRelease(window.input, Qt.Key.Key_Control)
    release(window, key=Qt.Key.Key_K)
    wait_for(lambda: window.thread is None and bool(window.service.inference.requests))
    assert window.service.store.messages()[0]["content"] == "CUSTOM"


def test_existing_mode_failure_rolls_back_inside_shared_service_admission(windows):
    window = windows("local")
    service = window.service
    original = service.inference.set_mode

    def partial_failure(mode):
        original(mode)
        if mode == "cloud":
            raise InferenceUnavailable("synthetic mode failure")

    service.inference.set_mode = partial_failure
    window.model_selector.setCurrentIndex(window.model_selector.findData("cloud"))
    assert service.inference.mode == window.inference.mode == "local"
    assert service._run_lock.acquire(blocking=False)
    service._run_lock.release()


def test_public_audio_drives_real_streaming_composer_then_normal_chat(windows, monkeypatch):
    fixture = os.getenv("ORSI_TEST_WAV")
    if not fixture:
        pytest.skip("Set ORSI_TEST_WAV to a 16 kHz English WAV with at least ten words to run real CPU recognition.")
    window = windows()
    ptt = window._ptt
    mic = Microphone()
    monkeypatch.setattr(ptt, "microphone", mic)
    mic.audio.connect(ptt._audio)
    mic.failed.connect(ptt._capture_error)
    open_voice(window)
    press(window)
    with wave.open(fixture, "rb") as source:
        while pcm := source.readframes(1600):
            mic.audio.emit(pcm)
            QApplication.processEvents()
            sleep(0.015)
    wait_for(lambda: len(window.input.toPlainText().split()) > 5)
    assert window.voice_orb.width() == 116 and window.voice_status.isVisible()
    assert mic.active and not window.service.inference.requests
    release(window)
    wait_for(lambda: window.thread is None and bool(window.service.inference.requests))
    assert not mic.active and len(window.service.inference.requests) == 1
    assert len(window.service.store.messages()[0]["content"].split()) > 10
    assert window.service.store.messages()[1]["content"] == "Reply"

def test_qt_microphone_release_freezes_capture_before_draining_buffer(windows):
    from types import SimpleNamespace

    from app.voice.audio import Microphone as QtMicrophone

    events = []
    device = QtMicrophone(windows())
    device.source = SimpleNamespace(suspend=lambda: events.append("suspend"),
                                    stop=lambda: events.append("stop"),
                                    deleteLater=lambda: events.append("dispose"))

    def read():
        events.append("read")
        return b"tail"

    device.io = SimpleNamespace(readAll=read)
    assert device.stop(flush=True) == b"tail"
    assert events == ["suspend", "read", "stop", "dispose"]
    assert device.source is device.io is None

def test_qt_microphone_accepts_native_success_and_reports_native_stop(windows, monkeypatch):
    from types import SimpleNamespace
    from PySide6.QtCore import QBuffer
    from PySide6.QtMultimedia import QtAudio
    from app.voice import audio

    class Source(QObject):
        stateChanged = Signal(object)

        def __init__(self, device, fmt, parent):
            super().__init__(parent)
            self.io = QBuffer(self)
            self.current_state = QtAudio.State.IdleState

        def start(self):
            self.io.open(QBuffer.OpenModeFlag.ReadOnly)
            return self.io

        def error(self):
            return QtAudio.Error.NoError

        def state(self):
            return self.current_state

        def stop(self):
            self.io.close()

    device = SimpleNamespace(isNull=lambda: False, isFormatSupported=lambda fmt: True)
    monkeypatch.setattr(audio, "QMediaDevices", SimpleNamespace(defaultAudioInput=lambda: device))
    monkeypatch.setattr(audio, "QAudioSource", Source)
    mic = audio.Microphone()
    failures = []
    mic.failed.connect(failures.append)
    mic.start(None)
    try:
        mic.source.stateChanged.emit(QtAudio.State.IdleState)
        assert not failures
        mic.source.current_state = QtAudio.State.StoppedState
        mic.source.stateChanged.emit(QtAudio.State.StoppedState)
        assert failures == ["The microphone disconnected or stopped."]
    finally:
        mic.stop()
