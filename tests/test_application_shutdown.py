import os
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtTest import QTest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.inference.engine import InferenceEngine
from app.inference.hybrid import HybridInferenceEngine
from app.state.storage import JsonStore
from app.ui.main_window import MainWindow


class BlockingBackend(InferenceEngine):
    def __init__(self):
        self.started, self.released = Event(), Event()
        self.close_calls = 0

    def respond(self, messages):
        self.started.set()
        assert self.released.wait(5)
        return "Stopped"

    def close(self):
        self.close_calls += 1
        self.released.set()


def wait_for_close(window, app):
    deadline = monotonic() + 5
    while not window._close_complete and monotonic() < deadline:
        app.processEvents()
        QTest.qWait(10)
    assert window._close_complete


def test_window_close_cancels_response_waits_for_worker_and_saves_preferences(tmp_path):
    app = QApplication.instance() or QApplication([])
    backend = BlockingBackend()
    inference = HybridInferenceEngine(local=backend, cloud=None)
    service = ConversationService(inference, ConversationStore(tmp_path / "chat.json"))
    window = MainWindow(service, "TEST", inference=inference,
                        preferences_store=JsonStore(tmp_path / "preferences.json"))
    window.show()
    window.input.setPlainText("hello")
    window.submit()
    try:
        assert backend.started.wait(3)
        window.greeting_input.setText("Saved during close")
        save = Mock(wraps=window._save_greeting_message)
        window._save_greeting_message = save
        window.window_controls.close_button.click()
        wait_for_close(window, app)
        assert window.thread is None
        assert not window.isVisible()
        assert backend.close_calls == 1
        save.assert_called_once()
    finally:
        backend.released.set()
        service.shutdown()
        if window.thread is not None:
            window.thread.quit()
            window.thread.wait(5000)
        window.close()


def test_preference_failure_still_closes_inference(tmp_path):
    app = QApplication.instance() or QApplication([])
    backend = BlockingBackend()
    inference = HybridInferenceEngine(local=backend, cloud=None)
    window = MainWindow(None, "TEST", inference=inference)
    window._greeting_save_timer.start(1000)
    window._save_greeting_message = Mock(side_effect=OSError("unwritable settings"))
    window.close()
    wait_for_close(window, app)
    assert backend.close_calls == 1
    assert window._shutdown_failed


def test_slow_session_save_keeps_gui_live_and_closes_only_once(tmp_path):
    app = QApplication.instance() or QApplication([])
    backend = BlockingBackend()
    inference = HybridInferenceEngine(local=backend, cloud=None)
    store = ConversationStore(tmp_path / "chat.json")
    store.append("user", "Synthetic retained history")
    service = ConversationService(inference, store)
    window = MainWindow(service, "TEST", inference=inference)
    save_started, release_save = Event(), Event()
    close_session = store.close_session

    def slow_save():
        save_started.set()
        assert release_save.wait(5)
        close_session()

    store.close_session = Mock(side_effect=slow_save)
    beats = []
    timer = QTimer(window, interval=10)
    timer.timeout.connect(lambda: beats.append(save_started.is_set()))
    timer.start()
    try:
        window.show()
        window.close()
        window.close()
        deadline = monotonic() + 2
        while not any(beats) and monotonic() < deadline:
            QTest.qWait(10)
        assert any(beats)
        assert window.isVisible()
    finally:
        release_save.set()
        wait_for_close(window, app)
    assert not window.isVisible()
    assert not window._shutdown_failed
    assert backend.close_calls == 1
    store.close_session.assert_called_once()
    assert JsonStore(store.path).load()["session_status"] == "closed"
    assert ConversationStore(store.path).messages() == [{"role": "user", "content": "Synthetic retained history"}]


@pytest.mark.parametrize("failure", ["window", "loop", None])
def test_entry_point_always_closes_model_even_when_service_cleanup_fails(monkeypatch, tmp_path, failure):
    import app.main as entry
    import app.ui.profile_application as profiles
    application = QApplication.instance() or QApplication([])
    inference = HybridInferenceEngine(local=BlockingBackend(), cloud=None)
    inference.close = Mock(wraps=inference.close)
    service = ConversationService(inference, ConversationStore(tmp_path / "chat.json"))
    service.shutdown = Mock(side_effect=RuntimeError("cleanup failed"))
    loop = Mock(return_value=0)
    window_factory = Mock(side_effect=MainWindow)
    owner_type, owners = profiles.ProfileApplication, []
    def owner_factory(*args, **kwargs):
        owner = owner_type(*args, **kwargs)
        # This fixture exercises an allocated legacy composition, not first-run setup.
        owner._legacy_selected = True
        owners.append(owner)
        return owner
    if failure == "window":
        window_factory.side_effect = RuntimeError("window failed")
    if failure == "loop":
        loop.side_effect = RuntimeError("loop failed")
    monkeypatch.setattr(application, "exec", loop)
    monkeypatch.setattr("PySide6.QtWidgets.QApplication", lambda *a: application)
    monkeypatch.setattr(profiles, "MainWindow", window_factory)
    monkeypatch.setattr(profiles, "ProfileApplication", owner_factory)
    monkeypatch.setattr(entry, "configure_logging", Mock())
    monkeypatch.setattr(entry, "PATHS", SimpleNamespace(ensure_directories=Mock(), root=tmp_path, state=tmp_path / "state"))
    monkeypatch.setattr(entry, "load_agent_feature_config", lambda: SimpleNamespace(full_local_read_enabled=False))
    monkeypatch.setattr(entry, "build_application", lambda **k: (service, {"hostname": "TEST"}, None, inference))
    try:
        if failure:
            with pytest.raises(RuntimeError, match=f"{failure} failed"):
                entry.main()
        else:
            assert entry.main() == 1
        inference.close.assert_called_once()
        owners[0].shutdown()
        inference.close.assert_called_once()
    finally:
        # A failed assertion must not leave visible windows in later vault tests.
        for owner in owners:
            owner.shutdown()
            application.removeEventFilter(owner)
            application.aboutToQuit.disconnect(owner.shutdown)
            if owner.window is not None:
                owner.window.close()
            owner.deleteLater()
        application.processEvents()
    from app.ui.instance import DesktopInstance
    retry = DesktopInstance(tmp_path, application)
    try:
        assert retry.claim()  # Window/loop/service failures release startup ownership.
    finally:
        retry.close()
