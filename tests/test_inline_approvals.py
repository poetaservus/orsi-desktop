from __future__ import annotations

import os
from threading import Event
from time import monotonic
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QPlainTextEdit

from app.ui.main_window import MainWindow


class ApprovalService:
    def __init__(self):
        self.statuses = {"one": "pending", "two": "pending"}
        self.decisions = []

    def estimated_context_tokens(self):
        return 0

    def approval_status(self, approval_id):
        return self.statuses.get(approval_id)

    def resolve_approval(self, approval_id, approved):
        if self.approval_status(approval_id) == "pending":
            self.decisions.append((approval_id, approved))
            self.statuses[approval_id] = "approved" if approved else "denied"


def record(**changes):
    values = dict(approval_id="one", capability="filesystem.write_text",
                  resource="C:/workspace/example.txt", approval_preview="Exact file content\n",
                  expires_at=monotonic() + 300)
    return SimpleNamespace(**(values | changes))


def settle_composer(window):
    for _ in range(100):
        QApplication.processEvents()
        if window._approval_transition is None:
            return
        QTest.qWait(10)
    raise AssertionError("Composer animation did not finish.")


@pytest.fixture
def ui():
    app = QApplication.instance() or QApplication([])
    service = ApprovalService()
    window = MainWindow(service, "test")
    window.show()
    window.activateWindow()
    app.processEvents()
    yield app, window, service
    window.close()
    app.processEvents()


@pytest.mark.parametrize("key,approved", [(Qt.Key.Key_Return, True),
                                         (Qt.Key.Key_Enter, True), (Qt.Key.Key_Escape, False)])
def test_keyboard_review_is_inline_preserves_draft_and_resolves_once(ui, key, approved):
    app, window, service = ui
    message_height = window.composer.height()
    window.input.setPlainText("Unsent draft")
    window._show_approval(record())
    app.processEvents()
    panel = window._approval_panel
    assert panel.parentWidget() is window.composer and not panel.isWindow()
    assert not window.findChildren(QDialog)
    assert window._composer_stack.currentWidget() is panel
    settle_composer(window)
    assert window.composer.height() == 280
    preview = panel.findChild(QPlainTextEdit, "approvalContent")
    assert preview.toPlainText() == "Exact file content\n" and preview.isReadOnly()
    preview.setFocus()
    app.processEvents()
    QTest.keyClick(preview, key)
    app.processEvents()
    assert service.decisions == [("one", approved)]
    settle_composer(window)
    assert window._approval_panel is None and window.composer.height() == message_height
    assert window.input.toPlainText() == "Unsent draft"
    assert window.input.hasFocus()
    assert window.chat._messages == []


def test_animation_reverses_mid_growth_and_keeps_bottom_anchored_on_resize(ui):
    _, window, service = ui
    message_height = window.composer.height()
    window._show_approval(record())
    window._approval_transition.setCurrentTime(100)
    growing_height = window.composer.height()
    assert message_height < growing_height < 280
    assert window.composer.geometry().bottom() == window._content.height() - 43
    window.resize(760, 600)
    assert window.composer.geometry().bottom() == window._content.height() - 43
    assert abs(window.composer.geometry().center().x() - window._content.rect().center().x()) <= 1
    window._approval_panel.finish(False)
    assert service.decisions == [("one", False)]
    assert window.composer.height() == growing_height
    window._approval_transition.setCurrentTime(100)
    assert message_height < window.composer.height() < growing_height
    settle_composer(window)
    assert window.composer.height() == message_height


@pytest.mark.parametrize("approved", [True, False])
def test_shell_command_details_are_visible_and_can_be_approved_or_declined(ui, approved):
    app, window, service = ui
    preview = 'Run with your account access\n{"workdir":"C:/project","command":"Get-ChildItem | Select-Object -First 1","timeout_seconds":60}'
    window._show_approval(record(capability="shell.run", resource="C:/project", approval_preview=preview))
    app.processEvents()
    panel = window._approval_panel
    assert panel is not None
    details = panel.findChild(QPlainTextEdit, "approvalDetails")
    assert details.isReadOnly() and details.toPlainText() == preview
    panel.finish(approved)
    assert service.decisions == [("one", approved)]


def test_new_approval_reverses_retraction_without_old_animation_overwriting_it(ui):
    _, window, service = ui
    message_height = window.composer.height()
    window._show_approval(record())
    settle_composer(window)
    window._approval_panel.finish(True)
    window._approval_transition.setCurrentTime(180)
    retracting_height = window.composer.height()
    assert message_height < retracting_height < 154
    window._show_approval(record(approval_id="two", capability="filesystem.mkdir", approval_preview=None))
    assert window.composer.height() == retracting_height
    settle_composer(window)
    assert window.composer.height() == 154 and window._approval_panel is not None
    assert service.decisions == [("one", True)]
    window.close()
    assert window._approval_transition is None and window.composer.height() == message_height
    assert service.decisions == [("one", True), ("two", False)]


@pytest.mark.parametrize("changes", [dict(capability="unknown"), dict(resource=None),
                                     dict(approval_preview=None)])
def test_malformed_operation_is_denied_without_opening_review(ui, changes):
    _, window, service = ui
    window._show_approval(record(**changes))
    assert window._approval_panel is None
    assert service.decisions == [("one", False)]


def test_second_request_cannot_replace_the_operation_being_reviewed(ui):
    _, window, service = ui
    window._show_approval(record())
    original = window._approval_panel
    window._show_approval(record(approval_id="two", resource="C:/different.txt"))
    assert window._approval_panel is original
    assert service.decisions == [("two", False)]
    original.finish(True)
    original.finish(True)
    assert service.decisions == [("two", False), ("one", True)]


def test_allowlisted_launch_shows_executable_and_file_in_inline_review(ui):
    app, window, service = ui
    details = "Launch Blender\nExecutable: C:/Blender/blender.exe\nOpen file: C:/workspace/scene.blend"
    window._show_approval(record(capability="application.launch",
                                resource="C:/Blender/blender.exe", approval_preview=details))
    app.processEvents()
    panel = window._approval_panel
    assert panel.findChild(QPlainTextEdit, "approvalDetails").toPlainText() == details
    QTest.keyClick(panel, Qt.Key.Key_Escape)
    app.processEvents()
    assert service.decisions == [("one", False)] and window._approval_panel is None


def test_cancellation_and_stale_approval_restore_the_composer(ui):
    app, window, service = ui
    window._show_approval(record())
    service.statuses["one"] = "cancelled"
    QTest.qWait(150)
    app.processEvents()
    assert window._approval_panel is None and not service.decisions
    window._show_approval(record())
    assert window._approval_panel is None


def test_review_shows_time_remaining_and_closes_on_expiry(ui, monkeypatch):
    from app.ui import approvals

    _, window, service = ui
    clock = [10.0]
    monkeypatch.setattr(approvals, "monotonic", lambda: clock[0])
    window._show_approval(record(expires_at=310.0))
    panel = window._approval_panel
    hint = panel.findChild(QLabel, "approvalHint")
    assert "5:00 to approve" in hint.text()

    clock[0] += 228.0
    panel._refresh()
    assert "1:12 to approve" in hint.text()

    clock[0] = 310.0
    service.statuses["one"] = "expired"
    panel._refresh()
    panel.finish(True)
    assert window._approval_panel is None and service.decisions == []


@pytest.mark.skipif(os.name != "nt", reason="Windows host-write adapter.")
def test_saved_off_runs_native_write_with_status_and_no_composer_review(tmp_path, monkeypatch):
    from app.conversation.orchestrator import ConversationService
    from app.conversation.store import ConversationStore
    from app.state.storage import JsonStore
    from tests.test_tool_approval_preferences import native_runtime

    app = QApplication.instance() or QApplication([])
    target = tmp_path / "xyz.py"
    runtime = native_runtime(tmp_path, "filesystem.write_text", {"path": str(target), "text": "saved\n"})
    runtime.set_tool_approval_required(True)
    portable = tmp_path / "portable"
    service = ConversationService(runtime.model, ConversationStore(portable / "conversation.json"),
                                  agent_runtime=runtime, portable_root=portable)
    preferences = JsonStore(tmp_path / "ui.json")
    preferences.save({"tool_approval_required": False})
    entered, release = Event(), Event()
    original = runtime.executor.execute
    def hold(prepared, authorization):
        result = original(prepared, authorization)
        entered.set()
        release.wait(3)
        return result
    monkeypatch.setattr(runtime.executor, "execute", hold)
    window = MainWindow(service, "fixture", preferences_store=preferences)
    reviews, notifications = [], []
    window.approval_requested.connect(reviews.append)
    monkeypatch.setattr(window.notifications, "notify", notifications.append)
    try:
        window.show()
        window.input.setPlainText(f'Write text to "{target}":\nsaved')
        window.submit()
        # Cold language-detection imports can outlast the filesystem operation.
        # Keep Qt responsive while waiting for the worker and its status signals.
        deadline = monotonic() + 10
        while not entered.is_set() and monotonic() < deadline:
            QTest.qWait(10)
        assert entered.is_set()
        QTest.qWait(60)
        assert target.read_bytes() == b"saved\n"
        assert not runtime.tool_approval_required
        assert not reviews and "approval" not in notifications
        assert window._approval_panel is None
        assert window._composer_stack.currentWidget() is window._message_composer
        assert "Writing xyz.py…" in window.chat.technical_details.toPlainText()
        assert window.chat.activity_label.text() != "Writing xyz.py…"
    finally:
        release.set()
        deadline = monotonic() + 10
        while window.thread is not None and monotonic() < deadline:
            QTest.qWait(10)
        assert window.thread is None
        window.close()
        service.shutdown()


@pytest.mark.parametrize("full_local", [False, True])
def test_app_startup_uses_configured_access_without_warning(monkeypatch, tmp_path, full_local):
    import app.main as main
    import app.ui.profile_application as profiles
    import app.ui.profile_loading as loading
    import PySide6.QtWidgets as widgets
    from app.state.storage import JsonStore
    from app.ui.motion_runtime import MotionPolicy

    application = QApplication.instance() or QApplication([])
    selected = profiles.ProfileManager(tmp_path)
    selected.create(tmp_path / "profiles/selected", encrypted=False)
    selected.lock()
    expected_policy = MotionPolicy(reduced_motion=True, speed=2.0)
    JsonStore(selected.bootstrap.path.parent / "login_appearance_v1.json").save({
        "version": 1, "profile_id": selected.locator.profile_id, "theme_id": "original",
        "motion": {"reduced_motion": True, "speed": 2.0},
    })
    loading_policies = []
    config = SimpleNamespace(full_local_read_enabled=full_local)
    captured = {}
    owner_type, owners = profiles.ProfileApplication, []
    def owner_factory(*args, **kwargs):
        owner = owner_type(*args, **kwargs)
        owners.append(owner)
        return owner
    monkeypatch.setattr(main.sys, "argv", ["orsi"])
    monkeypatch.setattr(main, "PATHS", SimpleNamespace(root=tmp_path, state=tmp_path / "state", ensure_directories=lambda: None))
    monkeypatch.setattr(main, "configure_logging", lambda path: None)
    monkeypatch.setattr(main, "load_agent_feature_config", lambda: config)
    monkeypatch.setattr(widgets.QMessageBox, "question", lambda *args: pytest.fail("Startup warning"))
    monkeypatch.setattr(widgets, "QApplication", lambda args: application)
    monkeypatch.setattr(application, "exec", lambda: 0)
    monkeypatch.setattr(profiles, "ProfileApplication", owner_factory)
    def loading_cover(*, policy):
        loading_policies.append(policy)
        return SimpleNamespace(geometry=None, present=lambda: None,
                               dismiss=lambda **kwargs: None, deleteLater=lambda: None)
    monkeypatch.setattr(loading, "ProfileLoadingCover", loading_cover)

    def build(*, profile_session, **kwargs):
        assert profile_session._active
        captured.update(kwargs)
        return None, {"hostname": "test"}, None, None

    monkeypatch.setattr(main, "build_application", build)
    try:
        assert main.main() == 0
        assert loading_policies == [expected_policy]
        assert captured == dict(agent_config_override=config, full_local_read_acknowledged=full_local)
    finally:
        for owner in owners:
            owner.shutdown()
            if owner.window is not None:
                owner.window.close()
            application.removeEventFilter(owner)
            owner.deleteLater()
        application.processEvents()
