"""Native status accounting and real Qt composer integration, without a provider."""
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.conversation.status_dashboard import aggregate_conversation, status_document
from app.inference.completion import CompletionMetadata, CompletionText, TokenUsage
from app.inference.engine import InferenceEngine
from app.inference.openai_metrics import OpenAIRequestMetrics
from app.state.storage import JsonStore


def completion(*, input=100, cached=40, output=20, total=None, reasoning=8, attempts=1,
               duration=100, event=10, text=None, identity=None, failure=None):
    return CompletionMetadata(finish_reason="stop", failure_reason=failure,
        usage=TokenUsage(input_tokens=input, cached_input_tokens=cached, output_tokens=output,
                         reasoning_tokens=reasoning, total_tokens=total),
        request_metrics=OpenAIRequestMetrics(outcome="completed", attempts=attempts, queue_ms=5.,
            duration_ms=float(duration), first_event_ms=float(event) if event is not None else None,
            first_text_ms=text, request_id=identity))


def conversation(*completions, status="completed", **outcome):
    history = [c.model_dump(mode="json") for c in completions]
    return {"messages": [{"role": "user", "content": "PRIVATE USER TEXT"},
        {"role": "assistant", "content": "PRIVATE ANSWER", "completion_history": history}],
        "turns": [{"assistant_index": 1, "started_at": "2026-11-12T10:00:00+00:00",
            "ended_at": "2026-11-12T10:00:02+00:00", "outcome": {"status": status,
                "model_requests": len(history), "completion_history": history, **outcome}}]}


def test_canonical_history_tokens_cache_denominator_and_reasoning_subset():
    data = conversation(completion(), completion(input=900, cached=90, output=80, reasoning=30, total=980))
    s = aggregate_conversation(data)
    assert s["model_requests"] == 2 and s["user_requests"] == 1
    assert (s["input_tokens"], s["cached_input_tokens"], s["uncached_input_tokens"]) == (1000, 130, 870)
    assert s["cache_hit_rate"] == 13  # Weighted token ratio, not mean of request percentages.
    assert s["output_tokens"] == 100 and s["reasoning_tokens"] == 38
    assert s["total_tokens"] == 1100 and s["average_tokens"] == 550  # Reasoning already in output.
    assert s["completed"] == 1 and s["success_rate"] == 100


def test_missing_cache_and_timings_are_excluded_and_usage_coverage_is_explicit():
    s = aggregate_conversation(conversation(completion(), completion(input=900, cached=None), CompletionMetadata()))
    assert s["cache_hit_rate"] == 40 and s["cache_input_tokens"] == 100
    assert s["cache_requests"] == 1 and s["uncached_input_tokens"] == 60
    assert s["usage_requests"] == 2 and s["model_requests"] == 3
    assert s["average_duration_ms"] == 100 and s["average_first_text_ms"] is None
    doc = status_document(s)
    assert "Pricing unavailable." in doc.model_dump_json()
    assert "2 of 3" in doc.fallbackText


def test_missing_usage_never_becomes_zero_and_empty_conversation_is_valid():
    unknown = aggregate_conversation(conversation(CompletionMetadata()))
    assert unknown["input_tokens"] is None and unknown["total_tokens"] is None
    assert unknown["cache_hit_rate"] is None and unknown["retries"] is None
    empty = aggregate_conversation({})
    assert empty["model_requests"] == empty["total_tokens"] == 0
    assert empty["success_rate"] is None and empty["cache_hit_rate"] is None
    doc = status_document(empty)
    assert doc.title == "O.R.S.I. Status"
    rows = {r["metric"]: r["value"] for r in doc.datasets[0].rows}
    assert rows["Run completion rate"] == "Unavailable"


def test_dashboard_rate_uses_recorded_runtime_outcomes():
    turns = [{"outcome": outcome} for outcome in (
        {"status": "completed", "fulfillment": "unknown"},
        {"status": "incomplete", "fulfillment": "unfinished"},
        {"status": "timed_out"},
        {"status": "cancelled"},
        None,
    )]
    doc = status_document(aggregate_conversation({"turns": turns}))
    rows = {r["metric"]: r["value"] for r in doc.datasets[0].rows}
    assert rows["Completed task runs"] == "2" and rows["Failed task runs"] == "1"
    assert rows["Run completion rate"] == "66.7%"


def test_repeated_request_ids_are_not_double_counted():
    c = completion(identity="a" * 32)
    s = aggregate_conversation(conversation(c, c))
    assert s["request_records"] == 1 and s["total_tokens"] == 120


def test_local_stop_placeholder_is_not_a_model_request_and_legacy_usage_is_retained():
    data = conversation(status="incomplete", model_requests=0,
        completion=CompletionMetadata(finish_reason="agent_task_unfinished", interrupted=True))
    s = aggregate_conversation(data)
    assert s["model_requests"] == 0 and s["total_tokens"] == 0
    data["turns"][0]["outcome"]["completion"] = completion()
    s = aggregate_conversation(data)
    assert s["model_requests"] == 1 and s["total_tokens"] == 120


def test_invalid_subset_metrics_are_unavailable_and_compaction_recovery_is_counted():
    s = aggregate_conversation(conversation(completion(input=100, cached=200, output=10, reasoning=20), compaction_failures=1))
    assert s["cache_hit_rate"] is None and s["reasoning_tokens"] is None and s["cached_input_tokens"] is None
    assert s["recovered"] == 1 and s["total_tokens"] == 110


@pytest.mark.parametrize("status,bucket", [("cancelled", "interrupted"), ("timed_out", "failed"),
    ("incomplete", "failed"), ("repeated_call", "failed"), ("transcript_limit", "failed"),
    ("approval_required", "unfinished"), (None, "unfinished")])
def test_failed_interrupted_and_unfinished_are_never_successful(status, bucket):
    s = aggregate_conversation(conversation(completion(), status=status))
    assert s["completed"] == 0 and s[bucket] == 1 and s["recovered"] == 0
    assert s["success_rate"] in (0, None)


def test_measured_performance_recovery_tools_and_compaction_details():
    data = conversation(completion(duration=100, event=10, text=50.),
        completion(duration=300, event=None, attempts=3, failure="stream_timeout"),
        context_compactions=2, compaction_failures=1,
        last_compaction={"created_at": "2026-11-12T10:00:01+00:00", "before_tokens": 1000, "after_tokens": 400})
    data["turns"][0]["settled_calls"] = [
        {"result": {"duration_ms": 50}, "call": {"arguments": {"secret": "PRIVATE TOOL DATA"}}},
        {"result": {"duration_ms": None}}]
    s = aggregate_conversation(data)
    assert s["retries"] == 2 and s["recovered"] == 1 and s["provider_attempts"] == 4
    assert s["average_duration_ms"] == s["median_duration_ms"] == 200
    assert s["average_first_event_ms"] == 10 and s["average_first_text_ms"] == 50
    assert s["average_tool_ms"] == 50 and s["tool_executions"] == 2 and s["average_task_ms"] == 2000
    assert s["model_processing_ms"] == 400 and s["provider_timeouts"] == 1
    assert s["compactions"] == 2 and s["compaction_failures"] == 1
    doc = status_document(s, context_used=500, context_limit=2000, context_basis="Estimated")
    rows = {r["metric"]: r["value"] for r in doc.datasets[0].rows}
    assert rows["Tokens reduced by last compaction"] == "600"
    assert rows["Context utilization"] == "25.0%" and rows["Remaining context budget"] == "1,500"
    assert "PRIVATE" not in doc.model_dump_json()


def test_legacy_malformed_optional_records_and_unknown_context_are_safe():
    data = {"messages": [None, {"role": "user"}, {"role": "assistant", "completion_history": [None, {}, {"usage": "bad"}]}],
            "turns": [None, {"outcome": {"status": []}, "started_at": "invalid"}]}
    s = aggregate_conversation(data)
    doc = status_document(s)
    rows = {r["metric"]: r["value"] for r in doc.datasets[0].rows}
    assert rows["Context capacity"] == rows["Context usage"] == "Unavailable"
    assert s["completed"] == 0 and s["compaction_failures"] is None


class OfflineModel(InferenceEngine):
    mode = "cloud"
    available_modes = ("cloud",)
    active_model = "gpt-6-luna"
    cloud_provider_name = "Offline fixture"
    cloud_has_api_key = False
    context_length = 16000

    def __init__(self):
        self.requests = []

    def respond(self, messages):
        self.requests.append(messages)
        return CompletionText("Hello back", completion())

    def consume_notice(self):
        return None


def test_service_dispatch_is_local_and_repeated_status_does_not_change_records(tmp_path, monkeypatch):
    model = OfflineModel()
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    try:
        service.run("Hello")
        original = service.store.path.read_bytes()
        turns = service._turn_result
        monkeypatch.setattr(service, "_run_turn", lambda *a, **k: pytest.fail("status admitted an agent turn"))
        monkeypatch.setattr(model, "respond", lambda *a, **k: pytest.fail("status invoked inference"))
        for _ in range(3):
            result = service.run("  /status \n")
            assert result.interactive_response.title == "O.R.S.I. Status"
            assert result.completion_history == ()
        assert service.store.path.read_bytes() == original and service._turn_result is turns
        assert len(model.requests) == 1
        assert service.store.status_snapshot()["model_requests"] == 1
    finally:
        service.shutdown()


def test_status_cache_invalidates_on_conversation_change_and_reset(tmp_path, monkeypatch):
    import app.conversation.status_dashboard as status
    service = ConversationService(OfflineModel(), ConversationStore(tmp_path / "chat.json"))
    original = status.aggregate_conversation
    calls = []
    def counted(value, **kwargs):
        calls.append(1)
        return original(value, **kwargs)
    monkeypatch.setattr(status, "aggregate_conversation", counted)
    try:
        assert service.store.status_snapshot()["user_requests"] == 0
        service.store.status_snapshot()
        assert len(calls) == 1
        service.run("Hello")
        assert service.store.status_snapshot()["user_requests"] == 1 and len(calls) == 2
        service.new_session()
        assert service.store.status_snapshot()["user_requests"] == 0 and len(calls) == 3
        service.store.forget_protected_state()
        assert service.store._status_cache is None
    finally:
        service.shutdown()


def test_other_slash_commands_retain_their_existing_dispatch(tmp_path):
    model = OfflineModel()
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    try:
        service.select_interactive_responses(True)
        service.run("/ui show a table")
        service.run("/status explain")
        assert len(model.requests) == 2
        assert service.store.status_snapshot()["user_requests"] == 2
    finally:
        service.shutdown()


def test_status_does_not_invent_backend_context_limit_and_reports_selected_model(tmp_path):
    from tests.test_conversation import RecordingInference
    model = RecordingInference(CompletionText("Hello back", completion()))
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    try:
        service.run("Hello")  # Its budget helper uses a compatibility fallback window.
        doc = service.status_dashboard()
        rows = {r["metric"]: r["value"] for r in doc.datasets[0].rows}
        assert rows["Context capacity"] == "Unavailable"
        model.mode = "cloud"
        model.active_model = "gpt-6-luna"
        model.cloud_provider_name = "Offline fixture"
        model.cloud_model_catalog = SimpleNamespace(current_profile=SimpleNamespace(reasoning_effort="high"))
        rows = {r["metric"]: r["value"] for r in service.status_dashboard().datasets[0].rows}
        assert rows["Active model"] == "gpt-6-luna" and rows["Reasoning effort"] == "high"
        assert rows["Provider"] == "Offline fixture"
    finally:
        service.shutdown()


@pytest.fixture
def qt():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_real_composer_dispatch_refresh_theme_and_narrow_rendering(qt, tmp_path, monkeypatch):
    from PySide6.QtCore import QAbstractAnimation, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton
    from app.ui.main_window import MainWindow
    from tests.test_attachment_composer import wait_for
    model = OfflineModel()
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    window = MainWindow(service, "SYNTHETIC STATUS", inference=model,
        preferences_store=JsonStore(tmp_path / "preferences.json"))
    window.show()
    monkeypatch.setattr(window, "_ensure_cloud_ready", lambda: pytest.fail("status requested credentials"))
    monkeypatch.setattr(service, "run", lambda *a, **k: pytest.fail("status used the conversation worker"))
    window.startup_error = "Synthetic unavailable backend"
    try:
        assert not service.interactive_settings.irui_enabled
        window.input.setPlainText("/status")
        QTest.keyClick(window.input, Qt.Key.Key_Return)
        wait_for(lambda: window.thread is None)
        assert window.input.toPlainText() == ""
        band = window._status_band
        wait_for(lambda: band.message.status_disclosure.animation.state() == QAbstractAnimation.State.Stopped)
        assert band.message.interactive_response is not None
        panel = band.message.interactive_response
        assert not panel.isHidden() and panel.widgets["cache"].toolTip().startswith("Cached input / input tokens")
        assert service.store.messages() == [] and not model.requests
        count = len(window.chat._message_bands)
        panel.controls["section"][1].setCurrentIndex(2)
        qt.processEvents()
        refresh = next(b for b in panel.findChildren(QPushButton) if b.text() == "Refresh")
        QTest.mouseClick(refresh, Qt.MouseButton.LeftButton)
        wait_for(lambda: window.thread is None)
        assert window._status_band is band and len(window.chat._message_bands) == count
        assert band.message.interactive_response.state["section"] == "tokens"
        first_panel = band.message.interactive_response
        expanded_height = band.message.height()
        QTest.mouseClick(band.status_toggle, Qt.MouseButton.LeftButton)
        wait_for(first_panel.isHidden)
        assert first_panel.isHidden() and not band.status_toggle.isChecked()
        assert band.status_toggle.arrowType() == Qt.ArrowType.RightArrow
        wait_for(lambda: band.message.height() < expanded_height)
        assert window.grab().save(str(tmp_path / "native-status-collapsed.png"))
        window.input.setPlainText("/status")
        window.submit()
        wait_for(lambda: window.thread is None)
        second_band = window._status_band
        second_panel = second_band.message.interactive_response
        wait_for(lambda: second_band.message.status_disclosure.animation.state() == QAbstractAnimation.State.Stopped)
        assert second_band is not band and len(window.chat._message_bands) == count + 1
        assert second_band.status_toggle.isChecked() and not second_panel.isHidden()
        assert second_band.status_toggle.arrowType() == Qt.ArrowType.DownArrow
        assert first_panel is band.message.interactive_response and first_panel.isHidden()
        assert second_panel.state["section"] == "overview" and not model.requests
        # Refresh an earlier dashboard after opening a newer one.
        QTest.mouseClick(band.status_toggle, Qt.MouseButton.LeftButton)
        wait_for(lambda: band.message.status_disclosure.animation.state() == QAbstractAnimation.State.Stopped)
        refresh = next(b for b in first_panel.findChildren(QPushButton) if b.text() == "Refresh")
        QTest.mouseClick(refresh, Qt.MouseButton.LeftButton)
        wait_for(lambda: window.thread is None)
        assert band.message.interactive_response is not first_panel
        assert band.message.interactive_response.state["section"] == "tokens"
        assert second_band.message.interactive_response is second_panel
        assert window._status_band is second_band and len(window.chat._message_bands) == count + 1
        # Each disclosure also supports the keyboard and retains its controls.
        second_band.status_toggle.setFocus()
        QTest.keyClick(second_band.status_toggle, Qt.Key.Key_Space)
        wait_for(second_panel.isHidden)
        assert second_panel.isHidden()
        QTest.keyClick(second_band.status_toggle, Qt.Key.Key_Space)
        wait_for(lambda: second_band.message.status_disclosure.animation.state() == QAbstractAnimation.State.Stopped)
        assert not second_panel.isHidden() and second_panel.state["section"] == "overview"
        band = second_band
        window.theme_controller.repository.add({"manifest": {"version": 1, "id": "statuslight", "name": "Status light",
            "background": {"type": "solid", "color": "#ffffff"}, "palette": {"surface": "#ffffff", "text": "#000000",
                "text_muted": "#222222", "border": "#777777", "focus": "#000000"}}, "assets": {}})
        for theme in ("original", "statuslight"):
            window.theme_controller.select(theme)
            for width in (760, 1280):
                window.resize(width, 900)
                qt.processEvents()
                window.chat.refresh_theme()
                qt.processEvents()
                panel = band.message.interactive_response
                assert panel.root.width() <= band.message.width()
                assert panel.widgets["summary"]._active_columns >= 1
                assert band.status_toggle.width() <= band.message.width()
            window.chat.verticalScrollBar().setValue(0)
            qt.processEvents()
            assert window.grab().save(str(tmp_path / f"native-status-{theme}.png"))
        assert not model.requests and service.store.messages() == []
    finally:
        if window.thread is not None:
            wait_for(lambda: window.thread is None)
        window.close()


def test_status_disclosure_clips_without_reflow_and_uses_motion_settings(qt, tmp_path, monkeypatch):
    from PySide6.QtCore import QAbstractAnimation, QPoint
    from PySide6.QtTest import QTest
    from app.settings.motion import SPEEDS
    from app.ui.main_window import MainWindow
    from tests.test_attachment_composer import wait_for

    model = OfflineModel()
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    window = MainWindow(service, "SYNTHETIC STATUS", inference=model,
        preferences_store=JsonStore(tmp_path / "preferences.json"))
    window.resize(960, 900)
    window.show()
    try:
        window.animation_speed_slider.setValue(SPEEDS.index(0.5))
        window.input.setPlainText("/status")
        window.submit()
        wait_for(lambda: window.thread is None)
        if window._intro_transition is not None:
            window._intro_transition.setCurrentTime(window._intro_transition.duration())
        band = window._status_band
        disclosure = band.message.status_disclosure
        panel = band.message.interactive_response
        animation = disclosure.animation
        assert animation.state() == QAbstractAnimation.State.Running and animation.duration() == 480
        animation.pause()
        QTest.qWait(30)  # Let the newly shown tables finish sizing their rows.
        panel_size, message_width = panel.size(), band.message.width()
        message_left = band.message.mapTo(window, QPoint()).x()
        monkeypatch.setattr(window.chat, "refresh_theme", lambda: pytest.fail("Disclosure reflows the full chat"))
        window.chat._follow_tail = False
        animation.setCurrentTime(animation.duration() // 2)
        qt.processEvents()
        middle = disclosure.height()
        assert 0 < middle < panel_size.height()
        assert disclosure.geometry().bottom() < band.message.height()
        assert panel.size() == panel_size and band.message.width() == message_width
        assert band.message.mapTo(window, QPoint()).x() == message_left
        window.chat.verticalScrollBar().setValue(0)
        assert not panel.widgets["summary"].visibleRegion().isEmpty()
        assert window.grab().save(str(tmp_path / "status-opening.png"))

        window.animation_speed_slider.setValue(SPEEDS.index(2.0))
        assert animation.duration() == 120 and disclosure.height() == middle
        band.status_toggle.click()
        assert animation.state() == QAbstractAnimation.State.Running and disclosure.height() == middle
        animation.pause()
        animation.setCurrentTime(animation.duration() // 2)
        qt.processEvents()
        assert 0 < disclosure.height() < middle and panel.size() == panel_size
        assert band.message.mapTo(window, QPoint()).x() == message_left
        assert window.grab().save(str(tmp_path / "status-closing.png"))

        window.reduced_motion_toggle.click()
        assert animation.state() == QAbstractAnimation.State.Stopped
        assert disclosure.height() == 0 and panel.isHidden()
        assert band.message.width() == message_width
        band.status_toggle.click()
        assert animation.state() == QAbstractAnimation.State.Stopped
        assert disclosure.height() == panel.height() and not panel.isHidden()
        qt.processEvents()
        assert disclosure.geometry().bottom() < band.message.height()
        assert window.grab().save(str(tmp_path / "status-open.png"))
        band.status_toggle.click()
        assert disclosure.height() == 0 and panel.isHidden()
        assert model.requests == [] and service.store.messages() == []
    finally:
        window.close()
        wait_for(lambda: window._close_complete)


def test_populated_gui_uses_reported_context_and_bypasses_unready_attachments(qt, tmp_path, monkeypatch):
    from app.ui.main_window import MainWindow
    from tests.test_attachment_composer import wait_for
    model = OfflineModel()
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    service.run("Hello")
    original = service.store.path.read_bytes()
    window = MainWindow(service, "SYNTHETIC STATUS", inference=model,
        preferences_store=JsonStore(tmp_path / "preferences.json"))
    window.show()
    review_enabled = window.operation_review_button.isEnabled()
    monkeypatch.setattr(type(window.attachment_tray), "count", property(lambda _: 1))
    monkeypatch.setattr(type(window.attachment_tray), "ready", property(lambda _: False))
    monkeypatch.setattr(window, "_ensure_cloud_ready", lambda: pytest.fail("credentials requested"))
    try:
        window.input.setPlainText("/status")
        window.submit()
        wait_for(lambda: window.thread is None)
        panel = window._status_band.message.interactive_response
        rows = {r["metric"]: r["value"] for r in panel.document.datasets[0].rows}
        assert rows["Context usage"] == "120" and rows["Context capacity"] == "16,000"
        assert rows["User requests"] == rows["Model requests (recorded)"] == "1"
        assert rows["Run completion rate"] == "100.0%"
        value, = [widget.text() for node, widget in panel.displays if node.id == "success"]
        assert value == "100.0%"
        assert window.operation_review_button.isEnabled() == review_enabled
        assert len(model.requests) == 1 and service.store.path.read_bytes() == original
        assert window.attachment_tray.count == 1
    finally:
        if window.thread is not None:
            wait_for(lambda: window.thread is None)
        window.close()
