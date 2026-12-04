"""Context display follows request admission without changing context policy."""
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from app.agent.contracts import AgentRunStatus
from app.conversation.context import ContextBudget, calculate_context_budget
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.inference.completion import CompletionMetadata, TokenUsage
from app.inference.protocol import ModelResponse
from app.settings.compaction import CompactionConfig
from app.state.storage import JsonStore
from tests.test_auto_compaction import OBJECTIVE, Script, operations, pressured_messages, setup


@pytest.mark.parametrize("compact", [False, True])
def test_runtime_reports_selected_request_budget_after_compaction(setup, compact):
    make, _, _, _ = setup
    runtime, model, args = make([ModelResponse.text("Finished.")], enabled=compact)
    events = []
    messages = pressured_messages(15000 if compact else 10)
    result = runtime.run(messages, **args, context_observer=events.append)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    selected = [value for value in events if value is not None]
    assert len(selected) == len(model.requests) == 1
    expected = calculate_context_budget(model, model.requests[0], reserved_tokens=200)
    assert selected[0] == expected and selected[0].fits
    assert result.context_compactions == int(compact)
    assert len(model.summaries) == int(compact)
    assert (None in events) == compact
    assert all(type(value) is int for value in selected[0].diagnostic_values().values())


def test_context_observer_cannot_interrupt_execution_or_advertise_rejected_request(setup):
    make, _, _, _ = setup
    runtime, model, args = make([ModelResponse.text("Finished.")])
    def broken(_):
        raise RuntimeError("Display unavailable")
    result = runtime.run(pressured_messages(10), **args, context_observer=broken)
    assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 1
    runtime2, model2, args2 = make([])
    args2["turn_id"] = "rejected-turn"
    events = []
    result2 = runtime2.run([{"role": "user", "content": "x" * 30000}], **args2,
        context_observer=events.append)
    assert result2.status == AgentRunStatus.CONTEXT_LIMIT and not model2.requests
    assert not [value for value in events if value is not None]


def test_each_mid_turn_request_reports_its_projected_budget(setup):
    make, _, project, _ = setup
    model = Script(operations(project, 8))
    model.context_length = 10000
    runtime, _, args = make(model=model)
    events = []
    result = runtime.run([{"role": "user", "content": OBJECTIVE}], **args, context_observer=events.append)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert result.context_compactions >= 1 and result.capability_calls == 16
    selected = [value for value in events if value is not None]
    assert len(selected) == len(model.requests) == 17
    assert selected == [calculate_context_budget(model, request, reserved_tokens=200) for request in model.requests]
    assert all(value.fits for value in selected)


@pytest.fixture
def qt(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


@pytest.mark.parametrize("enabled", [False, True])
def test_forecast_marks_compaction_instead_of_claiming_active_context_is_full(qt, tmp_path, enabled):
    from app.ui.main_window import MainWindow
    used, limit, reserves = 1678804, 1050000, 128256
    budget = ContextBudget(model_context_limit=limit, system_message_tokens=1000,
        conversation_tokens=used-reserves-1200, structured_tool_history_tokens=0,
        capability_schema_reserve=200, requested_output_reserve=128000, safety_buffer=256,
        total_estimated_request_tokens=used, remaining_tokens=0)
    service = SimpleNamespace(composer_context_budget=lambda **_: budget,
        agent_runtime=SimpleNamespace(auto_compaction=CompactionConfig(enabled=enabled)))
    model = SimpleNamespace(mode="cloud", available_modes=("cloud",), context_length=limit,
        cloud_provider_name="Offline fixture", cloud_has_api_key=True, consume_notice=lambda: None)
    window = MainWindow(service, "TEST", inference=model,
        preferences_store=JsonStore(tmp_path / "preferences.json"))
    try:
        window.input.setPlainText("a" * 6351)
        window._refresh_context_draft()
        tooltip = window.context_window.toolTip()
        assert window.context_window.used_tokens == 1680937
        assert "160% (1,680,937 of 1,050,000 tokens)" in tooltip
        assert "Draft: 2,133" in tooltip and "Remaining: 0 tokens" in tooltip
        assert ("before automatic compaction" in tooltip) == enabled
        assert ("may reduce" in tooltip) == enabled
        # Crossing the soft threshold by editing the draft also changes its label.
        smaller = replace(budget, model_context_limit=5000, system_message_tokens=100,
            conversation_tokens=100, requested_output_reserve=512,
            total_estimated_request_tokens=1168, remaining_tokens=3832)
        service.composer_context_budget = lambda **_: smaller
        window.input.clear()
        window._update_context_window()
        assert "before automatic compaction" not in window.context_window.toolTip()
        window.input.setPlainText("a" * 9000)
        window._refresh_context_draft()
        assert ("before automatic compaction" in window.context_window.toolTip()) == enabled
    finally:
        window.close()


def test_worker_updates_live_gauge_and_ignores_late_events(qt, setup, monkeypatch):
    from app.ui.main_window import MainWindow
    from app.ui.worker import ConversationWorker
    from tests.test_attachment_composer import wait_for
    make, application, project, policy = setup
    entered, release = Event(), Event()
    def hold(_):
        entered.set()
        assert release.wait(10), "test did not release its provider"
        return ModelResponse.text("Finished.")
    runtime, model, _ = make([hold])
    service = ConversationService(model, ConversationStore(application / "state" / "gauge-chat.json"),
        agent_runtime=runtime, portable_root=application, allowed_read_roots=(project,), host_access_policy=policy)
    monkeypatch.setattr(MainWindow, "_load_tool_approval_required", lambda _: False)
    window = MainWindow(service, "TEST", semantic_progress_enabled=False,
        preferences_store=JsonStore(application / "state" / "gauge-preferences.json"))
    try:
        window.input.setPlainText("Check the request context.")
        window._refresh_context_draft()
        window.submit()
        assert "Preparing request context" in window.context_window.toolTip()
        wait_for(lambda: entered.is_set() and "Active request estimate" in window.context_window.toolTip())
        expected = calculate_context_budget(model, model.requests[-1], reserved_tokens=200)
        assert window.context_window.used_tokens == expected.total_estimated_request_tokens
        assert window.context_window.context_limit == expected.model_context_limit
        assert "Draft:" not in window.context_window.toolTip()
        current = window.context_window.toolTip()
        old_worker = ConversationWorker(service, "Earlier turn")
        old_worker.context_updated.connect(window._receive_context_budget)
        old_worker.context_updated.emit(None)
        assert window.context_window.toolTip() == current
        release.set()
        wait_for(lambda: window.thread is None)
        assert service._turn_result.status == AgentRunStatus.COMPLETED
        assert "Latest request context" in window.context_window.toolTip()
        assert window.context_window.used_tokens == expected.total_estimated_request_tokens
        current = window.context_window.toolTip()
        window._receive_context_budget(expected)
        assert window.context_window.toolTip() == current
    finally:
        release.set()
        if window.thread is not None:
            wait_for(lambda: window.thread is None)
        window.close()


def test_chat_turn_also_reports_its_request_budget(tmp_path):
    from tests.test_conversation import RecordingInference
    model = RecordingInference()
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    events = []
    try:
        assert service.run("Hello", context_observer=events.append) == "Hello back"
        assert events == [calculate_context_budget(model, model.calls[0])]
    finally:
        service.shutdown()


def test_gauge_keeps_latest_usage_across_turns_instead_of_full_empty_full(qt, setup, monkeypatch):
    from app.ui.main_window import MainWindow
    from tests.test_attachment_composer import wait_for
    make, application, project, policy = setup
    entered, release = [Event(), Event()], [Event(), Event()]
    def held(index):
        def reply(messages):
            entered[index].set()
            assert release[index].wait(10)
            amount = calculate_context_budget(model, messages, reserved_tokens=200).request_input_tokens
            return ModelResponse.text("Finished.").model_copy(update={"completion": CompletionMetadata(
                usage=TokenUsage(input_tokens=amount, output_tokens=100, total_tokens=amount + 100))})
        return reply
    runtime, model, _ = make([held(0), held(1)])
    service = ConversationService(model, ConversationStore(application / "state" / "retained-gauge.json"),
        agent_runtime=runtime, portable_root=application, allowed_read_roots=(project,), host_access_policy=policy)
    archive = calculate_context_budget(model, [{"role": "user", "content": "Archived source. " * 10000}])
    assert not archive.fits
    monkeypatch.setattr(service, "composer_context_budget", lambda **_: archive)
    monkeypatch.setattr(MainWindow, "_load_tool_approval_required", lambda _: False)
    window = MainWindow(service, "TEST", semantic_progress_enabled=False,
        preferences_store=JsonStore(application / "state" / "retained-gauge-preferences.json"))
    try:
        for index in range(2):
            window.input.setPlainText("Check this request.")
            window._refresh_context_draft()
            before = window.context_window.used_tokens
            window.submit()
            assert window.context_window.used_tokens == before, "preparation must not advertise zero usage"
            wait_for(lambda: entered[index].is_set() and "Active request estimate" in window.context_window.toolTip())
            active = window.context_window.used_tokens
            window.worker.context_updated.emit(None)
            wait_for(lambda: "Preparing request context" in window.context_window.toolTip())
            assert window.context_window.used_tokens == active, "summary preparation must retain the reading"
            release[index].set()
            wait_for(lambda: window.thread is None)
            expected = service.reported_context_tokens()
            assert expected is not None and 0 < expected < model.context_length
            assert window.context_window.used_tokens == expected
            assert "Latest request context" in window.context_window.toolTip()
            assert "reported input and output" in window.context_window.toolTip()
            assert service.latest_context_budget() is not None
            # Draft refresh must not rebuild the large archived forecast.
            window.input.setPlainText("next")
            window._refresh_context_draft()
            assert expected < window.context_window.used_tokens < model.context_length
            window.input.clear()
            window._refresh_context_draft()
            assert window.context_window.used_tokens == expected
        assert len(model.requests) == 2 and not model.summaries
    finally:
        for event in release:
            event.set()
        if window.thread is not None:
            wait_for(lambda: window.thread is None)
        window.close()


def test_retained_request_budget_is_scoped_to_session_model_and_profile(tmp_path):
    from tests.test_conversation import RecordingInference
    model = RecordingInference()
    model.context_revision = 0
    model.context_length = 8192
    service = ConversationService(model, ConversationStore(tmp_path / "scope.json"))
    try:
        assert service.latest_context_budget() is None
        service.run("Hello", context_observer=lambda _: None)
        assert service.latest_context_budget() is not None
        model.context_revision += 1
        assert service.latest_context_budget() is None
        model.context_revision += 1
        assert service.latest_context_budget() is None
        service.run("Next", context_observer=lambda _: None)
        assert service.latest_context_budget() is not None
        previous = service.store.session_id
        service.new_session(preserve_history=True)
        assert service.latest_context_budget() is None
        service.restore_session(previous)
        assert service.latest_context_budget() is None
        service.run("Fresh", context_observer=lambda _: None)
        assert service.latest_context_budget() is not None
        service.clear_for_profile()
        assert service.latest_context_budget() is None
    finally:
        service.shutdown()
