"""Offline cutoff audit, safe exported evidence and saved-message UI access."""
import json
import warnings

import pytest

from app.inference.completion import CompletionMetadata, CompletionText, TokenUsage
from app.inference.openai_metrics import OpenAIRequestMetrics
from app.inference.request_report import request_report


def cutoff(**changes):
    metrics = OpenAIRequestMetrics(outcome="incomplete", attempts=1, queue_ms=0.0, duration_ms=30.0,
        model="gpt-6-luna", reasoning_effort="none", configured_output_tokens=128000,
        effective_output_tokens=128000, echoed_output_tokens=128000, terminal_reason="output_limit")
    return CompletionMetadata(finish_reason="length", failure_reason="output_limit", request_phase="reply",
        observed_function_call=True, request_metrics=metrics,
        usage=TokenUsage(input_tokens=10724, output_tokens=4216, total_tokens=14940)).model_copy(update=changes)


def test_report_distinguishes_usage_from_configured_sent_and_echoed_caps():
    item = cutoff()
    report = json.loads(request_report(item, (item, item, item)))
    assert report["recorded_requests"] == 3
    assert report["reported_usage_sum"]["output_tokens"] == 12648
    assert report["final"]["total_tokens"] == 14940
    assert all(r["effective_output_tokens"] == r["echoed_output_tokens"] == 128000 for r in report["requests"])
    assert all(r["output_limit_below_sent_allowance"] for r in report["requests"])


def test_legacy_missing_metrics_do_not_invent_caps_or_history():
    item = CompletionMetadata(finish_reason="length", failure_reason="output_limit")
    report = json.loads(request_report(item))
    assert report["recorded_requests"] is None and report["history_available"] is False
    assert report["reported_usage_sum"]["total_tokens"] is None
    assert report["final"]["effective_output_tokens"] is None
    assert report["final"]["output_limit_below_sent_allowance"] is None


def test_incomplete_usage_does_not_become_an_aggregate_total():
    known = cutoff()
    unknown = CompletionMetadata()
    report = json.loads(request_report(known, (unknown, known)))
    assert report["reported_usage_sum"]["total_tokens"] is None
    assert report["recorded_requests"] == 2


def test_report_drops_forged_content_and_provider_identifiers():
    secret = "PRIVATE sk-proj-SECRET C:/private/project"
    original = cutoff()
    metrics = original.request_metrics.model_copy(update={"model": secret, "request_id": secret,
        "turn_id": secret, "echoed_model": secret, "message": secret, "arguments": secret,
        "duration_ms": float("nan"), "effective_output_tokens": secret})
    usage = original.usage.model_copy(update={"input_tokens": secret})
    forged = original.model_copy(update={"request_metrics": metrics, "usage": usage,
        "finish_reason": "sk-proj-SECRET", "provider_response_id": secret, "failure_reason": secret,
        "local_stop_reason": secret})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        text = request_report(forged, (forged,))
    assert not caught
    assert secret not in text and "sk-proj-SECRET" not in text and "arguments" not in text
    assert "NaN" not in text
    report = json.loads(text)
    assert report["final"]["model"] is None and report["final"]["input_tokens"] is None


def test_saved_failure_exposes_budgets_and_copies_only_safe_history(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtWidgets import QApplication, QMenu
    from app.ui.chat import ChatView
    qt = QApplication.instance() or QApplication([])
    item = cutoff()
    restored = CompletionMetadata.model_validate_json(item.model_dump_json())
    chat = ChatView()
    try:
        chat.add_message("Agent", CompletionText("PRIVATE PROJECT CONTENT", restored, (restored, restored, restored)))
        message = chat._messages[-1]
        tooltip = message.completion_label.toolTip()
        assert tooltip.startswith("Latest reported request use: 14,940\n")
        assert "configured 128000 · sent 128000 · provider 128000" in tooltip
        assert message.completion_label.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
        class MenuProbe(QMenu):
            def exec(self, position):
                assert self.actions()[0].text() == "Copy technical details"
                self.actions()[0].trigger()
        monkeypatch.setattr("app.ui.chat.QMenu", MenuProbe)
        message._show_diagnostics_menu(QPoint())
        copied = QApplication.clipboard().text()
        assert "PRIVATE PROJECT CONTENT" not in copied
        assert json.loads(copied)["recorded_requests"] == 3
    finally:
        QApplication.clipboard().clear()
        chat.close()


def test_real_sdk_repeated_cutoffs_shrink_operation_shapes_preserving_work_state(tmp_path, monkeypatch):
    from app.agent.bootstrap import build_agent_runtime
    from app.agent.contracts import AgentRunStatus
    from app.security.host_access import HostAccessPolicy
    from app.settings.agent import AgentFeatureConfig
    from app.settings.cloud import load_cloud_config
    from tests.test_openai_phase1 import response
    from tests.test_openai_tools import scripted_sdk, function
    app, project = tmp_path/"app", tmp_path/"project"
    app.mkdir(); project.mkdir()
    path = project/"answer.txt"; path.write_text("original")
    policy = HostAccessPolicy.full_local(application_root=app, user_home=tmp_path, acknowledged=True)
    payloads = []
    engine, client, bodies, _ = scripted_sdk(monkeypatch, payloads, engine_config=load_cloud_config())
    runtime = build_agent_runtime(engine, config=AgentFeatureConfig(filesystem_stat_enabled=True,
        filesystem_read_text_enabled=True, filesystem_write_text_enabled=True, full_local_read_enabled=True),
        portable_root=app, state_directory=app/"state", host_access_policy=policy)
    definitions = {d.name: d for d in runtime.registry.model_definitions()}
    payloads.append(response(id="resp_read", output=[function(definitions["filesystem.read_text"],
        {**{key: None for key in definitions["filesystem.read_text"].input_schema["properties"]}, "path": str(path)}, call_id="read")]))
    for index in range(3):
        payloads.append(response(id="resp_cut_"+str(index), output=[function(definitions["filesystem.write_text"],
            {"path": str(path), "text": "DISCARDED SAME LARGE PROPOSAL", "reversal_reason": None, "repair_diagnosis": None},
            call_id="cut_"+str(index))], status="incomplete", incomplete_details={"reason": "max_output_tokens"},
            max_output_tokens=128000, usage={"input_tokens": 10724, "output_tokens": 4216, "total_tokens": 14940}))
    approvals = []
    def approve(record):
        approvals.append(record)
        runtime.resolve_approval(record.approval_id, True)
    runtime.set_approval_requester(approve)
    try:
        result = runtime.run([{"role": "user", "content": "fix the project"}], session_id="audit", turn_id="turn-1",
            portable_root=app, allowed_read_roots=(project,), host_access_policy=policy)
        assert result.status == AgentRunStatus.INCOMPLETE and result.output_repairs == 2
        assert len(result.settled_calls) == 1 and result.settled_calls[0].call.capability == "filesystem.read_text"
        assert result.settled_calls[0].result.success
        assert not approvals and path.read_text() == "original" and len(bodies) == 4
        attempts = bodies[1:]
        assert all(b["max_output_tokens"] == 128000 for b in attempts)
        assert [b["parallel_tool_calls"] for b in attempts] == [True, False, False]
        write_tools = [next(t for t in b["tools"] if "text" in t["parameters"]["properties"]) for b in attempts]
        assert [t["parameters"]["properties"]["text"]["maxLength"] for t in write_tools] == [65536, 1024, 512]
        assert all("DISCARDED SAME LARGE PROPOSAL" not in json.dumps(b["input"]) for b in attempts)
        assert all(sum(i.get("type") == "function_call_output" for i in b["input"]) == 1 for b in attempts)
        report = json.loads(request_report(result.completion, result.completion_history))
        assert sum(r["output_limit_below_sent_allowance"] is True for r in report["requests"]) == 3
    finally:
        runtime.shutdown(); engine.close()
    assert client.is_closed()
