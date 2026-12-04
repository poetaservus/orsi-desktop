"""Pricing metadata through the real SDK and mocked HTTP/SSE transport."""
import json
from decimal import Decimal

import httpx
import pytest

from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.inference.pricing import request_cost
from app.inference.request_report import request_evidence
from app.settings.pricing import default_pricing
from tests.test_openai_phase1 import response
from tests.test_openai_streaming import make_engine, Stream, events, streaming_response
from tests.test_native_status import qt


def payload(model="gpt-6-luna", tier="default", **extra):
    return response("Synthetic complete response.", model=model, service_tier=tier, usage={
        "input_tokens": 10000, "output_tokens": 1000, "total_tokens": 11000,
        "input_tokens_details": {"cached_tokens": 4000, "cache_write_tokens": 2000},
        "output_tokens_details": {"reasoning_tokens": 500}}, **extra)


def test_actual_terminal_tier_model_switch_and_persistence(make_engine, tmp_path):
    calls = []
    def handle(request):
        body = json.loads(request.content)
        calls.append(body)
        return streaming_response(Stream(events(payload(body["model"], "fast"))))
    engine = make_engine(handle)
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    try:
        service.run("Hello")
        engine.select_model("gpt-6.1-sol")
        service.run("Hello again")
        catalog = default_pricing()
        metas = [turn.outcome.completion_history[0] for turn in service.store.turns()]
        assert [m.request_metrics.model for m in metas] == ["gpt-6-luna", "gpt-6.1-sol"]
        for m in metas:
            metrics = m.request_metrics
            assert metrics.pricing_revision == catalog.active.revision
            assert metrics.cache_ttl == "30m" and metrics.service_tier == "fast"
            assert metrics.regional_processing is False
        s = service.store.status_snapshot(pricing=catalog)
        assert s["cost"]["priced_requests"] == 2 and s["cost"]["status"] == "complete"
        assert Decimal(s["cost"]["amounts"]["total"]) == sum(
            request_cost(request_evidence(m), catalog)[0]["total"] for m in metas)
        assert all("service_tier" not in body and "prompt_cache_options" not in body for body in calls)
        restored = ConversationStore(tmp_path / "chat.json")
        assert restored.status_snapshot(pricing=catalog)["cost"] == s["cost"]
        assert len(calls) == 2
    finally:
        service.shutdown()


def test_sdk_retry_is_not_a_usage_multiplier(make_engine):
    calls = []
    def handle(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded"}}, headers={"retry-after-ms": "1"})
        return streaming_response(Stream(events(payload())))
    engine = make_engine(handle, max_retries=1)
    reply = engine.respond([{"role": "user", "content": "Hello"}])
    assert reply.completion.request_metrics.attempts == len(calls) == 2
    cost, reason = request_cost(request_evidence(reply.completion), default_pricing())
    assert reason is None and cost["total"] == Decimal("0.00119")


@pytest.mark.parametrize("tier", [None, "auto", "unrecognized"])
def test_unresolved_effective_tier_is_not_assumed_standard(make_engine, tier):
    engine = make_engine(lambda _: streaming_response(Stream(events(payload(tier=tier)))))
    reply = engine.respond([{"role": "user", "content": "Hello"}])
    assert request_cost(request_evidence(reply.completion), default_pricing())[1] == "billing_context_unavailable"


def test_incomplete_response_with_reported_usage_is_priced(make_engine, tmp_path):
    body = payload(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    engine = make_engine(lambda _: streaming_response(Stream(events(body))))
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    try:
        service.run("Hello")
        stats = service.store.status_snapshot(pricing=default_pricing())
        assert stats["failed"] == 1 and stats["completed"] == 0
        assert stats["cost"]["priced_requests"] == 1
        assert Decimal(stats["cost"]["amounts"]["total"]) == Decimal("0.00119")
    finally:
        service.shutdown()


def test_failed_terminal_preserves_reported_usage_without_private_error_content(make_engine, tmp_path):
    from app.inference.cloud_errors import CloudInferenceError
    body = payload(status="failed", output=[], error={"code": "server_error", "message": "PRIVATE provider error"})
    engine = make_engine(lambda _: streaming_response(Stream(events(body))))
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    try:
        with pytest.raises(CloudInferenceError):
            service.run("Hello")
        stats = service.store.status_snapshot(pricing=default_pricing())
        assert stats["failed"] == 1 and stats["cost"]["priced_requests"] == 1
        assert Decimal(stats["cost"]["amounts"]["total"]) == Decimal("0.00119")
        saved = service.store.path.read_text(encoding="utf-8")
        assert "PRIVATE provider error" not in saved
    finally:
        service.shutdown()


def test_compaction_request_keeps_its_phase_and_output_cap(make_engine):
    from app.inference.summary_request import task_summary_request
    bodies = []
    def handle(request):
        bodies.append(json.loads(request.content))
        body = payload()
        body["usage"]["output_tokens"] = 20
        body["usage"]["output_tokens_details"]["reasoning_tokens"] = 12
        body["usage"]["total_tokens"] = 10020
        return streaming_response(Stream(events(body)))
    engine = make_engine(handle)
    with task_summary_request(256):
        reply = engine.respond([{"role": "user", "content": "Hello"}])
    assert reply.completion.request_phase == reply.completion.request_metrics.request_phase == "context_compaction"
    assert bodies[0]["max_output_tokens"] == 256
    assert request_cost(request_evidence(reply.completion), default_pricing())[0] is not None


def test_sdk_to_native_composer_cost_is_local_and_refreshes_without_requests(make_engine, qt, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton
    from app.ui.main_window import MainWindow
    from app.state.storage import JsonStore
    from tests.test_attachment_composer import wait_for
    calls = []
    def handle(request):
        calls.append(1)
        return streaming_response(Stream(events(payload())))
    engine = make_engine(handle)
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    service.run("Hello")
    original = service.store.path.read_bytes()
    monkeypatch.setattr(engine, "respond", lambda *_: pytest.fail("Native status invoked inference"))
    window = MainWindow(service, "SYNTHETIC SDK COST", preferences_store=JsonStore(tmp_path / "preferences.json"))
    window.show()
    try:
        window.input.setPlainText("/status")
        QTest.keyClick(window.input, Qt.Key.Key_Return)
        wait_for(lambda: window.thread is None)
        panel = window._status_band.message.interactive_response
        assert panel.document.root.children[1].children[2].children[0].value == "$0.00"
        QTest.mouseClick(next(b for b in panel.findChildren(QPushButton) if b.text() == "Refresh"), Qt.MouseButton.LeftButton)
        wait_for(lambda: window.thread is None)
        assert window._status_band.message.interactive_response.document.root.children[1].children[2].children[0].value == "$0.00"
        assert len(calls) == 1 and service.store.path.read_bytes() == original
    finally:
        if window.thread is not None: wait_for(lambda: window.thread is None)
        window.close()
