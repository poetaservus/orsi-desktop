"""Real SDK over offline transport: effective budgets and durable safe evidence."""
import json
import logging
from types import SimpleNamespace

import pytest

from app.inference.completion import CompletionMetadata
from app.inference.openai_metrics import safe_metrics_event
from app.runtime.diagnostic_context import begin_turn, end_turn
from app.vault.logging import ProfileLogHandler
from tests.test_openai_phase1 import config, response
from tests.test_openai_tools import scripted_sdk
from tests.test_cloud_attachment_input import native_sdk, user
from app.conversation.attachments import AttachmentStore
from app.inference.openai_rate_limits import OpenAIRatePacer
from tests.test_openai_rate_limits import Clock, headers, limits


def test_truncation_records_requested_effective_echoed_limits_and_local_correlation(monkeypatch):
    payload = response(status="incomplete", incomplete_details={"reason": "max_output_tokens"},
                       max_output_tokens=32, usage={"input_tokens": 14, "output_tokens": 32, "total_tokens": 46})
    engine, client, bodies, _ = scripted_sdk(monkeypatch, [payload], engine_config=config())
    token = begin_turn()
    try:
        result = engine.respond([{"role": "user", "content": "PRIVATE request"}])
        metrics = result.completion.request_metrics
        assert result.completion.failure_reason == metrics.terminal_reason == "output_limit"
        assert metrics.configured_output_tokens == metrics.effective_output_tokens == bodies[0]["max_output_tokens"] == 4096
        assert metrics.echoed_output_tokens == 32  # Preserve discrepancy; do not substitute actual usage.
        assert metrics.model == metrics.echoed_model == "gpt-6-luna"
        assert metrics.reasoning_effort == "none" and metrics.request_phase == "reply"
        assert len(metrics.turn_id) == len(metrics.request_id) == 32
        assert metrics.timestamp_ms > 0 and metrics.measured_input_tokens is None
        assert CompletionMetadata.model_validate_json(result.completion.model_dump_json()) == result.completion
        assert "PRIVATE" not in metrics.model_dump_json()
    finally:
        end_turn(token)
        engine.close()
    assert client.is_closed()


def test_attachment_diagnostic_reports_actual_rate_trim_without_changing_profile(tmp_path, native_sdk):
    from app.settings.openai_cloud import OpenAIModelProfile
    settings = config(rate_limits=limits(), profiles=(
        OpenAIModelProfile(id='gpt-6-luna', context_length=200_000, max_input_tokens=100_000, max_output_tokens=100_000),))
    engine, counts, bodies, _ = native_sdk(count=90_000, engine_config=settings,
        rate_headers=headers('project-tokens', 92_000, 92_000, '1s'))
    clock = Clock()
    engine._rate_pacer = OpenAIRatePacer(limits(), clock=clock, sleep=clock.sleep)
    store = AttachmentStore(tmp_path / 'attachments')
    engine.set_attachment_store(store)
    source = store.import_bytes(b'PRIVATE source', name='private.txt')
    result = engine.respond([user(source)])
    metrics = result.completion.request_metrics
    assert len(counts) == len(bodies) == 1
    assert metrics.measured_input_tokens == 90_000 and metrics.token_rate_ceiling == 92_000
    assert metrics.configured_output_tokens == 100_000
    assert metrics.effective_output_tokens == bodies[0]['max_output_tokens'] == 1744
    assert engine.max_response_tokens == 100_000 and metrics.echoed_output_tokens is None


def handler_for(path):
    return ProfileLogHandler(SimpleNamespace(storage_path=lambda _: path, register=lambda **_: None))


def emit(handler, **fields):
    record = logging.LogRecord('app.inference.openai_backend', logging.INFO, '', 1, 'PRIVATE %s', ('PRIVATE',), None)
    record.orsi_openai_metrics_diagnostic = {"outcome": "incomplete", **fields}
    handler.emit(record)


def test_profile_reload_retains_bounded_history_and_revalidates_persisted_records(tmp_path):
    path = tmp_path / 'events.json'
    path.write_text(json.dumps([{"event": "openai_request_metrics", "outcome": "incomplete",
        "timestamp_ms": n, "output_tokens": n, "model": "PRIVATE", "request_id": "PRIVATE",
        "message": "PRIVATE", "level": "error"} for n in range(220)]))
    first = handler_for(path)
    emit(first, output_tokens=999, effective_output_tokens=4096, timestamp_ms=1234)
    first.close()
    second = handler_for(path)
    emit(second, output_tokens=1000)
    events = json.loads(path.read_text())
    assert len(events) == 200 and events[0]['timestamp_ms'] == 22
    assert events[-2]['output_tokens'] == 999 and events[-1]['output_tokens'] == 1000
    assert events[-2]['timestamp_ms'] == 1234 and events[-2]['recorded_at_ms'] > 1234
    assert events[0]['level'] == 'error' and events[-1]['timestamp_ms'] > 0
    assert events[0]['model'] is events[0]['request_id'] is None
    assert 'PRIVATE' not in path.read_text()
    second.close()


@pytest.mark.parametrize('original', ['invalid JSON', '{"wrong":"shape"}'])
def test_unreadable_evidence_is_preserved_on_handler_replacement(tmp_path, original):
    path = tmp_path / 'events.json'
    path.write_text(original)
    handler = handler_for(path)
    emit(handler, output_tokens=8)
    assert path.read_text() == original
    handler.close()


def test_budget_diagnostic_boundary_drops_untrusted_names_values_and_contents():
    private = 'PRIVATE key path response content'
    event = safe_metrics_event(dict(outcome=private, model=private, echoed_model=[private],
        reasoning_effort=private, terminal_reason=private, configured_output_tokens=True,
        effective_output_tokens=-1, echoed_output_tokens=10**100, measured_input_tokens=private,
        token_rate_ceiling=float('inf'), request_phase=private, turn_id=private,
        request_id=private, timestamp_ms=private, input=private, output=private))
    assert private not in json.dumps(event)
    for key in ('model', 'echoed_model', 'reasoning_effort', 'terminal_reason', 'configured_output_tokens',
                'effective_output_tokens', 'echoed_output_tokens', 'measured_input_tokens',
                'token_rate_ceiling', 'turn_id', 'request_id', 'timestamp_ms'):
        assert event[key] is None


def test_image_clamp_has_its_own_phase_and_diagnostic_limit(monkeypatch, tmp_path):
    from app.conversation.orchestrator import ConversationService
    from app.conversation.store import ConversationStore
    from app.settings.cloud import load_cloud_config
    from tests.test_image_generation import image_payload
    engine, client, bodies, _ = scripted_sdk(monkeypatch, [image_payload()], engine_config=load_cloud_config())
    service = ConversationService(engine, ConversationStore(tmp_path / 'chat.json'))
    try:
        result = service.run('Generate an image of a blue circle')
        metrics = result.completion.request_metrics
        assert len(result.generated_images) == 1
        assert metrics.configured_output_tokens == 128_000
        assert metrics.effective_output_tokens == bodies[0]['max_output_tokens'] == 4096
        assert metrics.request_phase == 'image_generation' and metrics.terminal_reason == 'none'
    finally:
        service.shutdown()
    assert client.is_closed()


def test_local_protocol_stop_after_rejected_calls_has_explicit_reason_without_provider_failure(tmp_path):
    from app.agent.contracts import AgentRunStatus
    from app.inference.protocol import ModelProtocolFailureCode, ModelResponse
    from app.settings.agent import AgentRuntimeLimits
    from tests.test_agent_runtime import build_runtime, capability_call, run
    runtime, _, _, _, _ = build_runtime(tmp_path,
        [*(capability_call(index, arguments={"value": 1}) for index in (1, 2, 3)),
         *([ModelResponse.failure(ModelProtocolFailureCode.MALFORMED_RESPONSE, "Malformed reply.")] * 2)],
        limits=AgentRuntimeLimits(max_identical_calls=2, max_semantic_corrections=1))
    try:
        result = run(runtime, tmp_path)
        assert result.status == AgentRunStatus.PROTOCOL_FAILURE_LIMIT
        assert result.semantic_corrections == 3
        assert result.completion.local_stop_reason == 'protocol_failure_limit'
        assert result.completion.finish_reason == 'agent_recovery_stop'
        assert result.completion.failure_reason is None
        assert CompletionMetadata.model_validate_json(result.completion.model_dump_json()) == result.completion
    finally:
        runtime.shutdown()
