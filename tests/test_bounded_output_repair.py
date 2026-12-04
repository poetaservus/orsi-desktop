"""Truncated proposals are discarded; new attempts retain execution boundaries."""
import json

import pytest

from app.agent.contracts import AgentRunResult, AgentRunStatus
from app.capabilities.contracts import PermissionClass
from app.inference.completion import CompletionMetadata
from app.inference.protocol import ModelResponse, ModelProtocolFailureCode
from app.runtime.cancellation import CancellationSource
from app.security.permissions import PermissionDecision, PermissionGate, PermissionRule
from app.settings.agent import AgentRuntimeLimits
from tests.test_agent_runtime import EchoCapability, ScriptedModel, build_runtime, capability_call, run
from tests.test_openai_phase1 import response
from tests.test_openai_tools import function, scripted_sdk
from tests.test_cloud_attachment_input import native_sdk


class CloudModel(ScriptedModel):
    mode = 'cloud'


class WriteEcho(EchoCapability):
    permission = PermissionClass.WRITE


def cut(**changes):
    fields = dict(finish_reason='length', interrupted=True, failure_reason='output_limit',
                  observed_function_call=True, request_phase='reply')
    fields.update(changes)
    return ModelResponse.failure(ModelProtocolFailureCode.OUTPUT_TRUNCATED, 'Truncated.').model_copy(
        update={'completion': CompletionMetadata(**fields), 'partial_text': 'PRIVATE PARTIAL ARGUMENTS'})


def build(tmp_path, values, **options):
    model = CloudModel(values)
    return build_runtime(tmp_path, [], model=model, **options)


def test_truncated_tool_generation_repairs_once_and_preserves_settled_receipts(tmp_path):
    runtime, model, echo, journal, _ = build(tmp_path, [capability_call(1, 'first'), cut(),
        capability_call(2, 'smaller'), ModelResponse.text('Done')])
    try:
        result = run(runtime, tmp_path)
        assert result.status == AgentRunStatus.COMPLETED and result.output_repairs == 1
        assert echo.values == ['first', 'smaller'] and len(journal.records) == 2
        assert len(result.settled_calls) == 2 and result.model_requests == result.steps == len(model.requests) == 4
        assert result.completion_history[1].failure_reason == 'output_limit'
        following = json.dumps(model.requests[2])
        assert 'PRIVATE PARTIAL ARGUMENTS' not in following
        assert 'one smaller complete operation' in following
        assert sum(message.get('role') == 'capability' for message in model.requests[2]) == 1
        assert AgentRunResult.model_validate_json(result.model_dump_json()) == result
    finally:
        runtime.shutdown()


def test_repair_bound_does_not_reset_after_intervening_success(tmp_path):
    runtime, model, echo, _, _ = build(tmp_path, [cut(), capability_call(1, 'first'),
        cut(), capability_call(2, 'second'), cut(), capability_call(3, 'unused')])
    try:
        result = run(runtime, tmp_path)
        assert result.status == AgentRunStatus.INCOMPLETE and result.output_repairs == 2
        assert result.completion.failure_reason == 'output_limit'
        assert result.model_requests == 5 and len(model.requests) == 5 and echo.values == ['first', 'second']
        assert 'allowance was exhausted' in result.message
        assert len(result.settled_calls) == 2
    finally:
        runtime.shutdown()


@pytest.mark.parametrize('limits', [
    AgentRuntimeLimits(cloud_max_model_requests=1),
    AgentRuntimeLimits(cloud_max_steps=1),
])
def test_repair_can_continue_past_former_work_budget(tmp_path, limits):
    runtime, model, echo, journal, _ = build(tmp_path, [cut(), capability_call(1), ModelResponse.text("Done")], limits=limits)
    try:
        result = run(runtime, tmp_path)
        assert result.status == AgentRunStatus.COMPLETED and result.model_requests == len(model.requests) == 3
        assert echo.values == ["hello"] and not journal.records
    finally:
        runtime.shutdown()


@pytest.mark.parametrize('fields', [
    {'observed_function_call': False}, {'observed_function_call': None},
    {'request_phase': 'completion_review'}, {'request_phase': 'image_generation'},
    {'finish_reason': 'error', 'failure_reason': 'stream_connection'},
    {'finish_reason': 'content_filter', 'failure_reason': 'content_filter'},
    {'finish_reason': 'cancelled', 'failure_reason': 'cancelled'},
])
def test_only_observed_reply_tool_output_limit_is_repaired(tmp_path, fields):
    runtime, model, echo, _, _ = build(tmp_path, [cut(**fields), capability_call(1)])
    try:
        result = run(runtime, tmp_path)
        assert result.output_repairs == 0 and result.status != AgentRunStatus.COMPLETED
        assert len(model.requests) == 1 and not echo.values
    finally:
        runtime.shutdown()


def test_local_adapter_keeps_its_existing_interruption_contract(tmp_path):
    runtime, model, echo, _, _ = build_runtime(tmp_path, [cut(), capability_call(1)])
    try:
        result = run(runtime, tmp_path)
        assert result.output_repairs == 0 and len(model.requests) == 1 and not echo.values
    finally:
        runtime.shutdown()


def test_cancellation_before_repair_prevents_new_request(tmp_path):
    source = CancellationSource()
    runtime, model, echo, _, _ = build(tmp_path, [cut(), capability_call(1)])
    model.before_request[0] = lambda *_: source.cancel('stop')
    try:
        result = run(runtime, tmp_path, cancellation=source.token)
        assert result.status == AgentRunStatus.CANCELLED and result.output_repairs == 0
        assert len(model.requests) == 1 and not echo.values
    finally:
        runtime.shutdown()


def test_repaired_proposal_still_requires_approval(tmp_path):
    runtime, model, echo, journal, _ = build(tmp_path, [cut(), capability_call(1)], decision=PermissionDecision.ASK)
    try:
        result = run(runtime, tmp_path)
        assert result.status == AgentRunStatus.APPROVAL_REQUIRED and result.output_repairs == 1
        from app.execution.audit import CallLifecycleState
        assert len(model.requests) == 2 and not echo.values
        assert len(journal.records) == 1 and journal.records[0].state == CallLifecycleState.AWAITING_APPROVAL
    finally:
        runtime.shutdown()


def test_new_write_after_repair_requires_a_new_approval_and_receipt(tmp_path):
    runtime, model, echo, journal, _ = build(tmp_path,
        [capability_call(1, 'once'), cut(), capability_call(2, 'once'), ModelResponse.text("Done")],
        capability=WriteEcho())
    runtime.permission_gate = PermissionGate((PermissionRule('write-test', PermissionDecision.ASK,
        permission=PermissionClass.WRITE, capability_pattern='test.echo'),))
    runtime.set_approval_requester(lambda record: runtime.resolve_approval(record.approval_id, True))
    try:
        result = run(runtime, tmp_path)
        assert result.status == AgentRunStatus.COMPLETED and result.output_repairs == 1
        assert echo.values == ['once', 'once'] and len(journal.records) == len(result.settled_calls) == 2
        assert len({record.call_id for record in journal.records}) == 2 and len(model.requests) == 4
    finally:
        runtime.shutdown()


def test_existing_unknown_write_outcome_does_not_trigger_generation_repair(tmp_path):
    from tests.test_operation_review import uncertain
    runtime, model, echo, journal, _ = build(tmp_path, [cut(), capability_call(1)])
    uncertain(journal, tmp_path)
    try:
        result = run(runtime, tmp_path)
        assert result.status == AgentRunStatus.INCOMPLETE and result.output_repairs == 0
        assert len(model.requests) == 1 and not echo.values
        assert len(journal.records) == 1 and journal.get('interrupted-call').review_required
    finally:
        runtime.shutdown()


def test_real_sdk_repair_discards_even_valid_json_from_incomplete_parent(monkeypatch, tmp_path):
    from app.capabilities.registry import CapabilityRegistry, CapabilityRegistration
    echo = EchoCapability()
    definition = CapabilityRegistry((CapabilityRegistration(echo, enabled=True, model_visible=True),)).model_definitions()[0]
    engine, client, bodies, _ = scripted_sdk(monkeypatch, [
        response(output=[function(definition, {'value': 'never-execute'})], status='incomplete',
                 incomplete_details={'reason': 'max_output_tokens'}),
        response(id='resp_repair', output=[function(definition, {'value': 'small'}, call_id='small')]),
        response('Done', id='resp_done')])
    runtime, _, _, journal, _ = build_runtime(tmp_path, [], model=engine, capability=echo)
    try:
        result = run(runtime, tmp_path)
        assert result.status == AgentRunStatus.COMPLETED and result.output_repairs == 1
        assert echo.values == ['small'] and len(journal.records) == 1 and len(bodies) == 3
        assert 'never-execute' not in json.dumps(bodies[1]['input'])
        assert [m.request_metrics.terminal_reason for m in result.completion_history] == ['output_limit', 'none', 'none']
    finally:
        runtime.shutdown()
        engine.close()
    assert client.is_closed()


def test_sdk_website_file_sequence_finishes_after_discarded_css_proposal(tmp_path, native_sdk):
    """Disposable host files, production writes/approvals/history, offline SDK."""
    from app.agent.bootstrap import build_agent_runtime
    from app.conversation.orchestrator import ConversationService
    from app.conversation.store import ConversationStore
    from app.settings.agent import AgentFeatureConfig
    portable = tmp_path / 'portable'
    portable.mkdir()
    site = tmp_path / 'showcase_project'
    site.mkdir()
    payloads = []
    engine, _, bodies, _ = native_sdk(payloads=payloads)
    runtime = build_agent_runtime(engine, config=AgentFeatureConfig(filesystem_stat_enabled=True,
        filesystem_read_text_enabled=True, filesystem_write_text_enabled=True),
        portable_root=portable, state_directory=portable / 'state')
    definition = next(d for d in runtime.registry.model_definitions() if d.name == 'filesystem.write_text')
    contents = {'index.html': '<link rel="stylesheet" href="style.css"><script src="app.js"></script>',
                'style.css': 'body { color: white; background: black; }',
                'app.js': 'document.documentElement.dataset.ready = "true";'}
    def proposal(filename, text, identity, **extra):
        return response(id='resp_' + identity, output=[function(definition,
            {'path': str(site / filename), 'text': text, 'reversal_reason': None,
             'repair_diagnosis': None}, call_id=identity)], **extra)
    payloads.extend([
        proposal('index.html', contents['index.html'], 'html'),
        proposal('style.css', 'DISCARDED CSS', 'incomplete', status='incomplete',
                 incomplete_details={'reason': 'max_output_tokens'}),
        proposal('style.css', contents['style.css'], 'css'),
        proposal('app.js', contents['app.js'], 'js'), response('The three requested files were saved.', id='resp_done')])
    service = ConversationService(engine, ConversationStore(portable / 'history.json'),
        agent_runtime=runtime, portable_root=portable)
    approvals = []
    def approve(record):
        approvals.append(record)
        if record.resource.endswith('style.css'):
            assert (site / 'index.html').read_text() == contents['index.html']
            assert not (site / 'style.css').exists()
            assert record.approval_preview == contents['style.css']
        service.resolve_approval(record.approval_id, True)
    service.set_approval_requester(approve)
    try:
        result = service.run('Create the HTML, CSS and script files for the requested website.')
        assert str(result) == 'The three requested files were saved.'
        outcome = service._turn_result
        assert outcome.status == AgentRunStatus.COMPLETED and outcome.output_repairs == 1
        assert len(approvals) == len(outcome.settled_calls) == 3
        assert all(s.result.success for s in outcome.settled_calls)
        assert all(service.approval_status(a.approval_id) == 'consumed' for a in approvals)
        assert {name: (site / name).read_text() for name in contents} == contents
        assert 'DISCARDED CSS' not in json.dumps(bodies[2]['input'])
        restored = ConversationStore(service.store.path).turns()[0]
        assert restored.outcome.output_repairs == 1 and len(restored.settled_calls) == 3
        assert sum(c.failure_reason == 'output_limit' for c in restored.outcome.completion_history) == 1
    finally:
        service.shutdown()
