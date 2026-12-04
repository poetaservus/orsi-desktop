"""Diagnostic overhead and GUI dispatch through deterministic execution traces."""
from copy import deepcopy
from pathlib import Path
from threading import Barrier, Lock
from types import SimpleNamespace

import pytest

from app.agent.bootstrap import build_agent_runtime
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.infrastructure.baseline import BaselineRecorder
from app.inference.hybrid import HybridInferenceEngine
from app.inference.protocol import ModelResponse, ModelCapabilityCall
from app.portable.workspace import Workspace, usage
from app.security.host_access import HostAccessPolicy
from app.settings.agent import AgentFeatureConfig
from app.ui.worker import ConversationWorker
from app.vault.engine import Vault
from app.vault.session import ProfileSession
from tests.test_t3_orchestration import Replay


@pytest.fixture
def diagnostic_probes(monkeypatch):
    calls = {'gpu': 0, 'revision': 0}
    def gpu():
        calls['gpu'] += 1
        return (16384, 12000)
    def revision(root):
        calls['revision'] += 1
        return {'commit': 'a' * 40, 'tracked_changes': False, 'untracked_files': False}
    monkeypatch.setattr('app.infrastructure.baseline.detect_nvidia_memory_mib', gpu)
    monkeypatch.setattr('app.infrastructure.baseline.source_revision', revision)
    return calls


def diagnostic_state():
    profile = SimpleNamespace(id='gpt-6-luna', effective_context_length=1050000,
        max_input_tokens=922000, max_output_tokens=128000, reasoning_effort='medium',
        temperature=None, qualified=False)
    local = {'effective': {'context_length': 16384}}
    return SimpleNamespace(model_catalog=SimpleNamespace(diagnostic=lambda: local),
        local=SimpleNamespace(is_loaded=False), cloud_model_catalog=SimpleNamespace(current_profile=profile),
        mode='cloud', context_length=1050000, max_response_tokens=128000)


@pytest.mark.parametrize('changed', ['mode', 'context', 'output', 'loaded', 'model', 'reasoning', 'sampling', 'local'])
def test_unchanged_diagnostics_skip_probes_and_writes_but_changes_are_captured(tmp_path, diagnostic_probes, changed):
    inference = diagnostic_state()
    recorder = BaselineRecorder(tmp_path, tmp_path / 'diagnostic.json', AgentFeatureConfig(), agent_available=True)
    writes = []
    recorder._store.save = lambda value: writes.append(deepcopy(value))
    for _ in range(10):
        recorder(inference)
    assert diagnostic_probes == {'gpu': 1, 'revision': 1}
    assert len(writes) == 1
    if changed == 'mode': inference.mode = 'local'
    elif changed == 'context': inference.context_length = 8192
    elif changed == 'output': inference.max_response_tokens = 1024
    elif changed == 'loaded': inference.local.is_loaded = True
    elif changed == 'model': inference.cloud_model_catalog.current_profile.id = 'gpt-6.1-sol'
    elif changed == 'reasoning': inference.cloud_model_catalog.current_profile.reasoning_effort = 'high'
    elif changed == 'sampling': inference.cloud_model_catalog.current_profile.temperature = .1
    elif changed == 'local': inference.model_catalog.diagnostic()['effective']['context_length'] = 8192
    recorder(inference)
    recorder(inference)
    assert len(writes) == 2 and writes[0] != writes[1]
    assert diagnostic_probes == {'gpu': 2, 'revision': 2}


def test_failed_diagnostic_save_remains_nonfatal_and_retries(tmp_path, diagnostic_probes):
    recorder = BaselineRecorder(tmp_path, tmp_path / 'diagnostic.json', AgentFeatureConfig(), agent_available=True)
    attempts = []
    def save(value):
        attempts.append(deepcopy(value))
        if len(attempts) == 1:
            raise OSError('Synthetic write failure')
    recorder._store.save = save
    inference = diagnostic_state()
    recorder(inference)
    recorder(inference)
    recorder(inference)
    assert len(attempts) == 2 and attempts[0]['active_limits'] == attempts[1]['active_limits']
    assert diagnostic_probes == {'gpu': 2, 'revision': 2}


@pytest.mark.parametrize('encrypted', [False, True])
@pytest.mark.parametrize('task', ['greeting', 'reads'])
@pytest.mark.parametrize('workspace_reads', [False, True])
def test_gui_worker_trace_preserves_batches_and_avoids_recapture(
        tmp_path, diagnostic_probes, monkeypatch, record_property, encrypted, task, workspace_reads):
    app = tmp_path / 'application'; app.mkdir()
    project = app / 'workspace/project' if workspace_reads else tmp_path / 'project'
    project.mkdir(parents=True)
    paths = [project / f'{i}.txt' for i in range(10)]
    for i, path in enumerate(paths): path.write_text(f'Synthetic file {i}', encoding='utf-8')
    vault = Vault.create(app / 'profile', b'synthetic-gui-stabilization') if encrypted else None
    session = ProfileSession(vault) if vault else None
    workspace = Workspace(app, session) if workspace_reads else None
    quota_scans, transaction_scans = [], []
    if vault:
        (app / 'workspace').mkdir(exist_ok=True)
        (app / 'workspace' / 'fixture.txt').write_bytes(b'synthetic workspace')
        def workspace_usage():
            quota_scans.append(True)
            return usage(app / 'workspace')
        vault.external_usage = workspace_usage
        write_batch = vault.write_batch
        def measured_write(writes, **options):
            before = len(quota_scans)
            result = write_batch(writes, **options)
            transaction_scans.append(len(quota_scans) - before)
            return result
        monkeypatch.setattr(vault, 'write_batch', measured_write)
    state = session.storage_path('state') if session else app / 'state'
    class Cloud(Replay):
        context_length = 1050000
        max_response_tokens = 128000
        def respond(self, messages):
            self.requests.append((deepcopy(messages), ()))
            return 'Hello.'
        def respond_with_capabilities(self, messages, capabilities):
            self.requests.append((deepcopy(messages), tuple(capabilities)))
            return next(self.responses)
    payloads = []
    cloud = Cloud(payloads)
    model = HybridInferenceEngine(local=None, cloud=cloud, default_mode='cloud', fallback_to_local=False)
    policy = HostAccessPolicy.full_local(application_root=app, user_home=tmp_path, acknowledged=True)
    config = AgentFeatureConfig(filesystem_stat_enabled=True, filesystem_read_text_enabled=True,
                                full_local_read_enabled=True)
    runtime = build_agent_runtime(model, config=config, portable_root=app, state_directory=app / 'state',
        host_access_policy=policy, workspace=workspace,
        **({'journal_path': state / 'capability_journal_v1.json'} if session else {}))
    service = ConversationService(model, ConversationStore(state / 'conversation.json'), agent_runtime=runtime,
        portable_root=app, allowed_read_roots=(project,), host_access_policy=policy)
    recorder = BaselineRecorder(app, state / 'diagnostics/effective_baseline_v1.json', config, agent_available=True)
    model.baseline_observer = recorder
    model.record_baseline()
    expected_probes = dict(diagnostic_probes)
    if task == 'reads':
        for start in (0, 4, 8):
            payloads.append(ModelResponse.calls(tuple(ModelCapabilityCall(capability='filesystem.read_text',
                arguments={'path': str(paths[i])}, provider_call_id=f'read_{i}')
                for i in range(start, min(start + 4, 10)))))
    payloads.append(ModelResponse.text('Read all ten files.'))
    implementation = runtime.registry.resolve('filesystem.read_text')
    execute = implementation.execute
    barriers = [Barrier(4), Barrier(4), Barrier(2)]
    gate = Lock()
    active = maximum = 0
    def concurrent_read(arguments, context):
        nonlocal active, maximum
        with gate:
            active += 1
            maximum = max(active, maximum)
        try:
            barriers[paths.index(Path(arguments.path)) // 4].wait(timeout=5)
            return execute(arguments, context)
        finally:
            with gate: active -= 1
    monkeypatch.setattr(implementation, 'execute', concurrent_read)
    message = 'Hello!' if task == 'greeting' else 'Read these ten files.\n' + '\n'.join(map(str, paths))
    worker = ConversationWorker(service, message, narrative_enabled=True)
    finished, failed, activity, row_counts = [], [], [], []
    worker.finished.connect(finished.append); worker.failed.connect(failed.append); worker.activity.connect(activity.append)
    def observe_row(event):
        if event.item.operation is not None:
            row_counts.append(len(service.store.turns()[0].settled_calls))
    worker.narrative.connect(observe_row)
    quota_scans.clear(); transaction_scans.clear()
    try:
        worker.run()
        assert finished and not failed
        assert service._turn_result.status.value == 'completed'
        assert diagnostic_probes == expected_probes
        assert len(cloud.requests) == (1 if task == 'greeting' else 4)
        settled = service.store.turns()[0].settled_calls
        assert len(settled) == (0 if task == 'greeting' else 10)
        if task == 'greeting':
            assert not cloud.requests[0][1]
        else:
            assert maximum == 4
            assert [item.call.provider_call_id for item in settled] == [f'read_{i}' for i in range(10)]
            assert all(item.result.success for item in settled)
            assert sum(value.startswith('Read batch timing:') for value in activity) == 3
            assert row_counts == [4] * 4 + [8] * 4 + [10] * 2
            for index, expected in enumerate((4, 8, 10), start=1):
                outputs = [item for item in cloud.requests[index][0] if item.get('role') == 'capability']
                assert len(outputs) == expected
        record_property('trace_model_requests', len(cloud.requests))
        record_property('trace_settled_calls', len(settled))
        record_property('trace_max_read_concurrency', maximum)
        record_property('trace_diagnostic_captures', diagnostic_probes['revision'])
        if vault:
            assert transaction_scans and all(count == 2 for count in transaction_scans)
            assert len(transaction_scans) == (2 if task == 'greeting' else 18)
            record_property('trace_quota_inventories', len(quota_scans))
            record_property('trace_vault_transactions', len(transaction_scans))
    finally:
        service.shutdown()
        if session: session.lock()
