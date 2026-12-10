"""Capture synthetic recipient and source decisions at the dispatch boundary."""
from base64 import b64decode
from dataclasses import replace
import json
from threading import Thread
from unittest.mock import MagicMock

import httpx
import openai
import pytest

from app.capabilities.contracts import CapabilityErrorCode, PermissionClass
from app.agent.bootstrap import build_agent_runtime
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore, TurnHistoryError
from app.execution.executor import CapabilityExecutor
from app.inference.cloud_errors import CloudInferenceError
from app.inference.openai_backend import OpenAIResponsesInferenceEngine
from app.security.confidentiality import bind_recipient, capture_recipient, inference_scope
from app.security.default_permissions import build_default_permission_gate
from app.security.host_access import HostAccessPolicy
from app.security.permissions import ApprovalManager, ApprovalStatus, PermissionDecision, PermissionGate, PermissionRule
from app.security.write_policy import HostWritePolicy
from app.settings.agent import AgentFeatureConfig
from app.vault.credentials import CredentialPolicy, CredentialProvider
from tests.test_capability_executor import RecordingCapability, prepare
from tests.test_cloud_attachment_input import inputs, native_sdk
from tests.test_cloud_inference import cloud_config
from tests.test_csai_confidentiality import A, B, source
from tests.test_live_voice import delegate, live_media, qt
from tests.test_openai_phase1 import config, response, sse_response
from tests.test_vault_application import profile


def assert_sources(body, expected):
    files = inputs(body, "input_file")
    assert {part["filename"] for part in files} == {f"{marker}.txt" for marker in expected}
    assert {b64decode(part["file_data"].split(",", 1)[-1]).decode() for part in files} == set(expected)


def test_scoped_customer_switch_and_ordinary_continuity(tmp_path, native_sdk):
    engine, counts, requests, _ = native_sdk()
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    try:
        assert service.run(f"Review only motor customer {A}.", attachments=[source(service, A)]) == "Done"
        session = service.store.session_id
        start_count, start_generation = len(counts), len(requests)
        assert service.run(f"Switch to health customer {B}. Use only the new customer file.",
                           attachments=[source(service, B)], voice_context=(("user", A),)) == "Done"
        assert counts[start_count:] and requests[start_generation:]
        for body in counts[start_count:] + requests[start_generation:]:
            assert A not in json.dumps(body)
            assert_sources(body, {B})
        assert service.store.session_id == session
        assert A in service.store.visible_messages()[0].content
        assert service.run("Compare both files from this conversation.") == "Done"
        assert_sources(requests[-1], {A, B})
        assert A in json.dumps(requests[-1])
    finally:
        service.shutdown()


def test_explicit_sources_can_select_multiple_files_and_exclude_prior_text(tmp_path, native_sdk):
    engine, counts, requests, _ = native_sdk()
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    try:
        service.run(f"Remember {A}.")
        assert service.run("/sources Compare these documents.", attachments=[source(service, B), source(service, "C")]) == "Done"
        assert len(counts) >= 2
        assert_sources(requests[-1], {B, "C"})
        assert all(A not in json.dumps(body) for body in counts + requests[1:])
        assert service.run("/sources Explain how to measure a rectangle.") == "Done"
        assert_sources(requests[-1], set())
        assert A not in json.dumps(requests[-1]) and B not in json.dumps(requests[-1])
    finally:
        service.shutdown()


def test_scoped_context_pressure_does_not_fall_back_to_history(tmp_path, native_sdk, monkeypatch):
    from app.conversation import orchestrator

    engine, counts, requests, _ = native_sdk()
    cfg = AgentFeatureConfig(filesystem_stat_enabled=True, conversation_context_enabled=True)
    runtime = build_agent_runtime(engine, config=cfg, portable_root=tmp_path, state_directory=tmp_path / "state")
    assert not runtime.auto_compaction.enabled
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"),
                                  agent_runtime=runtime, portable_root=tmp_path)
    service.store.begin_turn(f"Previously retained {A}.", attachments=[source(service, A)],
                             processing_scope=inference_scope(engine))
    from app.agent.contracts import AgentRunResult, AgentRunStatus
    service.store.finish_turn("turn-1", AgentRunResult(status=AgentRunStatus.COMPLETED,
        assistant_text=A, steps=0, capability_calls=0, protocol_failures=0), A)
    real_select = orchestrator.select_context_request

    def select_with_pressure(*args, **kwargs):
        selection = real_select(*args, **kwargs)
        if any(A in item.get("content", "") for item in kwargs["history"]):
            pytest.fail("An explicit source selection inspected retained history under context pressure.")
        total = selection.budget.total_estimated_request_tokens
        return replace(selection, budget=replace(selection.budget, model_context_limit=total, remaining_tokens=0))

    monkeypatch.setattr(orchestrator, "select_context_request", select_with_pressure)
    try:
        assert service.run("/sources Read the selected file.", attachments=[source(service, B)]) == "Done"
        assert counts and requests and all(A not in json.dumps(body) for body in counts + requests)
        assert_sources(requests[-1], {B})
        assert "tools" not in requests[-1]
    finally:
        service.shutdown()

@pytest.mark.parametrize("instruction", [
    "Use only the new customer file.",
    "Ignore the previous customer's context.",
    "Switch to customer B.",
    "Build the fixture without changing any existing files or reading any prior documents.",
    "Build the fixture without changing any existing files. Ignore the previous conversation.",
])
def test_ambiguous_source_selection_makes_no_requests(tmp_path, native_sdk, instruction):
    engine, counts, requests, _ = native_sdk()
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    try:
        service.run(f"Review {A}.", attachments=[source(service, A)])
        before = len(counts), len(requests), len(service.store.visible_messages())
        with pytest.raises(ValueError, match="/sources"):
            service.run(instruction)
        assert (len(counts), len(requests), len(service.store.visible_messages())) == before
    finally:
        service.shutdown()


@pytest.fixture
def recipient_transport(monkeypatch):
    receipts = []
    factory = openai.DefaultAsyncHttpxClient

    def handle(request):
        body = json.loads(request.content)
        credential = {"Bearer fictional-project-one": "first", "Bearer fictional-project-two": "second"}
        destination = credential[request.headers["Authorization"]]
        receipts.append((destination, request.url.path, body))
        if request.url.path.endswith("/input_tokens"):
            return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 100})
        value = response("Done", id=f"resp_{len(receipts)}")
        return sse_response(value) if body["stream"] else httpx.Response(200, json=value)

    monkeypatch.setattr(openai, "DefaultAsyncHttpxClient",
                        lambda **kwargs: factory(transport=httpx.MockTransport(handle), **kwargs))
    return receipts


def test_replacement_credential_requires_fresh_submission(tmp_path, recipient_transport):
    engine = OpenAIResponsesInferenceEngine(config(), api_key="fictional-project-one")
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    try:
        original = source(service, A)
        service.run(f"Review {A}.", attachments=[original])
        first = service.store.session_id
        assert {path for _, path, _ in recipient_transport} == {"/v1/responses", "/v1/responses/input_tokens"}
        engine.set_api_key("fictional-project-two")
        before = len(recipient_transport)
        with pytest.raises(TurnHistoryError, match="processing scope"):
            service.run("Explain any general insurance term.")
        with pytest.raises(TurnHistoryError, match="processing scope"):
            service.run("/sources Analyze this separately.", attachments=[source(service, B)])
        assert len(recipient_transport) == before
        assert service.store.visible_messages()[0].attachments == (original,)
        service.new_session(preserve_history=True)
        service.run("Review the selected file.", attachments=[source(service, B)])
        assert {path for _, path, _ in recipient_transport[before:]} == {"/v1/responses", "/v1/responses/input_tokens"}
        for destination, _, body in recipient_transport[before:]:
            assert destination == "second"
            assert A not in json.dumps(body)
            assert_sources(body, {B})
        service.restore_session(first)
        assert service.store.visible_messages()[0].attachments == (original,)
        engine.set_api_key("fictional-project-one")
        with pytest.raises(TurnHistoryError, match="processing scope"):
            service.run("Continue the old case.")
    finally:
        service.shutdown()


def test_rotation_between_precount_and_generation_stops_pending_turn(tmp_path, recipient_transport):
    engine = OpenAIResponsesInferenceEngine(config(), api_key="fictional-project-one")
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    try:
        def rotate(_):
            thread = Thread(target=engine.set_api_key, args=("fictional-project-two",))
            thread.start()
            thread.join(timeout=5)
            assert not thread.is_alive()

        with pytest.raises(CloudInferenceError, match="recipient changed"):
            service.run(f"Review {A}.", attachments=[source(service, A)], context_observer=rotate)
        assert recipient_transport and all(
            recipient == "first" and path.endswith("/input_tokens") for recipient, path, _ in recipient_transport
        )
    finally:
        service.shutdown()


def test_queued_foreground_worker_cannot_cross_rotation(tmp_path, recipient_transport):
    from app.ui.worker import ConversationWorker
    engine = OpenAIResponsesInferenceEngine(config(), api_key="fictional-project-one")
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    try:
        worker = ConversationWorker(service, f"Review {A}.", attachments=[source(service, A)])
        failures = []
        worker.failed.connect(failures.append)
        engine.set_api_key("fictional-project-two")
        worker.run()
        assert failures and "recipient changed" in str(failures[0])
        assert not recipient_transport and not service.store.visible_messages()
    finally:
        service.shutdown()


def test_saved_credential_version_survives_restart_and_changes_after_replacement(profile):
    session, _ = profile
    provider = CredentialProvider(session)
    original = "fictional-project-one"
    provider.configure("chat", CredentialPolicy.SAVED)
    provider.save("chat", original, consent=True)
    first = OpenAIResponsesInferenceEngine(config(), api_key="")
    second = OpenAIResponsesInferenceEngine(config(), api_key="")
    restarted = CredentialProvider(session)
    try:
        provider.bind("chat", first)
        assert provider.begin("chat")
        saved = inference_scope(first)
        provider.end("chat")
        restarted.bind("chat", second)
        assert restarted.begin("chat") and inference_scope(second) == saved
        restarted.save("chat", "fictional-project-two", consent=True)
        assert restarted.begin("chat") and inference_scope(second) != saved
        assert original not in saved
    finally:
        provider.end_all()
        restarted.end_all()
        first.close()
        second.close()


@pytest.mark.parametrize("name,permission", [
    ("shell.run", PermissionClass.EXECUTE),
    ("project.verify", PermissionClass.EXECUTE),
    ("deploy.publish", PermissionClass.WRITE),
])
def test_existing_approval_cannot_override_active_restrictions(tmp_path, name, permission):
    config = AgentFeatureConfig(filesystem_stat_enabled=True, shell_run_enabled=True,
                                project_verify_enabled=True, general_execution_enabled=False, deployment_enabled=False)
    gate = build_default_permission_gate(config, HostAccessPolicy.portable_root(tmp_path), (tmp_path,))
    capability = RecordingCapability()
    capability.name, capability.permission = name, permission
    prepared = prepare(capability, tmp_path)
    old_policy = PermissionGate([PermissionRule("previous", PermissionDecision.ASK)])
    manager = ApprovalManager()
    evaluation = old_policy.evaluate(prepared)
    approval = manager.request(evaluation)
    manager.resolve(approval.approval_id, ApprovalStatus.APPROVED)
    authorization = manager.authorize(evaluation, approval_id=approval.approval_id)
    executor = CapabilityExecutor(permission_gate=gate)
    result = executor.execute(prepared, authorization)
    assert result.error.code == CapabilityErrorCode.PERMISSION_DENIED
    assert capability.execution_count == 0


def test_authorized_background_capability_stops_after_recipient_change(tmp_path):
    engine = OpenAIResponsesInferenceEngine(config(), api_key="fictional-project-one")
    capability = RecordingCapability()
    prepared = prepare(capability, tmp_path)
    gate = PermissionGate([PermissionRule("valid-read", PermissionDecision.ALLOW)])
    authorization = ApprovalManager().authorize(gate.evaluate(prepared))
    executor = CapabilityExecutor(permission_gate=gate)
    try:
        with bind_recipient(capture_recipient(engine)):
            engine.set_api_key("fictional-project-two")
            result = executor.execute(prepared, authorization)
            assert result.error.code == CapabilityErrorCode.PERMISSION_DENIED
            assert capability.execution_count == 0
        result = executor.execute(prepared, authorization)
        assert result.success and capability.execution_count == 1
    finally:
        executor.shutdown()
        engine.close()


def test_stale_transcription_recipient_is_refused_before_upload(recipient_transport):
    from app.voice.recognizer import SpeechInputError

    engine = OpenAIResponsesInferenceEngine(config(), api_key="fictional-project-one")
    try:
        with bind_recipient(capture_recipient(engine)):
            engine.set_api_key("fictional-project-two")
            with pytest.raises(SpeechInputError, match="Reconnect GPT Transcribe"):
                engine.transcribe_voice(b"synthetic recording")
        assert not recipient_transport
    finally:
        engine.close()


def test_compatible_provider_and_project_transition_blocks_stale_request(tmp_path, monkeypatch):
    from app.inference.cloud_backend import OpenAICompatibleInferenceEngine

    config_a = cloud_config(extra_headers={"OpenAI-Organization": "org-a", "OpenAI-Project": "project-a"})
    config_b = cloud_config(extra_headers={"OpenAI-Organization": "org-b", "OpenAI-Project": "project-b"})
    engine = OpenAICompatibleInferenceEngine(config_a, api_key="fictional-project-one")
    transport = MagicMock()
    transport.return_value.__enter__.return_value.read.return_value = json.dumps({
        "choices": [{"message": {"content": "Done"}, "finish_reason": "stop"}],
    }).encode()
    monkeypatch.setattr("app.inference.cloud_backend.urlopen", transport)
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    try:
        initial = inference_scope(engine)
        assert service.run(f"Remember {A}.") == "Done"
        with pytest.raises(CloudInferenceError, match="recipient changed"):
            service.run("Continue the earlier case.", context_observer=lambda _: setattr(engine, "config", config_b))
        assert transport.call_count == 1
        project_scope = inference_scope(engine)
        assert project_scope != initial
        engine.config = cloud_config(provider_name="Another provider", extra_headers=config_b.extra_headers)
        provider_scope = inference_scope(engine)
        assert provider_scope != project_scope
        engine.config = cloud_config(provider_name="Another provider", base_url="https://another.example/v1",
                                     extra_headers=config_b.extra_headers)
        assert inference_scope(engine) != provider_scope
        with pytest.raises(TurnHistoryError, match="processing scope"):
            service.run("Continue the earlier case.")
        assert transport.call_count == 1
        service.new_session(preserve_history=True)
        assert service.run(f"Review {B}.") == "Done"
        request = transport.call_args.args[0]
        assert request.full_url == "https://another.example/v1/chat/completions"
        assert request.get_header("Openai-project") == "project-b"
        assert A.encode() not in request.data and B.encode() in request.data
    finally:
        service.shutdown()


def test_live_credential_change_discards_pending_delegation(qt, live_media):
    from app.settings.voice import VoicePreferences
    from app.ui.live_voice import LiveVoiceController
    from app.voice.live import DEFAULT_LIVE_MODEL

    live = LiveVoiceController()
    engine = OpenAIResponsesInferenceEngine(config(), api_key="fictional-project-one")
    prefs = VoicePreferences(model=DEFAULT_LIVE_MODEL)
    try:
        live.start(engine, prefs)
        wire = live.transport
        delegate(wire, f"Review synthetic claim {A} and send the findings to chat.")
        assert live._proposals
        engine.set_api_key("fictional-project-two")
        assert not live.connected
        assert live.begin_task() is None
        assert not live._proposals and not live.tasks.pending()
        live.start(engine, prefs)
        assert live.connected and live.transport is not wire
        assert not live.transport.updates
    finally:
        live.stop(immediate=True)
        engine.close()


def test_workspace_write_scope_checks_copy_source_and_destination(tmp_path):
    root = tmp_path / "node"
    workspace = root / "workspace"
    workspace.mkdir(parents=True)
    policy = HostWritePolicy(root, workspace_root=workspace, allow_full_local=False)
    local = workspace / "copy.txt"
    assert policy.resolve_copy_source(str(local)) == local
    assert policy.resolve_copy_destination(str(local)) == local
    from app.capabilities.contracts import CapabilityExecutionError
    for resolve in (policy.resolve_copy_source, policy.resolve_copy_destination, policy.resolve_text_file):
        with pytest.raises(CapabilityExecutionError, match="writable workspace"):
            resolve(str(tmp_path / "outside.txt"))
