"""Regression gates for recipient approval and durable processing scope."""
import json
from types import SimpleNamespace

import pytest

from app.agent.bootstrap import build_agent_runtime
from app.capabilities.contracts import CapabilityContext, CapabilityErrorCode
from app.capabilities.web import ReadArguments, WebAccess, WebReadCapability
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore, TurnHistoryError
from app.inference.attachments import AttachmentError
from app.inference.hybrid import HybridInferenceEngine
from app.inference.protocol import ModelResponse
from app.runtime.cancellation import CancellationToken
from app.security.confidentiality import inference_scope
from app.security.host_access import HostAccessPolicy
from app.security.permissions import ApprovalStatus
from app.settings.agent import AgentFeatureConfig
from app.settings.web import WebSearchSettings
from app.web import network, worker
from tests.test_attachment_composer import wait_for
from tests.test_cloud_attachment_input import inputs, native_sdk
from tests.test_live_voice import delegate, harness, live_media, live_window, qt
from tests.test_local_document_input import DocumentRecorder
from tests.test_t3_orchestration import Replay, call
from tests.test_web_tools import Response, fake_connections
from tests.test_openai_phase1 import response

A = "CSAI-FICTIONAL-POLICY-A"
B = "CSAI-FICTIONAL-POLICY-B"


def source(service, marker):
    return service.store.attachment_store.import_bytes(marker.encode(), name=f"{marker}.txt")


def test_local_to_cloud_scope_blocks_history_before_counting_and_survives_restart(tmp_path, native_sdk):
    cloud, counts, requests, _ = native_sdk()
    local = DocumentRecorder()
    hybrid = HybridInferenceEngine(local=local, cloud=cloud, default_mode="local")
    path = tmp_path / "conversation.json"
    service = ConversationService(hybrid, ConversationStore(path))
    try:
        ref = source(service, A)
        assert service.run(f"Locally review {A}", attachments=[ref]) == "Document reply"
        local_id = service.store.session_id
        service.select_inference_mode("cloud")
        cloud_id = service.store.session_id
        assert local_id != cloud_id and not counts and not requests
        assert service.run(f"Review only {B}", attachments=[source(service, B)]) == "Done"
        assert counts and requests
        for body in counts + requests:
            encoded = json.dumps(body)
            assert A not in encoded
            assert inputs(body, "input_file")[0]["filename"] == f"{B}.txt"

        service.restore_session(local_id)
        assert A in service.store.visible_messages()[0].content
        before = len(counts), len(requests)
        with pytest.raises(TurnHistoryError, match="processing scope"):
            service.run("Continue the restored case")
        historical_answer = service.store.visible_messages()[-1]
        with pytest.raises(TurnHistoryError, match="processing scope"):
            service.visualize_answer((historical_answer.timestamp, historical_answer.turn_id))
        assert (len(counts), len(requests)) == before
        service = ConversationService(hybrid, ConversationStore(path))
        with pytest.raises(TurnHistoryError, match="processing scope"):
            service.run("Continue after restarting")
        assert (len(counts), len(requests)) == before
        service.restore_session(cloud_id)
        assert service.run("Continue the cloud case") == "Done"
        assert A not in json.dumps(requests[-1])
    finally:
        service.shutdown()


def test_folder_change_isolates_cloud_context_and_reattachment_is_explicit(tmp_path, native_sdk):
    cloud, counts, requests, _ = native_sdk()
    service = ConversationService(cloud, ConversationStore(tmp_path / "conversation.json"))
    first, second = (tmp_path / name for name in ("customer-a", "customer-b"))
    first.mkdir()
    second.mkdir()
    try:
        service.select_directory(first)
        original = source(service, A)
        service.run(f"Review {A}", attachments=[original])
        previous = service.store.session_id
        service.select_directory(second)
        assert service.store.session_id != previous
        saved = service.store.session_id
        before = (len(counts), len(requests))
        with pytest.raises(AttachmentError, match="another conversation"):
            service.run(f"Review {B} only.", attachments=[original])
        assert before == (len(counts), len(requests))
        service.run(f"Review {B} only.", attachments=[source(service, B)])
        for body in counts[before[0]:] + requests[before[1]:]:
            assert A not in json.dumps(body)
            assert inputs(body, "input_file")[0]["filename"] == f"{B}.txt"
        service.select_directory(second)
        assert service.store.session_id == saved
        service.restore_session(previous)
        assert service.selected_directory == first
        assert service.run(f"Continue the restored case {A}.") == "Done"
        assert B not in json.dumps(requests[-1])
    finally:
        service.shutdown()

def test_same_chat_workspace_switch_isolates_cloud_context(tmp_path, native_sdk):
    cloud, counts, requests, _ = native_sdk()
    service = ConversationService(cloud, ConversationStore(tmp_path / "chat.json"))
    first = tmp_path / "customer-a"
    second = tmp_path / "customer-b"
    first.mkdir()
    second.mkdir()

    try:
        service.select_keep_chat_on_workspace_change(True)
        service.select_directory(first)
        service.run(f"Review {A}.", attachments=[source(service, A)])
        original_id = service.store.session_id
        original_messages = service.store.messages()

        service.select_directory(second)
        assert service.store.session_id == original_id
        assert service.store.messages() == original_messages
        assert service.selected_directory == second.resolve()

        count_start, request_start = len(counts), len(requests)
        service.run(f"Review {B}.", attachments=[source(service, B)])

        new_counts = counts[count_start:]
        new_requests = requests[request_start:]
        assert new_counts and new_requests
        for body in new_counts + new_requests:
            sent = json.dumps(body)
            assert A not in sent
            assert first.name not in sent
            assert [item["filename"] for item in inputs(body, "input_file")] == [f"{B}.txt"]

        final_request = json.dumps(new_requests[-1])
        assert second.name in final_request
        assert f"Review {B}." in final_request
    finally:
        service.shutdown()


def test_explicit_workspace_recall_is_limited_to_one_request(tmp_path, native_sdk):
    cloud, _, requests, _ = native_sdk(payloads=[
        response("The archive decision was ARCHIVE-RECALL-MARKER.", id="resp_archives"),
        response("The log decision was LOG-RECALL-MARKER.", id="resp_logs"),
        response("I found the earlier log decision.", id="resp_recall"),
        response("I can help with the current workspace.", id="resp_current"),
    ])
    store = ConversationStore(tmp_path / "chat.json")
    service = ConversationService(cloud, store)
    first, second = tmp_path / "workspace-a", tmp_path / "workspace-b"
    first.mkdir()
    second.mkdir()

    try:
        service.select_keep_chat_on_workspace_change(True)
        service.select_directory(first)
        service.run("Should we use Zstandard for archives?")
        service.run("Should we use Zstandard for logs?", attachments=[source(service, A)])
        service.select_directory(second)

        question = "What did we decide about Zstandard logs in the previous workspace?"
        service.run(question)
        recall_body = json.dumps(requests[-1])
        assert "LOG-RECALL-MARKER" in recall_body
        assert "ARCHIVE-RECALL-MARKER" not in recall_body
        assert not inputs(requests[-1], "input_file")
        assert store.messages()[-2]["content"] == question
        assert store.turns()[-1].provider_responses == []

        ordinary_question = "Outline the work for the current workspace."
        service.run(ordinary_question)
        ordinary_body = json.dumps(requests[-1])
        assert ordinary_question in ordinary_body
        assert second.name in ordinary_body
        assert "LOG-RECALL-MARKER" not in ordinary_body
        assert "ARCHIVE-RECALL-MARKER" not in ordinary_body
        assert not inputs(requests[-1], "input_file")
    finally:
        service.shutdown()


def test_legacy_or_new_provider_context_is_held_until_new_submission(tmp_path, native_sdk):
    cloud, counts, requests, _ = native_sdk()
    store = ConversationStore(tmp_path / "conversation.json")
    store.append("user", A)
    service = ConversationService(cloud, store)
    try:
        with pytest.raises(TurnHistoryError, match="processing scope"):
            service.run("Continue the older chat")
        assert not counts and not requests
        service.new_session(preserve_history=True)
        service.run("Use this new request")
        assert len(requests) == 1
        assert A not in json.dumps(requests[-1])
        another = SimpleNamespace(mode="cloud", config=SimpleNamespace(base_url="https://provider.example/v1"))
        assert inference_scope(another) != store.processing_scope
    finally:
        service.shutdown()


@pytest.mark.parametrize("operation,args,review", [
    ("search", {"query": f"general regulations {A}"}, "deny"),
    ("read", {"url": f"https://example.org/claims?policy={A}"}, "deny"),
    ("search", {"query": "general home insurance rules"}, "approve"),
    ("read", {"url": "https://example.org/public-regulations"}, "approve"),
    ("search", {"query": "general home insurance rules"}, "automatic"),
    ("read", {"url": "https://example.org/public-regulations"}, "automatic"),
])
def test_research_keeps_exact_call_authorization_in_both_review_modes(tmp_path, monkeypatch, operation, args, review):
    prefs = WebSearchSettings()
    opened = []
    monkeypatch.setattr("app.capabilities.web.run_web_worker",
        lambda request, **kwargs: opened.append(request) or {"text": "Public result"})
    provider = Replay([call("web." + operation, args), ModelResponse.text("The public task is settled.")])
    runtime = build_agent_runtime(provider, config=AgentFeatureConfig(filesystem_stat_enabled=True, web_search_enabled=True),
        portable_root=tmp_path, state_directory=tmp_path / "state", web_settings=prefs)
    service = ConversationService(provider, ConversationStore(tmp_path / "chat.json"),
        agent_runtime=runtime, portable_root=tmp_path, web_settings=prefs)
    automatic = review == "automatic"
    approved = review != "deny"
    service.set_tool_approval_required(not automatic)
    reviews = []

    def decide(record):
        reviews.append(record)
        assert opened == []
        runtime.resolve_approval(record.approval_id, approved)
    try:
        runtime.set_approval_requester(decide)
        service.run("Search the public web for insurance regulations and read a source if appropriate.")
        record, = runtime.approval_manager.records
        assert record.status == (ApprovalStatus.CONSUMED if approved else ApprovalStatus.DENIED)
        if automatic:
            assert not reviews
        else:
            displayed, = reviews
            assert displayed.approval_id == record.approval_id
            assert "Send to: https://" in displayed.approval_preview
            assert next(iter(args.values())) in displayed.approval_preview
        assert len(opened) == int(approved)
        if approved:
            assert opened[0]["operation"] == operation
            assert all(opened[0]["arguments"][key] == value for key, value in args.items())
        else:
            settled = service._turn_result.settled_calls[0]
            assert settled.result.error.code == CapabilityErrorCode.PERMISSION_DENIED
    finally:
        service.shutdown()


def test_unapproved_redirect_stops_after_one_http_request(monkeypatch):
    opened, _ = fake_connections(monkeypatch, [
        Response(302, {"Location": f"https://example.net/path?policy={A}"})])
    with pytest.raises(network.WebError, match="redirect_requires_approval"):
        worker.dispatch({"operation": "read", "arguments": {"url": "https://example.org/"}})
    assert len(opened) == 1
    assert A not in opened[0].request_args[1]


@pytest.mark.parametrize("approval", ["missing", "mismatched"])
def test_web_boundary_rejects_missing_or_mismatched_approval(tmp_path, approval):
    from dataclasses import replace

    args = ReadArguments(url="https://example.org/")
    access = WebAccess(SimpleNamespace(mode="cloud"), WebSearchSettings())
    capability = WebReadCapability(access)
    context = CapabilityContext("call", "session", "turn", tmp_path, (tmp_path,), CancellationToken())
    _, identity = capability.approval_details(args, context)
    unauthorized = replace(context, authorized_resource_identity=identity) if approval == "missing" else replace(
        context, authorized_resource_identity="wrong", explicit_approval=True)
    result = capability.invoke(args.model_dump(), unauthorized)
    assert result.error.code == CapabilityErrorCode.PERMISSION_DENIED


def test_automatic_research_does_not_send_credentials(tmp_path, monkeypatch):
    query = "password=synthetic-web-credential"
    model = Replay([call("web.search", {"query": query}), ModelResponse.text("The search was refused.")])
    settings = WebSearchSettings()
    runtime = build_agent_runtime(model, config=AgentFeatureConfig(filesystem_stat_enabled=True, web_search_enabled=True),
        portable_root=tmp_path, state_directory=tmp_path / "state", web_settings=settings)
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"),
        agent_runtime=runtime, portable_root=tmp_path, web_settings=settings)
    service.set_tool_approval_required(False)
    reviews, workers = [], []
    service.set_approval_requester(reviews.append)
    monkeypatch.setattr("app.capabilities.web.start_owned_process", lambda *args, **kwargs: workers.append(args))
    try:
        service.run("Search the web for a public fixture.")
        settled, = service._turn_result.settled_calls
        assert settled.result.error.code == CapabilityErrorCode.PERMISSION_DENIED
        assert not reviews and not workers
    finally:
        service.shutdown()


def test_canonical_workspace_constrains_traversal_and_keeps_local_reads(tmp_path):
    allowed, other = (tmp_path / name for name in ("allowed", "other"))
    allowed.mkdir()
    other.mkdir()
    (allowed / "policy.txt").write_text(B)
    (other / "policy.txt").write_text(A)
    from dataclasses import replace
    policy = replace(HostAccessPolicy.portable_root(tmp_path), workspace_root=allowed)
    assert policy.resolve_read("policy.txt").resolved == allowed / "policy.txt"
    with pytest.raises(RuntimeError, match="workspace"):
        policy.resolve_read("../other/policy.txt")


def test_worker_result_requires_live_readback_authorization(live_window, monkeypatch):
    from app.ui.main_window import BottomGlassPane
    monkeypatch.setattr(BottomGlassPane, "_soften", lambda self, pixmap: pixmap)
    window, _, _ = live_window([ModelResponse.text(f"Fictional claim result for {A}.")])
    live = window._live_voice
    wire = live.transport
    delegate(wire, "Put the insurance claim findings in chat.")
    wait_for(lambda: live.tasks.recent() and window.thread is None)
    live._user_until = live._assistant_until = 0
    wait_for(lambda: any("See chat for details." in update[1] for update in wire.updates))
    assert all(A not in update[1] for update in wire.updates)
    task = live.tasks.recent()[-1]
    preview = live.readback_preview(task.id)
    assert A in preview[1].result
    assert live.send_approved_readback(preview)
    assert any(A in message and speaks for _, message, _, speaks in wire.updates)
    assert not live.send_approved_readback(preview)
    preview = live.readback_preview(task.id)
    window._close_voice_view()
    assert not live.send_approved_readback(preview)
    assert not live.microphone.active


def test_explicit_live_readback_action_sends_without_a_dialog_when_approval_is_off(live_window, monkeypatch):
    from app.ui.main_window import BottomGlassPane

    monkeypatch.setattr(BottomGlassPane, "_soften", lambda self, pixmap: pixmap)
    result = f"Fictional claim result for {A}."
    window, _, _ = live_window([ModelResponse.text(result)])
    window._set_tool_approval_required(False)
    live = window._live_voice
    wire = live.transport
    delegate(wire, "Put the insurance claim findings in chat.")
    wait_for(lambda: live.tasks.recent() and window.thread is None)
    assert all(A not in message for _, message, _, _ in wire.updates)

    def unexpected_dialog(_):
        pytest.fail("Automatic mode opened a readback confirmation")

    monkeypatch.setattr("app.ui.main_window.QMessageBox.exec", unexpected_dialog)
    window._populate_live_menu()
    task_menu = next(action.menu() for action in window._live_menu.actions() if action.menu() is not None)
    action, = task_menu.actions()
    assert action.text() == "Send excerpt to OpenAI Live"
    action.trigger()
    assert [message for _, message, _, speak in wire.updates if speak and A in message] == [result]


def test_restricted_launch_disables_research_online_import_and_sdk(monkeypatch, tmp_path):
    from app.inference.openai_transport import private_http_client
    from app.runtime.skills.import_source import SkillImportError, prepare_import

    monkeypatch.setenv("ORSI_RESTRICTED_LOCAL", "1")
    assert not WebAccess(SimpleNamespace(mode="cloud"), WebSearchSettings()).available
    with pytest.raises(PermissionError, match="Restricted Local"):
        private_http_client(object())
    with pytest.raises(SkillImportError, match="Restricted Local"):
        prepare_import("https://github.com/synthetic/example")



def test_late_attachment_preparation_keeps_original_owner(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from io import BytesIO

    store = ConversationStore(tmp_path / "conversation.json")
    previous = store.session_id

    @contextmanager
    def delayed_read(path, limit, cancellation):
        store.new_session(preserve_history=True)
        yield BytesIO(A.encode())

    monkeypatch.setattr("app.conversation.attachments._snapshot_stream", delayed_read)
    ref = store.attachment_store.import_file(tmp_path / "fixture.txt", draft=True)
    assert ref.conversation_id == previous and store.session_id != previous
    with pytest.raises(AttachmentError, match="another conversation"):
        store.check_new_attachments([ref])


def test_restricted_startup_skips_cloud_config_even_with_external_tools_enabled(tmp_path, monkeypatch):
    from app import startup
    from app.settings.paths import RuntimePaths

    monkeypatch.setenv("ORSI_RESTRICTED_LOCAL", "1")
    paths = RuntimePaths(tmp_path, tmp_path / "config", tmp_path / "models", tmp_path / "state")
    paths.ensure_directories()
    monkeypatch.setattr(startup, "PATHS", paths)
    monkeypatch.setattr(startup, "load_cloud_config", lambda: pytest.fail("Cloud configuration was loaded"))

    def unavailable_local():
        raise FileNotFoundError("No fictional model is installed")

    monkeypatch.setattr(startup, "load_model_config", unavailable_local)
    service, _, error, engine = startup.build_application(agent_config_override=AgentFeatureConfig(
        filesystem_stat_enabled=True, web_search_enabled=True, shell_run_enabled=True))
    assert service is None and engine is None and error


def test_empty_local_chat_changes_attachment_authority_on_switch(tmp_path, native_sdk):
    cloud, counts, requests, _ = native_sdk()
    inference = HybridInferenceEngine(local=DocumentRecorder(), cloud=cloud, default_mode="local")
    service = ConversationService(inference, ConversationStore(tmp_path / "conversation.json"))
    try:
        previous = service.store.session_id
        draft = source(service, A)
        service.select_inference_mode("cloud")
        assert service.store.session_id != previous
        with pytest.raises(AttachmentError, match="another conversation"):
            service.run("Read this attachment", attachments=[draft])
        assert not counts and not requests
    finally:
        service.shutdown()


def test_restricted_transport_keeps_owned_loopback_only(monkeypatch):
    from urllib.request import Request
    from app.security import network_transport

    monkeypatch.setenv("ORSI_RESTRICTED_LOCAL", "1")
    calls = []
    opener = SimpleNamespace(open=lambda request, *, timeout: calls.append((request.full_url, timeout)))
    monkeypatch.setattr(network_transport, "_direct_opener", lambda: opener)
    local = Request("http://127.0.0.1:8172/health")
    network_transport.local_inference_urlopen(local, timeout=1)
    with pytest.raises(PermissionError):
        network_transport.direct_urlopen(local, timeout=1)
    with pytest.raises(PermissionError):
        network_transport.local_inference_urlopen(Request("http://example.test:8172/health"), timeout=1)
    assert calls == [(local.full_url, 1)]
