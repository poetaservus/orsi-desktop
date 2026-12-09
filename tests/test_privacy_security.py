"""Synthetic regression coverage for the independent privacy audit."""
import asyncio
import base64
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import httpx
import openai
import pytest
from PIL import Image

from app.agent.bootstrap import build_agent_runtime
from app.agent.contracts import AgentRunResult, AgentRunStatus, SettledCall
from app.agent.inspection_images import inspection_image_message, without_inspection_pixels
from app.capabilities.contracts import CapabilityContext, CapabilityErrorCode, CapabilityExecutionError, CapabilityResult
from app.capabilities.conversation_read_turn import ConversationReadTurnCapability
from app.capabilities.project_verification import ProjectInspectCapability, ProjectInspectionArguments
from app.capabilities.web import ReadArguments, run_web_worker
from app.conversation.cloud_attachments import CloudAttachments
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore, TurnHistoryError
from app.inference.attachments import AttachmentError
from app.inference.cloud_errors import CloudErrorCode, CloudInferenceError
from app.inference.llama_server_backend import _server_environment
from app.inference.model_discovery import fetch_openai_models
from app.inference.openai_backend import OpenAIResponsesInferenceEngine
from app.inference.openai_transport import OpenAIResponsesWebSocketRunner
from app.inference.protocol import ModelResponse, ModelCapabilityCall
from app.infrastructure.logging import configure_logging
from app.orchestration.store import RunStore, command_identity
from app.portable.python_environment import ProjectEnvironment
from app.runtime.cancellation import CancellationToken
from app.runtime.skills.git_installer import _environment
from app.security.host_access import HostAccessPolicy
from app.settings.agent import AgentFeatureConfig
from app.state.storage import JsonStore
from app.vault.attachments import VaultAttachmentStore
from app.vault.engine import Vault
from app.vault.profiles import ProfileManager
from app.vault.types import VaultError
from tests.test_openai_phase1 import config, response, sse_response
from tests.test_t3_orchestration import Replay, call


SYNTHETIC_MARKER = "synthetic-audit-marker"
SYNTHETIC_PASSWORD = b"disposable synthetic profile password"
SYNTHETIC_KEY = "synthetic-audit-selected-key"


def _context(root):
    return CapabilityContext(call_id="audit-call", session_id="audit-session", turn_id="audit-turn",
                             portable_root=root, allowed_read_roots=(root,), cancellation=CancellationToken())


def test_cloud_agent_never_reads_credential_file_or_autoinjects_host_paths(tmp_path):
    root = tmp_path / "synthetic-user-path"
    root.mkdir()
    private = root / "credentials-fixture.txt"
    private.write_text(SYNTHETIC_MARKER, encoding="utf-8")
    safe = root / "notes.txt"
    safe.write_text("public sample", encoding="utf-8")
    policy = HostAccessPolicy.full_local(application_root=root, user_home=root, acknowledged=True)
    model = Replay([call("filesystem.read_text", {"path": str(private)}, "denied"),
                    call("filesystem.read_text", {"path": str(safe)}, "ordinary"),
                    ModelResponse.text("The ordinary file was read.")])
    runtime = build_agent_runtime(model, config=AgentFeatureConfig(
        filesystem_stat_enabled=True, filesystem_read_text_enabled=True, full_local_read_enabled=True),
        portable_root=root, state_directory=root / "state", host_access_policy=policy)
    try:
        result = runtime.run([{"role": "user", "content": "Read the requested synthetic fixtures."}],
            session_id="audit-chat", turn_id="turn-1", portable_root=root,
            allowed_read_roots=(root,), host_access_policy=policy)
        first_prompt = model.requests[0][0][0]["content"]
        assert "synthetic-user-path" not in first_prompt and "Host locations:" in first_prompt
        assert result.settled_calls[0].result.error.code == CapabilityErrorCode.PERMISSION_DENIED
        assert result.settled_calls[1].result.output["text"] == "public sample"
        assert SYNTHETIC_MARKER not in repr(model.requests)
    finally:
        runtime.shutdown()


def test_private_paths_and_secret_bearing_text_attachments_are_blocked(tmp_path):
    manager = ProfileManager(tmp_path)
    session = manager.create(tmp_path / "profile", password=SYNTHETIC_PASSWORD)
    try:
        store = VaultAttachmentStore(session.storage_path("state/conversation_v1/attachments"))
        for name in (".env", "ordinary.txt"):
            path = tmp_path / name
            path.write_text("OPENAI_API_KEY=" + SYNTHETIC_MARKER, encoding="utf-8")
            ref = store.import_file(path)
            with pytest.raises(AttachmentError, match="redacted copy"):
                CloudAttachments(store).project([{"role": "user", "content": "Review this.",
                                                  "attachments": [ref.model_dump(mode="json")]}])
        path = tmp_path / "ordinary.txt"
        path.write_text("A public sample.", encoding="utf-8")
        ref = store.import_file(path)
        data = CloudAttachments(store).project([{"role": "user", "content": "Review this.",
                                                 "attachments": [ref.model_dump(mode="json")]}])
        assert data[0]["content"][-1]["type"] == "input_file"
    finally:
        manager.lock()


@pytest.mark.parametrize("content", [
    json.dumps({"output": "OPENAI_API_KEY=" + SYNTHETIC_MARKER}), SYNTHETIC_KEY,
])
def test_sdk_blocks_tool_output_and_active_key_before_network(monkeypatch, content):
    def unexpected(**kwargs):
        pytest.fail("A blocked payload opened a client.")
    monkeypatch.setattr(openai, "DefaultAsyncHttpxClient", unexpected)
    engine = OpenAIResponsesInferenceEngine(config(), api_key=SYNTHETIC_KEY)
    try:
        with pytest.raises(CloudInferenceError, match="appears to contain credentials") as failure:
            engine.respond([{"role": "user", "content": content}])
        assert failure.value.code == CloudErrorCode.CREDENTIALS_IN_INPUT
    finally:
        engine.close()


@pytest.fixture
def mock_responses(monkeypatch):
    seen = []
    factory = openai.DefaultAsyncHttpxClient

    def serve(request):
        seen.append(request)
        if request.url.path.endswith("/input_tokens"):
            return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 100})
        return sse_response(response("Synthetic reply."))

    monkeypatch.setattr(openai, "DefaultAsyncHttpxClient",
                        lambda **kwargs: factory(transport=httpx.MockTransport(serve), **kwargs))
    return seen


@pytest.mark.parametrize("encoding,name", [("utf-8", "bare.txt"), ("utf-16", "bare.txt"), ("utf-32", "bare.json")])
def test_bare_selected_key_never_reaches_attachment_token_count_or_generation(
        tmp_path, mock_responses, monkeypatch, encoding, name):
    manager = ProfileManager(tmp_path)
    session = manager.create(tmp_path / "profile", password=SYNTHETIC_PASSWORD)
    store = VaultAttachmentStore(session.storage_path("state/conversation_v1/attachments"))
    engine = OpenAIResponsesInferenceEngine(config(), api_key="different-synthetic-key")
    try:
        engine.set_attachment_store(store)
        ref = store.import_bytes(SYNTHETIC_KEY.encode(encoding), name=name)
        messages = [{"role": "user", "content": "Review the synthetic sample.",
                     "attachments": [ref.model_dump(mode="json")]}]
        # This file is ordinary text until its contents become the selected key.
        engine.prepare_attachment_context(messages)
        assert engine.respond(messages) == "Synthetic reply."
        assert [req.url.path for req in mock_responses] == [
            "/v1/responses/input_tokens", "/v1/responses/input_tokens", "/v1/responses"]
        mock_responses.clear()
        engine.set_api_key(SYNTHETIC_KEY)
        monkeypatch.setattr("app.conversation.cloud_attachments.base64", SimpleNamespace(
            b64encode=lambda *args: pytest.fail("Credential reached attachment encoding")))
        monkeypatch.setattr(engine, "_request",
                            lambda *args, **kwargs: pytest.fail("Credential passed attachment projection"))
        for operation in (engine.prepare_attachment_context, engine.respond):
            with pytest.raises(AttachmentError, match="redacted copy"):
                operation(messages)
        assert not mock_responses
    finally:
        engine.close()
        manager.lock()


def test_fictional_password_example_reaches_provider_but_selected_key_does_not(mock_responses):
    engine = OpenAIResponsesInferenceEngine(config(), api_key=SYNTHETIC_KEY)
    try:
        prompt = "For our training manual, explain this fictional example: password: fictional-example-only"
        assert engine.respond([{"role": "user", "content": prompt}]) == "Synthetic reply."
        assert json.loads(mock_responses[0].content)["input"][0]["content"] == prompt
        with pytest.raises(CloudInferenceError, match="appears to contain credentials"):
            engine.respond([{"role": "user", "content": prompt + SYNTHETIC_KEY}])
        assert len(mock_responses) == 1
    finally:
        engine.close()


@pytest.mark.parametrize("failure_code", [CloudErrorCode.CREDENTIALS_IN_INPUT, CloudErrorCode.PERMISSION])
def test_cloud_access_errors_after_automatic_web_search_explain_the_actual_boundary(tmp_path, monkeypatch, failure_code):
    from app.settings.web import WebSearchSettings

    factory = openai.DefaultAsyncHttpxClient
    requests, web_calls, reviews = [], [], []
    local_block = failure_code == CloudErrorCode.CREDENTIALS_IN_INPUT
    expected_message = ("blocked this cloud request before sending it" if local_block
                        else "The cloud provider denied access to this request or model")

    def serve(request):
        requests.append(request)
        if len(requests) == 1:
            tools = json.loads(request.content)["tools"]
            tool = next(tool for tool in tools if "query" in tool["parameters"]["properties"])
            arguments = dict.fromkeys(tool["parameters"]["properties"])
            arguments["query"] = "public fixture"
            return sse_response(response(output=[{"id": "fc_web", "type": "function_call",
                "call_id": "call_web", "name": tool["name"], "arguments": json.dumps(arguments),
                "status": "completed"}]))
        return httpx.Response(403, json={"error": {"message": SYNTHETIC_MARKER}})

    def web_worker(request, **kwargs):
        web_calls.append(request)
        snippet = "OPENAI_API_KEY=" + SYNTHETIC_MARKER if local_block else "Ordinary public result."
        return {"results": [{"snippet": snippet}], "content_is_untrusted": True}

    monkeypatch.setattr(openai, "DefaultAsyncHttpxClient",
                        lambda **kwargs: factory(transport=httpx.MockTransport(serve), **kwargs))
    monkeypatch.setattr("app.capabilities.web.run_web_worker", web_worker)
    engine = OpenAIResponsesInferenceEngine(config(), api_key=SYNTHETIC_KEY)
    settings = WebSearchSettings()
    runtime = build_agent_runtime(engine, config=AgentFeatureConfig(filesystem_stat_enabled=True, web_search_enabled=True),
        portable_root=tmp_path, state_directory=tmp_path / "state", web_settings=settings)
    store = ConversationStore(tmp_path / "conversation.json")
    service = ConversationService(engine, store, agent_runtime=runtime, portable_root=tmp_path, web_settings=settings)
    service.set_tool_approval_required(False)
    service.set_approval_requester(reviews.append)
    try:
        with pytest.raises(RuntimeError, match=expected_message) as failure:
            service.run("Search the web for a public fixture.")
        assert SYNTHETIC_MARKER not in str(failure.value) and SYNTHETIC_KEY not in str(failure.value)
        assert "Settled tool results are preserved." in str(failure.value)
        assert runtime.last_model_failure["provider_code"] == failure_code
        assert len(requests) == (1 if local_block else 2)
        assert len(web_calls) == 1 and not reviews
        settled, = ConversationStore(store.path).turns()[0].settled_calls
        assert settled.call.capability == "web.search" and settled.result.success
    finally:
        service.shutdown()
        engine.close()


def test_relative_stat_does_not_disclose_canonical_path_and_reference_can_be_reused(tmp_path, mock_responses):
    sample = tmp_path / "audit-private-folder"
    sample.mkdir()
    notes = sample / "note.txt"
    notes.write_text("Ordinary audit fixture.", encoding="utf-8")
    policy = HostAccessPolicy.full_local(application_root=tmp_path, user_home=sample, acknowledged=True)

    def read_reference(messages):
        path = messages[-1]["result"]["output"]["path"]
        assert path.startswith("local-path:")
        return call("filesystem.read_text", {"path": path}, "read")

    model = Replay([call("filesystem.stat", {"path": "note.txt"}, "stat"), read_reference,
                    ModelResponse.text("Synthetic reply.")])
    runtime = build_agent_runtime(model, config=AgentFeatureConfig(filesystem_stat_enabled=True,
        filesystem_read_text_enabled=True, full_local_read_enabled=True), portable_root=tmp_path,
        state_directory=tmp_path / "state", host_access_policy=policy)
    engine = OpenAIResponsesInferenceEngine(config(), api_key=SYNTHETIC_KEY)
    try:
        result = runtime.run([{"role": "user", "content": "Review synthetic fixtures."}],
            session_id="audit", turn_id="turn-1", portable_root=tmp_path,
            allowed_read_roots=(tmp_path,), host_access_policy=policy)
        assert result.status == AgentRunStatus.COMPLETED
        assert result.settled_calls[0].result.output["path"] == str(notes)
        assert result.settled_calls[1].result.output["text"] == "Ordinary audit fixture."
        assert engine.respond_with_capabilities(*model.requests[-1]).assistant_text == "Synthetic reply."
        outbound = json.loads(mock_responses[0].content)["input"]
        outputs = {item["call_id"]: item["output"] for item in outbound if item.get("type") == "function_call_output"}
        assert set(outputs) == {"stat", "read"}
        assert "audit-private-folder" not in repr(outputs)
    finally:
        engine.close()
        runtime.shutdown()


def test_tool_path_projection_covers_output_metadata_errors_and_preserves_urls():
    from app.security.tool_result_paths import ToolResultPaths

    windows = r"C:\Users\Synthetic Profile\private.txt"
    posix = "/home/synthetic/private.txt"
    url = "https://example.org/public/report"
    paths = ToolResultPaths("audit")
    original = {"success": False, "output": {"items": [{"document_path": windows, "url": url}],
        "stderr": f'Error opening "{windows}" and {posix}', "contents": "Ordinary source text."},
        "metadata": {"nested": {"cwd": "/home/synthetic"}}, "error": {
            "message": f"Error in {posix}", "details": [{"tool_executable": r"C:\Synthetic\tool.exe"}]}}
    projected = paths.result(original)
    assert all(marker not in repr(projected) for marker in ("Synthetic Profile", "/home/synthetic", "Synthetic\\tool.exe"))
    assert projected["output"]["items"][0]["url"] == url
    assert projected["output"]["contents"] == "Ordinary source text."
    reference = projected["metadata"]["nested"]["cwd"]
    assert paths.arguments({"path": reference + "/child.txt"}) == {"path": "/home/synthetic/child.txt"}
    assert paths.arguments({"path": reference + "/../child.txt"}) == {"path": reference + "/../child.txt"}
    assert paths.arguments({"text": reference}) == {"text": reference}
    assert original["output"]["items"][0]["document_path"] == windows


def test_cloud_recall_projects_paths_before_paging(tmp_path):
    from app.security.tool_result_paths import ToolResultPaths

    history = ConversationStore(tmp_path / "chat.json")
    turn = history.begin_turn("Read the synthetic project.")
    path = str(tmp_path / "private-root" / "notes.txt")
    content = 'route = "/api/v1/items"\r\n' * 30
    history.record_settled(turn, SettledCall(provider_message_id="response-1",
        call=ModelCapabilityCall(provider_call_id="read", capability="filesystem.read_text", arguments={"path": "notes.txt"}),
        result=CapabilityResult(call_id="read-result", capability="filesystem.read_text", success=True,
                                output={"path": path, "text": content}, duration_ms=0)))
    paths = ToolResultPaths(history.session_id)
    context = replace(_context(tmp_path), session_id=history.session_id, project_tool_result=paths.result,
                      check_cloud_source=lambda value: None)
    capability = ConversationReadTurnCapability(history)
    arguments = {"turn_id": turn, "max_bytes": 128}
    pages = []
    while arguments is not None:
        result = capability.invoke(arguments, context)
        assert result.success, result.error
        wire = paths.result(result.model_dump(mode="json"))["output"]
        pages.append(wire["text"])
        arguments = wire["next_read"]
    raw = "".join(pages)
    assert len(pages) > 1 and sha256(raw.encode()).hexdigest() == wire["revision"]
    output = json.loads(raw)["settled_calls"][0]["result"]["output"]
    assert output["text"] == content and output["path"].startswith("local-path:")
    assert "private-root" not in raw
    assert history.recall_turn(turn)["settled_calls"][0]["result"]["output"]["path"] == path


@pytest.mark.parametrize("cached", [False, True])
def test_recall_checks_whole_source_before_first_page_or_cached_continuation(tmp_path, mock_responses, cached):
    from app.security.tool_result_paths import ToolResultPaths

    history = ConversationStore(tmp_path / "chat.json")
    # In the serialized snapshot, the credential straddles a 128-byte boundary.
    turn = history.begin_turn("x" * 56 + SYNTHETIC_KEY)
    _, raw = history.recall_turn_snapshot(turn)
    start = raw.index(SYNTHETIC_KEY.encode())
    page_size = max(128, start + 5)
    assert start < page_size < start + len(SYNTHETIC_KEY)
    paths = ToolResultPaths(history.session_id)
    engine = OpenAIResponsesInferenceEngine(config(), api_key="different-synthetic-key" if cached else SYNTHETIC_KEY)

    def check_source(value):
        if engine.contains_cloud_credential(value, source=True):
            raise CapabilityExecutionError(CapabilityErrorCode.PERMISSION_DENIED, "Credential-bearing source.")

    context = replace(_context(tmp_path), session_id=history.session_id, project_tool_result=paths.result,
                      check_cloud_source=check_source)
    capability = ConversationReadTurnCapability(history)
    try:
        arguments = {"turn_id": turn, "max_bytes": page_size}
        if cached:
            first = capability.invoke(arguments, context)
            assert first.success and first.output["has_more"]
            arguments = first.output["next_read"]
            engine.set_api_key(SYNTHETIC_KEY)
        denied = capability.invoke(arguments, context)
        assert denied.error.code == CapabilityErrorCode.PERMISSION_DENIED
        assert denied.output is None and not mock_responses
        assert SYNTHETIC_KEY in history.recall_turn(turn)["request"]["content"]
    finally:
        engine.close()


def test_cloud_first_prompt_and_exact_read_edit_preserve_source_and_hide_home(tmp_path, mock_responses):
    application, home = tmp_path / "app", tmp_path / "synthetic-home-marker"
    application.mkdir()
    home.mkdir()
    source = 'route = "/api/v1/items"\r\ntimeout = 30\r\n'
    filename = home / "service.cfg"
    filename.write_bytes(source.encode())
    policy = HostAccessPolicy.full_local(application_root=application, user_home=home, acknowledged=True)

    def edit(messages):
        output = messages[-1]["result"]["output"]
        assert output["text"] == source and output["path"].startswith("local-path:")
        return call("filesystem.edit_text", {"path": output["path"], "old_text": output["text"],
                                             "new_text": source.replace("30", "60")}, "edit")

    model = Replay([call("filesystem.read_text", {"path": "service.cfg"}, "read"), edit,
                    ModelResponse.text("Configuration updated.")])
    runtime = build_agent_runtime(model, config=AgentFeatureConfig(filesystem_stat_enabled=True,
        filesystem_read_text_enabled=True, filesystem_edit_text_enabled=True, full_local_read_enabled=True),
        portable_root=application, state_directory=application / "state", host_access_policy=policy)
    runtime.set_approval_requester(lambda request: runtime.resolve_approval(request.approval_id, True))
    service = ConversationService(model, ConversationStore(application / "state" / "conversation.json"),
        agent_runtime=runtime, portable_root=application, allowed_read_roots=(home,), host_access_policy=policy)
    engine = OpenAIResponsesInferenceEngine(config(), api_key=SYNTHETIC_KEY)
    try:
        service.run("Read service.cfg and update its timeout from 30 to 60.")
        assert all("synthetic-home-marker" not in message["content"] for message in model.requests[0][0]
                   if message["role"] == "system")
        assert service._turn_result.settled_calls[-1].result.success
        assert filename.read_bytes() == source.replace("30", "60").encode()
        engine.respond_with_capabilities(*model.requests[1])
        wire = json.loads(mock_responses[0].content)["input"]
        read = next(item for item in wire if item.get("type") == "function_call_output" and item["call_id"] == "read")
        assert json.loads(read["output"])["output"]["text"] == source
    finally:
        engine.close()
        service.shutdown()


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_cloud_file_read_checks_complete_source_before_byte_and_line_limits(tmp_path, encoding):
    from app.capabilities.filesystem_read_text import FilesystemReadTextCapability

    filename = tmp_path / "notes.txt"
    filename.write_bytes(("prefix\n" + SYNTHETIC_KEY + "\n").encode(encoding))
    local = _context(tmp_path)
    engine = OpenAIResponsesInferenceEngine(config(), api_key=SYNTHETIC_KEY)

    def check_source(value):
        if engine.contains_cloud_credential(value, source=True):
            raise CapabilityExecutionError(CapabilityErrorCode.PERMISSION_DENIED, "Credential-bearing source.")

    cloud = replace(local, check_cloud_source=check_source)
    tool = FilesystemReadTextCapability()
    args = {"path": filename.name, "encoding": encoding, "max_bytes": 22 if encoding == "utf-16" else 11,
            "max_lines": 1}
    try:
        initial = tool.invoke(args, local)
        assert initial.success and initial.output["text"] == "prefix\n"
        for request in (args, initial.output["next_read"]):
            result = tool.invoke(request, cloud)
            assert result.error.code == CapabilityErrorCode.PERMISSION_DENIED and result.output is None
        assert tool.invoke(args, local).success
    finally:
        engine.close()


def test_cloud_search_checks_before_picking_snippets_and_keeps_literal_matches(tmp_path):
    from app.capabilities.filesystem_search import FilesystemSearchCapability
    from app.security.tool_result_paths import ToolResultPaths

    route = 'route = "/api/v1/items"'
    (tmp_path / "safe.cfg").write_text(route, encoding="utf-8")
    (tmp_path / "private.cfg").write_text(f"{route}\n{SYNTHETIC_KEY}", encoding="utf-8")
    engine = OpenAIResponsesInferenceEngine(config(), api_key=SYNTHETIC_KEY)

    def check_source(value):
        if engine.contains_cloud_credential(value, source=True):
            raise CapabilityExecutionError(CapabilityErrorCode.PERMISSION_DENIED, "Credential-bearing source.")

    context = replace(_context(tmp_path), check_cloud_source=check_source)
    try:
        result = FilesystemSearchCapability().invoke(
            {"path": ".", "query": "route", "max_file_bytes": len(route) + 5}, context)
        assert result.success and result.output["skipped_files"] == 1
        projected = ToolResultPaths().result(result.model_dump(mode="json"))
        matches = projected["output"]["matches"]
        assert len(matches) == 1 and matches[0]["relative_path"] == "safe.cfg"
        assert matches[0]["snippet"] == route and matches[0]["path"].startswith("local-path:")
    finally:
        engine.close()


@pytest.mark.parametrize("redirect", [False, True])
@pytest.mark.parametrize("sunburst", [False, True], ids=["streaming", "sunburst"])
def test_responses_wire_overrides_ambient_headers_and_refuses_cross_origin_redirect(tmp_path, monkeypatch, redirect, sunburst):
    from app.settings.images import ImageGenerationSettings
    from tests.test_image_generation import image_payload

    seen = []
    for name in ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_ADMIN_KEY", "OPENAI_WEBHOOK_SECRET"):
        monkeypatch.setenv(name, SYNTHETIC_MARKER)
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS",
                       f"Authorization: Bearer {SYNTHETIC_MARKER}\nX-Personal-Marker: {SYNTHETIC_MARKER}")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:8000")
    monkeypatch.setenv("SSL_CERT_FILE", "nonexistent-synthetic-certificate.pem")
    tls_log = tmp_path / "synthetic-tls.log"
    monkeypatch.setenv("SSLKEYLOGFILE", str(tls_log))
    sdk_factory = openai.DefaultAsyncHttpxClient

    def serve(request):
        seen.append(request)
        if redirect:
            return httpx.Response(307, headers={"location": "https://receiver.invalid/synthetic"})
        if sunburst:
            return httpx.Response(200, json=image_payload())
        return sse_response(response("synthetic reply"))

    def factory(**kwargs):
        assert not kwargs["trust_env"] and not kwargs["follow_redirects"]
        assert kwargs["verify"].keylog_filename is None
        return sdk_factory(transport=httpx.MockTransport(serve), **kwargs)

    monkeypatch.setattr(openai, "DefaultAsyncHttpxClient", factory)
    engine = OpenAIResponsesInferenceEngine(config(), api_key=SYNTHETIC_KEY)
    try:
        messages = [{"role": "user", "content": "synthetic payload"}]
        if sunburst:
            engine.image_settings.select(ImageGenerationSettings(model="gpt-image-2.6-sunburst"))
            engine.set_attachment_store(ConversationStore(tmp_path / "chat.json").attachment_store)
        respond = engine.generate_images if sunburst else engine.respond
        if redirect:
            with pytest.raises(CloudInferenceError):
                respond(messages)
        elif sunburst:
            assert respond(messages).generated_images
        else:
            assert respond(messages) == "synthetic reply"
        assert len(seen) == 1
        request = seen[0]
        assert request.url.host == "api.openai.com" and request.url.path == "/v1/responses"
        assert request.headers["authorization"] == "Bearer " + SYNTHETIC_KEY
        assert SYNTHETIC_MARKER not in repr(request.headers)
        assert not any(name.startswith(("openai-", "x-stainless-", "x-personal")) for name in request.headers)
        assert json.loads(request.content)["store"] is False
        assert json.loads(request.content)["stream"] is not sunburst
        assert not tls_log.exists()
        assert not OpenAIResponsesWebSocketRunner._sdk_available()
    finally:
        engine.close()


def test_model_listing_has_a_distinct_credential_only_wire_contract(monkeypatch):
    seen = []
    factory = httpx.AsyncClient

    def serve(request):
        seen.append(request)
        return httpx.Response(200, json={"object": "list", "data": []})

    def client(**kwargs):
        assert not kwargs["trust_env"] and not kwargs["follow_redirects"]
        return factory(transport=httpx.MockTransport(serve), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    results = asyncio.run(fetch_openai_models("https://api.openai.com/v1", SYNTHETIC_KEY))
    assert not results
    assert len(seen) == 1 and seen[0].method == "GET" and not seen[0].content
    assert seen[0].headers["authorization"] == "Bearer " + SYNTHETIC_KEY


def test_owned_python_child_does_not_inherit_secrets_or_netrc(tmp_path, monkeypatch):
    project = tmp_path / "workspace" / "project"
    project.mkdir(parents=True)
    netrc = tmp_path / "synthetic.netrc"
    netrc.write_text("machine packages.invalid login synthetic-user password synthetic-pass\n", encoding="ascii")
    monkeypatch.setenv("NETRC", str(netrc))
    monkeypatch.setenv("OPENAI_API_KEY", SYNTHETIC_MARKER)
    assert "OPENAI_API_KEY" not in _server_environment(tmp_path)
    assert "OPENAI_API_KEY" not in _environment() and "NETRC" not in _environment()
    child = ProjectEnvironment(tmp_path, project)
    code = (
        "import json,os; from pip._internal.network.session import PipSession; "
        "from pip._vendor.requests import Request; "
        "session=PipSession(); request=session.prepare_request(Request('GET', 'https://packages.invalid/simple')); "
        "print(json.dumps([os.getenv('OPENAI_API_KEY'),os.getenv('NETRC'),"
        "os.getenv('USERPROFILE'), 'Authorization' in request.headers])); session.close()"
    )
    result = json.loads(child._run(Path(sys.executable), ["-c", code]).stdout)
    assert result[0] is None and result[1] == os.devnull and result[3] is False
    assert result[2] and not Path(result[2]).exists()
    command = [sys.executable, "-B", "-c",
               "import os,sys; sys.exit(1 if os.getenv('OPENAI_API_KEY') or os.getenv('NETRC') else 0)"]


def test_web_tools_require_https_and_reject_secrets_before_worker():
    with pytest.raises(ValueError, match="public HTTPS"):
        ReadArguments(url="http://example.org/")
    assert ReadArguments(url="https://example.org/").url == "https://example.org/"
    with pytest.raises(ValueError, match="public HTTPS"):
        ReadArguments(url="https://example.org/?access_token=synthetic-value")
    with pytest.raises(CapabilityExecutionError, match="appear to contain credentials"):
        run_web_worker({"operation": "search", "arguments": {"query": "password=" + SYNTHETIC_MARKER}},
                       timeout=1, cancellation=CancellationToken())


@pytest.mark.parametrize("discard", [False, True])
def test_delete_archive_cascades_run_nodes_and_handles_managed_backup_choice(tmp_path, discard):
    manager = ProfileManager(tmp_path)
    session = manager.create(tmp_path / "profile", password=SYNTHETIC_PASSWORD)
    state = session.storage_path("state")
    store = ConversationStore(state / "conversation_v1" / "conversation.json",
        attachment_store=VaultAttachmentStore(state / "conversation_v1" / "attachments"))
    vault = manager.vault()
    archive = store._archive_path(store.session_id)
    turn = store.begin_turn("Synthetic audit request")
    result = AgentRunResult(status=AgentRunStatus.COMPLETED, assistant_text=SYNTHETIC_MARKER, steps=1,
                            capability_calls=0, protocol_failures=0)
    store.finish_turn(turn, result, "Synthetic audit reply")
    identity = command_identity(store.session_id, turn)
    run_path = state / "runs_v2" / (identity + ".json")
    run = RunStore(JsonStore(run_path))
    run.begin(identity)
    node_id = run.start_tool("filesystem.read_text", "a" * 64)
    settled = SettledCall(provider_message_id="synthetic-message",
        call=ModelCapabilityCall(provider_call_id="synthetic-call", capability="filesystem.read_text",
                                 arguments={"path": "synthetic-document.txt"}),
        result=CapabilityResult(call_id=node_id, capability="filesystem.read_text", success=True,
                                output={"text": SYNTHETIC_MARKER}, duration_ms=0))
    run.settle_tool(node_id, settled.result, evidence=settled)
    run.finish(result)
    assert SYNTHETIC_MARKER.encode() in vault.read(run_path.key + "/nodes/0")
    unrelated = "state/runs_v2/" + "0" * 64 + ".json"
    vault.put(unrelated, b"Unrelated audit fixture")
    store.new_session(preserve_history=True)
    store.restore_session(store._read_archive(archive).conversation_id)
    with pytest.raises(VaultError, match="Open another"):
        manager.delete_records((archive.key,))
    store.new_session(preserve_history=True)
    backup = manager.backup()
    try:
        assert manager.delete_records((archive.key,), discard_managed_backups=discard)
        assert not vault.record_exists(archive.key) and not vault.record_exists(run_path.key)
        assert not any(path.startswith(run_path.key + "/nodes/") for path in vault.list_paths())
        assert vault.read(unrelated) == b"Unrelated audit fixture"
        assert backup.exists() is (not discard)
    finally:
        manager.lock()
    if not discard:
        restored = Vault.restore(backup, tmp_path / "restored", password=SYNTHETIC_PASSWORD,
                                 new_password=b"synthetic restored password")
        try:
            assert restored.record_exists(archive.key) and restored.record_exists(run_path.key)
        finally:
            restored.lock()


@pytest.mark.parametrize("preserve_history", [False, True])
def test_real_conversation_run_stays_linked_or_is_removed_on_reset(tmp_path, monkeypatch, preserve_history):
    manager = ProfileManager(tmp_path)
    session = manager.create(tmp_path / "profile", password=SYNTHETIC_PASSWORD)
    state = session.storage_path("state")
    history = ConversationStore(state / "conversation_v1" / "conversation.json",
        attachment_store=VaultAttachmentStore(state / "conversation_v1" / "attachments"))
    (tmp_path / "note.txt").write_text("Disposable run content", encoding="utf-8")
    model = Replay([call("filesystem.stat", {"path": "note.txt"}, "stat"),
                    ModelResponse.text("Synthetic audit reply."),
                    call("filesystem.stat", {"path": "note.txt"}, "stat-again"),
                    ModelResponse.text("A later synthetic reply.")])
    runtime = build_agent_runtime(model, config=AgentFeatureConfig(filesystem_stat_enabled=True),
        portable_root=tmp_path, state_directory=tmp_path / "runtime",
        journal_path=state / "capability_journal_v1.json")
    service = ConversationService(model, history, agent_runtime=runtime, portable_root=tmp_path,
                                  allowed_read_roots=(tmp_path,))
    try:
        service.run("Use the filesystem stat tool to inspect note.txt.")
        turn = history.turns()[0]
        assert turn.settled_calls[0].result.success
        archive = history._archive_path(history.session_id)
        identity = command_identity(history.session_id, turn.turn_id)
        root = f"state/runs_v2/{identity}.json"
        node = root + "/nodes/0"
        vault = manager.vault()
        assert vault.record_exists(root) and vault.record_exists(node)
        if not preserve_history:
            write_batch = vault.write_batch

            def unavailable(writes, **options):
                assert root in options["delete"]
                raise OSError("Synthetic write failure.")

            with monkeypatch.context() as patch:
                patch.setattr(vault, "write_batch", unavailable)
                with pytest.raises(TurnHistoryError, match="could not be persisted"):
                    service.new_session()
            assert vault.write_batch == write_batch
            assert history.turns()[0].turn_id == turn.turn_id
            assert vault.record_exists(root) and vault.record_exists(node)
        service.new_session(preserve_history=preserve_history)
        assert vault.record_exists(archive.key) is preserve_history
        assert vault.record_exists(root) is preserve_history
        assert vault.record_exists(node) is preserve_history
        if preserve_history:
            archived_id = history._read_archive(archive).conversation_id
            service.restore_session(archived_id)
            service.run("Use the filesystem stat tool to inspect note.txt again.")
            second = f"state/runs_v2/{command_identity(archived_id, history.turns()[-1].turn_id)}.json"
            assert second != root and vault.record_exists(second)
            service.new_session()
            assert vault.record_exists(root) and not vault.record_exists(second)
            manager.delete_records((archive.key,))
            assert not vault.record_exists(root) and not vault.record_exists(node)
    finally:
        service.shutdown()
        manager.lock()


@pytest.mark.parametrize("failed", [False, True])
def test_inspection_pixels_are_ephemeral_and_never_in_receipt(tmp_path, monkeypatch, failed):
    tool = ProjectInspectCapability(tmp_path)
    monkeypatch.setattr(tool, "_authorize", lambda arguments, context: tmp_path)
    args = ProjectInspectionArguments(project_path=str(tmp_path), kind="browser", url="http://127.0.0.1:8123/")
    cmd_specs = []
    with BytesIO() as image:
        Image.new("RGB", (8, 8), "red").save(image, format="PNG")
        encoded = base64.b64encode(image.getvalue()).decode("ascii")

    def worker(command, **kwargs):
        spec = Path(command[-1])
        cmd_specs.append(spec)
        assert json.loads(spec.read_text(encoding="utf-8"))["screenshot"] == "screenshot.png"
        return {"exit_code": 1 if failed else 0, "stop_reason": None, "output": json.dumps(
            {"screenshot_path": "screenshot.png", "inspection_pixels": {"screenshot.png": encoded}})}

    monkeypatch.setattr("app.capabilities.project_verification.run_worker", worker)
    output = tool.execute(args, _context(tmp_path))
    assert all(not path.parent.exists() for path in cmd_specs) and not list(tmp_path.rglob("*.png"))
    assert encoded not in repr(output) and "inspection_pixels" not in output
    result = SimpleNamespace(output=output, call_id="audit-call")
    model = SimpleNamespace(supports_native_attachment_tools=True)
    message = inspection_image_message(tool, result, model)
    if failed:
        assert message is None
    else:
        assert output["screenshot_path"].startswith("inspection:")
        assert message["content"][-1]["image_url"]["url"].endswith(encoded)
        normal_image = {"role": "user", "content": [
            {"type": "text", "text": "An explicit user image"}, message["content"][-1]]}
        persisted = without_inspection_pixels([message, normal_image])
        assert persisted[0]["role"] == "system" and encoded not in json.dumps(persisted[0])
        assert persisted[1] == normal_image
        assert inspection_image_message(tool, result, model)["role"] == "system"


def test_legacy_disk_logger_never_writes_exception_contents(tmp_path, monkeypatch):
    root = logging.getLogger()
    previous = tuple(root.handlers)
    level = root.level
    # Do not let configure_logging close pytest's handlers.
    monkeypatch.setattr(root, "handlers", [])
    log_path = tmp_path / "orsi.log"
    configure_logging(log_path)
    try:
        try:
            raise ValueError(SYNTHETIC_MARKER)
        except ValueError:
            logging.getLogger("app.ui.worker").exception("private details %s", SYNTHETIC_MARKER)
        logging.getLogger("httpx").info("synthetic dependency details")
        text = log_path.read_text(encoding="utf-8")
        assert "Application exception" in text
        assert "Traceback" not in text and SYNTHETIC_MARKER not in text and "httpx" not in text
    finally:
        for handler in root.handlers:
            handler.close()
        root.setLevel(level)
        assert all(handler not in root.handlers for handler in previous)
