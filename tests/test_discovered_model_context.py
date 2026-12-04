"""The discovered model's documented window admits settled file-read history."""
import json

import pytest

from app.agent.bootstrap import build_agent_runtime
from app.agent.contracts import AgentRunStatus
from app.capabilities.filesystem_read_text import FilesystemReadTextCapability
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.inference.openai_context import estimate_input_tokens, estimate_schema_tokens
from app.inference.protocol import ModelCapabilityDefinition
from app.settings.agent import AgentFeatureConfig
from app.settings.openai_cloud import OpenAIModelProfile
from tests.test_api_model_discovery import install_listing
from tests.test_openai_phase1 import response
from tests.test_openai_tools import function, scripted_sdk


@pytest.mark.parametrize("old_profile", [True, False], ids=["reproduce-old-cap", "documented-window"])
def test_terra_continues_after_multiple_settled_file_reads(monkeypatch, tmp_path, old_profile):
    reader = FilesystemReadTextCapability()
    definition = ModelCapabilityDefinition(name=reader.name, description=reader.description,
        input_schema=reader.arguments_model.model_json_schema())
    payloads, contents = [], []
    for index in range(4):
        path = tmp_path / f"source-{index}.txt"
        content = f"Synthetic source {index} with alphabet values 0123456789.\n" * 450
        path.write_text(content, encoding="utf-8", newline="\n")
        contents.append(content)
        payloads.append(response(model="gpt-6.1-terra", id=f"resp_read_{index}", output=[
            function(definition, {"path": str(path), "encoding": None, "max_bytes": 32768,
                                  "max_lines": 1000, "offset": None, "expected_revision": None},
                     call_id=f"read_{index}")]))
    payloads.append(response("All four sources were read.", model="gpt-6.1-terra", id="resp_final"))
    cloud, client, bodies, _ = scripted_sdk(monkeypatch, payloads)
    install_listing(monkeypatch, api_key="fake-never-live")
    assert cloud.model_discovery.refresh().wait(3)
    if old_profile:
        base_profile = cloud.catalog._base_profile
        monkeypatch.setattr(cloud.catalog, "_base_profile", lambda model: (
            OpenAIModelProfile(id=model, reasoning_effort="medium")
            if model == "gpt-6.1-terra" else base_profile(model)))
    cloud.select_model("gpt-6.1-terra")
    runtime = build_agent_runtime(cloud,
        config=AgentFeatureConfig(filesystem_stat_enabled=True, filesystem_read_text_enabled=True),
        portable_root=tmp_path, state_directory=tmp_path / "state")
    service = ConversationService(cloud, ConversationStore(tmp_path / "state/chat.json"),
        agent_runtime=runtime, portable_root=tmp_path, allowed_read_roots=(tmp_path,))
    try:
        prompt = "Read source-0.txt, source-1.txt, source-2.txt and source-3.txt, then report that all four were read."
        if old_profile:
            with pytest.raises(RuntimeError, match="context_overflow") as stopped:
                service.run(prompt)
            answer = str(stopped.value)
        else:
            answer = service.run(prompt)
        result = service._turn_result
        if old_profile:
            assert result.status == AgentRunStatus.MODEL_UNAVAILABLE
            assert "context_overflow" in answer and "Settled tool results are preserved" in answer
            assert result.settled_calls and all(call.result.success for call in result.settled_calls)
            assert len(bodies) < 5
        else:
            assert result.status == AgentRunStatus.COMPLETED, answer
            assert result.assistant_text == str(answer) == "All four sources were read."
            assert len(result.settled_calls) == 4 and all(call.result.success for call in result.settled_calls)
            assert len(bodies) == 5
            final = bodies[-1]
            required = estimate_input_tokens(final["input"]) + estimate_schema_tokens(final["tools"]) + 256
            assert 28_672 < required < cloud.catalog.current_profile.max_input_tokens
            outputs = [json.loads(item["output"])["output"]["text"] for item in final["input"]
                       if item.get("type") == "function_call_output"]
            assert outputs == contents
            assert all(body["max_output_tokens"] == 128000 and body["reasoning"] == {"effort": "medium"}
                       and "temperature" not in body for body in bodies)
    finally:
        service.shutdown()
    assert client.is_closed()


@pytest.mark.parametrize("model_id", ["gpt-6.1-terra", "gpt-6-astra"])
def test_discovered_profile_uses_exact_documented_admission_boundary(monkeypatch, model_id):
    from app.inference.cloud_errors import CloudErrorCode, CloudInferenceError
    from tests.test_openai_phase1 import engine_with_transport
    cloud, client, requests, _ = engine_with_transport(monkeypatch)
    install_listing(monkeypatch)
    try:
        assert cloud.model_discovery.refresh().wait(3)
        cloud.select_model(model_id)
        profile = cloud.catalog.current_profile
        assert (profile.context_length, profile.max_input_tokens, profile.max_output_tokens) == (1050000, 922000, 128000)
        assert profile.reasoning_effort == "medium" and profile.temperature is None
        boundary = profile.max_input_tokens - 256
        monkeypatch.setattr("app.inference.openai_backend.estimate_input_tokens", lambda items: boundary)
        assert cloud.respond([{"role": "user", "content": "Synthetic context boundary."}]) == "hello"
        body = json.loads(requests[0].content)
        assert body["model"] == model_id and body["max_output_tokens"] == 128000
        assert body["reasoning"] == {"effort": "medium"} and "temperature" not in body
        monkeypatch.setattr("app.inference.openai_backend.estimate_input_tokens", lambda items: boundary + 1)
        with pytest.raises(CloudInferenceError) as rejected:
            cloud.respond([{"role": "user", "content": "Synthetic context boundary."}])
        assert rejected.value.code == CloudErrorCode.CONTEXT_OVERFLOW and len(requests) == 1
    finally:
        cloud.close()
    assert client.is_closed()


def test_explicit_profile_limits_remain_authoritative():
    from app.settings.openai_cloud import OpenAIModelCatalog
    from tests.test_openai_phase1 import config
    profile = OpenAIModelProfile(id="gpt-6.1-terra", context_length=16384,
        max_input_tokens=12288, max_output_tokens=4096, reasoning_effort="low")
    catalog = OpenAIModelCatalog(config(profiles=(profile,), default_model=profile.id))
    assert catalog.current_profile is profile
