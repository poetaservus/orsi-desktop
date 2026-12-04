"""The active T3 loop repairs preview arguments and actually supplies verified pixels."""
import base64
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import socket
from types import SimpleNamespace

import pytest
from PIL import Image

from app.agent.bootstrap import build_agent_runtime
from app.agent.contracts import AgentRunStatus
from app.inference.openai_tools import responses_input
from app.inference.protocol import ModelResponse, native_chat_messages
from app.runtime.cancellation import CancellationSource
from app.security.host_access import HostAccessPolicy
from app.settings.agent import AgentFeatureConfig
from tests.test_t3_orchestration import Replay, call, run_arguments


class SnapshotReplay(Replay):
    def respond_with_capabilities(self, messages, capabilities):
        self.requests.append((deepcopy(messages), capabilities))
        item = next(self.responses)
        return item(messages) if callable(item) else item


@pytest.fixture
def inspector(tmp_path, monkeypatch):
    opened = []
    def make(*, vision="cloud", real=False, tamper=False, large=False, allow=True):
        app, project = tmp_path / "application", tmp_path / "project"
        app.mkdir(); project.mkdir()
        (project / "index.html").write_text('<html><head><link rel="icon" href="data:,"></head><body><h1 id="proof">Preview ready</h1></body></html>')
        model = SnapshotReplay([])
        model.supports_native_attachment_tools = vision == "cloud"
        model.supports_local_image_inputs = vision == "local"
        policy = HostAccessPolicy.full_local(application_root=app, user_home=tmp_path, acknowledged=True)
        runtime = build_agent_runtime(model, config=AgentFeatureConfig(filesystem_stat_enabled=True,
            filesystem_read_text_enabled=True, filesystem_write_text_enabled=True,
            project_inspect_enabled=True, full_local_read_enabled=True),
            portable_root=app, state_directory=app / "state", host_access_policy=policy)
        opened.append(runtime)
        approvals, executions = [], []
        def approve(record):
            approvals.append(record)
            runtime.resolve_approval(record.approval_id, allow)
        runtime.set_approval_requester(approve)
        tool = runtime.registry.resolve("project.inspect")
        pixels = BytesIO()
        image = (Image.frombytes("RGB", (128, 128), random.Random(7).randbytes(128 * 128 * 3))
                 if large else Image.new("RGB", (16, 12), "#305090"))
        image.save(pixels, format="PNG")
        data = pixels.getvalue()
        if not real:
            def execute(arguments, context):
                executions.append(context.call_id)
                image_id = f"inspection:{context.call_id}/screenshot.png"
                tool._inspection_images[context.call_id] = {image_id: data if not tamper else b"changed pixels"}
                return {"inspection_complete": True, "passed": True, "screenshot_path": image_id,
                    "screenshot_sha256": sha256(data).hexdigest(), "visual_verification_status": "requires_review"}
            monkeypatch.setattr(tool, "execute", execute)
        args = {"project_path": str(project), "kind": "browser", "url": "http://127.0.0.1:8000/",
                "server_executable": runtime._host_environment["python_executable"],
                "server_arguments": ["-m", "http.server", "8000", "--bind", "127.0.0.1"]}
        run = lambda **kw: runtime.run([{"role": "user", "content": "Check this page visually."}],
            **run_arguments(app, project, policy), **kw)
        return runtime, model, tool, args, run, approvals, executions, data, app, project
    yield make
    for runtime in opened:
        runtime.shutdown()


def image_messages(messages):
    return [m for m in messages if m.get("role") == "user" and isinstance(m.get("content"), list)]


@pytest.mark.parametrize("bad", ["unmanaged_alias", "computed_property"])
def test_rejected_inspection_gets_one_followthrough_and_corrected_approval(inspector, bad):
    runtime, model, tool, args, run, approvals, executions, data, app, project = inspector()
    invalid = {**args, "server_executable": "other-python"} if bad == "unmanaged_alias" else {
        **args, "steps": [{"action": "checkpoint", "target": "h1", "label": "initial", "properties": ["background-image"]}]}
    write = call("filesystem.write_text", {"path": str(project / "saved.txt"), "text": "saved once"}, "write")
    rejected = call("project.inspect", invalid, "bad")
    def correct(messages):
        assert not executions and len(approvals) == 1
        assert "Correct the request in this task" in messages[-1]["content"]
        locations = json.loads(messages[0]["content"].split("Host locations: ", 1)[1])
        assert locations == {"python_executable": "python"}
        return call("project.inspect", args, "corrected")
    def finish(messages):
        assert base64.b64decode(image_messages(messages)[-1]["content"][-1]["image_url"]["url"].split(",", 1)[1]) == data
        return ModelResponse.text("The saved change and screenshot were checked.")
    model.responses = iter([ModelResponse.calls((*write.capability_calls, *rejected.capability_calls)),
        ModelResponse.text("The browser cannot be used."), correct, finish])
    result = run()
    assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 4
    assert len(executions) == 1 and len(approvals) == 2
    assert (project / "saved.txt").read_text() == "saved once"
    assert len([s for s in result.settled_calls if s.call.capability == "filesystem.write_text"]) == 1
    assert result.delivered_visuals == (sha256(data).hexdigest(),)
    definitions = {d.name: d for d in runtime.registry.model_definitions()}
    schema = definitions["project.inspect"].input_schema["properties"]["server_executable"]
    assert "Absolute canonical" in schema["description"]


@pytest.mark.parametrize("vision", ["cloud", "local"])
def test_batch_results_precede_pixels_and_only_metadata_is_persisted(inspector, vision):
    runtime, model, tool, args, run, approvals, executions, data, app, project = inspector(vision=vision)
    inspect = call("project.inspect", args, "inspect")
    read = call("filesystem.read_text", {"path": str(project / "index.html")}, "read")
    model.responses = iter([ModelResponse.calls((*inspect.capability_calls, *read.capability_calls)), ModelResponse.text("Reviewed.")])
    result = run()
    assert result.status == AgentRunStatus.COMPLETED
    messages, definitions = model.requests[1]
    native_chat_messages(messages, definitions)  # Rejects images amid outstanding calls.
    wire = responses_input(messages, definitions)
    image = next(part for item in wire if item.get("role") == "user" and isinstance(item.get("content"), list)
                 for part in item["content"] if part["type"] == "input_image")
    assert base64.b64decode(image["image_url"].split(",", 1)[1]) == data
    assert messages[-1]["role"] == "user" and "not a new user request or permission" in messages[-1]["content"][0]["text"]
    assert result.delivered_visuals == (sha256(data).hexdigest(),)
    saved = next((app / "state/runs_v2").glob("*.json")).read_text()
    assert "data:image" not in saved and base64.b64encode(data).decode() not in saved
    again = run()
    assert again == result and len(model.requests) == 2 and len(executions) == 1


@pytest.mark.parametrize("condition", ["unsupported", "tampered"])
def test_unavailable_pixels_are_reported_without_false_delivery(inspector, condition):
    runtime, model, tool, args, run, *rest = inspector(vision="none" if condition == "unsupported" else "cloud",
                                                   tamper=condition == "tampered")
    model.responses = iter([call("project.inspect", args), ModelResponse.text("Visual correctness remains unverified.")])
    result = run()
    assert result.status == AgentRunStatus.COMPLETED and not result.delivered_visuals
    messages = model.requests[1][0]
    assert not image_messages(messages) and "unverified" in messages[-1]["content"]


def test_image_budget_is_separate_from_unchanged_text_limit(inspector):
    runtime, model, tool, args, run, approvals, executions, data, *rest = inspector(large=True)
    runtime.limits = runtime.limits.model_copy(update={"max_transcript_bytes": 20_000})
    assert len(base64.b64encode(data)) > runtime.limits.max_transcript_bytes
    model.responses = iter([call("project.inspect", args), ModelResponse.text("Reviewed.")])
    assert run().status == AgentRunStatus.COMPLETED


def test_image_limit_and_request_limit_do_not_claim_unsent_pixels(inspector, monkeypatch):
    import app.inference.local_images as images
    runtime, model, tool, args, run, *rest = inspector()
    monkeypatch.setattr(images, "MAX_IMAGE_REQUEST_BYTES", 64)
    model.responses = iter([call("project.inspect", args)])
    result = run()
    assert result.status == AgentRunStatus.TRANSCRIPT_LIMIT and not result.delivered_visuals
    assert len(model.requests) == 1


def test_cancelled_continuation_cannot_record_a_screenshot_as_delivered(inspector):
    runtime, model, tool, args, run, *rest = inspector()
    runtime.limits = runtime.limits.model_copy(update={"cloud_max_steps": 1, "cloud_max_model_requests": 1})
    model.responses = iter([call("project.inspect", args)])
    control = CancellationSource()
    result = run(cancellation=control.token, settled_observer=lambda _: control.cancel())
    assert result.status == AgentRunStatus.CANCELLED and not result.delivered_visuals and len(model.requests) == 1


def test_denial_is_not_a_recoverable_argument_error(inspector):
    runtime, model, tool, args, run, approvals, executions, *rest = inspector(allow=False)
    model.responses = iter([call("project.inspect", args), ModelResponse.text("Inspection permission was denied.")])
    result = run()
    assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 2
    assert len(approvals) == 1 and not executions and not result.delivered_visuals


def test_followthrough_is_bounded_when_model_still_reports_a_blocker(inspector):
    runtime, model, tool, args, run, *rest = inspector()
    model.responses = iter([call("project.inspect", {**args, "server_executable": "other-python"}),
        ModelResponse.text("Cannot check."), ModelResponse.text("Preview remains unverified; the command could not be corrected.")])
    result = run()
    assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 3
    assert not result.delivered_visuals and len(result.settled_calls) == 1


def test_followthrough_can_use_a_request_past_the_former_request_budget(inspector):
    runtime, model, tool, args, run, *rest = inspector()
    runtime.limits = runtime.limits.model_copy(update={"cloud_max_steps": 2, "cloud_max_model_requests": 2})
    model.responses = iter([call("project.inspect", {**args, "server_executable": "other-python"}),
                            ModelResponse.text("Cannot check."), ModelResponse.text("Preview remains unverified.")])
    result = run()
    assert result.status == AgentRunStatus.COMPLETED and result.model_requests == 3
    assert len(model.requests) == 3 and not result.delivered_visuals


def test_portable_console_path_is_advertised_even_from_a_windowless_host(inspector, monkeypatch):
    import app.agent.bootstrap as bootstrap
    runtime, model, tool, args, run, approvals, executions, data, app, project = inspector()
    console = app / "runtime/python/python.exe"
    console.parent.mkdir(parents=True)
    console.write_bytes(b"synthetic interpreter identity")
    windowless = console.with_name("pythonw.exe")
    windowless.write_bytes(b"synthetic windowless identity")
    monkeypatch.setattr(bootstrap, "sys", SimpleNamespace(executable=str(windowless)))
    second = build_agent_runtime(model, config=AgentFeatureConfig(filesystem_stat_enabled=True),
        portable_root=app, state_directory=app / "other-state")
    try:
        assert second._host_environment["python_executable"] == str(console.resolve())
    finally:
        second.shutdown()


def test_cancellation_prevents_the_corrective_model_request(inspector):
    runtime, model, tool, args, run, *rest = inspector()
    source = CancellationSource()
    def stop(messages):
        source.cancel("User stop")
        return ModelResponse.text("Cannot inspect.")
    model.responses = iter([call("project.inspect", {**args, "server_executable": "python"}), stop])
    result = run(cancellation=source.token)
    assert result.status == AgentRunStatus.CANCELLED and len(model.requests) == 2


def test_real_browser_pixels_reach_next_t3_model_request(inspector):
    pytest.importorskip("playwright")
    runtime, model, tool, args, run, approvals, executions, data, app, project = inspector(real=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0)); port = probe.getsockname()[1]
    args.update(url=f"http://127.0.0.1:{port}/", server_arguments=["-m", "http.server", str(port), "--bind", "127.0.0.1"])
    model.responses = iter([call("project.inspect", args), ModelResponse.text("Screenshot received.")])
    result = run()
    assert result.status == AgentRunStatus.COMPLETED
    output = result.settled_calls[0].result.output
    assert output["passed"] and output["owned_processes_released"]
    image = image_messages(model.requests[1][0])[0]["content"][-1]["image_url"]["url"]
    assert sha256(base64.b64decode(image.split(",", 1)[1])).hexdigest() == output["screenshot_sha256"]
    assert result.delivered_visuals == (output["screenshot_sha256"],)
