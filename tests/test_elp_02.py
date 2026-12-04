"""Fresh proposals and delivery identity through the actual task runtime."""
import json
import os
import sys
from zipfile import ZipFile

import pytest

from app.agent.bootstrap import build_agent_runtime
from app.agent.contracts import AgentRunStatus
from app.capabilities.contracts import CapabilityErrorCode
from app.inference.cloud_errors import CloudErrorCode, CloudInferenceError
from app.inference.protocol import ModelProtocolFailureCode, ModelResponse
from app.orchestration.store import RunStore
from app.security.host_access import HostAccessPolicy
from app.settings.agent import AgentFeatureConfig
from app.settings.compaction import CompactionConfig
from app.settings.web import WebSearchSettings
from app.state.storage import JsonStore
from tests.test_auto_compaction import Crash, Script, call, summary_value
from tests.test_openai_replay import evidence
from tests.test_openai_tools import function
from tests.test_t3_orchestration import Replay


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Portable Windows host capabilities.")
OBJECTIVE = [{"role": "user", "content": "Complete and verify the requested disposable file operations."}]
DONE = ModelResponse.text("I finished the requested operations.")


@pytest.fixture
def task(tmp_path):
    application, project = tmp_path / "portable", tmp_path / "work"
    application.mkdir()
    project.mkdir()
    policy = HostAccessPolicy.full_local(application_root=application, user_home=tmp_path, acknowledged=True)
    opened = []

    def make(replies, *, compaction=False, model=None, web_settings=None):
        model = model or (Script(replies) if compaction else Replay(replies))
        model.context_length = 20_000 if compaction else 922_000
        settings = AgentFeatureConfig(filesystem_stat_enabled=True, filesystem_list_enabled=True,
            filesystem_search_enabled=True, filesystem_read_text_enabled=True,
            filesystem_copy_enabled=True, filesystem_move_enabled=True, filesystem_mkdir_enabled=True,
            filesystem_edit_text_enabled=True, filesystem_write_text_enabled=True, project_verify_enabled=True,
            shell_run_enabled=True, full_local_read_enabled=True,
            web_search_enabled=web_settings is not None,
            auto_compaction=CompactionConfig(enabled=compaction, soft_threshold=0.75,
                target_fraction=0.50, recent_tokens=200, summary_tokens=768))
        runtime = build_agent_runtime(model, config=settings, portable_root=application,
            state_directory=application / "state", host_access_policy=policy, web_settings=web_settings)
        opened.append(runtime)
        approvals = []

        def approve(record):
            approvals.append(record)
            runtime.resolve_approval(record.approval_id, True)

        runtime.set_approval_requester(approve)
        args = dict(session_id="synthetic-elp-02", turn_id="turn", portable_root=application,
            allowed_read_roots=(project,), host_access_policy=policy)
        return runtime, model, args, approvals

    yield make, project
    for runtime in reversed(opened):
        runtime.shutdown()


def path_call(name, path, identity, **arguments):
    return call(name, {"path": str(path), **arguments}, identity)


def copy_call(source, destination, identity, *, capability="filesystem.copy", **arguments):
    return call(capability, {"source_path": str(source), "destination_path": str(destination), **arguments}, identity)


def shell(project, command, identity):
    return call("shell.run", {"workdir": str(project), "shell": "powershell",
                            "command": command, "timeout_seconds": 30}, identity)


@pytest.mark.parametrize("capability", ["filesystem.read_text", "filesystem.list", "filesystem.stat", "filesystem.search"])
def test_identical_read_proposals_continue_even_with_reply_local_ids(task, capability):
    make, project = task
    path = project / "file.txt"
    path.write_text("fixture word")
    target = project if capability in {"filesystem.list", "filesystem.search"} else path
    arguments = {"query": "fixture"} if capability == "filesystem.search" else {}
    repeated = path_call(capability, target, "reply-local-id", **arguments)
    runtime, model, args, approvals = make([*([repeated] * 7), DONE])
    result = runtime.run(OBJECTIVE, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert len(result.settled_calls) == 7 and all(item.result.success for item in result.settled_calls)
    assert len({item.result.call_id for item in result.settled_calls}) == 7
    assert len(model.requests) == 8 and not approvals


def test_repeated_parallel_read_batches_settle_in_order(task):
    make, project = task
    files = [project / name for name in ("one.txt", "two.txt")]
    for path in files:
        path.write_text(path.name)
    batch = ModelResponse.calls(tuple(path_call("filesystem.read_text", path, f"read-{index}").capability_calls[0]
        for index, path in enumerate(files)))
    runtime, _, args, _ = make([*([batch] * 5), DONE])
    result = runtime.run(OBJECTIVE, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert [item.result.output["text"] for item in result.settled_calls] == ["one.txt", "two.txt"] * 5


def test_move_and_directory_collisions_are_model_visible(task):
    make, project = task
    source, destination = project / "source.txt", project / "moved.txt"
    source.write_text("move fixture")
    folder = project / "output"
    move = copy_call(source, destination, "move", capability="filesystem.move")
    mkdir = path_call("filesystem.mkdir", folder, "mkdir")
    alternative = path_call("filesystem.write_text", folder / "continued.txt", "alternative", text="continued")
    runtime, _, args, approvals = make([move, move, mkdir, mkdir, alternative, DONE])
    result = runtime.run(OBJECTIVE, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    first_move, second_move, first_mkdir, second_mkdir, saved = [item.result for item in result.settled_calls]
    assert first_move.success and first_mkdir.success and saved.success
    assert second_move.error.code == CapabilityErrorCode.NOT_FOUND
    assert second_mkdir.error.code == CapabilityErrorCode.INVALID_ARGUMENTS
    assert len(approvals) == 3 and destination.read_text() == "move fixture"
    assert (folder / "continued.txt").read_text() == "continued"


def test_repeated_shell_and_project_operations_get_new_exact_approval(task):
    make, project = task
    command = shell(project, "Write-Output 'fixture'", "shell")
    verify = call("project.verify", {"project_path": str(project), "kind": "test",
        "executable": sys.executable, "arguments": ["-c", "print('fixture')"], "timeout_seconds": 30}, "verify")
    failed = shell(project, "exit 7", "ordinary-failure")
    runtime, _, args, approvals = make([command, verify, failed, command, verify, failed, command, DONE])
    result = runtime.run(OBJECTIVE, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    receipts = [item.result for item in result.settled_calls]
    assert len(receipts) == len(approvals) == 7
    assert [item.output["exit_code"] for item in receipts] == [0, 0, 7, 0, 0, 7, 0]
    assert all(item.output["owned_processes_released"] for item in receipts)
    assert len({record.approval_id for record in approvals}) == 7


def test_repeated_archive_command_gets_new_approval(task):
    make, project = task
    content = project / "fixture.txt"
    content.write_text("first")
    archive = project / "archive.zip"
    operation = shell(project, "Compress-Archive -LiteralPath '.\\fixture.txt' -DestinationPath '.\\archive.zip' -Force",
                      "archive")
    runtime, _, args, approvals = make([operation, operation, DONE])
    result = runtime.run(OBJECTIVE, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert len(result.settled_calls) == len(approvals) == 2
    assert all(item.result.output["command_succeeded"] for item in result.settled_calls)
    with ZipFile(archive) as bundle:
        assert bundle.read("fixture.txt") == b"first"


def test_repeated_web_search_and_read_each_use_normal_approval(task, monkeypatch):
    make, project = task
    settings = WebSearchSettings(JsonStore(project / "web-settings.json"))
    executed = []

    def web(request, **_):
        executed.append(request["operation"])
        return {"url": "https://example.org/", "content_is_untrusted": True, "text": "Scripted public source"}

    monkeypatch.setattr("app.capabilities.web.run_web_worker", web)
    search = call("web.search", {"query": "scripted public source"}, "search")
    read = call("web.read", {"url": "https://example.org/"}, "web-read")
    runtime, _, args, approvals = make([search, read, search, read, search, read, DONE], web_settings=settings)
    result = runtime.run(OBJECTIVE, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert all(item.result.success for item in result.settled_calls)
    assert executed == ["search", "read"] * 3 and len(approvals) == 6
    assert len({record.approval_id for record in approvals}) == 6


@pytest.mark.parametrize("kind", ["unknown", "arguments"])
def test_repeated_correctable_protocol_rejections_leave_next_proposal_available(task, kind):
    make, project = task
    code = (ModelProtocolFailureCode.UNKNOWN_CAPABILITY if kind == "unknown"
            else ModelProtocolFailureCode.MALFORMED_ARGUMENTS)
    failure = ModelResponse.failure(code, "Synthetic rejected proposal.", provider_call_id="invalid",
        capability="filesystem.stat" if kind == "arguments" else None)
    runtime, model, args, _ = make([*([failure] * 5), path_call("filesystem.stat", project, "valid"), DONE])
    result = runtime.run(OBJECTIVE, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert len(model.requests) == 7 and result.protocol_failures == 5
    assert len(result.settled_calls) == 1 and result.settled_calls[0].result.success


@pytest.mark.parametrize("duplicate", ["batch", "native_response", "native_call"])
def test_duplicate_delivery_identity_remains_blocked(task, duplicate):
    make, project = task
    target = project / "one.txt"
    args = {"path": str(target), "text": "one"}
    first = call("filesystem.write_text", args, "call-native")
    if duplicate == "batch":
        proposals = [first.model_copy(update={"capability_calls": first.capability_calls * 2})]
    else:
        wire = function(arguments=args, call_id="call-native", name="filesystem_write_text")
        first = first.model_copy(update={"openai_response": evidence([wire], identity="resp-first")})
        next_reply = first if duplicate == "native_response" else first.model_copy(
            update={"openai_response": evidence([wire], identity="resp-new")})
        proposals = [first, next_reply]
    runtime, _, run_args, approvals = make(proposals)
    result = runtime.run(OBJECTIVE, **run_args)
    assert result.status == AgentRunStatus.INCOMPLETE and "tool-call identity" in result.message
    count = 0 if duplicate == "batch" else 1
    assert len(result.settled_calls) == len(approvals) == count
    assert target.exists() == bool(count)


def test_native_redelivery_is_blocked_after_committed_checkpoint(task, monkeypatch):
    make, project = task
    target = project / "once.txt"
    arguments = {"path": str(target), "text": "original"}
    wire = function(arguments=arguments, call_id="call-native", name="filesystem_write_text")
    first = call("filesystem.write_text", arguments, "call-native").model_copy(update={
        "openai_response": evidence([wire], identity="resp-first"),
        "assistant_text": "Progress notes. " * 1_400,
    })
    invalid_summary = json.dumps(summary_value(completed_actions=[
        {"text": "Unanchored", "call_ids": ["unknown-receipt"]},
    ]))
    runtime, _, args, approvals = make([], compaction=True, model=Script([first], summary=invalid_summary))
    runtime.limits = runtime.limits.model_copy(update={"max_transcript_bytes": 12_000})
    save = RunStore.save_continuation

    def stop_after_checkpoint(store, value, **options):
        save(store, value, **options)
        if value.checkpoints:
            raise Crash()

    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "save_continuation", stop_after_checkpoint)
        with pytest.raises(Crash):
            runtime.run(OBJECTIVE, **args)
    runtime.shutdown()
    resumed, model, _, resumed_approvals = make([first], compaction=True)
    resumed.limits = runtime.limits
    result = resumed.run(OBJECTIVE, **args)
    assert result.status == AgentRunStatus.INCOMPLETE and "redelivered" in result.message
    assert result.context_compactions == 1 and len(result.settled_calls) == 1
    assert len(model.requests) == 1 and len(approvals) == 1 and not resumed_approvals
    assert target.read_bytes() == b"original"


def test_mixed_coding_and_file_delivery_across_two_checkpoints(task):
    make, project = task
    path = project / "draft.py"
    path.write_text("state = 'before'")
    source = project / "deliverable-source.txt"
    source.write_text("ELP-02 fixture")
    destination = project / "deliverable.txt"
    under_test = shell(project, "Write-Output 'verified fixture'", "verify")
    inspection = path_call("filesystem.stat", path, "stat")

    def pressure(_messages):
        raise CloudInferenceError("Scripted context pressure.", code=CloudErrorCode.CONTEXT_OVERFLOW)

    edit = path_call("filesystem.edit_text", path, "edit", old_text="before", new_text="after")
    runtime, model, args, approvals = make([
        inspection, under_test, pressure, copy_call(source, destination, "copy"),
        edit, pressure, inspection, under_test, copy_call(source, destination, "repeat-copy"), DONE,
    ], compaction=True)
    result = runtime.run(OBJECTIVE, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert result.context_compactions == len(model.summaries) == 2
    assert len([item for item in result.settled_calls if item.call.capability == "shell.run"]) == 2
    assert len([record for record in approvals if record.capability == "shell.run"]) == 2
    assert result.settled_calls[-1].result.error.code == CapabilityErrorCode.INVALID_ARGUMENTS
    assert destination.read_text() == "ELP-02 fixture" and path.read_text() == "state = 'after'"


def test_synthetic_delivery_incident_reaches_completion_after_copy_collision(task):
    make, project = task
    final, archive = project / "deliverables", project / "deliverables.zip"
    source = project / "cover-source.txt"
    source.write_bytes(b"Synthetic cover")
    target = final / "cover.txt"
    expected = {f"item-{index:03}.txt": f"Synthetic deliverable {index}".encode() for index in range(240)}
    expected[target.name] = source.read_bytes()
    mkdir = path_call("filesystem.mkdir", final, "mkdir")
    writes = [path_call("filesystem.write_text", final / name, f"write-{name}", text=data.decode())
              for name, data in expected.items() if name != target.name]
    batches = [ModelResponse.calls(tuple(reply.capability_calls[0] for reply in writes[start:start + 8]))
               for start in range(0, len(writes), 8)]
    archive_command = shell(project,
        "Compress-Archive -Path '.\\deliverables\\*' -DestinationPath '.\\deliverables.zip' -Force", "zip")

    def finish(messages):
        error = messages[-1]["result"]["error"]
        assert error["code"] == "invalid_arguments" and "already exists" in error["message"]
        return DONE

    runtime, model, args, approvals = make([mkdir, *batches, copy_call(source, target, "copy"),
        archive_command, copy_call(source, target, "repeated-copy"), finish])
    result = runtime.run(OBJECTIVE, **args, retain_settled_evidence=True)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert len(result.settled_calls) == 244 and len(approvals) == 243
    assert result.settled_calls[-1].result.error.code == CapabilityErrorCode.INVALID_ARGUMENTS
    assert {path.name: path.read_bytes() for path in final.iterdir()} == expected
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None and len(bundle.namelist()) == len(expected)
        assert {name: bundle.read(name) for name in bundle.namelist()} == expected
    requests = len(model.requests)
    runtime._cached_results.clear()
    assert runtime.run(OBJECTIVE, **args) == result
    assert len(model.requests) == requests and len(approvals) == 243
