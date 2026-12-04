"""Repeated checks may use changed inputs; settled mutations are never replayed."""
import sys
from types import SimpleNamespace

import pytest

from app.agent.bootstrap import build_agent_runtime
from app.agent.contracts import AgentRunStatus
from app.inference.protocol import ModelResponse
from app.inference.completion import CompletionMetadata
from app.capabilities.contracts import CapabilityResult
from app.orchestration.repetition import CommandReplayGuard
from app.orchestration.store import RunStore
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.security.host_access import HostAccessPolicy
from app.settings.agent import AgentFeatureConfig
from app.settings.compaction import CompactionConfig
from tests.test_auto_compaction import Script, call


@pytest.fixture
def command_task(tmp_path):
    app, project = tmp_path / "application", tmp_path / "project"
    app.mkdir()
    project.mkdir()
    source = project / "source.txt"
    source.write_text("before", encoding="utf-8")
    policy = HostAccessPolicy.full_local(application_root=app, user_home=tmp_path, acknowledged=True)
    opened = []

    def make(responses, *, enabled=True, context_limit=20000):
        model = Script(responses)
        model.context_length = context_limit
        config = AgentFeatureConfig(filesystem_stat_enabled=True, filesystem_read_text_enabled=True,
            filesystem_write_text_enabled=True, filesystem_edit_text_enabled=True,
            shell_run_enabled=True, project_verify_enabled=True, full_local_read_enabled=True,
            auto_compaction=CompactionConfig(enabled=enabled))
        runtime = build_agent_runtime(model, config=config, portable_root=app,
            state_directory=app / "state", host_access_policy=policy)
        runtime.set_tool_approval_required(False)
        runtime.set_approval_requester(lambda record: runtime.resolve_approval(record.approval_id, True))
        opened.append(runtime)
        arguments = dict(session_id="command-repetition", turn_id="turn-1", portable_root=app,
            allowed_read_roots=(tmp_path,), host_access_policy=policy)
        return runtime, model, arguments

    yield make, project, source
    for runtime in opened:
        runtime.shutdown()


def check_call(capability, project, identity):
    if capability == "shell.run":
        return call(capability, {"command": "Get-Content -LiteralPath .\\source.txt -Raw",
            "workdir": str(project), "shell": "powershell", "timeout_seconds": 15}, identity)
    return call(capability, {"project_path": str(project), "kind": "test", "executable": sys.executable,
        "arguments": ["-c", "from pathlib import Path; print(Path('source.txt').read_text())"],
        "timeout_seconds": 15}, identity)


def read(source, identity):
    return call("filesystem.read_text", {"path": str(source)}, identity)


def write(source, text, identity):
    return call("filesystem.write_text", {"path": str(source), "text": text}, identity)


def cut():
    return ModelResponse.text("Discard this incomplete proposal.").model_copy(update={"completion": CompletionMetadata(
        finish_reason="length", interrupted=True, failure_reason="output_limit", request_phase="reply",
        observed_function_call=True)})


@pytest.mark.parametrize("capability", ["shell.run", "project.verify"])
@pytest.mark.parametrize("repair", [False, True])
def test_same_check_runs_again_after_verified_source_change(command_task, capability, repair):
    make, project, source = command_task
    check = check_call(capability, project, "first-check")
    repeat = check_call(capability, project, "second-check")
    responses = [read(source, "read"), check, *([cut()] if repair else []), write(source, "after", "write"), repeat,
        ModelResponse.text("Checked both source revisions.")]
    runtime, model, args = make(responses)
    result = runtime.run([{"role": "user", "content": "Read the source, check it, update it and check the new revision."}], **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    checks = [item for item in result.settled_calls if item.call.capability == capability]
    assert len(checks) == 2 and [item.result.output["output"].strip() for item in checks] == ["before", "after"]
    assert all(item.result.output["owned_processes_released"] for item in checks)
    assert len(model.requests) == 5 + int(repair) and result.capability_calls == 4
    assert result.output_repairs == int(repair) and result.context_compactions == 0 and not model.summaries


@pytest.mark.parametrize("repair", [False, True])
@pytest.mark.parametrize("repeat_again", [False, True])
def test_new_project_verification_gets_an_independent_receipt(command_task, monkeypatch, repair, repeat_again):
    from app.capabilities.project_verification import ProjectVerifyCapability

    make, project, _ = command_task
    check = check_call("project.verify", project, "first-check")
    repeat = check_call("project.verify", project, "repeat-check")
    executions = []
    execute = ProjectVerifyCapability.execute

    def record_execution(self, arguments, context):
        executions.append(arguments.kind)
        return execute(self, arguments, context)

    monkeypatch.setattr(ProjectVerifyCapability, "execute", record_execution)

    def recover(messages):
        original, repeated = [item["result"] for item in messages if item["role"] == "capability"]
        assert original["output"]["passed"] and repeated["output"]["passed"]
        assert repeated["call_id"] != original["call_id"] and executions == ["test", "test"]
        arguments = dict(check.capability_calls[0].arguments)
        if not repeat_again:
            arguments["kind"] = "build"
        return call("project.verify", arguments, "next-check")

    responses = [check, *([cut()] if repair else []), repeat, recover]
    responses.append(ModelResponse.text("The verification operations are finished."))
    runtime, model, args = make(responses, enabled=not repair)
    result = runtime.run([{"role": "user", "content": "Verify the project and finish the remaining work."}], **args)

    assert result.output_repairs == int(repair)
    assert len(model.requests) == len(responses)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert executions == ["test", "test", "test" if repeat_again else "build"]
    assert len(result.settled_calls) == 3 and all(item.result.output["passed"] for item in result.settled_calls)


def test_failed_project_check_can_be_proposed_again(command_task):
    make, project, _ = command_task
    arguments = dict(check_call("project.verify", project, "unused").capability_calls[0].arguments)
    arguments["arguments"] = ["-c", "raise SystemExit(1)"]
    runtime, model, args = make([call("project.verify", arguments, "first"),
        call("project.verify", arguments, "repeat"), ModelResponse.text("The checks failed.")])

    result = runtime.run([{"role": "user", "content": "Test the project."}], **args)

    assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 3
    assert len(result.settled_calls) == 2
    assert all(item.result.output["passed"] is False for item in result.settled_calls)


def test_repaired_batch_requires_normal_bounds_then_revalidates_every_call(command_task):
    make, project, source = command_task
    check = check_call("project.verify", project, "first")
    repeat = check_call("project.verify", project, "repeat")
    fresh = write(source, "after", "fresh")
    batch = ModelResponse.calls(fresh.capability_calls + repeat.capability_calls)
    def retry(messages):
        assert source.read_text() == "before" and "recover" in messages[-1]["content"].lower()
        return batch

    runtime, model, args = make([check, cut(), batch, retry, ModelResponse.text("Updated and verified.")])

    result = runtime.run([{"role": "user", "content": "Verify and update the project."}], **args)

    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert result.output_repairs == 1 and len(model.requests) == 5
    assert len(result.settled_calls) == 3 and source.read_text() == "after"


@pytest.mark.parametrize("scenario", ["reread", "noop", "unrelated", "reverted"])
def test_new_shell_checks_accept_unchanged_or_restored_inputs(command_task, scenario):
    make, project, source = command_task
    check = check_call("shell.run", project, "first-check")
    if scenario == "reread":
        middle = [read(source, "reread")]
    elif scenario == "noop":
        middle = [write(source, "before", "noop")]
    elif scenario == "unrelated":
        outside = project.parent / "unrelated.txt"
        middle = [write(outside, "unrelated", "outside")]
    else:
        middle = [write(source, "after", "change"), write(source, "before", "propose-restore"),
            read(source, "read-before-restore"), call("filesystem.write_text", {"path": str(source), "text": "before",
                "reversal_reason": "Restore the original input to check whether any net change remains."}, "restore")]
    runtime, model, args = make([read(source, "read"), check, *middle, check_call("shell.run", project, "repeat"),
        check_call("shell.run", project, "repeat-again"), ModelResponse.text("Checked the input.")])
    result = runtime.run([{"role": "user", "content": "Run the source check using current verified inputs."}], **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    checks = [item.result for item in result.settled_calls if item.call.capability == "shell.run"]
    assert len(checks) == 3 and all(item.output["owned_processes_released"] for item in checks)
    assert len({item.call_id for item in checks}) == 3 and source.read_text() == "before"
    assert len(model.requests) == len(result.settled_calls) + 1


class SimulatedCrash(BaseException):
    pass


@pytest.mark.parametrize("changed", [False, True])
def test_command_input_state_rebuilds_from_settled_receipts_on_restart(command_task, monkeypatch, changed):
    make, project, source = command_task
    operations = [read(source, "read"), check_call("shell.run", project, "first")]
    if changed:
        operations.append(write(source, "after", "change"))
    runtime, _, args = make(operations, context_limit=5000)
    messages = [{"role": "user", "content": "Read and check the source, then update and check its new revision."},
                {"role": "assistant", "content": "Historical notes. " * 2000}]
    save = RunStore.save_continuation
    def crash_after_boundary(store, value, **options):
        save(store, value, **options)
        if len(store.record.nodes) == len(operations):
            raise SimulatedCrash()
    monkeypatch.setattr(RunStore, "save_continuation", crash_after_boundary)
    with pytest.raises(SimulatedCrash):
        runtime.run(messages, **args)
    runtime.shutdown()
    monkeypatch.setattr(RunStore, "save_continuation", save)
    restarted, model, _ = make([check_call("shell.run", project, "repeat"), ModelResponse.text("Checked current source.")],
        context_limit=5000)
    result = restarted.run(messages, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert result.context_compactions >= 1
    checks = [item for item in result.settled_calls if item.call.capability == "shell.run"]
    assert len(checks) == 2 and checks[0].result.success
    assert checks[1].result.success and checks[1].result.output["output"].strip() == ("after" if changed else "before")
    assert len([item for item in result.settled_calls if item.call.capability == "filesystem.write_text"]) == int(changed)
    assert not model.summaries


def test_new_project_proposal_executes_after_checkpoint_restart(command_task, monkeypatch):
    make, project, _ = command_task
    first = check_call("project.verify", project, "first")
    repeat = check_call("project.verify", project, "repeat")
    runtime, _, args = make([first, repeat], context_limit=5000)
    messages = [{"role": "user", "content": "Verify the project and finish remaining work."},
                {"role": "assistant", "content": "Historical notes. " * 2000}]
    save = RunStore.save_continuation

    def crash_after_replay_feedback(store, value, **options):
        save(store, value, **options)
        if len(store.record.nodes) == 2:
            assert store.record.nodes[-1].settled.result.output["passed"]
            raise SimulatedCrash()

    monkeypatch.setattr(RunStore, "save_continuation", crash_after_replay_feedback)
    with pytest.raises(SimulatedCrash):
        runtime.run(messages, **args)
    runtime.shutdown()

    monkeypatch.setattr(RunStore, "save_continuation", save)
    restarted, model, _ = make([check_call("project.verify", project, "repeat-after-restart"), ModelResponse.text("Checked.")], context_limit=5000)
    result = restarted.run(messages, **args)

    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert len(model.requests) == 2 and len(result.settled_calls) == 3
    assert all(item.result.output["passed"] for item in result.settled_calls)
    assert len({item.result.call_id for item in result.settled_calls}) == 3


def test_independent_project_checks_each_have_distinct_receipts(command_task):
    make, project, _ = command_task
    args = check_call("project.verify", project, "unused").capability_calls[0].arguments
    build = {**args, "kind": "build", "arguments": ["-c", "print('build fixture')"]}
    runtime, model, runtime_args = make([call("project.verify", args, "test"), call("project.verify", args, "test-repeat"),
        call("project.verify", build, "build"), call("project.verify", build, "build-repeat"),
        ModelResponse.text("Earlier in this run, the test command passed. The build passed.")])
    result = runtime.run([{"role": "user", "content": "Verify the test and build."}], **runtime_args)
    assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 5
    assert all(item.result.output["passed"] for item in result.settled_calls)
    assert len({item.result.call_id for item in result.settled_calls}) == 4


@pytest.mark.parametrize("compact", [True, False])
def test_new_shell_check_can_relaunch_and_continue(command_task, compact):
    make, project, source = command_task
    runtime, _, args = make([check_call("shell.run", project, "first"), check_call("shell.run", project, "repeat"),
        write(source, "after", "remaining"), ModelResponse.text("Source updated.")], enabled=compact)
    result = runtime.run([{"role": "user", "content": "Check the source and update it."}], **args)
    assert result.status == AgentRunStatus.COMPLETED and source.read_text() == "after"
    original, repeated, change = (item.result for item in result.settled_calls)
    assert all(item.output["command_succeeded"] and item.output["owned_processes_released"]
               for item in (original, repeated))
    assert change.success and repeated.call_id != original.call_id


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("explicit_default", [True, False])
def test_equivalent_text_write_uses_new_receipt_and_verifies_final_bytes(command_task, compact, explicit_default):
    from app.execution.windows_filesystem import file_identity

    make, _, source = command_task
    args = {"path": str(source), "text": "after"}
    runtime, _, runtime_args = make([call("filesystem.write_text", args, "first"),
        call("filesystem.write_text", {**args, **({"reversal_reason": None} if explicit_default else {})}, "repeat"),
        ModelResponse.text("Finished the requested file.")], enabled=compact)
    result = runtime.run([{"role": "user", "content": "Write the file once."}], **runtime_args)
    assert result.status == AgentRunStatus.COMPLETED and len(result.settled_calls) == 2
    assert result.settled_calls[0].result.call_id != result.settled_calls[1].result.call_id
    assert result.settled_calls[1].result.output["identity"] == file_identity(source)
    assert source.read_text() == "after"


def observe(guard, response, output, *, success=True):
    value = response.capability_calls[0]
    result = CapabilityResult(call_id="receipt", capability=value.capability, success=success, output=output, duration_ms=0)
    guard.observe(value, result)


def test_reread_cannot_turn_command_side_effects_into_permission_to_replay(tmp_path):
    guard = CommandReplayGuard()
    source = tmp_path / "source.txt"
    check = check_call("shell.run", tmp_path, "check")
    observe(guard, read(source, "read"), {"path": str(source), "sha256": "a" * 64})
    observe(guard, check, {"workdir": str(tmp_path), "command_completed": True, "owned_processes_released": True})
    observe(guard, read(source, "reread"), {"path": str(source), "sha256": "b" * 64})
    assert not guard.may_repeat(check.capability_calls[0])


@pytest.mark.parametrize("name", ["filesystem.edit_text", "filesystem.copy", "filesystem.move", "filesystem.trash", "filesystem.mkdir"])
def test_scoped_structured_change_receipts_allow_a_new_check(tmp_path, name):
    guard = CommandReplayGuard()
    source = tmp_path / "source.txt"
    check = check_call("project.verify", tmp_path, "check")
    observe(guard, read(source, "read"), {"path": str(source), "sha256": "a" * 64})
    observe(guard, check, {"project_path": str(tmp_path), "stop_reason": None, "owned_processes_released": True})
    outputs = {
        "filesystem.edit_text": {"path": str(source), "sha256": "b" * 64, "replacements": 1},
        "filesystem.copy": {"source_path": str(source), "destination_path": str(tmp_path / "copy.txt"), "sha256": "a" * 64, "operation": "created"},
        "filesystem.move": {"source_path": str(source), "destination_path": str(tmp_path / "moved.txt"), "sha256": "a" * 64, "operation": "created"},
        "filesystem.trash": {"path": str(source), "type": "file", "sha256": "a" * 64, "trashed": True},
        "filesystem.mkdir": {"path": str(tmp_path / "folder"), "created": True, "type": "directory"},
    }
    observe(guard, call(name, {}, "change"), outputs[name])
    assert guard.may_repeat(check.capability_calls[0])
    observe(guard, check, {"project_path": str(tmp_path), "stop_reason": None, "owned_processes_released": True})
    assert not guard.may_repeat(check.capability_calls[0])


def test_created_then_removed_input_is_not_net_progress(tmp_path):
    guard = CommandReplayGuard()
    check = check_call("project.verify", tmp_path, "check")
    observe(guard, check, {"project_path": str(tmp_path), "stop_reason": None, "owned_processes_released": True})
    folder = tmp_path / "temporary"
    observe(guard, call("filesystem.mkdir", {}, "create"), {"path": str(folder), "created": True, "type": "directory"})
    assert guard.may_repeat(check.capability_calls[0])
    observe(guard, call("filesystem.trash", {}, "remove"), {"path": str(folder), "trashed": True, "type": "directory"})
    assert not guard.may_repeat(check.capability_calls[0])


def test_incomplete_command_cannot_be_retried_based_on_source_changes(tmp_path):
    guard = CommandReplayGuard()
    source = tmp_path / "source.txt"
    check = check_call("shell.run", tmp_path, "check")
    observe(guard, read(source, "read"), {"path": str(source), "sha256": "a" * 64})
    observe(guard, check, {"workdir": str(tmp_path), "command_completed": False, "owned_processes_released": True})
    observe(guard, write(source, "after", "edit"), {"path": str(source), "sha256": "b" * 64, "operation": "replaced"})
    assert not guard.may_repeat(check.capability_calls[0])


def test_invalid_session_action_reaches_tool_validation(command_task):
    make, _, _ = command_task
    runtime, _, args = make([call("shell.run", {"action": []}, "invalid"),
        ModelResponse.text("The session action was rejected.")])
    result = runtime.run([{"role": "user", "content": "Observe the owned session."}], **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert len(result.settled_calls) == 1
    assert result.settled_calls[0].result.error.code.value == "invalid_arguments"


@pytest.mark.parametrize("action", ["status", "list"])
@pytest.mark.parametrize("progress", [False, True])
def test_owned_shell_observations_use_new_evidence_instead_of_effect_replay(command_task, action, progress):
    make, project, _ = command_task
    identity = "shell-" + "a" * 32
    calls = [call("shell.run", {"action": action, **({"session_id": identity} if action == "status" else {})}, f"poll-{i}")
             for i in range(3 if progress else 10)]
    runtime, model, args = make([*calls, ModelResponse.text("Observed the owned session.")])
    state = [0]
    def snapshot(*_):
        state[0] += 1
        status = ("running", "stopping", "exited")[min(state[0]-1, 2)] if progress else "exited"
        return {"session_id": identity, "workdir": str(project), "status": status, "running": status == "running",
                "output": str(state[0]) if progress else "unchanged", "expires_in_seconds": 100-state[0],
                "background_processes_retained": status == "running",
                "owned_processes_released": status == "exited"}
    session = SimpleNamespace(workdir=project, wait_initial=lambda *a: None, snapshot=snapshot)
    manager = SimpleNamespace(get=lambda _: session, list=lambda: {"sessions": [snapshot()]}, close=lambda: None)
    runtime.registry.resolve("shell.run").sessions.close()
    runtime.registry.resolve("shell.run").sessions = manager
    result = runtime.run([{"role": "user", "content": "Observe progress of the owned background session."}], **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert state[0] == len(calls)
    assert not model.summaries


def test_status_can_wait_for_owned_live_work_without_treating_clock_as_progress(command_task):
    make, project, _ = command_task
    identity = "shell-" + "a" * 32
    calls = [call("shell.run", {"action": "status", "session_id": identity}, f"poll-{i}") for i in range(8)]
    runtime, _, args = make([*calls, ModelResponse.text("Observed the completed session.")])
    observed = [0]
    def snapshot(*_):
        observed[0] += 1
        running = observed[0] < 8
        return {"session_id": identity, "workdir": str(project), "status": "running" if running else "exited",
            "running": running, "background_processes_retained": running, "expires_in_seconds": 100-observed[0],
            "output": "unchanged", "owned_processes_released": not running}
    runtime.registry.resolve("shell.run").sessions.close()
    runtime.registry.resolve("shell.run").sessions = SimpleNamespace(
        get=lambda _: SimpleNamespace(workdir=project, wait_initial=lambda *a: None, snapshot=snapshot), close=lambda: None)
    result = runtime.run([{"role": "user", "content": "Wait for this owned session to finish."}], **args)
    assert result.status == AgentRunStatus.COMPLETED and result.capability_calls == observed[0] == 8

    from app.orchestration.read_progress import ReadProgress
    tracker = ReadProgress(4)
    tracker.repeats = 3
    live = {"running": True, "background_processes_retained": True, "expires_in_seconds": 10}
    query = calls[0].capability_calls[0]
    receipt = CapabilityResult(call_id="heartbeat", capability="shell.run", success=True, output=live, duration_ms=0)
    assert not tracker.observe(query, receipt, is_read=True) and tracker.repeats == 3


def test_real_owned_job_is_observed_twice_without_relaunch_and_released_at_shutdown(command_task):
    import psutil
    make, project, _ = command_task
    script = project / "owned_job.py"
    script.write_text("import os,pathlib,time\npathlib.Path('owned.pid').write_text(str(os.getpid()))\nprint('active',flush=True)\ntime.sleep(60)\n")
    quote = lambda text: "'" + str(text).replace("'", "''") + "'"
    start = call("shell.run", {"command": f"& {quote(sys.executable)} {quote(script)}", "workdir": str(project),
        "background": True, "session_timeout_seconds": 30, "yield_time_ms": 1000}, "start")
    def status(messages):
        identity = messages[-1]["result"]["output"]["session_id"]
        return call("shell.run", {"action": "status", "session_id": identity, "yield_time_ms": 100}, "status")
    runtime, model, args = make([start, status, status, ModelResponse.text("Observed the managed session.")])
    service = ConversationService(model, ConversationStore(args["portable_root"] / "state" / "owned-chat.json"),
        agent_runtime=runtime, portable_root=args["portable_root"], allowed_read_roots=args["allowed_read_roots"],
        host_access_policy=args["host_access_policy"])
    session = None
    pid = None
    try:
        assert service.run("Start the owned job, observe its status twice, and leave it running.") == "Observed the managed session."
        settled = service._turn_result.settled_calls
        assert len(settled) == 3 and [item.call.arguments.get("action", "run") for item in settled] == ["run", "status", "status"]
        identity = settled[0].result.output["session_id"]
        assert all(item.result.output["session_id"] == identity for item in settled)
        session = service.agent_runtime.registry.resolve("shell.run").sessions.get(identity)
        pid = int((project / "owned.pid").read_text())
        assert psutil.pid_exists(pid)
    finally:
        service.shutdown()
    assert session.snapshot()["owned_processes_released"] and not psutil.pid_exists(pid)

