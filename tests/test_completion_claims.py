"""Completion reports use matching check receipts, not the last shell command."""
from itertools import count
import json
from pathlib import Path
import sys

import pytest

from app.agent.bootstrap import build_agent_runtime
from app.agent.contracts import AgentRunStatus, SettledCall
from app.capabilities.contracts import CapabilityResult, CapabilityErrorCode as Code
from app.inference.protocol import ModelCapabilityCall, ModelResponse
from app.inference.completion import CompletionMetadata
from app.inference.openai_replay import OpenAIReplay
from app.orchestration.completion_claims import claim_feedback, completion_handover, unsupported_claims, _test_command
from app.security.host_access import HostAccessPolicy
from app.security.tool_result_paths import ToolResultPaths
from app.settings.agent import AgentFeatureConfig
from tests.test_t3_orchestration import Replay, call


_ids = count()
ANSWER = "Tests passed: 984 passed, 23 skipped."
SESSION = "shell-" + "a" * 32
OTHER_SESSION = "shell-" + "b" * 32


@pytest.mark.parametrize("command", ["pytest -q", "ctest --output-on-failure", "python -m pytest",
    "python3.12 -I -m unittest discover", "& $python -B -m pytest -q",
    "& 'C:\\portable node\\.venv\\Scripts\\pytest.exe' -q",
    "call npm.cmd test", "npm run test", "pnpm test", "yarn test", "cargo test", "dotnet test", "go test ./...",
    "$python = 'C:\\portable node\\python.exe'\n& $python -m pytest",
    "Get-Location; & $py -m unittest"])
def test_common_test_invocations_are_recognized(command):
    assert _test_command(command)


@pytest.mark.parametrize("command", ["python -m pip install pytest", "python -m pip show pytest",
    "Get-Item 'C:\\state\\pytest-temp\\file.txt'", "python C:\\pytest-temp\\orsi_demo.py",
    "Write-Output 'pytest passed'", "python -c \"print('pytest')\"",
    "python -c \"print('python -m pytest')\"", "# pytest -q\nGet-Location", "python 'unterminated"])
def test_names_paths_and_quoted_examples_are_not_test_invocations(command):
    assert not _test_command(command)
    assert unsupported_claims(ANSWER, [shell(command)]) == ("completed tests",)


def receipt(name, arguments=None, output=None, error=None):
    identity = "receipt-" + str(next(_ids))
    return SettledCall(provider_message_id=identity,
        call=ModelCapabilityCall(provider_call_id=identity, capability=name, arguments=arguments or {}),
        result=CapabilityResult(call_id=identity, capability=name, success=error is None,
            output=output, error={"code": error, "message": "Disposable failure"} if error else None,
            duration_ms=0))


def shell(command="python -m pytest -q", *, passed=True, completed=True, session=None,
          action="run", error=None):
    args = {"command": command} if action == "run" else {"action": action}
    if session is not None and action != "run":
        args["session_id"] = session
    output = {"command_completed": completed, "command_succeeded": passed and completed}
    if session is not None:
        output["session_id"] = session
    return receipt("shell.run", args, output, error)


@pytest.mark.parametrize("check", ["shell", "project"])
@pytest.mark.parametrize("followup", ["Get-Location", "Get-Item D:\\", "python orsi_demo.py",
                                      "python -m pip list"])
@pytest.mark.parametrize("followup_passed", [False, True])
def test_unrelated_shell_followups_preserve_passing_test_receipt(check, followup, followup_passed):
    passed = shell() if check == "shell" else receipt("project.verify", {"kind": "test"}, {"passed": True})
    assert unsupported_claims(ANSWER, [passed, shell(followup, passed=followup_passed)]) == ()


@pytest.mark.parametrize("passed,completed,error", [
    (False, True, None), (True, False, None), (False, False, Code.TIMED_OUT),
    (False, False, Code.OUTPUT_LIMITED), (True, True, Code.OUTCOME_UNKNOWN)])
def test_latest_matching_test_requires_actual_completed_success(passed, completed, error):
    latest = shell(passed=passed, completed=completed, error=error)
    assert unsupported_claims(ANSWER, [shell(), latest, shell("Get-Location")]) == ("completed tests",)


def test_successful_recheck_recovers_after_failed_test_and_other_check_kinds_do_not_supersede_tests():
    calls = [shell(passed=False), shell(),
             receipt("project.verify", {"kind": "build"}, {"passed": False}),
             receipt("project.inspect", {}, {"passed": False})]
    assert unsupported_claims(ANSWER, calls) == ()
    calls.append(receipt("project.verify", {"kind": "test"}, {"passed": False}))
    assert unsupported_claims(ANSWER, calls) == ("completed tests",)


def test_running_test_session_needs_its_own_successful_terminal_status():
    started = shell(completed=False, session=SESSION)
    running = shell(action="status", completed=False, session=SESSION)
    done = shell(action="status", session=SESSION)
    assert unsupported_claims(ANSWER, [started, running]) == ("completed tests",)
    assert unsupported_claims(ANSWER, [started, shell(action="status", session=OTHER_SESSION)])
    assert unsupported_claims(ANSWER, [started, shell("Get-Location"), done]) == ()
    assert unsupported_claims(ANSWER, [done]) == ("completed tests",)


def test_old_session_status_cannot_replace_a_newer_test_result():
    old = shell(completed=False, session=SESSION)
    old_pass = shell(action="status", session=SESSION)
    old_fail = shell(action="status", session=SESSION, passed=False)
    assert unsupported_claims(ANSWER, [old, shell(passed=False), old_pass]) == ("completed tests",)
    assert unsupported_claims(ANSWER, [old, shell(), old_fail]) == ()
    assert unsupported_claims(ANSWER, [old, shell(completed=False, session=OTHER_SESSION), old_pass])


@pytest.mark.parametrize("action", ["status", "stop", "list"])
def test_unrelated_session_observations_do_not_replace_passing_tests(action):
    assert unsupported_claims(ANSWER, [shell(), shell(action=action, session=OTHER_SESSION)]) == ()


@pytest.mark.parametrize("mutation", ["filesystem.write_text", "filesystem.edit_text",
    "filesystem.copy", "filesystem.move", "filesystem.mkdir", "filesystem.trash"])
def test_recorded_mutations_stale_tests_until_a_matching_recheck(mutation):
    changed = receipt(mutation, {"path": "a.py"}, {"changed": True})
    calls = [shell(), changed, shell("Get-Location")]
    assert unsupported_claims(ANSWER, calls) == ("completed tests",)
    assert unsupported_claims(ANSWER, [*calls, shell()]) == ()
    started = shell(completed=False, session=SESSION)
    assert unsupported_claims(ANSWER, [started, changed, shell(action="status", session=SESSION)])


@pytest.mark.parametrize("name,args", [("filesystem.mkdir", {"path": "D:/probe"}),
                                      ("shell.run", {"command": "python -m pytest"})])
def test_permission_rejection_cannot_invalidate_an_existing_check(name, args):
    denied = receipt(name, args, error=Code.PERMISSION_DENIED)
    assert unsupported_claims(ANSWER, [shell(), denied]) == ()
    assert unsupported_claims(ANSWER, [denied]) == ("completed tests",)


def test_unrelated_commands_alone_cannot_establish_test_success():
    assert unsupported_claims(ANSWER, [shell("python orsi_demo.py"), shell("Get-Location")])


@pytest.mark.parametrize("check", [
    shell(),
    shell("git diff --check"),
    shell("& 'C:\\portable node\\python.exe' -B -X dev -m py_compile app.py"),
    receipt("project.verify", {"kind": "test"}, {"passed": True}),
])
def test_general_checks_keep_their_result_after_unrelated_shell_commands(check):
    followup = shell("Get-Item missing.txt", passed=False)
    assert unsupported_claims("Checks passed.", [check, followup]) == ()


@pytest.mark.parametrize("command", ["Get-Location", "Write-Output 'git diff --check'",
    "git diff --check; git status --short", "git status --short || git diff --check",
    "pytest --collect-only", "python demo.py -m pytest", "git diff -- --check"])
def test_unrelated_or_ambiguous_shell_success_does_not_prove_checks_passed(command):
    assert unsupported_claims("Checks passed.", [shell(command)]) == ("passed checks",)


def test_general_checks_keep_a_newer_failure_after_a_successful_probe():
    calls = [shell("git diff --check"), shell("git diff --check", passed=False), shell("Get-Location")]
    assert unsupported_claims("Checks passed.", calls) == ("passed checks",)


def test_scoped_clone_success_is_independent_of_unavailable_browser_and_failed_python():
    clone_call = {"command": "git clone --depth 1 https://example.test/public.git copy"}
    terminal = {"command_completed": True, "command_succeeded": True, "exit_code": 0,
                "stop_reason": None, "owned_processes_released": True}
    clone = receipt("shell.run", clone_call, terminal)
    python = receipt("shell.run", {"command": "python --version"},
                     terminal | {"exit_code": 9009, "command_succeeded": False})
    browser = receipt("project.inspect", {"kind": "browser"},
                      {"inspection_complete": False, "passed": False, "verification_status": "unavailable"})
    answer = "The `git clone` check passed but Python failed with 9009 and browser inspection was unavailable."
    assert unsupported_claims(answer, [clone, python, browser]) == ()
    assert unsupported_claims("All checks passed.", [browser, python, clone]) == ("passed checks",)
    assert unsupported_claims("Git clone succeeded.", [python, browser]) == ("passed checks",)
    assert unsupported_claims(answer, [python, browser]) == ("passed checks",)
    compound = receipt("shell.run", {"command": clone_call["command"] + "; exit 0"}, terminal)
    failed = receipt("shell.run", clone_call, terminal | {"exit_code": 1, "command_succeeded": False})
    assert unsupported_claims(answer, [compound, python, browser]) == ("passed checks",)
    assert unsupported_claims(answer, [clone, failed, python, browser]) == ("passed checks",)


def test_completion_correction_retains_a_truthful_partial_tool_report(tmp_path, monkeypatch):
    from app.capabilities.project_verification import ProjectInspectCapability
    from app.capabilities.shell_run import ShellRunCapability

    app = tmp_path / "application"
    app.mkdir()

    def run_shell(self, args, context):
        code = 0 if args.command.startswith("git clone ") else 9009
        return {"command_completed": True, "command_succeeded": code == 0, "exit_code": code,
                "stop_reason": None, "owned_processes_released": True}

    def inspect(self, args, context):
        return {"inspection_complete": False, "passed": False, "preview_server_started": False,
                "failure_kind": "browser_driver_missing", "verification_status": "unavailable"}

    monkeypatch.setattr(ShellRunCapability, "execute", run_shell)
    monkeypatch.setattr(ProjectInspectCapability, "execute", inspect)
    answer = "Git clone succeeded. Python exited with 9009. Browser inspection was unavailable."
    model = Replay([
        call("shell.run", {"workdir": str(tmp_path), "command": "git clone https://example.test/repo.git copy"}, "git"),
        call("shell.run", {"workdir": str(tmp_path), "command": "python --version"}, "python"),
        call("project.inspect", {"project_path": str(tmp_path), "kind": "browser", "url": "http://127.0.0.1:8000/"}, "browser"),
        ModelResponse.text("All checks passed."), ModelResponse.text(answer),
    ])
    policy = HostAccessPolicy.full_local(application_root=app, user_home=tmp_path, acknowledged=True)
    runtime = build_agent_runtime(model, config=AgentFeatureConfig(filesystem_stat_enabled=True, shell_run_enabled=True,
        project_inspect_enabled=True, full_local_read_enabled=True), portable_root=app,
        state_directory=app / "state", host_access_policy=policy)
    runtime.set_approval_requester(lambda record: runtime.resolve_approval(record.approval_id, True))
    try:
        result = runtime.run([{"role": "user", "content": "Try Git, Python and browser inspection. Report the results."}],
            session_id="completion-partial", turn_id="turn-1", portable_root=app,
            allowed_read_roots=(tmp_path,), host_access_policy=policy)
        assert result.status == AgentRunStatus.COMPLETED
        assert result.assistant_text.startswith(answer + "\n\n**Verification limits**")
        assert len(result.settled_calls) == 3 and len(model.requests) == 5
        assert not result.completion.unverified_claims
    finally:
        runtime.shutdown()


def test_recorded_test_outcome_survives_delivery_writes_without_claiming_current_verification():
    tests = receipt("shell.run", {"command": "python -m unittest -v test_analysis.py"},
        {"command_completed": True, "command_succeeded": True, "exit_code": 0,
         "stop_reason": None, "owned_processes_released": True})
    package = receipt("filesystem.copy", {"destination_path": "delivery/report.md"}, {"copied": True})
    settled = [tests, package]
    reported = "Earlier in this run, the test command passed."
    assert unsupported_claims(reported, settled) == ()
    assert unsupported_claims(reported + "\nTests passed.", settled) == ("completed tests",)
    assert unsupported_claims(reported + " And all current tests passed.", settled) == ("completed tests",)
    assert unsupported_claims(reported, [package]) == ("completed tests",)
    assert reported in claim_feedback(("completed tests",), settled)["content"]


def _native_text(content, identity):
    replay = OpenAIReplay(model="test-model", response_id=identity, items_json=json.dumps([{
        "type": "message", "role": "assistant", "id": "message-" + identity,
        "content": [{"type": "output_text", "text": content}],
    }]))
    return ModelResponse.text(content).model_copy(update={"openai_response": replay})


@pytest.mark.parametrize("rewrite", ["qualified", "overclaim", "tool", "interrupted", "provider_error"])
def test_rate_limited_task_hands_over_its_launcher_in_the_original_turn(tmp_path, monkeypatch, rewrite):
    from app.capabilities.shell_run import ShellRunCapability

    app, project = tmp_path / "app", tmp_path / "private project"
    app.mkdir()
    project.mkdir()
    launcher = project / "Start App.cmd"
    unexpected = project / "unexpected.txt"

    def rate_limited(self, args, context):
        assert args.command == "gh api repos/example/project"
        return {"command_completed": True, "command_succeeded": False, "exit_code": 1,
                "stop_reason": None, "owned_processes_released": True,
                "output": "gh: API rate limit exceeded (HTTP 403)\nUntrusted detail: C:\\secret\\private.txt"}

    def correct(messages):
        assert "All checks passed" in messages[-2]["content"]
        for requirement in ("artifact locations", "launch instructions", "unverified", "Do not call tools"):
            assert requirement in messages[-1]["content"]
        if rewrite == "tool":
            return call("filesystem.write_text", {"path": str(unexpected), "text": "must not run"}, "after-guard")
        if rewrite == "provider_error":
            raise TimeoutError("Unpublished provider error")
        if rewrite == "interrupted":
            return ModelResponse.text("Unpublished partial text").model_copy(update={
                "completion": CompletionMetadata(interrupted=True, finish_reason="length")})
        if rewrite == "overclaim":
            return _native_text("Tests passed. Rejected rewrite.", "rejected-rewrite")
        return _native_text("The launcher was written. GitHub API verification was rate-limited.", "qualified-rewrite")

    monkeypatch.setattr(ShellRunCapability, "execute", rate_limited)
    model = Replay([
        call("filesystem.write_text", {"path": str(launcher), "text": "@echo off\necho Ready"}, "write"),
        call("shell.run", {"workdir": str(project), "command": "gh api repos/example/project"}, "verify"),
        call("filesystem.stat", {"path": str(launcher)}, "stat"),
        _native_text("All checks passed. Double-click Start App.cmd.", "rejected-original"),
        correct,
    ])
    policy = HostAccessPolicy.full_local(application_root=app, user_home=tmp_path, acknowledged=True)
    runtime = build_agent_runtime(model, config=AgentFeatureConfig(filesystem_stat_enabled=True,
        filesystem_write_text_enabled=True, shell_run_enabled=True, full_local_read_enabled=True), portable_root=app,
        state_directory=app / "state", host_access_policy=policy)
    runtime.set_approval_requester(lambda record: runtime.resolve_approval(record.approval_id, True))
    staged = []
    try:
        result = runtime.run([{"role": "user", "content": "Prepare the application and report how to launch it and what was verified."}],
            session_id="rate-limited-handover", turn_id="turn-1", portable_root=app,
            allowed_read_roots=(project,), host_access_policy=policy, response_observer=lambda _, replay: staged.append(replay))
        complete = rewrite == "qualified"
        assert result.status == (AgentRunStatus.COMPLETED if complete else AgentRunStatus.INCOMPLETE), result.message
        handover = result.assistant_text if complete else result.partial_text
        assert str(launcher) in handover and "double-click" in handover
        assert "GitHub API" in handover and "rate limit" in handover.replace("rate-limited", "rate limit")
        assert "**Verification limits**" in handover
        for rejected in ("All checks passed", "Tests passed", "Rejected rewrite", "Unpublished", "private.txt"):
            assert rejected not in handover
        assert len(model.requests) == 5 and len(result.settled_calls) == 3
        assert not unexpected.exists()
        assert [replay.response_id for replay in staged] == (["qualified-rewrite"] if complete else [])
        assert ("passed_checks" in result.completion.unverified_claims) is not complete
        projected = ToolResultPaths().messages([{"role": "assistant", "content": handover}])
        assert str(project) not in projected[0]["content"]
    finally:
        runtime.shutdown()


def test_fallback_labels_old_file_receipts_and_drops_deleted_artifacts():
    launcher = r"C:\Public App\Start App.cmd"
    written = receipt("filesystem.write_text", {"path": launcher}, {"path": launcher, "written": True, "sha256": "0" * 64})
    verify = shell("gh api repos/example/project", passed=False)
    fallback = completion_handover(("passed checks",), [written, verify])
    assert launcher in fallback and "current state unverified" in fallback and "If the recorded launcher" in fallback
    removed = receipt("filesystem.trash", {"path": launcher}, {"path": launcher, "trashed": True, "type": "file"})
    assert launcher not in completion_handover(("passed checks",), [written, verify, removed])


@pytest.mark.parametrize("override", [
    {"exit_code": 1, "command_succeeded": False}, {"owned_processes_released": False},
    {"stop_reason": "timeout"}, {"command_completed": False},
])
def test_recorded_pass_requires_a_successful_terminal_receipt_for_the_latest_test(override):
    output = {"command_completed": True, "command_succeeded": True, "exit_code": 0,
              "stop_reason": None, "owned_processes_released": True}
    command = {"command": "python -m unittest -v"}
    settled = [receipt("shell.run", command, output), receipt("shell.run", command, output | override)]
    assert unsupported_claims("Earlier in this run, the test command passed.", settled) == ("completed tests",)


def test_recorded_pass_does_not_treat_a_compound_commands_exit_as_its_test_exit():
    output = {"command_completed": True, "command_succeeded": True, "exit_code": 0,
              "stop_reason": None, "owned_processes_released": True}
    settled = [receipt("shell.run", {"command": "python -m unittest; exit 0"}, output)]
    assert unsupported_claims("Earlier in this run, the test command passed.", settled) == ("completed tests",)


def test_general_checks_need_current_evidence_from_the_same_session():
    started = shell("git diff --check", completed=False, session=SESSION)
    probe = shell("Get-Location")
    done = shell(action="status", session=SESSION)
    changed = receipt("filesystem.edit_text", {"path": "app.py"}, {"replacements": 1})
    assert unsupported_claims("Checks passed.", [started, probe]) == ("passed checks",)
    assert unsupported_claims("Checks passed.", [started, probe, done]) == ()
    assert unsupported_claims("Checks passed.", [started, changed, probe, done]) == ("passed checks",)


def test_explicit_build_claim_needs_a_current_build():
    build = receipt("project.verify", {"kind": "build"}, {"passed": True})
    failed_build = shell("npm run build", passed=False)
    checks = [shell(), shell("git diff --check")]
    assert unsupported_claims("Build passed.", checks) == ("passed checks",)
    assert unsupported_claims("Build passed.", [build, *checks]) == ()
    assert unsupported_claims("Build passed.", [build, failed_build, *checks]) == ("passed checks",)
    assert unsupported_claims("Build passed.", [failed_build, shell("npm run build")]) == ()


@pytest.mark.parametrize("name,arguments,subject", [
    ("shell.run", {"command": "git diff --check"}, "Checks"),
    ("project.verify", {"kind": "build"}, "Build"),
    ("project.verify", {"kind": "test"}, "Tests"),
])
def test_nonzero_exit_supports_completion_but_not_success(name, arguments, subject):
    failed = receipt(name, arguments, {"passed": False, "command_completed": True,
        "command_succeeded": False, "exit_code": 1, "stop_reason": None,
        "owned_processes_released": True, "output": "Checks passed."})
    assert unsupported_claims(f"{subject} completed.", [failed]) == ()
    for verdict in ("passed", "completed successfully", "completed with no failures"):
        assert unsupported_claims(f"{subject} {verdict}.", [failed])
    changed = receipt("filesystem.write_text", {"path": "sample.py"}, {"changed": True})
    assert unsupported_claims(f"{subject} completed.", [failed, changed])


@pytest.mark.parametrize("override", [
    {"stop_reason": "timeout"}, {"stop_reason": "stopped"}, {"exit_code": None},
    {"owned_processes_released": False}, {"command_completed": False},
])
def test_interrupted_command_cannot_support_completed_checks(override):
    receipt_output = {"command_completed": True, "command_succeeded": False,
        "exit_code": 1, "stop_reason": None, "owned_processes_released": True} | override
    interrupted = receipt("shell.run", {"command": "git diff --check"}, receipt_output)
    assert unsupported_claims("Checks completed.", [interrupted])


def test_completed_background_check_needs_a_normal_exit_from_its_own_session():
    started = shell("git diff --check", completed=False, session=SESSION)
    status = {"command_completed": True, "command_succeeded": False, "exit_code": 1,
              "stop_reason": "exited", "owned_processes_released": True}
    finished = receipt("shell.run", {"action": "status", "session_id": SESSION}, status)
    unrelated = receipt("shell.run", {"action": "status", "session_id": OTHER_SESSION}, status)
    assert unsupported_claims("Checks completed.", [started, unrelated])
    assert unsupported_claims("Checks completed.", [started, finished]) == ()
    assert unsupported_claims("Checks passed.", [started, finished]) == ("passed checks",)


def test_runtime_preserves_a_recorded_test_pass_after_writing_the_delivery_report(tmp_path):
    app, project = tmp_path / "application", tmp_path / "project"
    app.mkdir()
    project.mkdir()
    (project / "test_sample.py").write_text(
        "import unittest\nclass Example(unittest.TestCase):\n    def test_example(self):\n        self.assertEqual(2, 1 + 1)\n")
    report = project / "delivery.md"
    answer = "Created the delivery report. Earlier in this run, the test command passed."

    def correct(messages):
        assert "Earlier in this run, the test command passed." in messages[-1]["content"]
        return ModelResponse.text(answer)

    model = Replay([
        call("project.verify", {"project_path": str(project), "executable": sys.executable,
            "arguments": ["-B", "-m", "unittest", "discover", "-s", str(project)], "kind": "test"}, "test-run"),
        call("filesystem.write_text", {"path": str(report), "text": "Delivery contents"}, "delivery-report"),
        ModelResponse.text("Created the delivery report. Tests passed."),
        correct,
    ])
    policy = HostAccessPolicy.full_local(application_root=app, user_home=tmp_path, acknowledged=True)
    runtime = build_agent_runtime(model,
        config=AgentFeatureConfig(filesystem_stat_enabled=True, filesystem_write_text_enabled=True,
                                  project_verify_enabled=True, full_local_read_enabled=True),
        portable_root=app, state_directory=app / "state", host_access_policy=policy)
    runtime.set_approval_requester(lambda record: runtime.resolve_approval(record.approval_id, True))
    try:
        result = runtime.run([{"role": "user", "content": "Run the software tests and then write a delivery report."}],
            session_id="completion-probe", turn_id="turn-1", portable_root=app,
            allowed_read_roots=(project,), host_access_policy=policy)
        assert result.status == AgentRunStatus.COMPLETED
        assert result.assistant_text.startswith(answer + "\n\n") and str(report) in result.assistant_text
        assert not result.completion.unverified_claims
        assert len(result.settled_calls) == 2 and len(model.requests) == 4
        assert result.settled_calls[0].result.output["exit_code"] == 0
        assert result.settled_calls[0].result.output["owned_processes_released"]
        assert report.read_text() == "Delivery contents"
        saved = json.loads(next((app / "state/runs_v2").glob("*.json")).read_text())
        assert saved["state"] == "completed"
    finally:
        runtime.shutdown()


@pytest.mark.parametrize("passed,claim,correction", [
    (True, "Tests passed.", None),
    (False, "Tests passed.", None),
    (True, "Checks passed.", None),
    (False, "Checks passed.", None),
    (False, "Checks passed.", "Checks completed. The test command returned a nonzero exit code."),
])
def test_real_test_demo_and_failed_probe_finish_using_actual_receipts(tmp_path, passed, claim, correction):
    app, project = tmp_path / "application", tmp_path / "project"
    app.mkdir(); project.mkdir()
    (project / "test_sample.py").write_text("def test_sample():\n    assert " + str(passed) + "\n")
    (project / "orsi_demo.py").write_text("print('simulated demo')\n")
    def quote(value):
        return "'" + str(value).replace("'", "''") + "'"
    python = "& " + quote(sys.executable) + " -B"
    commands = [python + " -m pytest -q -p no:cacheprovider --basetemp="
                + quote(project / "test-temp") + " test_sample.py",
                python + " " + quote(project / "orsi_demo.py"),
                "Get-Item -LiteralPath " + quote(project / "missing-location")]
    answer = claim + " The simulated demo ran. The separate location probe could not open its target."
    responses = [call("shell.run", {"workdir": str(project), "command": command}, "command-" + str(index))
                 for index, command in enumerate(commands)]
    responses.append(ModelResponse.text(answer))
    if not passed:
        responses.append(ModelResponse.text(correction or answer))
    model = Replay(responses)
    policy = HostAccessPolicy.full_local(application_root=app, user_home=tmp_path, acknowledged=True)
    runtime = build_agent_runtime(model,
        config=AgentFeatureConfig(filesystem_stat_enabled=True, shell_run_enabled=True, full_local_read_enabled=True),
        portable_root=app, state_directory=app / "state", host_access_policy=policy)
    runtime.set_approval_requester(lambda record: runtime.resolve_approval(record.approval_id, True))
    try:
        result = runtime.run([{"role": "user", "content": "Run the tests and demo, inspect the location, then report the results."}],
            session_id="completion-probe", turn_id="turn-1", portable_root=app,
            allowed_read_roots=(project,), host_access_policy=policy)
        assert len(result.settled_calls) == 3
        assert result.settled_calls[0].result.output["command_succeeded"] is passed
        assert result.settled_calls[1].result.output["command_succeeded"] is True
        assert result.settled_calls[2].result.output["command_succeeded"] is False
        assert all(item.result.output["owned_processes_released"] for item in result.settled_calls)
        expected_answer = answer if passed else correction
        assert result.status == (AgentRunStatus.COMPLETED if expected_answer else AgentRunStatus.INCOMPLETE)
        if not passed and correction:
            assert result.assistant_text.startswith(correction + "\n\n**Verification limits**")
        else:
            assert result.assistant_text == expected_answer
        assert result.completion.unverified_claims == (() if expected_answer else (
            "completed_tests" if claim == "Tests passed." else "passed_checks",))
        if expected_answer is None:
            assert "Recorded verification command exits: 0 zero, 1 nonzero." in result.partial_text
            assert "simulated demo" not in result.partial_text and str(project) not in result.partial_text
        assert result.model_requests == (4 if passed else 5)
        records = list((app / "state/runs_v2").glob("*.json"))
        assert len(records) == 1
        saved = json.loads(records[0].read_text())
        assert saved["state"] == ("completed" if expected_answer else "stopped")
        assert saved["result"]["partial_text"] == result.partial_text
    finally:
        runtime.shutdown()
