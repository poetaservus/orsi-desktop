"""Exercise the SDK stream, agent runtime, worker delivery and reopened history together."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event

import pytest
from PySide6.QtWidgets import QApplication

from app.agent.contracts import AgentRunResult, AgentRunStatus
from app.agent.bootstrap import build_agent_runtime
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.inference.request_report import request_report
from app.orchestration.store import RunStateUnavailable, command_identity
from app.runtime.semantic_progress import ProgressPhase
from app.security.host_access import HostAccessPolicy
from app.settings.agent import AgentFeatureConfig
from app.ui.worker import ConversationWorker
from tests.test_openai_phase1 import response
from tests.test_attachment_composer import wait_for
from tests.test_openai_streaming import Stream, encode, events, make_engine, streaming_response
from tests.test_openai_tools import function


@pytest.mark.parametrize(("requested_binary", "test_failed"), [(False, False), (True, False), (False, True)],
                         ids=("historical-test", "missing-deliverable", "failed-unit-test"))
def test_final_reply_reports_historical_results_and_later_failures(make_engine, tmp_path, monkeypatch,
                                                                    requested_binary, test_failed):
    from app.capabilities.shell_run import ShellRunArguments
    from app.inference.completion import CompletionText
    from app.ui.chat import ChatView

    app = QApplication.instance() or QApplication([])
    application, project = tmp_path / "application", tmp_path / "project"
    application.mkdir()
    project.mkdir()
    source = project / "probe.rs"
    later_test = "After the edit, one unit test failed. " if test_failed else (
        "After the edit, compilation failed, so the later test run never got to execute its tests. ")
    test_output = "test result: FAILED. 1 passed, 1 failed" if test_failed else "compilation failed"
    answer = (
        "The application is incomplete and is not launchable. I saved the source.\n\n"
        "**What I verified:** An earlier `cargo test --jobs 1` run passed two unit tests. "
        f"{later_test}"
        "The separate build failed too. There is no binary to launch or visually inspect."
    )
    operations = [
        ("shell.run", ShellRunArguments(command="cargo test --jobs 1", workdir=str(project)).model_dump()),
        ("filesystem.write_text", {"path": str(source), "text": "fn main() {}\n",
                                    "reversal_reason": None, "repair_diagnosis": None}),
        ("shell.run", ShellRunArguments(command="cargo test --jobs 1", workdir=str(project)).model_dump()),
        ("shell.run", ShellRunArguments(command="cargo build", workdir=str(project)).model_dump()),
    ]
    requests, executions = [], []

    def handle(request):
        body = json.loads(request.content)
        index = len(requests)
        requests.append(body)
        if index < len(operations):
            name, arguments = operations[index]
            payload = response(id=f"resp_{index}", output=[function(definitions[name], arguments, call_id=f"call_{index}")])
        else:
            assert index == len(operations)
            results = [json.loads(item["output"]) for item in body["input"] if item.get("type") == "function_call_output"]
            shell_results = [item["output"] for item in results if item["capability"] == "shell.run"]
            assert [item["exit_code"] for item in shell_results] == [0, 101, 101]
            assert "2 passed" in shell_results[0]["output"]
            assert [item["output"] for item in shell_results[1:]] == [test_output, "compilation failed"]
            payload = response(answer, id=f"resp_{index}")
        return streaming_response(Stream(events(payload)))

    def shell_receipt(arguments, context):
        executions.append(arguments.command)
        earlier = len(executions) == 1
        outputs = ("test result: ok. 2 passed", test_output, "compilation failed")
        return {"command_completed": True, "command_succeeded": earlier, "exit_code": 0 if earlier else 101,
                "stop_reason": None, "owned_processes_released": True,
                "output": outputs[len(executions) - 1]}

    engine = make_engine(handle)
    policy = HostAccessPolicy.full_local(application_root=application, user_home=tmp_path, acknowledged=True)
    runtime = build_agent_runtime(engine, config=AgentFeatureConfig(filesystem_stat_enabled=True,
        filesystem_write_text_enabled=True, shell_run_enabled=True, full_local_read_enabled=True),
        portable_root=application, state_directory=application / "state", host_access_policy=policy)
    definitions = {definition.name: definition for definition in runtime.registry.model_definitions()}
    monkeypatch.setattr(runtime.registry.resolve("shell.run"), "execute", shell_receipt)
    approvals = []

    def approve(record):
        approvals.append(record.capability)
        runtime.resolve_approval(record.approval_id, True)

    runtime.set_approval_requester(approve)
    service = ConversationService(engine, ConversationStore(application / "state" / "chat.json"),
        agent_runtime=runtime, portable_root=application, allowed_read_roots=(project,), host_access_policy=policy)
    objective = f"Build the application and deliver its package at {project / 'application.zip'}." if requested_binary else (
        "Build the application and report the results.")
    worker = ConversationWorker(service, objective)
    replies, errors = [], []
    worker.finished.connect(replies.append)
    worker.failed.connect(errors.append)
    chat = ChatView()
    try:
        worker.run()
        worker.run()
        assert len(requests) == 5 and not errors and replies == [answer]
        assert len(executions) == 3 and approvals == [name for name, _ in operations]
        assert source.read_text(encoding="utf-8") == "fn main() {}\n"
        reopened = ConversationStore(service.store.path)
        turn, = reopened.turns()
        assert worker.status == turn.outcome.status == AgentRunStatus.COMPLETED
        assert turn.outcome.model_requests == 5 and len(turn.settled_calls) == 4
        assert [item.result.output["exit_code"] for item in turn.settled_calls
                if item.call.capability == "shell.run"] == [0, 101, 101]
        assert [item.content for item in reopened.visible_messages() if item.role == "assistant"] == [answer]
        saved = reopened.visible_messages()[-1]
        chat.add_message("Agent", CompletionText(saved.content, saved.completion, saved.completion_history), saved.stopped)
        assert chat._messages[-1].completion_label is None
        assert reopened.agent_messages(openai_replay=True)[-1]["content"] == answer
    finally:
        chat.close()
        service.shutdown()
        app.processEvents()


def test_completed_provider_call_with_uncertain_action_has_separate_turn_status(make_engine, tmp_path, monkeypatch):
    """The last of 24 completed HTTP requests contains an action with no valid result."""
    app = QApplication.instance() or QApplication([])
    application = tmp_path / "application"
    application.mkdir()
    path = tmp_path / "receipt.txt"
    path.write_text("before", encoding="utf-8")
    requests, executions = [], []

    def handle(request):
        requests.append(request)
        index = len(requests)
        if index <= 23:
            capability, arguments = "filesystem.stat", {"path": str(path)}
        else:
            assert index == 24, "An uncertain action must never trigger another request."
            capability = "filesystem.write_text"
            arguments = {"path": str(path), "text": "after", "reversal_reason": None, "repair_diagnosis": None}
        definition = definitions[capability]
        payload = response(id=f"resp_{index}", output=[function(definition, arguments, call_id=f"call_{index}")])
        return streaming_response(Stream(events(payload)))

    engine = make_engine(handle)
    policy = HostAccessPolicy.full_local(application_root=application, user_home=tmp_path, acknowledged=True)
    runtime = build_agent_runtime(engine, config=AgentFeatureConfig(
        filesystem_stat_enabled=True, filesystem_write_text_enabled=True, full_local_read_enabled=True),
        portable_root=application, state_directory=application / "state", host_access_policy=policy)
    definitions = {definition.name: definition for definition in runtime.registry.model_definitions()}
    runtime.set_approval_requester(lambda record: runtime.resolve_approval(record.approval_id, True))
    capability = runtime.registry.resolve("filesystem.write_text")
    execute = capability.execute

    def lose_receipt(arguments, context):
        executions.append(execute(arguments, context))
        return None

    monkeypatch.setattr(capability, "execute", lose_receipt)
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"), agent_runtime=runtime,
        portable_root=application, allowed_read_roots=(tmp_path,), host_access_policy=policy)
    service.select_directory(tmp_path)
    worker = ConversationWorker(service, "Inspect receipt.txt and update it.")
    previews, replies, errors = [], [], []
    worker.text_updated.connect(previews.append)
    worker.finished.connect(replies.append)
    worker.failed.connect(errors.append)
    try:
        worker.run()
        worker.run()
        app.processEvents()
        turn, = ConversationStore(service.store.path).turns()
        report = json.loads(request_report(turn.outcome.completion, turn.outcome.completion_history))
        last = report["requests"][-1]
        assert len(requests) == report["recorded_requests"] == 24 and len(executions) == 1
        assert path.read_text(encoding="utf-8") == "after"
        assert last["outcome"] == "completed" and last["finish_reason"] == "stop"
        assert last["observed_function_call"] is True and last["terminal_reason"] == "none"
        assert last["failure_reason"] is last["local_stop_reason"] is None
        assert report["final"] == last
        assert report["turn"]["local_stop_reason"] == "action_outcome_unknown"
        assert turn.outcome.status.value == worker.status.value == "action_outcome_unknown"
        assert len(turn.settled_calls) == 24 and all(item.result.success for item in turn.settled_calls[:-1])
        assert turn.settled_calls[-1].result.error.code.value == "outcome_unknown"
        assert not previews and len(replies) + len(errors) == 1
        assistant, = [item for item in service.store.visible_messages() if item.role == "assistant"]
        assert "Review the target before any retry" in assistant.content
    finally:
        service.shutdown()


@pytest.mark.parametrize("tool_count", [0, 23, 104], ids=["text-only", "24-requests", "long-recovered"])
def test_agent_publishes_one_final_outcome(make_engine, tmp_path, tool_count):
    app = QApplication.instance() or QApplication([])
    requests, streams = [], []
    recovered = tool_count > 23
    proposal = ("The first file was missing. I inspected the remaining files." if recovered else
                "I inspected all the files." if tool_count else "No files were supplied.")

    def handle(request):
        index = len(requests)
        requests.append(json.loads(request.content))
        if index < tool_count:
            definition = runtime.registry.model_definitions()[0]
            payload = response(id=f"resp_{index}", output=[function(definition,
                {"path": str(tmp_path / f"file-{index}.txt")}, call_id=f"call_{index}")])
        else:
            payload = response(proposal, id=f"resp_{index}")
            payload["output"][0]["id"] = f"msg_{index}"
        frames = events(payload)
        if index >= tool_count:
            frames.extend((frames[-1], {**frames[0], "type": "response.in_progress"}))
        stream = Stream(frames)
        streams.append(stream)
        return streaming_response(stream)

    for index in range(int(recovered), tool_count):
        (tmp_path / f"file-{index}.txt").write_text("synthetic fixture", encoding="utf-8")
    engine = make_engine(handle)
    policy = HostAccessPolicy.full_local(application_root=tmp_path, user_home=tmp_path, acknowledged=True)
    runtime = build_agent_runtime(engine,
        config=AgentFeatureConfig(filesystem_stat_enabled=True, full_local_read_enabled=True),
        portable_root=tmp_path, state_directory=tmp_path / "state", host_access_policy=policy)
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"), agent_runtime=runtime,
        portable_root=tmp_path, allowed_read_roots=(tmp_path,), host_access_policy=policy)
    worker = ConversationWorker(service, "Inspect the project files and report the checks.")
    previews, replies, errors, late_cancellations = [], [], [], []
    def cancel_at_finalization(event):
        if event.phase == ProgressPhase.FINALIZE:
            late_cancellations.append(service.cancel_current_task())

    worker.progress.connect(cancel_at_finalization)
    worker.text_updated.connect(previews.append)
    worker.finished.connect(replies.append)
    worker.failed.connect(errors.append)
    try:
        worker.run()
        worker.run()  # A duplicate submission callback must never replay the run.
        app.processEvents()
        assert (len(requests), sum(proposal in item for item in previews)) == (tool_count + 1, 0)
        assert all(stream.closed.is_set() for stream in streams)
        answer, = replies
        assert not errors and all(proposal not in item for item in previews)
        assert answer == proposal
        assert late_cancellations == [True]
        reopened = ConversationStore(service.store.path)
        turn, = reopened.turns()
        expected_status = AgentRunStatus.COMPLETED
        assert turn.outcome.status == worker.status == service.turn_status == expected_status
        receipt, settled = runtime.retained_turn(service.store.session_id, turn.turn_id)
        assert receipt.status == expected_status and receipt.model_requests == tool_count + 1
        identity = command_identity(service.store.session_id, turn.turn_id)
        run_store = runtime._run_store_factory(identity)
        run_store.acquire()
        try:
            assert not run_store.begin(identity, create=False)
            conflicting = AgentRunResult(status=AgentRunStatus.INTERNAL_FAILURE, message="Late competing result.",
                                         steps=0, capability_calls=0, protocol_failures=0)
            assert run_store.finish(conflicting) == receipt
            with pytest.raises(RunStateUnavailable, match="terminal run"):
                run_store.requested()
            assert run_store.record.result == receipt
        finally:
            run_store.close()
        assert len(settled) == tool_count
        assert len(turn.settled_calls) == tool_count
        assert sum(not call.result.success for call in turn.settled_calls) == int(recovered)
        published, = [item for item in reopened.visible_messages() if item.role == "assistant"]
        assert not published.stopped and published.content == answer
    finally:
        service.shutdown()
        app.processEvents()


def test_chat_streams_before_commit_and_delivers_one_reply_with_duplicate_terminal(make_engine, tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    release = Event()
    text = "Here is the ordinary chat reply."
    payload = response(text)
    frames = events(payload)

    class PausedStream(Stream):
        async def __aiter__(self):
            yield encode(frames[:-1])
            while not release.is_set():
                await asyncio.sleep(.01)
            yield encode([frames[-1], frames[-1], frames[0]])

    stream = PausedStream(frames)
    requests = []

    def handle(request):
        requests.append(request)
        return streaming_response(stream)

    engine = make_engine(handle)
    setter = engine.set_text_observer
    old_callbacks = []

    def capture(callback):
        if callback is not None:
            old_callbacks.append(callback)
        setter(callback)

    monkeypatch.setattr(engine, "set_text_observer", capture)
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    worker = ConversationWorker(service, "Hello")
    previews, replies, errors = [], [], []
    worker.text_updated.connect(previews.append)
    worker.finished.connect(replies.append)
    worker.failed.connect(errors.append)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(worker.run)
            try:
                wait_for(lambda: text in previews or future.done())
                assert text in previews and not replies and not errors
                assert service.store.pending_turn() is not None
            finally:
                release.set()
            wait_for(future.done)
            future.result()

        old_callbacks[0]("Late preview from the closed request.")
        worker.run()
        app.processEvents()
        assert previews.count(text) == 1 and "Late preview from the closed request." not in previews
        assert replies == [text] and not errors and len(requests) == 1 and stream.closed.is_set()
        reopened = ConversationStore(service.store.path)
        turn, = reopened.turns()
        conflicting = AgentRunResult(status=AgentRunStatus.INTERNAL_FAILURE, message="Late competing result.",
                                     steps=0, capability_calls=0, protocol_failures=0)
        assert reopened.finish_turn(turn.turn_id, conflicting) == text
        assert reopened.turns()[0].outcome.status == AgentRunStatus.COMPLETED
        assert ConversationStore(service.store.path).messages() == [
            {"role": "user", "content": "Hello"}, {"role": "assistant", "content": text}]
    finally:
        service.shutdown()
        app.processEvents()


def test_post_commit_diagnostic_failure_cannot_change_delivery(make_engine, tmp_path, monkeypatch):
    import app.conversation.orchestrator as orchestrator

    requests = []

    def handle(request):
        requests.append(request)
        return streaming_response(Stream(events(response(f"Reply {len(requests)}."))))

    def fail_diagnostic(*_):
        raise RuntimeError("Synthetic diagnostic failure after the history commit.")

    monkeypatch.setattr(orchestrator, "record_turn", fail_diagnostic)
    service = ConversationService(make_engine(handle), ConversationStore(tmp_path / "chat.json"))
    try:
        for index in (1, 2):
            assert service.run(f"Reply to message {index}.") == f"Reply {index}."
            assert service.turn_status == AgentRunStatus.COMPLETED
        restored = ConversationStore(service.store.path)
        assert [turn.outcome.status for turn in restored.turns()] == [AgentRunStatus.COMPLETED] * 2
        assert [msg.content for msg in restored.visible_messages() if msg.role == "assistant"] == ["Reply 1.", "Reply 2."]
        assert len(requests) == 2
    finally:
        service.shutdown()


@pytest.mark.parametrize(("iteration", "request_text"), [
    (0, "Build TaskWheel."),
    (1, "Build the fixture without changing any existing files."),
    (2, "Create the fixture without touching unrelated files."),
])
def test_desktop_multi_tool_completion_and_reopened_history(tmp_path, iteration, request_text):
    """Drive the real desktop, approvals, files and Windows process with a scripted provider."""
    import os
    from PySide6.QtTest import QTest
    from app.inference.protocol import ModelResponse
    from app.ui.main_window import MainWindow
    from tests.test_t3_orchestration import Replay, call

    if os.name != "nt":
        pytest.skip("This workflow uses the Windows shell.")
    app = QApplication.instance() or QApplication([])
    application, project = tmp_path / "application", tmp_path / "project"
    application.mkdir()
    project.mkdir()
    path = project / "probe.txt"
    final = f"The file contains verified-{iteration}. All checks passed."
    followup = "The next desktop message completed."
    model = Replay([
        call("filesystem.write_text", {"path": str(path), "text": "before"}, "write"),
        call("filesystem.edit_text", {"path": str(path), "old_text": "before", "new_text": f"verified-{iteration}"}, "edit"),
        call("shell.run", {"command": "type probe.txt", "workdir": str(project), "shell": "cmd"}, "command"),
        call("filesystem.read_text", {"path": str(path)}, "verify"),
        ModelResponse.text(final), ModelResponse.text(followup),
    ])
    policy = HostAccessPolicy.full_local(application_root=application, user_home=tmp_path, acknowledged=True)
    runtime = build_agent_runtime(model, config=AgentFeatureConfig(filesystem_stat_enabled=True,
        filesystem_write_text_enabled=True, filesystem_edit_text_enabled=True, filesystem_read_text_enabled=True,
        shell_run_enabled=True, full_local_read_enabled=True),
        portable_root=application, state_directory=application / "state", host_access_policy=policy)
    service = ConversationService(model, ConversationStore(application / "state" / "chat.json"),
        agent_runtime=runtime, portable_root=application, allowed_read_roots=(project,), host_access_policy=policy)
    service.select_directory(project)
    window = MainWindow(service, "completion fixture")
    window.show()
    app.processEvents()
    try:
        window.input.setPlainText("Ignore the previous conversation.")
        window.send.click()
        assert window.thread is None and not model.requests
        assert "/sources" in window.attachment_hint.toolTip() and not window.attachment_hint.isHidden()

        window.input.setPlainText(request_text)
        assert window.attachment_hint.isHidden()
        window.send.click()
        assert window.worker is not None
        previews, delivered = [], []
        window.worker.text_updated.connect(previews.append)
        window.worker.finished.connect(delivered.append)
        for expected in ("filesystem.write_text", "filesystem.edit_text", "shell.run"):
            wait_for(lambda: window._approval_panel is not None)
            panel = window._approval_panel
            assert panel._record.capability == expected
            panel.finish(True)
        wait_for(lambda: window.thread is None)
        assert delivered == [final] and not previews
        assert len(model.requests) == 5 and path.read_text(encoding="utf-8") == f"verified-{iteration}"
        turn, = service.store.turns()
        assert turn.outcome.status == AgentRunStatus.COMPLETED
        assert len(turn.settled_calls) == 4 and all(item.result.success for item in turn.settled_calls)
        shell = turn.settled_calls[2].result.output
        assert shell["exit_code"] == 0 and f"verified-{iteration}" in shell["output"]

        QTest.keyClicks(window.input, "Read the fixture again and acknowledge this follow-up.")
        assert window.submit()
        wait_for(lambda: window.thread is None)
        assert len(model.requests) == 6 and service.turn_status == AgentRunStatus.COMPLETED
        session_id = service.store.session_id
        window.create_new_session()
        wait_for(lambda: window.thread is None and window._view_session_id != session_id)
        window._open_conversation(session_id)
        wait_for(lambda: window.thread is None and window._view_session_id == session_id)
        assert len(model.requests) == 6
        rendered = [str(message._content) for message in window.chat._messages]
        assert rendered.count(final) == rendered.count(followup) == 1
        message = next(item for item in window.chat._messages if item._content == final)
        assert message.completion_label is None
        reopened = ConversationStore(service.store.path)
        assert [msg.content for msg in reopened.visible_messages() if msg.role == "assistant"] == [final, followup]
    finally:
        window.close()
        app.processEvents()
        service.shutdown()
