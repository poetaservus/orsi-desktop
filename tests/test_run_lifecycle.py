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
from app.orchestration.store import RunStateUnavailable, command_identity
from app.runtime.semantic_progress import ProgressPhase
from app.security.host_access import HostAccessPolicy
from app.settings.agent import AgentFeatureConfig
from app.ui.worker import ConversationWorker
from tests.test_openai_phase1 import response
from tests.test_attachment_composer import wait_for
from tests.test_openai_streaming import Stream, encode, events, make_engine, streaming_response
from tests.test_openai_tools import function


@pytest.mark.parametrize(("tool_count", "verified"), [(0, False), (104, False), (104, True)],
                         ids=["unsupported", "long-unsupported", "long-recovered"])
def test_agent_publishes_one_final_outcome(make_engine, tmp_path, tool_count, verified):
    app = QApplication.instance() or QApplication([])
    requests, streams = [], []
    proposal = "The first file was missing. I inspected the remaining files." if verified else (
        "Tests completed. All checks passed.")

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

    for index in range(1 if verified else 0, tool_count):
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
    if verified:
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
        if verified:
            assert answer == proposal
            assert late_cancellations == [True]
        else:
            assert "**Verification limits**" in answer
        reopened = ConversationStore(service.store.path)
        turn, = reopened.turns()
        expected_status = AgentRunStatus.COMPLETED if verified else AgentRunStatus.INCOMPLETE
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
        assert sum(not call.result.success for call in turn.settled_calls) == int(verified)
        expected_claims = set() if verified else {"completed_tests", "passed_checks"}
        assert set(turn.outcome.completion.unverified_claims) == expected_claims
        published, = [item for item in reopened.visible_messages() if item.role == "assistant"]
        assert published.stopped is not verified and published.content == answer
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
