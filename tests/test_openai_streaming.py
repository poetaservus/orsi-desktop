"""Real async SDK/SSE coverage for stream completion, Stop and retry ownership."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from threading import Event
from time import monotonic

import httpx
import openai
import pytest

from app.agent.contracts import AgentRunStatus
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.inference.cloud_backend import CloudErrorCode, CloudInferenceError
from app.inference.completion import CompletionMetadata, CompletionText, IncompleteResponseError
from app.inference.openai_backend import OpenAIResponsesInferenceEngine
from app.inference.protocol import ModelResponseKind
from app.runtime.cancellation import CancellationSource
from app.settings.agent import AgentRuntimeLimits
from tests.test_agent_runtime import build_runtime, run
from tests.test_cloud_inference import capability_definition
from tests.test_openai_phase1 import config, response, sse_response
from tests.test_openai_tools import function

MESSAGES = [{"role": "user", "content": "Synthetic streaming probe."}]


def events(payload=None, *, terminal=True):
    payload = payload or response()
    values = [{"type": "response.created", "response": {**payload, "status": "in_progress", "output": []}}]
    for index, item in enumerate(payload["output"]):
        staged = {**item, "status": "in_progress"}
        if item["type"] == "message":
            staged["content"] = []
        elif item["type"] == "function_call":
            staged["arguments"] = ""
        values.append({"type": "response.output_item.added", "output_index": index, "item": staged})
        if item["type"] == "message":
            for part_index, part in enumerate(item["content"]):
                field = "text" if part["type"] == "output_text" else "refusal"
                values.append({"type": "response.content_part.added", "output_index": index,
                    "content_index": part_index, "item_id": item["id"], "part": {**part, field: ""}})
                values.append({"type": "response." + part["type"] + ".delta", "output_index": index,
                    "content_index": part_index, "item_id": item["id"], "delta": part[field], "logprobs": []})
        elif item["type"] == "function_call":
            values.append({"type": "response.function_call_arguments.delta", "output_index": index,
                "item_id": item["id"], "delta": item["arguments"]})
        elif item["type"] == "reasoning":
            values.append({"type": "response.reasoning_summary_text.delta", "output_index": index,
                "item_id": item["id"], "summary_index": 0, "delta": "private-reasoning-summary"})
        values.append({"type": "response.output_item.done", "output_index": index, "item": item})
    if terminal:
        values.append({"type": "response." + payload["status"], "response": payload})
    return [{**value, "sequence_number": sequence} for sequence, value in enumerate(values)]


def encode(values):
    return b"".join(("data: " + json.dumps(value) + "\n\n").encode() for value in values)


class Stream(httpx.AsyncByteStream):
    def __init__(self, values, *, hold=False, failure=None):
        self.values, self.hold, self.failure = values, hold, failure
        self.waiting, self.closed = Event(), Event()

    async def __aiter__(self):
        for value in self.values:
            yield encode([value])
        self.waiting.set()
        if self.failure:
            raise self.failure("private-stream-failure")
        if self.hold:
            await asyncio.Future()

    async def aclose(self):
        self.closed.set()


@pytest.fixture
def make_engine(monkeypatch):
    owned = []
    real_http = openai.DefaultAsyncHttpxClient
    def make(handler, **settings):
        def http_factory(**kwargs):
            return real_http(transport=httpx.MockTransport(handler), **kwargs)
        monkeypatch.setattr(openai, "DefaultAsyncHttpxClient", http_factory)
        engine = OpenAIResponsesInferenceEngine(config(**settings), api_key="fake-never-live")
        owned.append(engine)
        return engine
    yield make
    for engine in owned:
        engine.close()


def streaming_response(stream):
    return httpx.Response(200, stream=stream, headers={"content-type": "text/event-stream"})


def early_provider_error(code="server_error"):
    created = events()[0]
    progress = {"type": "response.in_progress", "sequence_number": 1, "response": created["response"]}
    return [created, progress, {"error": {"code": code, "message": "private-provider-message",
                                        "param": "private-param"}}]


def test_text_preview_precedes_terminal_and_final_usage_and_replay_survive(make_engine):
    payload = response("visible answer", output=[{"type": "reasoning", "id": "rs_test",
        "summary": [], "encrypted_content": "private-cipher"}, *response("visible answer")["output"]])
    stream = Stream(events(payload))
    engine = make_engine(lambda request: streaming_response(stream))
    previews = []
    engine.set_text_observer(previews.append)
    answer = engine.respond(MESSAGES)
    assert answer == "visible answer" and previews[0] == "" and previews[-1] == answer
    assert "private" not in "".join(previews)
    assert answer.completion.usage.total_tokens == 22
    assert answer.openai_response.items()[0]["encrypted_content"] == "private-cipher"
    assert stream.closed.is_set()


@pytest.mark.parametrize("failure", [None, httpx.ReadError, httpx.ReadTimeout])
def test_interrupted_stream_keeps_text_with_unknown_usage_and_never_retries(make_engine, failure, caplog):
    stream = Stream(events(response("partial  "), terminal=False), failure=failure)
    requests = []
    def handle(request):
        requests.append(request)
        return streaming_response(stream)
    engine = make_engine(handle, max_retries=3)
    with pytest.raises(IncompleteResponseError) as caught:
        engine.respond(MESSAGES)
    assert caught.value.partial_text == "partial  "
    assert caught.value.completion.interrupted and caught.value.completion.usage.total_tokens is None
    expected = {None: "stream_ended", httpx.ReadError: "stream_connection", httpx.ReadTimeout: "stream_timeout"}[failure]
    assert caught.value.completion.failure_reason == expected
    assert caught.value.completion.failure_message == str(caught.value)
    assert f"reason={expected}" in caplog.text
    assert len(requests) == 1 and stream.closed.is_set()
    assert "private-stream-failure" not in str(caught.value) + caplog.text


@pytest.mark.parametrize("mutation", ["sequence", "identity", "item", "delta", "unknown", "json"])
def test_invalid_stream_never_accepts_its_terminal(make_engine, mutation, caplog):
    values = events()
    if mutation == "sequence":
        values[-1]["sequence_number"] += 1
    elif mutation == "identity":
        values[-1]["response"]["id"] = "wrong"
    elif mutation == "item":
        values[-1]["response"]["output"][0]["id"] = "wrong"
    elif mutation == "delta":
        values[3]["item_id"] = "wrong"
    elif mutation == "unknown":
        values[3]["type"] = "private-unrecognized-event"
    body = encode(values) if mutation != "json" else encode(values[:4]) + b"data: {broken-private\n\n"
    engine = make_engine(lambda request: httpx.Response(200, content=body,
        headers={"content-type": "text/event-stream"}))
    with pytest.raises(IncompleteResponseError) as caught:
        engine.respond(MESSAGES)
    assert caught.value.completion.incomplete and "private" not in str(caught.value)
    expected = {"sequence": "invalid_sequence", "identity": "invalid_terminal",
        "item": "unknown_completed_item", "delta": "invalid_text",
        "unknown": "unsupported_event", "json": "invalid_stream"}[mutation]
    assert caught.value.completion.failure_reason == expected
    assert f"reason={expected}" in caplog.text
    assert "private-unrecognized-event" not in caplog.text and "broken-private" not in caplog.text


def test_tool_arguments_are_private_and_incomplete_calls_cannot_execute(make_engine):
    definition = capability_definition()
    payload = response(output=[function(definition, {"path": "private-tool-path"})])
    stream = Stream(events(payload, terminal=False))
    engine = make_engine(lambda request: streaming_response(stream), max_retries=3)
    previews = []
    engine.set_text_observer(previews.append)
    result = engine.respond_with_capabilities(MESSAGES, (definition,))
    assert result.kind == ModelResponseKind.PROTOCOL_FAILURE and not result.capability_calls
    assert result.openai_response is None and result.completion.incomplete
    assert "private-tool-path" not in "".join(previews)


def test_tool_call_waits_for_terminal_before_runtime_execution(make_engine, tmp_path):
    # Feed complete arguments and item.done, then hold the socket before the terminal.
    engine = make_engine(lambda request: streaming_response(stream))
    runtime, _, capability, _, _ = build_runtime(tmp_path, [], model=engine)
    definition = runtime.registry.model_definitions()[0]
    stream = Stream(events(response(output=[function(definition, {"value": "hello"})]), terminal=False), hold=True)
    source = CancellationSource()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run, runtime, tmp_path, cancellation=source.token)
        try:
            assert stream.waiting.wait(3)
            assert capability.values == []
        finally:
            source.cancel("Stop")
            engine.cancel_current_request()
        result = future.result(timeout=3)
    assert result.status == AgentRunStatus.CANCELLED and capability.values == []
    assert stream.closed.is_set()
    runtime.shutdown()


@pytest.mark.parametrize("failed_streams", [1, 2], ids=["stream-retry", "terminal-recovery"])
def test_early_provider_error_resumes_the_reply_without_reexecuting_settled_tools(
        make_engine, tmp_path, caplog, failed_streams):
    requests, streams = [], []
    finished = response("Finished the task.", id="resp_recovered")

    def handle(request):
        requests.append(json.loads(request.content))
        if not requests[-1]["stream"]:
            assert not replies
            return httpx.Response(200, json=finished)
        stream = Stream(replies.pop(0))
        streams.append(stream)
        return streaming_response(stream)

    engine = make_engine(handle)
    runtime, _, capability, _, _ = build_runtime(tmp_path, [], model=engine)
    definition = runtime.registry.model_definitions()[0]
    replies = [
        events(response(id="resp_first", output=[function(definition, {"value": "first"}, call_id="call_first")])),
        events(response(id="resp_second", output=[function(definition, {"value": "second"}, call_id="call_second")])),
        *(early_provider_error() for _ in range(failed_streams)),
    ]
    if failed_streams == 1:
        replies.append(events(finished))
    try:
        result = run(runtime, tmp_path)
        assert result.status == AgentRunStatus.COMPLETED and result.assistant_text == "Finished the task."
        assert capability.values == ["first", "second"] and result.capability_calls == 2
        assert len(requests) == 3 + failed_streams and requests[2] == requests[3]
        assert requests[-1] == {**requests[2], "stream": failed_streams == 1}
        assert [item["call_id"] for item in requests[-1]["input"] if item.get("type") == "function_call_output"] == [
            "call_first", "call_second"]
        assert [entry.request_metrics.attempts for entry in result.completion_history] == [1, 1, 1 + failed_streams]
        assert result.completion.usage.total_tokens == 22
        assert "code=server_error" in caplog.text and "private-provider-message" not in caplog.text
        assert all(stream.closed.is_set() for stream in streams)
    finally:
        runtime.shutdown()


@pytest.mark.parametrize("terminal_outcome", ["completed", "unfinished-call", "http-error"])
def test_unknown_early_event_requests_one_complete_reply_from_settled_context(
        make_engine, tmp_path, caplog, terminal_outcome):
    requests, streams = [], []

    def handle(request):
        requests.append(json.loads(request.content))
        if not requests[-1]["stream"]:
            if terminal_outcome == "http-error":
                return httpx.Response(500, json={"error": {"code": "server_error"}})
            return httpx.Response(200, json=terminal)
        stream = Stream(replies.pop(0))
        streams.append(stream)
        return streaming_response(stream)

    engine = make_engine(handle, max_retries=3)
    runtime, _, capability, _, _ = build_runtime(tmp_path, [], model=engine)
    definition = runtime.registry.model_definitions()[0]
    terminal = response(id="resp_terminal", output=[function(definition, {"value": "replacement"},
                        call_id="call_replacement")])
    if terminal_outcome == "unfinished-call":
        terminal["output"][0]["status"] = "in_progress"
    replies = [
        events(response(id="resp_first", output=[function(definition, {"value": "previous"}, call_id="call_previous")])),
        [*early_provider_error()[:2], {"type": "response.private-future-event", "sequence_number": 2,
                                      "private": "DISCARDED_PROVIDER_PAYLOAD"}],
        events(response("Finished the task.", id="resp_finished")),
    ]

    try:
        result = run(runtime, tmp_path)
        terminal_valid = terminal_outcome == "completed"
        expected = AgentRunStatus.COMPLETED if terminal_valid else AgentRunStatus.INCOMPLETE
        assert result.status == expected
        assert capability.values == (["previous", "replacement"] if terminal_valid else ["previous"])
        assert len(requests) == (4 if terminal_valid else 3)
        assert requests[2] == {**requests[1], "stream": False}
        assert [item["call_id"] for item in requests[2]["input"]
                if item.get("type") == "function_call_output"] == ["call_previous"]
        assert "DISCARDED_PROVIDER_PAYLOAD" not in json.dumps(requests[2])
        assert "DISCARDED_PROVIDER_PAYLOAD" not in caplog.text and "response.private-future-event" not in caplog.text
        assert "unsupported_event" in caplog.text and "event_fingerprint" in caplog.text
        assert result.completion_history[1].request_metrics.attempts == 2
        assert all(stream.closed.is_set() for stream in streams)
    finally:
        runtime.shutdown()


@pytest.mark.parametrize("stage", ["known-provider-tool", "invalid-sequence", "after-output"])
def test_early_event_recovery_rejects_unapproved_or_already_started_streams(make_engine, stage):
    values = early_provider_error()[:2]
    if stage == "after-output":
        values = events(response("Partial answer."), terminal=False)
    values.append({"type": ("response.web_search_call.in_progress" if stage == "known-provider-tool"
                            else "response.private-future-event"),
                   "sequence_number": len(values) + int(stage == "invalid-sequence")})
    attempts = []

    def handle(request):
        attempts.append(request)
        return streaming_response(Stream(values))

    result = make_engine(handle).respond_with_capabilities(MESSAGES, (capability_definition(),))
    assert result.completion.failure_reason == ("invalid_sequence" if stage == "invalid-sequence" else "unsupported_event")
    assert result.completion.incomplete and not result.capability_calls and len(attempts) == 1


@pytest.mark.parametrize("failure_frame", ["sdk_envelope", "response.failed"])
def test_provider_error_during_tool_arguments_recovers_from_settled_calls(make_engine, tmp_path, failure_frame):
    requests, streams = [], []

    def handle(request):
        requests.append(json.loads(request.content))
        stream = Stream(replies.pop(0))
        streams.append(stream)
        return streaming_response(stream)

    engine = make_engine(handle)
    runtime, _, capability, _, _ = build_runtime(tmp_path, [], model=engine)
    definition = runtime.registry.model_definitions()[0]

    def proposed(value, identity):
        return response(id="resp_" + identity, output=[function(definition, {"value": value}, call_id=identity)])

    failed = proposed("DISCARDED TOOL ARGUMENTS", "call_vanished")
    if failure_frame == "sdk_envelope":
        failed["output"][:0] = response("DISCARDED COMMENTARY")["output"]
    frames = events(failed, terminal=False)[:-1]  # End at arguments.delta, before item.done.
    if failure_frame == "sdk_envelope":
        frames.append(early_provider_error()[-1])
    else:
        frames.append({"type": failure_frame, "sequence_number": len(frames), "response": {
            **failed, "status": "failed", "error": {"code": "server_error", "message": "private provider text"},
        }})
    replies = [events(proposed("already executed", "call_settled")), frames,
               events(proposed("small replacement", "call_replacement")),
               events(response("Finished the task.", id="resp_finished"))]

    try:
        result = run(runtime, tmp_path)
        assert result.status == AgentRunStatus.COMPLETED and result.assistant_text == "Finished the task."
        assert result.output_repairs == 1 and result.capability_calls == 2
        assert capability.values == ["already executed", "small replacement"]
        assert len(requests) == 4 and not replies
        assert requests[1]["parallel_tool_calls"] is True and requests[2]["parallel_tool_calls"] is False
        assert requests[1]["model"] == requests[2]["model"]
        assert requests[1]["max_output_tokens"] == requests[2]["max_output_tokens"]
        assert "DISCARDED TOOL ARGUMENTS" not in json.dumps(requests[2]["input"])
        assert "DISCARDED COMMENTARY" not in json.dumps(requests[2]["input"])
        assert [item["call_id"] for item in requests[2]["input"]
                if item.get("type") == "function_call_output"] == ["call_settled"]
        assert result.completion_history[1].failure_reason == "provider_unavailable"
        assert result.completion_history[1].observed_function_call is True
        assert all(stream.closed.is_set() for stream in streams)
    finally:
        runtime.shutdown()


def test_failed_http_continuation_retains_the_attempt_and_settled_tool(make_engine, tmp_path, caplog):
    calls = []

    def handle(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return sse_response(response(output=[function(definition, {"value": "settled"})]))
        return httpx.Response(500, json={"error": {"code": "server_error", "message": "private-http-error"}})

    engine = make_engine(handle)
    runtime, _, capability, _, _ = build_runtime(tmp_path, [], model=engine)
    definition = runtime.registry.model_definitions()[0]
    try:
        result = run(runtime, tmp_path)
        assert result.status == AgentRunStatus.MODEL_UNAVAILABLE and capability.values == ["settled"]
        assert len(result.settled_calls) == 1 and len(calls) == 2
        assert [entry.request_metrics.outcome for entry in result.completion_history] == ["completed", "error"]
        assert result.completion.request_metrics.attempts == 1 and result.completion.failure_reason == "provider_unavailable"
        assert '"http_status": 500' in caplog.text
        assert "private-http-error" not in result.message + caplog.text
    finally:
        runtime.shutdown()


@pytest.mark.parametrize("stage", ["headers", "body", "backoff", "stream_retry"])
def test_stop_interrupts_pending_io_or_retry_delay_and_next_request_works(make_engine, stage):
    waiting = Event()
    stream = (Stream(early_provider_error()) if stage == "stream_retry"
              else Stream(events(response("partial"), terminal=False), hold=True))
    calls = []
    async def handle(request):
        calls.append(request)
        if len(calls) > 1:
            return sse_response(response("next response"))
        if stage == "headers":
            waiting.set()
            await asyncio.Future()
        if stage == "backoff":
            waiting.set()
            return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded"}}, headers={"retry-after": "30"})
        return streaming_response(stream)
    engine = make_engine(handle, max_retries=2)
    if stage == "stream_retry":
        engine.set_activity_observer(lambda text: waiting.set() if text == "Retrying the cloud response…" else None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(engine.respond, MESSAGES)
        try:
            assert (stream.waiting if stage == "body" else waiting).wait(3)
        finally:
            started = monotonic()
            engine.cancel_current_request()
            engine.cancel_current_request()
        with pytest.raises(IncompleteResponseError) as caught:
            future.result(timeout=2)
    assert monotonic() - started < 2
    assert caught.value.completion.finish_reason == "cancelled"
    assert caught.value.partial_text == ("partial" if stage == "body" else None)
    assert len(calls) == 1
    if stage in {"body", "stream_retry"}:
        assert stream.closed.is_set()
    assert engine.respond(MESSAGES) == "next response"
    runner, client = engine._runner, engine._client
    engine.close()
    assert client.is_closed() and not runner._thread.is_alive()


@pytest.mark.parametrize("operation", ["close", "key"])
def test_shutdown_and_key_replacement_release_active_request_and_owned_thread(make_engine, operation):
    stream = Stream(events(terminal=False), hold=True)
    engine = make_engine(lambda request: streaming_response(stream))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(engine.respond, MESSAGES)
        assert stream.waiting.wait(3)
        runner, client = engine._runner, engine._client
        if operation == "close":
            engine.close()
        else:
            engine.set_api_key("replacement-fake")
        with pytest.raises(IncompleteResponseError):
            future.result(timeout=2)
    assert stream.closed.is_set() and client.is_closed() and not runner._thread.is_alive()


@pytest.mark.parametrize("status,code,expected_calls", [
    (429, "rate_limit_exceeded", 3), (500, "server_error", 3),
    (429, "insufficient_quota", 1), (401, "invalid_api_key", 1), (400, "invalid_parameter", 1),
])
def test_sdk_owns_pre_stream_retries_and_does_not_retry_permanent_errors(make_engine, status, code, expected_calls):
    calls = []
    def handle(request):
        calls.append(request)
        return httpx.Response(status, json={"error": {"code": code, "message": "private-error"}},
                              headers={"retry-after-ms": "1"})
    engine = make_engine(handle, max_retries=2)
    with pytest.raises(CloudInferenceError) as caught:
        engine.respond(MESSAGES)
    assert len(calls) == expected_calls and "private-error" not in str(caught.value)
    assert all(json.loads(request.content)["model"] == "gpt-6-luna" for request in calls)


def test_whole_request_deadline_also_bounds_retry_after_delay(make_engine):
    calls = []
    def handle(request):
        calls.append(request)
        return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded"}}, headers={"retry-after": "30"})
    engine = make_engine(handle, max_retries=5, timeout_seconds=5)
    started = monotonic()
    with pytest.raises(CloudInferenceError) as caught:
        engine.respond(MESSAGES)
    assert caught.value.code == CloudErrorCode.TIMEOUT and len(calls) == 1
    assert 4.5 < monotonic() - started < 7


def test_chat_stop_preserves_partial_text_and_clears_preview_observer(make_engine, tmp_path):
    stream = Stream(events(response("partial text  "), terminal=False), hold=True)
    engine = make_engine(lambda request: streaming_response(stream))
    store = ConversationStore(tmp_path / "conversation.json")
    service = ConversationService(engine, store)
    previews = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(service.run, "Synthetic chat probe", text_observer=previews.append)
        try:
            assert stream.waiting.wait(3)
        finally:
            service.cancel_current_task()
        with pytest.raises(IncompleteResponseError) as caught:
            future.result(timeout=2)
    assert caught.value.partial_text == "partial text  " and previews[-1] == "partial text  "
    assert engine._text_observer is None
    assert store.messages()[-1]["content"] == "partial text  "
    assert store._conversation.turns[-1].outcome.status == AgentRunStatus.CANCELLED
    reopened = ConversationStore(tmp_path / "conversation.json")
    assert reopened._conversation.messages[-1].completion.finish_reason == "cancelled"


def test_overall_agent_deadline_preserves_timeout_status_and_partial_text(make_engine, tmp_path):
    stream = Stream(events(response("partial"), terminal=False), hold=True)
    engine = make_engine(lambda request: streaming_response(stream))
    runtime, _, capability, _, _ = build_runtime(tmp_path, [], model=engine,
        limits=AgentRuntimeLimits(overall_timeout_seconds=5))
    # Expire the task clock after the mock stream has delivered its partial text.
    runtime._clock = lambda: 6.0 if stream.waiting.is_set() else 0.0
    try:
        result = run(runtime, tmp_path)
        assert stream.waiting.is_set()
        assert result.status == AgentRunStatus.TIMED_OUT and result.partial_text == "partial"
        assert result.completion.interrupted and stream.closed.is_set() and capability.values == []
    finally:
        runtime.shutdown()


def test_disconnect_before_created_event_is_incomplete_not_safe_to_fallback(make_engine):
    stream = Stream([], failure=httpx.ReadError)
    engine = make_engine(lambda request: streaming_response(stream), max_retries=3)
    with pytest.raises(IncompleteResponseError) as caught:
        engine.respond(MESSAGES)
    assert caught.value.completion.incomplete and stream.closed.is_set()
    assert caught.value.completion.failure_reason == "stream_connection"


@pytest.mark.parametrize("partial", [False, True])
def test_stream_failure_reason_survives_runtime_store_and_chat_worker(make_engine, tmp_path, partial, caplog):
    from app.ui.worker import ConversationWorker
    from app.ui.chat import ChatView
    from PySide6.QtWidgets import QApplication
    from tests.test_phase8_filesystem_stat import build_service
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    engine = make_engine(lambda request: streaming_response(stream), max_retries=3)
    service, runtime, store, _ = build_service(tmp_path, engine)
    definition = runtime.registry.model_definitions()[0]
    payload = response("partial answer") if partial else response(output=[function(definition, {"path": "private-arguments"})])
    stream = Stream(events(payload, terminal=False), failure=httpx.ReadError)
    worker = ConversationWorker(service, "Synthetic stream failure")
    received = []
    worker.finished.connect(received.append)
    worker.failed.connect(received.append)
    chat = ChatView()
    try:
        worker.run()
        assert len(received) == 1 and received[0].completion.failure_reason == "stream_connection"
        chat.add_message("Agent", received[0])
        label = chat._messages[-1].completion_label
        assert "connection was interrupted" in label.text() + str(received[0])
        assert "stream_connection" in label.toolTip()
        reopened = ConversationStore(store.path)
        outcome = reopened._conversation.turns[-1].outcome
        assert outcome.capability_calls == 0 and reopened._conversation.turns[-1].settled_calls == []
        assert outcome.completion.failure_reason == "stream_connection"
        assert "connection was interrupted" in outcome.message
        assert ("incomplete tool generation was not executed" in outcome.message) is (not partial)
        assert outcome.completion.observed_function_call is (not partial)
        assert outcome.completion.request_phase == 'reply'
        saved = reopened._conversation.messages[-1]
        chat.add_message("Agent", CompletionText(saved.content, saved.completion))
        assert "connection was interrupted" in chat._messages[-1].completion_label.text() + saved.content
        assert "private-arguments" not in caplog.text
    finally:
        chat.close()
        service.shutdown()
        app.processEvents()


def test_failure_reason_rejects_provider_controlled_text_and_accepts_legacy_metadata():
    from pydantic import ValidationError
    assert CompletionMetadata.model_validate({"finish_reason": "error", "interrupted": True}).failure_reason is None
    with pytest.raises(ValidationError):
        CompletionMetadata(failure_reason="private-provider-error-body")


def test_failed_provider_terminal_with_partial_text_has_distinct_safe_reason(make_engine, caplog):
    payload = response("partial text", status="failed", error={"code": "private-code", "message": "private-provider-body"})
    engine = make_engine(lambda request: streaming_response(Stream(events(payload))))
    with pytest.raises(IncompleteResponseError) as caught:
        engine.respond(MESSAGES)
    assert caught.value.partial_text == "partial text"
    assert caught.value.completion.failure_reason == "provider_failed"
    assert "provider reported a failed response" in str(caught.value)
    assert "private-code" not in caplog.text and "private-provider-body" not in caplog.text


@pytest.mark.parametrize("code,expected", [
    ("rate_limit_exceeded", "provider_rate_limit"),
    ("insufficient_quota", "provider_quota"),
    ("context_length_exceeded", "provider_context_overflow"),
    ("server_error", "provider_unavailable"),
    ("private-unknown-code", "provider_stream_error"),
    ({"private": "invalid-code-type"}, "provider_stream_error"),
])
@pytest.mark.parametrize("tools", [False, True])
def test_sdk_error_envelope_after_two_events_is_not_misreported_as_decoding_failure(make_engine, code, expected, tools, caplog):
    # The pinned SDK consumes this error before yielding a typed event to Orsi.
    streams = []

    def handle(request):
        if not json.loads(request.content)["stream"]:
            assert code == "server_error" and len(streams) == 2
            return httpx.Response(200, json=response(status="failed", output=[], usage=None,
                error={"code": code, "message": "private-terminal-body"}))
        stream = Stream(early_provider_error(code))
        streams.append(stream)
        return streaming_response(stream)

    engine = make_engine(handle, max_retries=3)
    if tools:
        result = engine.respond_with_capabilities(MESSAGES, (capability_definition(),))
        completion = result.completion
        assert result.kind == ModelResponseKind.PROTOCOL_FAILURE and not result.capability_calls
    else:
        with pytest.raises(IncompleteResponseError) as caught:
            engine.respond(MESSAGES)
        completion = caught.value.completion
        assert "private" not in str(caught.value)
    assert completion.failure_reason == expected and completion.finish_reason == "error"
    assert completion.interrupted and completion.usage.total_tokens is None
    assert f"category={expected}" in caplog.text and '"events": 2' in caplog.text and '"sequence": 1' in caplog.text
    assert "private-provider-message" not in caplog.text and "private-param" not in caplog.text
    assert not any(part in caplog.text for part in ("private-unknown-code", "invalid-code-type", "private-terminal-body"))
    assert completion.request_metrics.attempts == (3 if code == "server_error" else 1)
    assert len(streams) == (2 if code == "server_error" else 1)
    assert all(stream.closed.is_set() for stream in streams)


@pytest.mark.parametrize("output", ["text", "function_call", "reasoning", "snapshot", "no_creation"])
def test_provider_internal_error_retries_only_after_empty_lifecycle_events(make_engine, output):
    definition = capability_definition()
    values = early_provider_error()
    if output == "snapshot":
        values[1]["response"] = {**values[1]["response"], "output": response()["output"]}
    elif output == "no_creation":
        values = values[-1:]
    else:
        if output == "function_call":
            payload = response(output=[function(definition)])
        elif output == "reasoning":
            payload = response(output=[{"type": "reasoning", "id": "rs_test", "summary": []}])
        else:
            payload = response("Partial answer.")
        values = [*events(payload, terminal=False), values[-1]]
    streams = []

    def handle(request):
        stream = Stream(values)
        streams.append(stream)
        return streaming_response(stream)

    engine = make_engine(handle)
    result = engine.respond_with_capabilities(MESSAGES, (definition,))
    assert result.kind == ModelResponseKind.PROTOCOL_FAILURE and not result.capability_calls
    assert result.completion.failure_reason == "provider_unavailable"
    assert result.completion.observed_function_call is (output == "function_call")
    assert result.partial_text == ("Partial answer." if output == "text" else None)
    assert len(streams) == 1 and streams[0].closed.is_set()


def test_early_stream_retry_does_not_restart_sdk_retries_or_enable_fallback(make_engine):
    calls = []

    def handle(request):
        calls.append(request)
        if len(calls) == 2:
            return streaming_response(Stream(early_provider_error()))
        return httpx.Response(500, json={"error": {"code": "server_error"}}, headers={"retry-after-ms": "1"})

    engine = make_engine(handle, max_retries=2)
    with pytest.raises(CloudInferenceError) as caught:
        engine.respond(MESSAGES)
    assert caught.value.code == CloudErrorCode.PROVIDER_UNAVAILABLE and not caught.value.allow_local_fallback
    assert len(calls) == caught.value.completion.request_metrics.attempts == 3
    assert len(engine._rate_pacer.budgets["gpt-6-luna"].ledger) == 3
    assert all(request.content == calls[0].content for request in calls)


@pytest.mark.parametrize("terminal", ["invalid-json", "unfinished-tool"])
def test_terminal_recovery_keeps_output_validation_and_rate_accounting(make_engine, terminal, caplog):
    calls = []
    definition = capability_definition()

    def handle(request):
        calls.append(json.loads(request.content)["stream"])
        if calls[-1]:
            return streaming_response(Stream(early_provider_error()))
        if terminal == "invalid-json":
            return httpx.Response(200, content=b"invalid private response body")
        return httpx.Response(200, json=response(output=[function(definition, status="in_progress")]))

    engine = make_engine(handle, max_retries=3)
    result = engine.respond_with_capabilities(MESSAGES, (definition,))
    assert result.kind == ModelResponseKind.PROTOCOL_FAILURE and not result.capability_calls
    assert result.openai_response is None and result.completion.incomplete
    assert result.completion.failure_reason == (
        "sdk_response_validation" if terminal == "invalid-json" else "unfinished_tool_call")
    assert calls == [True, True, False]
    first, second, third = (entry.tokens for entry in engine._rate_pacer.budgets["gpt-6-luna"].ledger)
    assert first == second and first > engine.max_response_tokens
    assert third == (22 if terminal == "unfinished-tool" else first)
    assert "private response body" not in caplog.text


def test_stop_closes_terminal_recovery_and_next_reply_works(make_engine):
    calls = []
    waiting = Stream([], hold=True)

    def handle(request):
        calls.append(json.loads(request.content)["stream"])
        if len(calls) <= 2:
            return streaming_response(Stream(early_provider_error()))
        if len(calls) == 3:
            return httpx.Response(200, stream=waiting, headers={"content-type": "application/json"})
        return sse_response(response("next reply"))

    engine = make_engine(handle)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(engine.respond, MESSAGES)
        try:
            assert waiting.waiting.wait(3)
        finally:
            engine.cancel_current_request()
        with pytest.raises(IncompleteResponseError) as caught:
            future.result(timeout=2)
    assert caught.value.completion.finish_reason == "cancelled" and waiting.closed.is_set()
    assert calls == [True, True, False]
    assert engine.respond(MESSAGES) == "next reply"


def test_sdk_schema_error_is_distinct_from_provider_error_and_does_not_log_body(make_engine, caplog):
    def failure(message):
        response = httpx.Response(200, request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
        return openai.APIResponseValidationError(response=response, body={"private-body": "secret"}, message=message)
    stream = Stream(events()[:1], failure=failure)
    engine = make_engine(lambda request: streaming_response(stream))
    with pytest.raises(IncompleteResponseError) as caught:
        engine.respond(MESSAGES)
    assert caught.value.completion.failure_reason == "sdk_response_validation"
    assert "private-body" not in caplog.text and "private-stream-failure" not in caplog.text


def test_stop_before_transport_starts_does_not_send_and_does_not_poison_next_turn(make_engine):
    calls = []
    def handle(request):
        calls.append(request)
        return sse_response(response())
    engine = make_engine(handle)
    source = CancellationSource()
    engine.set_request_cancellation(source.token)
    source.cancel("Stop")
    with pytest.raises(IncompleteResponseError) as caught:
        engine.respond(MESSAGES)
    assert caught.value.completion.finish_reason == "cancelled" and calls == []
    engine.set_request_cancellation(None)
    assert engine.respond(MESSAGES) == "hello" and len(calls) == 1


def test_preview_is_plain_text_temporary_and_late_chunks_are_ignored():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtCore import Qt
    from app.ui.chat import ChatView
    from app.ui.main_window import MainWindow
    app = qt.QApplication.instance() or qt.QApplication([])
    view = ChatView()
    view.set_thinking(True)
    view.set_stream_preview("<b>partial</b> ```python")
    assert view.stream_preview.textFormat() == Qt.TextFormat.PlainText
    assert view.stream_preview.text() == "<b>partial</b> ```python" and len(view._messages) == 0
    view.set_thinking(False)
    view.add_message("Agent", "final response")
    view.set_stream_preview("late")
    assert view.stream_preview.text() == "" and len(view._messages) == 1
    window = MainWindow(None, "TEST")
    window._preview_active = False
    window._stream_preview("late")
    assert window.chat.stream_preview.text() == ""
    window.close()
    view.close()
    app.processEvents()
