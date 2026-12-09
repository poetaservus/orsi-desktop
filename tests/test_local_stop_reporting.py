import pytest
from app.agent.contracts import AgentRunResult, AgentRunStatus
from app.inference.completion import AgentStoppedError, CompletionMetadata, IncompleteResponseError
from app.inference.protocol import ModelProtocolFailureCode, ModelResponse
from tests.test_bounded_edit_recovery import make_service, read
from tests.test_completion_state import qt_app


def test_local_protocol_stop_retains_provider_finish_and_separate_turn_status(tmp_path, make_service):
    path = tmp_path / 'private-name.txt'
    path.write_text('private document content')
    malformed = ModelResponse.failure(ModelProtocolFailureCode.MALFORMED_ARGUMENTS,
        "Invalid JSON.").model_copy(update={"completion": CompletionMetadata(finish_reason="stop")})
    service, model, _ = make_service([read(1, path), malformed, malformed])
    with pytest.raises(AgentStoppedError) as caught:
        service.run('Inspect the supplied file')
    error = caught.value
    assert not isinstance(error, IncompleteResponseError)
    assert error.status == AgentRunStatus.PROTOCOL_FAILURE_LIMIT
    assert error.completion.finish_reason == 'stop'
    assert error.completion.local_stop_reason == 'protocol_failure_limit'
    turn = service.store.turns()[-1]
    assert turn.outcome.status == AgentRunStatus.PROTOCOL_FAILURE_LIMIT
    assert turn.outcome.model_requests == len(model.requests) == 3 and len(turn.settled_calls) == 1
    assert not turn.outcome.execution_completed
    diagnostics = turn.outcome.model_dump(exclude={"settled_calls", "partial_text", "assistant_text", "message"})
    assert "private document content" not in repr(diagnostics) and str(tmp_path) not in repr(diagnostics)


@pytest.mark.parametrize('reason', ['output_limit', 'stream_connection', 'provider_incomplete'])
def test_provider_incompleteness_keeps_distinct_reporting(reason):
    completion = CompletionMetadata(finish_reason='length', failure_reason=reason, interrupted=True)
    result = AgentRunResult(status=AgentRunStatus.INCOMPLETE, message='Provider response incomplete',
        completion=completion, steps=1, capability_calls=0, protocol_failures=0)
    assert result.status == AgentRunStatus.INCOMPLETE
    assert result.completion.failure_reason == reason
    assert result.completion.finish_reason == 'length'


def test_local_stop_worker_and_restored_presentation(qt_app):
    from app.ui.worker import ConversationWorker
    from app.ui.chat import ChatView
    from app.inference.completion import CompletionText
    result = AgentRunResult(status=AgentRunStatus.REPEATED_CALL, message='Repeated inspection; not dispatched.',
        partial_text='Task remains unverified.', completion=CompletionMetadata(finish_reason='agent_recovery_stop', interrupted=True),
        steps=3, capability_calls=3, protocol_failures=0)
    class Service:
        def run(self, *args):
            raise AgentStoppedError(result)
    worker = ConversationWorker(Service(), 'test')
    failed = []
    worker.failed.connect(failed.append)
    worker.run()
    assert failed[0].status_message == result.message
    chat = ChatView()
    try:
        chat.add_message('Agent', CompletionText(str(failed[0]), result.completion))
        label = chat._messages[-1].completion_label.text()
        assert 'stopped locally' in label and 'Incomplete response' not in label
    finally:
        chat.close()


@pytest.mark.parametrize('reason', ['output_limit', 'stream_connection', 'provider_incomplete'])
def test_provider_incomplete_through_conversation(tmp_path, make_service, reason):
    completion = CompletionMetadata(finish_reason='length', failure_reason=reason, interrupted=True)
    response = ModelResponse.text('Partial provider output').model_copy(update={'completion': completion})
    service, _, _ = make_service([response], auto_review=False)
    answer = service.run('Answer this request')
    assert answer.completion.incomplete
    turn = service.store.turns()[-1]
    assert turn.outcome.status == AgentRunStatus.INCOMPLETE
    assert turn.outcome.completion.failure_reason == reason
