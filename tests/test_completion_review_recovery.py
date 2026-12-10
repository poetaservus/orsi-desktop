"""Compatibility for saved review ledgers and sanitized historical diagnostics."""
import json
import logging
from types import SimpleNamespace


def test_runtime_ledger_never_relabels_failed_stale_or_running_checks():
    from app.agent.completion_evidence import compile_review_evidence
    from app.agent.goals import TaskGoal, replay_goal
    from tests.test_orchestrator_completion_reliability import settled
    calls = [settled('project.verify', {'kind': 'build', 'project_path': 'C:/fixture'},
        {'project_path': 'C:/fixture', 'passed': True}, 'build'),
        settled('shell.run', {'command': 'synthetic', 'workdir': 'C:/fixture'},
        {'command_completed': True, 'command_succeeded': False}, 'failed'),
        settled('shell.run', {}, {'session_id': 'shell-' + 'a' * 32, 'running': True}, 'running')]
    goal = replay_goal(TaskGoal(goal_id='turn-1', objective='Report checks', evidence_version=2), calls)
    assert [entry.claim for entry in compile_review_evidence(goal, calls)] == ['unverified', 'failed', 'running']


def test_forged_review_diagnostics_are_revalidated_without_formatting_private_values(tmp_path):
    from app.vault.logging import ProfileLogHandler
    events = tmp_path / 'events.json'
    handler = ProfileLogHandler(SimpleNamespace(storage_path=lambda _: events, register=lambda **_: None))
    private = 'PRIVATE sk-proj-PRIVATE /private/file'
    record = logging.LogRecord('app.agent.review_diagnostics', logging.ERROR, private, 1, private, (private,), None)
    record.orsi_completion_review_diagnostic = {'phase': [private], 'reason': {private: True},
        'model_request': True, 'response_chars': private, 'receipt_count': 10**100, 'failure_count': -1,
        'response': private, 'message': private}
    handler.emit(record)
    value = json.loads(events.read_text())[0]
    assert value['phase'] == value['reason'] == 'unknown'
    assert all(value[key] is None for key in ('model_request', 'response_chars', 'receipt_count', 'failure_count'))
    assert 'PRIVATE' not in events.read_text() and 'response' not in value
