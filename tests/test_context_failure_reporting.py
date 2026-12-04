"""Context recovery stops retain work and diagnose only fixed, content-free categories."""
import json
import logging
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.agent.context_diagnostics import ContextRecoveryFailure
from app.agent.contracts import AgentRunResult, AgentRunStatus
from app.vault.logging import ProfileLogHandler


PRIVATE = 'PRIVATE sk-proj-PRIVATE C:/private/source.ts'


def test_forged_diagnostics_drop_raw_payload_and_do_not_format_exception(tmp_path):
    events = tmp_path / 'events.json'
    handler = ProfileLogHandler(SimpleNamespace(storage_path=lambda _: events, register=lambda **_: None))
    record = logging.LogRecord('app.agent.context_diagnostics', logging.ERROR, PRIVATE, 1,
        PRIVATE, (PRIVATE,), (RuntimeError, RuntimeError(PRIVATE), None))
    record.orsi_context_recovery_diagnostic = {'stage': [PRIVATE], 'reason': {PRIVATE: True},
        'exception_category': PRIVATE, 'traceback': PRIVATE, 'arguments': PRIVATE}
    try:
        handler.emit(record)
        recorded = json.loads(events.read_text())
        assert recorded[0].pop('timestamp_ms') > 0
        assert recorded[0].pop('recorded_at_ms') > 0
        assert recorded == [{'event': 'context_recovery', 'stage': 'unknown',
            'reason': 'unknown', 'exception_category': 'unknown', 'level': 'error'}]
        assert PRIVATE not in events.read_text()
    finally:
        handler.close()


def test_recovery_failure_metadata_is_optional_for_old_outcomes_and_rejects_private_fields():
    outcome = AgentRunResult(status=AgentRunStatus.INTERNAL_FAILURE, message='Stopped safely.',
        steps=0, capability_calls=0, protocol_failures=0)
    data = json.loads(outcome.model_dump_json())
    data.pop('context_recovery_failure')
    assert AgentRunResult.model_validate_json(json.dumps(data)).context_recovery_failure is None
    for forged in ({'stage': PRIVATE, 'exception_category': 'other'},
                   {'stage': 'budget', 'exception_category': PRIVATE},
                   {'stage': 'budget', 'exception_category': 'other', 'message': PRIVATE}):
        with pytest.raises(ValidationError):
            ContextRecoveryFailure(**forged)
