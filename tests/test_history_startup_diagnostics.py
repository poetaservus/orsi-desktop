"""Refused startup identifies the failed check without exposing or replacing history."""
import json
import logging

import pytest
from pydantic import ValidationError

from app.conversation.startup_diagnostics import history_startup_code, history_startup_message, history_schema_details
from app.conversation.store import Conversation, TurnHistoryError


PRIVATE = "synthetic-private-content-and-key-8971"


@pytest.mark.parametrize("error,expected", [
    (ValueError("Task goals must match the request and durable settled evidence."), "GOAL"),
    (ValueError("Completion review anchors must match their original evidence prefix."), "REVIEW-ANCHOR"),
    (PermissionError(PRIVATE), "ACCESS"),
    (OSError(PRIVATE), "IO"),
    (ValueError(PRIVATE), "UNKNOWN"),
    (TurnHistoryError("Conversation outcomes exceed the safe storage limit. History was preserved."), "SIZE"),
])
def test_wrapped_errors_have_fixed_content_free_codes(error, expected):
    wrapper = TurnHistoryError(PRIVATE)
    wrapper.__cause__ = error
    code = history_startup_code(wrapper, stage="load")
    assert code == "H1-LOAD-" + expected
    assert PRIVATE not in history_startup_message(code)
    assert history_startup_code(wrapper, stage="reconcile") == "H1-RECONCILE-" + expected


def test_schema_location_never_exposes_unknown_keys_or_input():
    payload = Conversation().model_dump(mode="json")
    payload[PRIVATE] = {"key": PRIVATE}
    with pytest.raises(ValidationError) as caught:
        Conversation.model_validate_json(json.dumps(payload))
    assert history_startup_code(caught.value, stage="load") == "H1-LOAD-SCHEMA-EXTRA"


def test_known_goal_validation_is_identified_through_pydantic_and_history_wrappers():
    payload = Conversation().model_dump(mode="json")
    payload["messages"] = [{"role": "user", "content": PRIVATE}]
    payload["turns"] = [{"turn_id": "turn-1", "user_index": 0,
                         "goal": {"goal_id": "turn-1", "objective": PRIVATE + "changed"}}]
    with pytest.raises(ValidationError) as caught:
        Conversation.model_validate_json(json.dumps(payload))
    wrapper = TurnHistoryError(PRIVATE)
    wrapper.__cause__ = caught.value
    assert history_startup_code(wrapper, stage="load") == "H1-LOAD-GOAL"


def test_invalid_json_and_exception_cycles_do_not_expose_messages_or_hang():
    with pytest.raises(json.JSONDecodeError) as caught:
        json.loads(PRIVATE)
    assert history_startup_code(caught.value, stage="load") == "H1-LOAD-JSON"
    error = RuntimeError(PRIVATE)
    error.__cause__ = error
    assert history_startup_code(error, stage="load") == "H1-LOAD-UNKNOWN"
    assert history_schema_details(error) == ""


def test_reports_rejected_turn_field_names_together_without_values_or_indices():
    payload = Conversation().model_dump(mode="json")
    payload["messages"] = [{"role": "user", "content": PRIVATE}]
    payload["turns"] = [{"turn_id": f"turn-{index + 1}", "user_index": 0,
                         "work_duration_ms": PRIVATE, "progress_history": {"private_value": PRIVATE}}
                        for index in range(2)]
    with pytest.raises(ValidationError) as caught:
        Conversation.model_validate_json(json.dumps(payload))
    wrapper = TurnHistoryError(PRIVATE)
    wrapper.__cause__ = caught.value
    details = history_schema_details(wrapper)
    assert details.count("turns[].work_duration_ms [extra]") == 1
    assert details.count("turns[].progress_history [extra]") == 1
    assert PRIVATE not in details and "private_value" not in details
    message = history_startup_message(history_startup_code(wrapper, stage="load"), error=wrapper)
    assert "H1-LOAD-SCHEMA-EXTRA-TURNS" in message and details in message


def test_schema_details_redact_non_identifier_keys_and_ignore_bad_input_values():
    payload = Conversation().model_dump(mode="json")
    payload["messages"] = [{"role": "user", "content": PRIVATE}]
    payload["turns"] = [{"turn_id": "turn-1", "user_index": PRIVATE, PRIVATE: PRIVATE}]
    with pytest.raises(ValidationError) as caught:
        Conversation.model_validate_json(json.dumps(payload))
    details = history_schema_details(caught.value)
    assert "turns[].user_index [type]" in details
    assert "turns[].REDACTED [extra]" in details
    assert PRIVATE not in details


def test_schema_details_have_a_bounded_number_of_unique_fields():
    payload = Conversation().model_dump(mode="json")
    payload.update({f"unknown_field_{index}": PRIVATE for index in range(30)})
    with pytest.raises(ValidationError) as caught:
        Conversation.model_validate_json(json.dumps(payload))
    details = history_schema_details(caught.value)
    assert details.count(" [extra]") == 12 and len(details) < 400
    assert PRIVATE not in details


def test_real_protected_startup_displays_code_and_preserves_rejected_record(tmp_path, monkeypatch):
    import app.startup as startup
    from app.inference.engine import InferenceUnavailable
    from app.settings.paths import RuntimePaths
    from app.state.storage import JsonStore
    from app.vault.engine import Vault
    from app.vault.session import ProfileSession
    from tests.test_openai_phase1 import config
    from tests.test_vault_application import Backend

    vault = Vault.create(tmp_path / "profile", b"synthetic startup diagnostic password")
    session = ProfileSession(vault)
    path = session.storage_path("state/conversation_v1/conversation.json")
    payload = Conversation().model_dump(mode="json")
    payload[PRIVATE] = PRIVATE
    payload["messages"] = [{"role": "user", "content": PRIVATE}]
    payload["turns"] = [{"turn_id": "turn-1", "user_index": 0, "unknown_turn_field": PRIVATE}]
    JsonStore(path).save(payload)
    original = path.read_bytes()
    monkeypatch.setattr(startup, "PATHS", RuntimePaths(tmp_path, tmp_path / "config", tmp_path / "models", tmp_path / "state"))
    def no_local():
        raise InferenceUnavailable("Synthetic no local model")
    monkeypatch.setattr(startup, "load_model_config", no_local)
    monkeypatch.setattr(startup, "load_cloud_config", lambda: config(default_mode="cloud"))
    monkeypatch.setattr(startup, "OpenAIResponsesInferenceEngine", lambda *args, **kwargs: Backend())
    errors = []
    monkeypatch.setattr(startup.log, "error", lambda *args, **kwargs: errors.append((args, kwargs)))
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    root.handlers = []
    try:
        service, _, error, inference = startup.build_application(
            profile_session=session, agent_config_override=startup.AgentFeatureConfig())
        assert service is None and inference is not None
        assert "H1-LOAD-SCHEMA-EXTRA" in error and PRIVATE not in error
        assert "turns[].unknown_turn_field [extra]" in error
        assert errors and PRIVATE not in repr(errors)
        assert "unknown_turn_field" not in repr(errors)  # Field names are UI-only.
        assert errors[-1][1] == {}  # No raw exception/traceback is passed to any logger.
        assert path.read_bytes() == original
        assert not (path.parent / "archives").exists()
        inference.close()
    finally:
        session.lock()
        root.handlers = handlers
        root.setLevel(level)
