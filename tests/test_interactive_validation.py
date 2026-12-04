"""Essential generation-contract and visible fallback regressions; no live model."""
from copy import deepcopy
import json
import logging

import pytest
from PySide6.QtWidgets import QApplication

from app.conversation.interactive import (GUIDANCE, IRUIDocument, MARKER, issue_notice,
    present_interactive, safe_interactive_event)
from app.conversation.orchestrator import ConversationService
from app.conversation.questions import present_questions, question_chat_text
from app.conversation.store import ChatMessage, ConversationStore
from app.inference.completion import CompletionMetadata, CompletionText
from app.state.storage import JsonStore
from app.ui.main_window import MainWindow
from app.ui.worker import ConversationWorker
from app.vault.logging import ProfileLogHandler, _safe_saved_event
from tests.test_interactive_responses import Replies, app, document, example, wire


def test_requested_model_contract_contains_exact_schema_and_missing_semantic_rules(tmp_path):
    assert json.loads(GUIDANCE.split("EXACT IRUI DOCUMENT JSON SCHEMA:\n", 1)[1]) == IRUIDocument.model_json_schema()
    assert "NO boolean dataset" in GUIDANCE and "counting root AND leaves" in GUIDANCE
    model = Replies([wire(), "Plain reply"])
    model.context_length = 16384
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    service.select_interactive_responses(True)
    try:
        result = service.run("/ui generate a showcase of all 12 modules")
        assert result.interactive_response == document() and result.interactive_issue is None
        assert GUIDANCE in model.requests[0][0]["content"]
        service.run("ordinary follow-up")
        assert GUIDANCE not in model.requests[1][0]["content"]
        assert len(model.requests) == 2
    finally:
        service.shutdown()


def damaged_wire(kind):
    value = example()
    if kind == "no_panel":
        return "The showcase is generated below. Here is a text summary of its modules."
    if kind == "boolean_column":
        value["datasets"][0]["columns"][-1]["type"] = "boolean"
        for row in value["datasets"][0]["rows"]:
            row["status"] = True
    elif kind == "unknown_version":
        value["version"] = "irui/99"
    elif kind == "deep":
        for i in range(4):
            value["root"] = dict(kind="column", id=f"outer{i}", children=[value["root"]])
    elif kind == "extra":
        value["root"]["onClick"] = "PRIVATE-COMMAND"
    elif kind == "bad_json":
        return "Showcase generated below.\n" + MARKER + '\n{"version":\n```'
    text = wire(value)
    if kind == "trailing": return text + "\nUnexpected trailing data"
    if kind == "multiple": return text + "\n" + text
    if kind == "unclosed": return text[:-3]
    return text


@pytest.mark.parametrize("damage,issue", [("boolean_column", "invalid_schema"), ("unknown_version", "unsupported_version"),
    ("deep", "display_limit"), ("extra", "invalid_schema"), ("bad_json", "invalid_json"),
    ("trailing", "trailing_text"), ("multiple", "multiple_panels"), ("unclosed", "incomplete_panel"),
    ("no_panel", "no_panel")])
def test_rejected_showcase_keeps_fallback_with_content_free_reason(damage, issue, caplog):
    with caplog.at_level(logging.INFO, logger="app.conversation.interactive"):
        result = present_interactive(damaged_wire(damage), requested=True)
    assert result.interactive_response is None and result.interactive_issue == issue
    assert MARKER not in result and str(result).strip()
    assert CompletionText(result).interactive_issue == issue
    assert present_questions(result).interactive_issue == issue
    assert question_chat_text(result).interactive_issue == issue
    event = next(record.orsi_interactive_diagnostic for record in caplog.records
                 if hasattr(record, "orsi_interactive_diagnostic"))
    assert event["issue"] == issue and event["fallback"] and not event["returned"]
    assert not any(token in caplog.text for token in ("PRIVATE-COMMAND", "Throughput", "week", "unexpected trailing"))


def test_invalid_ui_notice_survives_worker_persistence_restore_and_copy(app, tmp_path):
    model = Replies([damaged_wire("boolean_column")])
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    service.select_interactive_responses(True)
    worker = ConversationWorker(service, "/ui generate a showcase of all 12 modules")
    finished, failed = [], []
    worker.finished.connect(finished.append)
    worker.failed.connect(failed.append)
    worker.run()
    assert len(finished) == 1 and not failed and len(model.requests) == 1
    assert finished[0].interactive_issue == "invalid_schema"
    saved = service.store.visible_messages()[-1]
    assert saved.interactive_issue == "invalid_schema"
    assert "interactive_issue" not in service.store.messages()[-1]
    service.shutdown()
    model = Replies([])
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    service.select_interactive_responses(True)
    window = MainWindow(service, "SYNTHETIC")
    window.show()
    try:
        app.processEvents()
        message = window.chat._messages[-1]
        assert message.interactive_response is None
        assert message.interactive_notice.text() == issue_notice("invalid_schema")
        assert not message.interactive_notice.isHidden()
        message._copy_diagnostics()
        report = json.loads(QApplication.clipboard().text())
        assert report["interactive_response"] == {"status": "text_fallback", "reason": "invalid_schema"}
        assert "Throughput" not in QApplication.clipboard().text()
        window.interactive_response_toggle.setChecked(False)
        assert message.interactive_notice.isHidden()
        window.interactive_response_toggle.setChecked(True)
        assert not message.interactive_notice.isHidden()
        window.grab().save(str(tmp_path / "rejected-showcase-notice.png"))
    finally:
        window.close(); service.shutdown(); app.processEvents()


def test_issue_is_optional_bounded_and_ordinary_code_is_unchanged(caplog):
    assert ChatMessage(role="assistant", content="Fallback", interactive_issue="future-unknown").interactive_issue is None
    assert ChatMessage(role="user", content="Input", interactive_issue="invalid_schema").interactive_issue is None
    assert ChatMessage(role="assistant", content="Panel", interactive_response=example(), interactive_issue="invalid_schema").interactive_issue is None
    quoted = "```json\n" + json.dumps(example()) + "\n```"
    value = present_interactive(quoted, requested=True)
    assert str(value) == quoted and value.interactive_issue is None
    assert present_interactive(wire(), requested=False).interactive_issue is None
    with caplog.at_level(logging.INFO, logger="app.conversation.interactive"):
        present_interactive(wire(), requested=True, diagnostics=False)
    assert not [r for r in caplog.records if hasattr(r, "orsi_interactive_diagnostic")]


def test_profile_diagnostics_retain_only_allowlisted_ui_outcomes(tmp_path):
    from app.vault.engine import Vault
    from app.vault.session import ProfileSession
    vault = Vault.create(tmp_path / "profile", b"synthetic-irui-diagnostics")
    session = ProfileSession(vault)
    handler = ProfileLogHandler(session)
    try:
        raw = {"event": "interactive_response", "requested": True, "returned": False,
            "fallback": True, "issue": "invalid_schema", "bytes": 4000, "nodes": 0, "parse_ms": 3,
            "source": "PRIVATE-SOURCE", "credential": "PRIVATE-KEY", "path": str(tmp_path)}
        record = logging.LogRecord("app.conversation.interactive", logging.INFO, __file__, 1,
                                   "PRIVATE-MESSAGE", (), None)
        record.orsi_interactive_diagnostic = raw
        handler.emit(record)
        saved = handler._store.load()
        assert len(saved) == 1 and saved[0]["issue"] == "invalid_schema"
        assert _safe_saved_event(saved[0])["event"] == "interactive_response"
        assert not any(key in json.dumps(saved) for key in ("PRIVATE", str(tmp_path)))
        poisoned = deepcopy(raw)
        poisoned["issue"] = "PRIVATE-SOURCE"
        assert safe_interactive_event(poisoned) is None
        poisoned = dict(raw, bytes="PRIVATE", parse_ms=float("nan"))
        clean = safe_interactive_event(poisoned)
        assert clean["bytes"] is None and clean["parse_ms"] is None
    finally:
        handler.detach(); session.lock()
