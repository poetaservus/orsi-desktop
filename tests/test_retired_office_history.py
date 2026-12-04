"""Retired capability evidence stays readable without restoring live tools."""

from dataclasses import replace
import json

import pytest

from app.agent.contracts import AgentRunResult, AgentRunStatus, SettledCall
from app.capabilities.catalog import build_builtin_registry
from app.capabilities.contracts import CapabilityResult
from app.conversation.store import ConversationStore
from app.inference.protocol import ModelCapabilityCall
from app.settings import agent


def test_retired_settings_cannot_register_tools(tmp_path, monkeypatch):
    (tmp_path / "agent.json").write_text(json.dumps({
        "filesystem_stat_enabled": True,
        "office_files_enabled": True,
        "office_live_word_enabled": True,
        "office_live_excel_enabled": True,
        "office_live_powerpoint_enabled": True,
    }), encoding="utf-8")
    monkeypatch.setattr(agent, "PATHS", replace(agent.PATHS, config=tmp_path))
    monkeypatch.setenv("ORSI_ENABLE_OFFICE_FILES", "1")
    monkeypatch.setenv("ORSI_ENABLE_LIVE_WORD", "1")
    config = agent.load_agent_feature_config()
    registry = build_builtin_registry(config, application_root=tmp_path, state_directory=tmp_path)
    assert registry.model_visible_names == ("filesystem.stat",)
    assert not any(name.startswith("office_") for name in type(config).model_fields)
    for name in ("office.files.discover", "office.docx.live_open", "office_v2.select_decimal_task"):
        with pytest.raises(LookupError):
            registry.resolve(name)


@pytest.mark.parametrize("openai_replay", [False, True])
def test_saved_receipt_and_generated_file_survive_reopening(tmp_path, openai_replay):
    path = tmp_path / "conversation.json"
    store = ConversationStore(path)
    turn = store.begin_turn("Save the sample report.")
    revision = "a" * 64
    destination = "C:/sample/report.docx"
    name = "office.files.export"
    receipt = SettledCall(
        provider_message_id="sample-message",
        call=ModelCapabilityCall(provider_call_id="sample-call", capability=name,
                                 arguments={"path": destination, "revision": revision}),
        result=CapabilityResult(call_id="sample-receipt", capability=name, success=True, duration_ms=1,
            output={
                "contract_version": "orsi.office-files.v1", "status": "committed",
                "operation_id": "sample-receipt", "plan_digest": "b" * 64,
                "source_revision": revision, "output_revision": revision,
                "destination_operation": "created", "preservation": "byte_identical",
                "layout": "not_checked", "calculation": "not_checked",
                "artifact": {"path": destination, "filename": "report.docx", "identity": "1:2:3",
                             "format": "docx", "sha256": revision, "bytes": 64,
                             "media_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
            }),
    )
    opened = SettledCall(
        provider_message_id="sample-open-message",
        call=ModelCapabilityCall(provider_call_id="sample-open-call", capability="office.docx.live_open",
                                 arguments={"path": destination}),
        result=CapabilityResult(call_id="sample-open", capability="office.docx.live_open", success=True,
                                output={"path": destination, "sha256": revision}, duration_ms=1),
    )
    store.finish_turn(turn, AgentRunResult(status=AgentRunStatus.COMPLETED, assistant_text="Saved the report.",
        steps=2, capability_calls=2, protocol_failures=0, settled_calls=(opened, receipt)), "Saved the report.")
    before = json.loads(path.read_text(encoding="utf-8"))
    restored = ConversationStore(path)
    assert restored.turns()[0].settled_calls == [opened, receipt]
    messages = restored.visible_messages()
    assert messages[-1].content == "Saved the report."
    assert messages[-1].generated_files[0].path == destination
    after = json.loads(path.read_text(encoding="utf-8"))
    assert after["messages"] == before["messages"]
    assert after["turns"] == before["turns"]

    model_history = restored.agent_messages(openai_replay=openai_replay)
    assert any("retired tool" in item.get("content", "") for item in model_history)
    assert all(item["role"] != "capability" and "capability_calls" not in item for item in model_history)
    assert destination not in json.dumps(model_history)
    summary = restored.agent_messages(summarize_completed=True)
    assert opened.call.capability in json.dumps(summary)
    assert destination not in json.dumps(summary) and revision not in json.dumps(summary)
