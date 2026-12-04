"""Exact token estimates and existing request/accounting/GUI integration. No paid calls."""
from copy import deepcopy
from datetime import datetime
from decimal import Decimal
import json

import pytest

from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.conversation.status_dashboard import aggregate_conversation, status_document
from app.inference.completion import CompletionMetadata, CompletionText, TokenUsage
from app.inference.openai_metrics import OpenAIRequestMetrics, safe_metrics_event
from app.inference.pricing import request_cost, aggregate_costs, cost_text
from app.inference.request_report import request_evidence
from app.settings.pricing import default_pricing, load_pricing, PricingCatalog
from tests.test_native_status import OfflineModel, conversation, qt


@pytest.fixture
def catalog():
    return default_pricing()


def meta(catalog, *, inputs=10000, reads=4000, writes=2000, output=1000, reasoning=500,
         model="gpt-6-luna", phase="reply", tier="default", ttl="30m", regional=False, identity=None):
    return CompletionMetadata(finish_reason="stop", request_phase=phase,
        usage=TokenUsage(input_tokens=inputs, cached_input_tokens=reads, cache_write_tokens=writes,
                         output_tokens=output, reasoning_tokens=min(reasoning, output)),
        request_metrics=OpenAIRequestMetrics(outcome="completed", attempts=1, queue_ms=0., duration_ms=10.,
            model=model, request_phase=phase, request_id=identity,
            pricing_revision=catalog.active.revision, service_tier=tier, cache_ttl=ttl, regional_processing=regional))


def test_exact_partition_and_reasoning_is_already_output(catalog):
    cost, reason = request_cost(request_evidence(meta(catalog)), catalog)
    assert reason is None
    assert cost == {"ordinary_input": Decimal("0.0004"), "cached_input": Decimal("0.00004"),
        "cache_write": Decimal("0.00025"), "output": Decimal("0.0005"), "total": Decimal("0.00119")}
    stats = aggregate_conversation(conversation(meta(catalog)), pricing=catalog)
    assert cost_text(stats["cost"]) == "$0.00"


def test_published_snapshot_prices_use_exact_model_identity(catalog):
    model = "gpt-4.1-mini-2025-04-14"
    record = request_evidence(meta(catalog, model=model, inputs=300000, reads=100, writes=None, output=100))
    cost, reason = request_cost(record, catalog)
    assert reason is None and cost["total"] == Decimal("0.12013")
    record["echoed_model"] = "gpt-4.1-mini-unreviewed-snapshot"
    assert request_cost(record, catalog) == (None, "model_unavailable")


def test_previous_pricing_revision_remains_resolvable(catalog):
    previous = "ff75c1ee42a441cc687d8ca42c9ebe4fd49ecf8e1dc8a89a2956f67b1759f55c"
    assert catalog.find(previous).id == "openai-2026-11-13"
    record = request_evidence(meta(catalog))
    record["pricing_revision"] = previous
    cost, reason = request_cost(record, catalog)
    assert reason is None and cost["total"] == Decimal("0.00119")


def test_ultrafast_promotion_uses_effective_request_time(catalog):
    record = request_evidence(meta(catalog, model="gpt-6.2-sol", tier="ultrafast"))
    assert request_cost(record, catalog) == (None, "billing_context_unavailable")
    end = int(datetime.fromisoformat("2027-03-01T00:00:00-08:00").timestamp() * 1000)
    record["timestamp_ms"] = end - 1
    promotional, _ = request_cost(record, catalog)
    record["timestamp_ms"] = end
    regular, _ = request_cost(record, catalog)
    assert regular["total"] == 2 * promotional["total"]


@pytest.mark.parametrize("inputs,long", [(271999, False), (272000, False), (272001, True)])
def test_long_context_boundary_applies_to_whole_request(catalog, inputs, long):
    cost, _ = request_cost(request_evidence(meta(catalog, inputs=inputs)), catalog)
    assert cost["ordinary_input"] == Decimal(inputs - 6000) * Decimal("0.1") / 1000000 * (2 if long else 1)
    assert cost["cached_input"] == Decimal("0.00004") * (2 if long else 1)
    assert cost["cache_write"] == Decimal("0.00025") * (2 if long else 1)
    assert cost["output"] == Decimal("0.0005") * (Decimal("1.5") if long else 1)


@pytest.mark.parametrize("tier,factor", [("default", "1"), ("fast", "2"), ("priority", "2"), ("flex", "0.5"), ("batch", "0.5")])
def test_tiers_retention_and_regional_processing(catalog, tier, factor):
    cost, _ = request_cost(request_evidence(meta(catalog, tier=tier, ttl="12h", regional=True)), catalog)
    assert cost["total"] == Decimal("0.00144") * Decimal(factor) * Decimal("1.1")


@pytest.mark.parametrize("key,value,reason", [
    ("input_tokens", None, "usage_unavailable"), ("cached_input_tokens", None, "usage_unavailable"),
    ("cache_write_tokens", None, "usage_unavailable"), ("output_tokens", None, "usage_unavailable"),
    ("cache_write_tokens", 100000, "invalid_usage"), ("input_tokens", True, "usage_unavailable"),
    ("cache_ttl", None, "cache_lifetime_unavailable"), ("service_tier", None, "billing_context_unavailable"),
    ("service_tier", [], "billing_context_unavailable"), ("regional_processing", None, "billing_context_unavailable"),
    ("pricing_revision", None, "pricing_revision_unavailable"), ("model", "unknown", "model_unavailable"),
    ("request_phase", "image_generation", "unsupported_usage"), ("request_phase", [], "unsupported_usage")])
def test_missing_invalid_and_unsupported_data_are_not_zero(catalog, key, value, reason):
    record = request_evidence(meta(catalog))
    record[key] = value
    assert request_cost(record, catalog) == (None, reason)


def test_mixed_models_and_phases_use_each_request_not_active_model(catalog):
    values = [meta(catalog, model=model, phase=phase, identity=str(i) * 32) for i, (model, phase) in enumerate((
        ("gpt-6-luna", "reply"), ("gpt-6.1-sol", "completion_review"), ("gpt-6.1-terra", "context_compaction")), 1)]
    stats = aggregate_conversation(conversation(*values, status="cancelled"), pricing=catalog)
    assert stats["cost"]["priced_requests"] == 3 and stats["cost"]["status"] == "complete"
    assert Decimal(stats["cost"]["amounts"]["total"]) == sum(request_cost(request_evidence(m), catalog)[0]["total"] for m in values)
    assert stats["interrupted"] == 1 and stats["completed"] == 0
    doc = status_document(stats, model="gpt-6-astra")
    rows = {row["metric"]: row["value"] for row in doc.datasets[0].rows}
    assert rows["Total estimated token cost"] == cost_text(stats["cost"])
    assert rows["Application-session estimated cost"] == "Unavailable"


def test_partial_coverage_deduplication_unknown_legacy_and_no_pricing(catalog):
    known = meta(catalog, identity="1" * 32)
    data = conversation(known, known, CompletionMetadata(finish_reason="stop"))
    data["turns"][0]["outcome"]["model_requests"] = 2
    s = aggregate_conversation(data, pricing=catalog)
    assert s["cost"]["priced_requests"] == 1 and s["cost"]["expected_requests"] == 2
    assert cost_text(s["cost"]) == "$0.00 (partial)"
    assert s["cost"]["status"] == "partial"
    assert "1 / 2 recorded requests priced" in status_document(s).model_dump_json()
    assert request_cost(request_evidence(known), None) == (None, "pricing_unavailable")
    assert aggregate_conversation({}, pricing=catalog)["cost"]["amounts"]["total"] == "0"
    assert aggregate_conversation({"messages": [{"role": "assistant", "content": "legacy"}]}, pricing=catalog)["cost"]["status"] == "unavailable"


def test_zero_default_on_legacy_outcome_does_not_establish_zero_cost(catalog):
    data = conversation(status="completed", model_requests=0)
    stats = aggregate_conversation(data, pricing=catalog)
    assert stats["model_requests"] == 0
    assert stats["cost"]["status"] == "unavailable" and stats["cost"]["amounts"] is None


@pytest.mark.parametrize("amount,shown", [
    ("0.243544", "$0.24"), ("0.246", "$0.25"), ("0", "$0.00"),
    ("0.1", "$0.10"), ("0.0000001", "$0.00"), ("1234.567", "$1,234.57"),
])
def test_decimal_display_rounds_to_two_places_without_changing_amounts(amount, shown):
    cost = {"status": "complete", "amounts": {"total": amount}, "catalog_available": True}
    original = deepcopy(cost)
    assert cost_text(cost) == shown
    assert cost == original


def test_catalog_revisions_pin_prices_and_invalidate_snapshot_cache(catalog, tmp_path):
    data = catalog.model_dump(mode="json")
    previous = deepcopy(data["versions"][0])
    data["versions"][0]["id"] = data["active_version"] = "openai-next"
    data["versions"][0]["models"]["gpt-6-luna"]["input"] = "1.00"
    missing_previous = PricingCatalog.model_validate_json(json.dumps(data))
    known = meta(catalog)
    assert request_cost(request_evidence(known), missing_previous)[1] == "pricing_revision_unavailable"
    data["versions"].append(previous)
    with_previous = PricingCatalog.model_validate_json(json.dumps(data))
    assert request_cost(request_evidence(known), with_previous) == request_cost(request_evidence(known), catalog)
    store = ConversationStore(tmp_path / "chat.json")
    store.record_auxiliary_completions((known,))
    assert store.status_snapshot(pricing=catalog)["cost"]["status"] == "complete"
    assert store.status_snapshot(pricing=missing_previous)["cost"]["status"] == "unavailable"
    assert store.status_snapshot(pricing=with_previous)["cost"]["status"] == "complete"
    reopened = ConversationStore(tmp_path / "chat.json")
    assert reopened.status_snapshot(pricing=with_previous)["cost"] == store.status_snapshot(pricing=with_previous)["cost"]
    assert reopened.agent_messages() == []  # Accounting never becomes model context.


@pytest.mark.parametrize("damage", ["negative", "nan", "bool", "duplicate", "active", "source"])
def test_bad_pricing_is_unavailable_without_breaking_status(catalog, tmp_path, damage):
    data = catalog.model_dump(mode="json")
    if damage in {"negative", "nan"}:
        data["versions"][0]["models"]["gpt-6-luna"]["input"] = "-1" if damage == "negative" else "NaN"
    elif damage == "bool": data["versions"][0]["models"]["gpt-6-luna"]["input"] = True
    elif damage == "duplicate": data["versions"].append(data["versions"][0])
    elif damage == "active": data["active_version"] = "missing"
    else: data["versions"][0]["source"] = "https://unreviewed.invalid/"
    path = tmp_path / "pricing.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_pricing(path) is None
    assert status_document(aggregate_conversation(conversation(meta(catalog)), pricing=load_pricing(path))).title


def test_billing_metadata_uses_existing_diagnostic_allowlist(catalog):
    record = request_evidence(meta(catalog))
    record.update(service_tier=["PRIVATE"], cache_ttl="PRIVATE", regional_processing="PRIVATE", pricing_revision="PRIVATE", secret="PRIVATE")
    safe = safe_metrics_event(record)
    assert all(safe[key] is None for key in ("service_tier", "cache_ttl", "regional_processing", "pricing_revision"))
    assert "PRIVATE" not in json.dumps(safe)


def test_helper_usage_is_retained_for_invalid_questions_and_visualizations(catalog, tmp_path):
    from tests.test_answer_visualization import key
    from tests.test_interactive_responses import wire, document
    model = OfflineModel()
    replies = iter([CompletionText("Choose a colour?", meta(catalog, identity="1" * 32)),
        CompletionText("invalid form", meta(catalog, identity="2" * 32)),
        CompletionText("invalid panel", meta(catalog, identity="3" * 32)),
        CompletionText(wire(), meta(catalog, identity="4" * 32))])
    model.respond = lambda messages: next(replies)
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    try:
        service.run("Help me choose the colour for a room.")
        s = service.store.status_snapshot(pricing=catalog)
        assert s["model_requests"] == s["cost"]["priced_requests"] == 2
        message = service.store.visible_messages()[-1]
        with pytest.raises(ValueError): service.visualize_answer(key(message))
        assert service.visualize_answer(key(message)) == document()
        assert service.store.status_snapshot(pricing=catalog)["cost"]["priced_requests"] == 4
        assert service.store.visible_messages()[-1].content == message.content
        assert len(service.store.turns()) == 1
        assert service.visualize_answer(key(message)) == document()  # Existing panel costs nothing.
        assert service.store.status_snapshot(pricing=catalog)["cost"]["priced_requests"] == 4
    finally:
        service.shutdown()


@pytest.mark.parametrize("selection", ['{"skill": null}', 'invalid selection'])
def test_automatic_selector_usage_joins_conversation_without_agent_budget_changes(catalog, tmp_path, selection):
    from tests.test_skill_selection import Recorder, make_service
    from app.runtime.skills.selection import SELECTOR_SYSTEM_PROMPT
    model = Recorder()
    calls = []
    def respond(messages):
        calls.append(messages)
        selector = messages[0]["content"] == SELECTOR_SYSTEM_PROMPT
        return CompletionText(selection if selector else "Done.", meta(catalog, identity=("1" if selector else "2") * 32))
    model.respond = respond
    service = make_service(tmp_path, model, agent=False)
    try:
        assert service.run("Redesign this React landing page.") == "Done."
        stats = service.store.status_snapshot(pricing=catalog)
        assert len(calls) == stats["model_requests"] == stats["cost"]["priced_requests"] == 2
        assert service.store.turns()[0].outcome.model_requests == 1
        assert all("pricing_revision" not in json.dumps(message) for message in service.store.messages())
    finally:
        service.shutdown()


def test_encrypted_auxiliary_cost_survives_unlock_and_cache_is_cleared(catalog, tmp_path):
    from app.vault.engine import Vault
    from app.vault.session import ProfileSession
    from app.vault.types import VaultLocked
    root = tmp_path / "profile"
    session = ProfileSession(Vault.create(root, b"synthetic-cost-password"))
    store = ConversationStore(session.storage_path("state/conversation_v1/conversation.json"))
    store.record_auxiliary_completions((meta(catalog),))
    cost = store.status_snapshot(pricing=catalog)["cost"]
    assert cost["status"] == "complete"
    session.lock()
    assert store._status_cache is None
    with pytest.raises(VaultLocked): store.status_snapshot(pricing=catalog)
    for file in root.rglob("*"):
        if file.is_file():
            assert catalog.active.revision.encode() not in file.read_bytes()
    vault = Vault(root)
    vault.unlock(b"synthetic-cost-password")
    reopened = ProfileSession(vault)
    try:
        restored = ConversationStore(reopened.storage_path("state/conversation_v1/conversation.json"))
        assert restored.status_snapshot(pricing=catalog)["cost"] == cost
        assert restored.messages() == [] and restored.agent_messages() == []
    finally:
        reopened.lock()


def test_real_qt_cost_refresh_disclosure_and_no_inference(catalog, qt, tmp_path, monkeypatch):
    from PySide6.QtCore import QAbstractAnimation, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton
    from app.state.storage import JsonStore
    from app.ui.main_window import MainWindow
    from tests.test_attachment_composer import wait_for
    model = OfflineModel()
    model.respond = lambda messages: CompletionText("Hello back", meta(catalog))
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    service.run("Hello")
    original = service.store.path.read_bytes()
    monkeypatch.setattr(model, "respond", lambda *_: pytest.fail("status invoked inference"))
    window = MainWindow(service, "SYNTHETIC COST", inference=model, preferences_store=JsonStore(tmp_path / "preferences.json"))
    window.show()
    try:
        window.input.setPlainText("/status")
        QTest.keyClick(window.input, Qt.Key.Key_Return)
        wait_for(lambda: window.thread is None)
        band = window._status_band
        panel = band.message.interactive_response
        animation = band.message.status_disclosure.animation
        wait_for(lambda: animation.state() == QAbstractAnimation.State.Stopped)
        assert panel.document.root.children[1].children[2].children[0].value == "$0.00"
        QTest.mouseClick(next(b for b in panel.findChildren(QPushButton) if b.text() == "Refresh"), Qt.MouseButton.LeftButton)
        wait_for(lambda: window.thread is None)
        assert band.message.interactive_response.document.root.children[1].children[2].children[0].value == "$0.00"
        QTest.mouseClick(band.status_toggle, Qt.MouseButton.LeftButton)
        wait_for(band.message.interactive_response.isHidden)
        QTest.mouseClick(band.status_toggle, Qt.MouseButton.LeftButton)
        wait_for(lambda: animation.state() == QAbstractAnimation.State.Stopped)
        assert not band.message.interactive_response.isHidden()
        assert service.store.path.read_bytes() == original
        window.resize(1280, 950)
        QTest.qWait(400)  # Capture the settled cost panel, after the window entrance animation.
        qt.processEvents()
        window.chat.verticalScrollBar().setValue(0)
        qt.processEvents()
        window.grab().save(str(tmp_path / "native-cost-dark.png"))
        window.theme_controller.repository.add({"manifest": {"version": 1, "id": "costlight", "name": "Cost light",
            "background": {"type": "solid", "color": "#ffffff"}, "palette": {"surface": "#ffffff", "text": "#000000",
                "text_muted": "#222222", "border": "#777777", "focus": "#000000"}}, "assets": {}})
        window.theme_controller.select("costlight")
        for width in (760, 1280):
            window.resize(width, 950)
            qt.processEvents()
            window.chat.refresh_theme()
            qt.processEvents()
            panel = band.message.interactive_response
            assert panel.root.width() <= band.message.width()
            assert panel.document.root.children[1].children[2].children[0].value == "$0.00"
        window.chat.verticalScrollBar().setValue(0)
        QTest.qWait(200)
        qt.processEvents()
        window.grab().save(str(tmp_path / "native-cost-light.png"))
    finally:
        if window.thread is not None: wait_for(lambda: window.thread is None)
        window.close()
