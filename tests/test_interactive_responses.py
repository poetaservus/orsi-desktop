"""Essential IRUI contract, history, transport and native interaction gates."""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QLabel

from app.conversation.interactive import (
    Format, GUIDANCE, IRUIDocument, MAX_BYTES, MARKER, bounded_json, csv_text, filtered_rows,
    format_value, interactive_preview, metric_value, nodes, present_interactive, validate_document,
)
from app.conversation.orchestrator import ConversationService
from app.conversation.questions import present_questions
from app.conversation.store import ChatMessage, ConversationStore
from app.inference.completion import CompletionMetadata, CompletionText, IncompleteResponseError
from app.inference.engine import InferenceEngine
from app.inference.protocol import ModelResponse
from app.settings.interactive import InteractiveSettings
from app.state.storage import JsonStore
from app.ui.interactive import DataModel, DataTable, InteractiveResponse, LinePlot
from app.ui.main_window import MainWindow
from app.ui.worker import ConversationWorker
from tests.test_t3_orchestration import harness, call

ROOT = Path(__file__).resolve().parents[1]


def example():
    return json.loads((ROOT / "spec/examples/interactive-overview.json").read_text(encoding="utf-8"))


def document():
    return validate_document(example())


def wire(value=None):
    return "Here is the weekly data.\n\n" + MARKER + "\n" + json.dumps(example() if value is None else value) + "\n```"


class Replies(InferenceEngine):
    context_length = 131072
    max_response_tokens = 4096

    def __init__(self, replies):
        self.replies, self.requests = iter(replies), []

    def respond(self, messages):
        self.requests.append(deepcopy(messages))
        return next(self.replies)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_schema_matches_authoritative_contract_and_complete_example():
    schema = json.loads((ROOT / "spec/irui-v0.1.schema.json").read_text(encoding="utf-8"))
    for key in ("$schema", "$id", "$comment"):
        schema.pop(key)
    assert schema == IRUIDocument.model_json_schema()
    value = document()
    kinds = {node.kind for node, _ in nodes(value.root)}
    assert {"metric", "text", "grid", "card", "row", "column", "divider", "table", "lineChart", "choice", "toggle", "range"} <= kinds
    assert value.datasets[0].rows[-1]["throughput"] == 73


def test_bound_aggregates_and_formats_use_source_numbers():
    value = document()
    metric = next(node for node, _ in nodes(value.root) if node.id == "total")
    rows = value.datasets[0].rows
    for operation, expected in (("sum", 322), ("mean", 46), ("min", 22), ("max", 73), ("count", 7)):
        bound = metric.model_copy(update={"binding": metric.binding.model_copy(update={"operation": operation})})
        assert metric_value(bound, rows) == expected
    assert format_value(1892000, Format(style="compact", precision=3)) == "1.892M"
    assert format_value(.25, Format(style="percent", precision=0)) == "25%"
    assert format_value(-1234.5, Format(precision=1)) == "-1,234.5"
    assert format_value(None) == "—" and format_value("12m 36s") == "12m 36s"


@pytest.mark.parametrize("damage", ["version", "extra", "script", "duplicate_id", "missing_dataset", "cell_type",
    "missing_cell", "extra_cell", "duplicate_column", "nonfinite", "bool_number", "large_number", "huge_string",
    "numeric_axis", "duplicate_series", "text_series", "control_value", "choice_initial", "range_steps", "range_initial",
    "table_limit", "depth", "nodes"])
def test_adversarial_contract_rejects_without_rendering(damage):
    value = example()
    root = value["root"]
    children = root["children"]
    if damage == "version": value["version"] = "irui/99"
    elif damage == "extra": value["url"] = "https://invalid.example"
    elif damage == "script": root["onClick"] = "shell.run"
    elif damage == "duplicate_id": children[0]["id"] = "root"
    elif damage == "missing_dataset": children[-1]["dataset"] = "missing"
    elif damage == "cell_type": value["datasets"][0]["rows"][0]["throughput"] = "22"
    elif damage == "missing_cell": value["datasets"][0]["rows"][0].pop("status")
    elif damage == "extra_cell": value["datasets"][0]["rows"][0]["secret"] = 1
    elif damage == "duplicate_column": value["datasets"][0]["columns"].append(deepcopy(value["datasets"][0]["columns"][0]))
    elif damage == "nonfinite": value["datasets"][0]["rows"][0]["throughput"] = float("nan")
    elif damage == "bool_number": value["datasets"][0]["rows"][0]["throughput"] = True
    elif damage == "large_number": value["datasets"][0]["rows"][0]["throughput"] = 1e101
    elif damage == "huge_string": value["datasets"][0]["rows"][0]["status"] = "x" * 257
    elif damage == "numeric_axis": children[-2].update(axis="number", x="throughput")
    elif damage == "duplicate_series": children[-2]["series"].append(deepcopy(children[-2]["series"][0]))
    elif damage == "text_series": children[-2]["series"][0]["column"] = "status"
    elif damage == "control_value": children[2]["children"][0]["options"][0]["value"] = "not present"
    elif damage == "choice_initial": children[2]["children"][0]["initial"] = "unknown"
    elif damage == "range_steps": children[2]["children"][1]["step"] = .001
    elif damage == "range_initial": children[2]["children"][1]["initial"] = 100.5
    elif damage == "table_limit":
        for i in range(18): children.append(dict(kind="table", id=f"table{i}", dataset="week"))
    elif damage == "depth":
        for i in range(7): root = dict(kind="column", id=f"wrap{i}", children=[root])
        value["root"] = root
    else:
        value["root"] = dict(kind="column", id="many", children=[dict(kind="column", id=f"group{i}", children=[dict(kind="text", id=f"n{i}_{j}", text="x") for j in range(20)]) for i in range(5)])
    with pytest.raises((ValueError, TypeError)):
        validate_document(value)
    response = present_interactive(wire(value), requested=True)
    assert response.interactive_response is None and MARKER not in response


@pytest.mark.parametrize("payload", ['{"version":1,"version":2}', '{"__proto__":{}}', '{"constructor":0}',
    '{"prototype":0}', '{"x":NaN}', '{"x":Infinity}', '{"x":"\\ud800"}', '[' * 1000 + ']' * 1000, ' ' * (MAX_BYTES + 1)],
    ids=["duplicate", "proto", "constructor", "prototype", "nan", "infinity", "surrogate", "deep", "oversize"])
def test_preparse_limits_duplicate_fields_and_unicode(payload):
    with pytest.raises((ValueError, TypeError)):
        bounded_json(payload)


def test_streaming_projection_is_inert_at_every_boundary_and_preserves_metadata():
    raw = wire()
    first = raw.index("```")
    for end in range(first + 1, len(raw) + 1):
        assert interactive_preview(raw[:end]) == raw[:first].rstrip()
    value = CompletionText(raw, CompletionMetadata(finish_reason="stop"))
    result = present_interactive(value, requested=True)
    assert result.interactive_response == document()
    assert result.completion == value.completion and result.completion_history == value.completion_history
    assert CompletionText(result).interactive_response == document()
    assert present_questions(result).interactive_response == document()
    assert document().fallbackText in result and MARKER not in result
    for response in [raw + " trailing text", raw + "\n" + wire(), raw[:-3]]:
        assert present_interactive(response, requested=True).interactive_response is None
    assert present_interactive(CompletionText(raw, CompletionMetadata(finish_reason="length")), requested=True).interactive_response is None
    for end in range(1, len(MARKER)):
        partial = "Summary\n" + MARKER[:end]
        assert str(present_interactive(CompletionText(partial, CompletionMetadata(finish_reason="length")), requested=True)) == "Summary"


@pytest.mark.parametrize("text", ['```json\n' + json.dumps(example()) + '\n```',
    'Example:\n````text\n' + wire() + '\n````', '> ' + wire().replace('\n', '\n> ')], ids=["json", "nested", "quoted"])
def test_generic_quoted_and_nested_examples_remain_text(text):
    result = present_interactive(text, requested=True)
    assert str(result) == text and result.interactive_response is None
    assert str(present_interactive(wire(), requested=False)) == wire()


def test_history_tolerates_optional_damage_and_has_no_ui_authority(tmp_path):
    model = Replies([wire()])
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    service.select_interactive_responses(True)
    result = service.run("/ui show weekly data")
    assert result.interactive_response == document() and len(model.requests) == 1
    saved = service.store.visible_messages()[-1]
    assert saved.interactive_response == document()
    assert service.store.messages()[-1]["content"] == str(result)
    assert "interactive_response" not in service.store.messages()[-1]
    service.shutdown()
    restored = ConversationStore(tmp_path / "chat.json")
    assert restored.visible_messages()[-1].interactive_response == document()
    raw = json.loads((tmp_path / "chat.json").read_text())
    raw["messages"][-1]["interactive_response"]["version"] = "irui/99"
    (tmp_path / "chat.json").write_text(json.dumps(raw))
    fallback = ConversationStore(tmp_path / "chat.json").visible_messages()[-1]
    assert fallback.interactive_response is None and fallback.content == str(result)
    assert ChatMessage(role="user", content="hello", interactive_response=example()).interactive_response is None


def test_disabled_and_ordinary_turns_do_not_receive_ui_guidance_or_new_history_fields(tmp_path):
    model = Replies(["Plain reply", "Plain reply", "Plain reply"])
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    assert not service.interactive_settings.irui_enabled
    service.run("/ui show weekly data")
    assert GUIDANCE not in model.requests[0][0]["content"]
    assert "interactive_response" not in (tmp_path / "chat.json").read_text()
    service.select_interactive_responses(True)
    service.run("hello")
    assert GUIDANCE not in model.requests[1][0]["content"]
    service.run("/ui show weekly data")
    assert GUIDANCE in model.requests[2][0]["content"]
    service.shutdown()


def test_explicit_ui_in_other_languages_skips_auxiliary_image_selection(tmp_path, monkeypatch):
    model = Replies([wire()])
    model.supports_image_generation = True
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    service.select_interactive_responses(True)
    monkeypatch.setattr("app.conversation.orchestrator.detect_language", lambda _: "fr")
    def unexpected(*args, **kwargs):
        raise AssertionError("An explicit UI request must not invoke an image selector.")
    monkeypatch.setattr("app.conversation.turn_presentation.select_visual_intent", unexpected)
    try:
        assert not service.will_generate_images("/ui montre les mesures")
        answer = service.run("/ui montre les mesures")
        assert answer.interactive_response == document() and len(model.requests) == 1
    finally:
        service.shutdown()


def test_preference_persists_and_unreadable_state_is_preserved(tmp_path):
    path = tmp_path / "preference.json"
    settings = InteractiveSettings(JsonStore(path))
    assert not settings.irui_enabled and not path.exists()
    settings.select(True)
    assert InteractiveSettings(JsonStore(path)).irui_enabled
    path.write_text('{"irui_enabled":"invalid"}')
    saved = path.read_bytes()
    settings = InteractiveSettings(JsonStore(path))
    with pytest.raises(ValueError): settings.select(True)
    assert path.read_bytes() == saved and not settings.irui_enabled


def test_t3_tools_settle_before_final_ui_without_new_tools_or_model_loop(harness):
    make, _, project, _, _ = harness
    service, runtime, model = make([call("filesystem.read_text", {"path": str(project / "answer.txt")}), ModelResponse.text(wire())])
    service.select_interactive_responses(True)
    answer = service.run("/ui inspect and show weekly data\n" + str(project))
    assert answer.interactive_response == document()
    assert len(model.requests) == 2 and len(service._turn_result.settled_calls) == 1
    assert service._turn_result.engine_schema == "orsi.t3-runtime.v1"
    assert not any("irui" in name for name in runtime.registry.model_visible_names)


@pytest.mark.parametrize("backend", ["python", "native", "compatible", "responses"])
def test_actual_provider_adapters_use_same_contract_and_fallback_without_extra_request(tmp_path, monkeypatch, backend):
    bodies = []
    if backend == "python":
        from app.inference.llama_backend import LlamaCppInferenceEngine
        engine = object.__new__(LlamaCppInferenceEngine)
        engine.model = SimpleNamespace(create_chat_completion=lambda **body: (bodies.append(body) or
            {"choices": [{"message": {"content": wire()}}]}), close=lambda: None)
        engine.config = SimpleNamespace(temperature=.1, max_tokens=4096)
    elif backend == "native":
        from tests.test_llama_server_inference import completion, scripted_engine
        engine, bodies = scripted_engine([completion({"role": "assistant", "content": wire()})])
        monkeypatch.setattr(engine, "close", lambda: None)
    elif backend == "compatible":
        from app.inference.cloud_backend import OpenAICompatibleInferenceEngine
        from tests.test_cloud_inference import cloud_config
        engine = OpenAICompatibleInferenceEngine(cloud_config(), api_key="synthetic-never-live")
        monkeypatch.setattr(engine, "_request_completion", lambda body, **kw: (bodies.append(body) or
            {"choices": [{"message": {"content": wire()}}]}))
    else:
        from tests.test_openai_tools import scripted_sdk
        from tests.test_openai_phase1 import response
        followup = response("Plain follow-up.", id="resp_followup")
        followup["output"][0]["id"] = "msg_followup"
        engine, client, bodies, _ = scripted_sdk(monkeypatch, [response(wire()), followup])
    if backend in {"python", "native"}:
        engine.context_length, engine.max_response_tokens = 131072, 4096
        monkeypatch.setattr(engine, "count_message_tokens", lambda messages: InferenceEngine.count_message_tokens(engine, messages))
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    service.select_interactive_responses(True)
    try:
        answer = service.run("/ui show weekly data")
        assert answer.interactive_response == document() and len(bodies) == 1
        assert "INTERACTIVE RESPONSE PRESENTATION" in str(bodies[0])
        assert "tools" not in bodies[0] or not bodies[0]["tools"]
        if backend == "responses":
            assert service.store.turns()[0].provider_responses[0].replay.text == wire()
            assert service.run("Ordinary follow-up") == "Plain follow-up."
            assert len(bodies) == 2 and MARKER not in str(bodies[1])
            assert GUIDANCE not in str(bodies[1])
    finally:
        service.shutdown()
    if backend == "responses":
        assert client.is_closed() and engine._runner is None


def test_invalid_and_interrupted_provider_output_falls_back_without_retry(app, tmp_path):
    bad = example()
    bad["root"]["execute"] = "tool"
    model = Replies([wire(bad)])
    service = ConversationService(model, ConversationStore(tmp_path / "bad.json"))
    service.select_interactive_responses(True)
    result = service.run("/ui show weekly data")
    assert result.interactive_response is None and len(model.requests) == 1 and MARKER not in result
    service.shutdown()

    class Interrupted(Replies):
        def respond(self, messages):
            self.requests.append(messages)
            raise IncompleteResponseError("Cut off", CompletionMetadata(finish_reason="length"), wire()[:-3])
    model = Interrupted([])
    service = ConversationService(model, ConversationStore(tmp_path / "interrupted.json"))
    service.select_interactive_responses(True)
    worker = ConversationWorker(service, "/ui show weekly data")
    failures = []
    worker.failed.connect(failures.append)
    worker.run()
    assert len(failures) == 1 and MARKER not in failures[0] and failures[0].interactive_response is None
    assert MARKER not in service.store.visible_messages()[-1].content and len(model.requests) == 1
    service.shutdown()


def test_native_filters_update_all_bound_views_and_stay_per_message(app):
    one, two = InteractiveResponse(document()), InteractiveResponse(document())
    try:
        total = next(widget for node, widget in one.displays if node.id == "total")
        table = one.widgets["table"]
        assert total.text() == "322" and table.model.rowCount() == 7
        node, combo = one.controls["status"]
        combo.setCurrentIndex(combo.findData("active"))
        assert total.text() == "137" and table.model.rowCount() == 3
        assert two.widgets["table"].model.rowCount() == 7
        one.controls["ceiling"][1].setValue(50)
        assert total.text() == "83" and table.model.rowCount() == 2
        one.controls["readyOnly"][1].setChecked(True)
        assert total.text() == "—" and table.model.rowCount() == 0
        one.reset_button.click()
        assert total.text() == "322" and table.model.rowCount() == 7
        assert len(filtered_rows(one.document, "week", one.state)) == 7
    finally:
        one.close(); two.close()


def test_typed_sort_is_stable_null_last_and_csv_cells_are_inert(app):
    columns = document().datasets[0].columns
    rows = [dict(day=name, x=i, throughput=n, comparison=0, status="Ready") for i, (name,n) in enumerate([
        ("=CMD()", 10), ("duplicate-first", 2), ("duplicate-second", 2), ("missing", None), ("\t=SUM(1)", -1)])]
    table = DataTable(columns, rows)
    table.model.sort(2, Qt.SortOrder.AscendingOrder)
    assert [r["throughput"] for r in table.model.rows] == [-1, 2, 2, 10, None]
    assert [r["day"] for r in table.model.rows][1:3] == ["duplicate-first", "duplicate-second"]
    table.model.sort(2, Qt.SortOrder.DescendingOrder)
    assert [r["throughput"] for r in table.model.rows] == [10, 2, 2, -1, None]
    table.copy.click()
    text = QApplication.clipboard().text()
    assert "'=CMD()" in text and "'\t=SUM(1)" in text and ",-1," in text
    table.view.setCurrentIndex(table.model.index(0, 2))
    QTest.keyClick(table.view, Qt.Key.Key_Up, Qt.KeyboardModifier.AltModifier)
    assert [r["throughput"] for r in table.model.rows] == [-1, 2, 2, 10, None]
    table.close()


def test_chart_exact_numeric_axes_gaps_empty_single_point_and_keyboard(app):
    value = example()
    value["root"] = dict(kind="lineChart", id="chart", dataset="week", x="x", axis="number",
                         series=[dict(column="throughput")])
    rows = value["datasets"][0]["rows"]
    rows[0].update(x=0, throughput=-10)
    rows[1].update(x=1, throughput=None)
    rows[2].update(x=10, throughput=0)
    value["datasets"][0]["rows"] = rows[:3]
    chart = InteractiveResponse(validate_document(value))
    try:
        plot = chart.findChild(LinePlot)
        plot.resize(600, 280)
        area, low, high, points = plot.geometry_data()
        assert low == -10 and high == 0 and points[0][1] is None
        assert points[0][0].x() == area.left() and points[0][0].y() == area.bottom()
        assert points[0][2].x() == area.right() and points[0][2].y() == area.top()
        plot.show(); plot.setFocus()
        QTest.keyClick(plot, Qt.Key.Key_Right)
        assert plot.current == 1 and "—" in plot.summary.text()
        plot.set_rows(rows[:1])
        assert len(plot.geometry_data()[3][0]) == 1
        plot.set_rows([])
        assert plot.summary.text() == "No data" and plot.geometry_data()[3] == [[]]
    finally:
        chart.close()


def test_multiple_chart_series_are_lines_without_filled_polygons(app):
    value = example()
    value["root"] = dict(kind="lineChart", id="chart", dataset="week", x="x", axis="number",
                         series=[dict(column="throughput"), dict(column="comparison")])
    rows = value["datasets"][0]["rows"][:3]
    for i, row in enumerate(rows):
        row.update(x=i, throughput=0, comparison=30 if i == 1 else 10)
    value["datasets"][0]["rows"] = rows
    widget = InteractiveResponse(validate_document(value))
    plot = widget.findChild(LinePlot)
    plot.resize(600, 280)
    plot.show()
    app.processEvents()
    area, _, _, _ = plot.geometry_data()
    image = plot.grab().toImage()
    point = (round(area.left() + area.width() * .57), round(area.bottom() - area.height() * .6))
    # This lies inside the closed triangle, away from both lines and grid ticks.
    assert image.pixelColor(*point) not in (QColor("#91bfe0"), QColor("#8fcaac"))
    widget.close()


def test_encrypted_profile_owns_ui_history_and_preference_and_clears_on_lock(tmp_path):
    from app.vault.engine import Vault
    from app.vault.session import ProfileSession
    vault = Vault.create(tmp_path / "profile", b"synthetic-irui-password")
    session = ProfileSession(vault)
    settings = InteractiveSettings(JsonStore(session.storage_path("state/interactive_responses_v1.json")))
    store = ConversationStore(session.storage_path("state/conversation.json"))
    value = example()
    value["title"] = "PRIVATE-IRUI-SENTINEL"
    service = ConversationService(Replies([wire(value)]), store, interactive_settings=settings)
    try:
        settings.select(True)
        service.run("/ui show weekly data")
        assert store.visible_messages()[-1].interactive_response.title == "PRIVATE-IRUI-SENTINEL"
        assert InteractiveSettings(JsonStore(session.storage_path("state/interactive_responses_v1.json"))).irui_enabled
        session.lock()
        assert not settings.irui_enabled and store._recall_snapshots == {}
        for file in (tmp_path / "profile").rglob("*"):
            if file.is_file():
                assert b"PRIVATE-IRUI-SENTINEL" not in file.read_bytes()
    finally:
        service.shutdown(); session.lock()


def test_window_restore_toggle_themes_narrow_geometry_and_literal_labels(app, tmp_path):
    value = example()
    value["root"]["children"][0]["text"] = "<script>never execute</script> & literal text"
    service = ConversationService(Replies([wire(value)]), ConversationStore(tmp_path / "chat.json"))
    service.select_interactive_responses(True)
    service.run("/ui show weekly data")
    window = MainWindow(service, "SYNTHETIC", preferences_store=JsonStore(tmp_path / "preferences.json"))
    window.show()
    try:
        message = window.chat._messages[-1]
        response = message.interactive_response
        assert response is not None
        literal = response.widgets["intro"]
        assert literal.textFormat() == Qt.TextFormat.PlainText and literal.text().startswith("<script>")
        window.theme_controller.repository.add({"manifest": {"version": 1, "id": "contrast", "name": "Contrast",
            "background": {"type": "solid", "color": "#ffffff"},
            "palette": {"surface": "#ffffff", "text": "#000000", "text_muted": "#111111", "border": "#000000", "focus": "#000000"}}, "assets": {}})
        for theme in ("original", "ocean", "conformist", "cyber2077", "contrast"):
            window.theme_controller.select(theme)
            for width in (760, 1280):
                window.resize(width, 850)
                app.processEvents()
                window.chat.refresh_theme()
                app.processEvents()
                assert response.root.width() <= message.width()
                assert response.widgets["metrics"]._active_columns >= 1
            if theme == "cyber2077":
                window.grab().save(str(tmp_path / "irui-2077.png"))
            if theme == "contrast":
                assert response.findChild(LinePlot).series_color(0).lightnessF() < .5
                window.chat._follow_tail = False
                window.chat.verticalScrollBar().setValue(0)
                app.processEvents()
                window.grab().save(str(tmp_path / "irui-contrast-top.png"))
        window.interactive_response_toggle.setChecked(False)
        assert response.isHidden() and not service.interactive_settings.irui_enabled
        assert service.store.visible_messages()[-1].interactive_response is not None
        window.interactive_response_toggle.setChecked(True)
        assert not response.isHidden()
        window.chat._message_bands[-1].copy_message()
        assert QApplication.clipboard().text() == service.store.visible_messages()[-1].content
        window.resize(1280, 1000)
        app.processEvents()
        window.theme_controller.select("original")
        response.set_available_width(300)
        assert response.widgets["metrics"]._active_columns == 1
        window.chat.refresh_theme()
        app.processEvents()
        response.grab().save(str(tmp_path / "irui-full-response.png"))
        window.chat._follow_tail = False
        window.chat.verticalScrollBar().setValue(0)
        app.processEvents()
        window.grab().save(str(tmp_path / "irui-overview.png"))
    finally:
        window.close(); service.shutdown(); app.processEvents()
