"""Focused checks for the composition examples actually supplied to the model."""
import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame

from app.conversation.interactive import GUIDANCE, IRUIDocument, nodes, present_interactive, validate_document
from app.ui.interactive import InteractiveResponse
from tests.test_interactive_responses import app


def prompt_examples():
    before_schema = GUIDANCE.split("EXACT IRUI DOCUMENT JSON SCHEMA:\n", 1)[0]
    section = before_schema.split("COMPOSITION EXAMPLES (synthetic reference data, not facts for your answer):\n", 1)[1]
    return [json.loads(line) for line in section.splitlines() if line.startswith("{")]


def test_prompt_examples_are_complete_bounded_documents_covering_every_supported_kind():
    examples = prompt_examples()
    assert len(examples) == 2
    documents = [validate_document(value) for value in examples]
    covered = {node.kind for document in documents for node, _ in nodes(document.root)}
    supported = set(IRUIDocument.model_json_schema()["properties"]["root"]["discriminator"]["mapping"])
    assert covered == supported
    assert not documents[0].datasets  # Cards and section lines do not require made-up chart data.
    for value, document in zip(examples, documents):
        wire = "Readable summary.\n```orsi_irui\n" + json.dumps(value) + "\n```"
        result = present_interactive(wire, requested=True)
        assert result.interactive_response == document and result.interactive_issue is None
        assert len(list(nodes(document.root))) <= 14
        assert max(depth for _, depth in nodes(document.root)) <= 4


def test_qualitative_example_renders_cards_and_divider_with_responsive_grouping(app):
    document = validate_document(prompt_examples()[0])
    panel = InteractiveResponse(document)
    try:
        assert set(panel.widgets) == {node.id for node, _ in nodes(document.root)}
        assert panel.widgets["simple"].objectName() == "iruiCard"
        assert panel.widgets["flexible"].objectName() == "iruiCard"
        assert panel.widgets["decisionBoundary"].frameShape() == QFrame.Shape.HLine
        assert not panel.controls and not panel.displays
        panel.root.set_available_width(760)
        assert panel.widgets["options"]._active_columns == 2
        panel.root.set_available_width(300)
        assert panel.widgets["options"]._active_columns == 1
        assert panel.widgets["simpleBody"].text() == "Favors simplicity."
    finally:
        panel.close()


def test_data_example_controls_update_linked_summary_chart_and_table(app):
    from app.ui.interactive import LinePlot
    panel = InteractiveResponse(validate_document(prompt_examples()[1]))
    total = next(widget for node, widget in panel.displays if node.id == "total")
    chart = panel.findChild(LinePlot)
    table = panel.widgets["exact"]
    try:
        assert total.text() == "15.00" and table.model.rowCount() == 2
        choice = panel.controls["status"][1]
        choice.setCurrentIndex(choice.findData("ready"))
        assert total.text() == "5.00" and table.model.rowCount() == 1
        assert [row["amount"] for row in chart.rows] == [5]
        assert table.model.data(table.model.index(0, 0), Qt.ItemDataRole.DisplayRole) == "Step 1"
        panel.reset()
        panel.controls["readyOnly"][1].setChecked(True)
        assert total.text() == "5.00" and len(chart.rows) == 1
        panel.reset()
        panel.controls["ceiling"][1].setValue(4)
        assert table.model.rowCount() == 0 and not chart.rows and total.text() == "—"
        panel.reset()
        assert total.text() == "15.00" and table.model.rowCount() == 2 and len(chart.rows) == 2
    finally:
        panel.close()
