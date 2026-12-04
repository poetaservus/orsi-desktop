"""Display-only compact chart ticks retain source data and exact readouts."""
from copy import deepcopy

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter
from PySide6.QtTest import QTest

from app.conversation.interactive import csv_text, validate_document
from app.ui import interactive
from app.ui.interactive import DataTable, InteractiveResponse, LinePlot, _chart_tick_labels
from tests.test_interactive_responses import app, example


@pytest.mark.parametrize("low,high,first,last", [
    (0, 154789, "0", "154.8k"),
    (0, 1000, "0", "1k"),
    (0, 2900000, "0", "2.9M"),
    (0, 4500000000, "0", "4.5B"),
    (0, 6700000000000, "0", "6.7T"),
    (-154789, 0, "-154.8k", "0"),
    (-1000, 1000, "-1k", "1k"),
    (0, 999, "0", "999"),
    (0, .2, "0", "0.2"),
])
def test_axis_ticks_round_with_readable_units_and_distinct_labels(low, high, first, last):
    labels = _chart_tick_labels(low, high)
    assert labels[0] == first and labels[-1] == last
    assert len(labels) == len(set(labels)) == 5
    assert not any("e+" in text or "e-" in text or text == "-0" for text in labels)


def test_narrow_large_range_increases_precision_instead_of_repeating_ticks():
    labels = _chart_tick_labels(2910000, 2980000)
    assert labels[0] == "2.91M" and labels[-1] == "2.98M"
    assert len(set(labels)) == 5 and all(label.endswith("M") for label in labels)


def test_compact_ticks_are_painted_but_years_and_exact_source_values_are_preserved(app, monkeypatch):
    painted = []

    class RecordingPainter(QPainter):
        def drawText(self, *args):
            painted.append(args[-1])
            return super().drawText(*args)

    monkeypatch.setattr(interactive, "QPainter", RecordingPainter)
    value = example()
    rows = value["datasets"][0]["rows"][:2]
    rows[0].update(x=2023, throughput=154789)
    rows[1].update(x=2024, throughput=298123)
    original = deepcopy(rows)
    value["datasets"][0]["rows"] = rows
    value["root"] = dict(kind="lineChart", id="chart", dataset="week", x="x", axis="number",
                         series=[dict(column="throughput")])
    document = validate_document(value)
    panel = InteractiveResponse(document)
    plot = panel.findChild(LinePlot)
    try:
        plot.resize(600, 280)
        plot.show()
        app.processEvents()
        plot.grab()
        assert "154.8k" in painted and "298.1k" in painted
        assert "2023" in painted and "2024" in painted
        assert not any("e+05" in text for text in painted)
        assert "154789" in plot.summary.text()
        QTest.keyClick(plot, Qt.Key.Key_End)
        assert "298123" in plot.summary.text()
        assert panel.findChild(DataTable).model.rows == original
        csv = csv_text(document.datasets[0].columns, document.datasets[0].rows)
        assert "154789" in csv and "298123" in csv
        assert rows == original and plot.rows == original
    finally:
        panel.close()
