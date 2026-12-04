"""Focused native regressions for filtered tables, controls and chart hover."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QFont, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QToolTip

from app.conversation.interactive import validate_document
from app.ui.interactive import DataTable, InteractiveResponse, LinePlot
from app.ui.main_window import MainWindow
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.ui.fonts import load_font
from tests.test_interactive_responses import Replies, app, document, example, wire


def settle(app):
    for _ in range(5):
        app.processEvents()


@pytest.mark.parametrize("width", [380, 900])
def test_filtered_table_fits_actual_header_wrapped_row_and_scrollbars(app, tmp_path, width):
    data = document().datasets[0]
    rows = [dict(row) for row in data.rows[:3]]
    rows[0]["status"] = "On/off control that filters the displayed chart and table using the same source observations."
    table = DataTable(data.columns, rows, "Available controls")
    table.setFont(QFont(load_font("outfit"), 12))
    table.setStyleSheet("QTableView, QHeaderView { font-size: 18px; }")
    table.resize(width, 450)
    table.show()
    try:
        settle(app)
        assert table.view.rowHeight(0) > table.view.rowHeight(2)
        table.model.sort(1, Qt.SortOrder.DescendingOrder)
        settle(app)
        assert table.view.rowHeight(2) > table.view.rowHeight(0)
        table.set_rows(rows[:1])
        settle(app)
        view = table.view
        rect = view.visualRect(table.model.index(0, 0))
        assert rect.top() >= 0 and rect.bottom() < view.viewport().height()
        assert view.rowHeight(0) > view.fontMetrics().height()
        if width == 380:
            assert view.horizontalScrollBar().maximum() > 0
            assert view.horizontalScrollBar().isVisible()
        table.resize(width, table.sizeHint().height())
        settle(app)
        table.grab().save(str(tmp_path / f"filtered-table-{width}.png"))
        # Font/theme changes must refit an already filtered single-row table.
        table.setStyleSheet("QTableView, QHeaderView { font-size: 22px; }")
        settle(app)
        rect = view.visualRect(table.model.index(0, 0))
        assert rect.bottom() < view.viewport().height()
    finally:
        table.close()


def test_large_table_stays_bounded_and_last_row_is_reachable(app):
    data = document().datasets[0]
    rows = [dict(data.rows[i % 7], x=i) for i in range(100)]
    table = DataTable(data.columns, rows)
    table.resize(400, 450)
    table.show()
    try:
        settle(app)
        assert table.view.height() <= 320 and table.view.verticalScrollBar().maximum() > 0
        last_visible = table.view.indexAt(QPoint(2, table.view.viewport().height() - 2))
        assert last_visible.isValid()
        assert table.view.visualRect(last_visible).bottom() < table.view.viewport().height()
        index = table.model.index(99, 0)
        table.view.scrollTo(index, table.view.ScrollHint.PositionAtBottom)
        settle(app)
        rect = table.view.visualRect(index)
        assert rect.top() >= 0 and rect.bottom() < table.view.viewport().height()
    finally:
        table.close()


def test_control_focus_seamless_arrow_and_equal_action_widths_across_themes(app, tmp_path):
    value = example()
    filters, table = value["root"]["children"][2], value["root"]["children"][-1]
    filters["kind"] = "column"
    value["root"]["children"] = [filters, table]
    service = ConversationService(Replies([wire(value)]), ConversationStore(tmp_path / "chat.json"))
    service.select_interactive_responses(True)
    service.run("/ui show the available controls")
    window = MainWindow(service, "SYNTHETIC")
    window.resize(1280, 1000)
    window.show()
    try:
        response = window.chat._messages[-1].interactive_response
        for theme in ("original", "cyber2077"):
            window.theme_controller.select(theme)
            settle(app)
            slider = response.controls["ceiling"][1]
            combo = response.controls["status"][1]
            combo.setFocus()
            settle(app)
            before = slider.grab().toImage()
            slider.setFocus(Qt.FocusReason.MouseFocusReason)
            settle(app)
            after = slider.grab().toImage()
            # Focus must not paint a perimeter around the slider's groove.
            for x in range(3, before.width() - 3):
                assert before.pixelColor(x, 0) == after.pixelColor(x, 0)
                assert before.pixelColor(x, before.height() - 1) == after.pixelColor(x, after.height() - 1)
            slider.setValue(50)
            settle(app)
            assert response.state["ceiling"] == 50
            copy = response.widgets["table"].copy
            assert copy.width() == response.reset_button.width()
            # Opening from the drawn arrow retains the native popup and keyboard input.
            QTest.mouseClick(combo, Qt.MouseButton.LeftButton, pos=QPoint(combo.width() - 16, combo.height() // 2))
            settle(app)
            assert combo.view().isVisible()
            QTest.keyClick(combo, Qt.Key.Key_Down)
            QTest.keyClick(combo, Qt.Key.Key_Return)
            settle(app)
            assert combo.currentIndex() == 1 and response.state["status"] == "ready"
            response.reset()
            settle(app)
            table_widget = response.widgets["table"]
            assert table_widget.view.geometry().bottom() < copy.geometry().top()
            assert copy.geometry().bottom() < table_widget.height()
            window.chat._follow_tail = False
            window.chat.verticalScrollBar().setValue(0)
            settle(app)
            window.grab().save(str(tmp_path / f"controls-{theme}.png"))
            window.chat.verticalScrollBar().setValue(window.chat.verticalScrollBar().maximum())
            settle(app)
            window.grab().save(str(tmp_path / f"controls-{theme}-bottom.png"))
    finally:
        window.close()
        service.shutdown()
        settle(app)


def move(plot, position):
    event = QMouseEvent(QEvent.Type.MouseMove, position, QPointF(plot.mapToGlobal(position.toPoint())),
                        Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(plot, event)


def test_hover_is_anchored_escaped_and_cleared_when_data_or_pointer_changes(app, monkeypatch):
    value = example()
    value["root"] = dict(kind="lineChart", id="chart", dataset="week", x="day",
                         series=[dict(column="throughput", label="<b>Literal label</b>")])
    widget = InteractiveResponse(validate_document(value))
    plot = widget.findChild(LinePlot)
    plot.resize(700, 280)
    shown, hidden = [], []
    monkeypatch.setattr(QToolTip, "showText", lambda *args: shown.append(args))
    monkeypatch.setattr(QToolTip, "hideText", lambda: hidden.append(True))
    plot.show()
    try:
        settle(app)
        point = plot.geometry_data()[3][0][5]
        move(plot, point)
        assert plot.current == 5 and len(shown) == 1
        assert "&lt;b&gt;Literal label&lt;/b&gt;" in shown[-1][1]
        assert "<b>Literal label</b>" not in shown[-1][1]
        assert plot.toolTip() == ""
        anchor = shown[-1][0]
        move(plot, point + QPointF(2, 1))
        assert len(shown) == 1 and shown[-1][0] == anchor
        move(plot, QPointF(5, 5))
        assert len(hidden) == 1 and plot._hover_target is None
        move(plot, point)
        assert len(shown) == 2
        # Filtering before repaint must not hit cached points from the old rows.
        plot.set_rows(plot.rows[:1])
        move(plot, point)
        assert plot.current == 0 and plot._hover_target is None and len(shown) == 2
        new_point = plot.geometry_data()[3][0][0]
        move(plot, new_point)
        assert len(shown) == 3
        QApplication.sendEvent(plot, QEvent(QEvent.Type.Leave))
        assert plot._hover_target is None
        plot.set_rows([])
        move(plot, new_point)
        assert plot._hover_target is None
    finally:
        widget.close()
