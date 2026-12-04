"""Slider updates retain table state and ease only the chart's presentation."""
import pytest
from PySide6.QtCore import QAbstractAnimation, QPoint, Qt
from PySide6.QtTest import QSignalSpy, QTest

from app.conversation.interactive import filtered_rows
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.ui.interactive import DataModel, DataTable, InteractiveResponse, LinePlot
from app.ui.main_window import MainWindow
from app.ui.motion_runtime import MotionController, MotionPolicy
from tests.test_interactive_responses import Replies, app, document, example, wire
from tests.test_interactive_ui_polish import settle


def test_table_filter_keeps_retained_selection_and_avoids_resets(app):
    data = document().datasets[0]
    table = DataTable(data.columns, data.rows)
    table.resize(700, 400)
    table.show()
    try:
        settle(app)
        table.model.sort(2, Qt.SortOrder.DescendingOrder)
        selected = next(i for i, row in enumerate(table.model.rows) if row["day"] == "Wed")
        table.view.setCurrentIndex(table.model.index(selected, 0))
        resets = QSignalSpy(table.model.modelReset)
        removed = QSignalSpy(table.model.rowsRemoved)
        inserted = QSignalSpy(table.model.rowsInserted)
        rows = [row for row in data.rows if row["throughput"] <= 50]
        table.set_rows(rows)
        settle(app)
        assert table.model.rows == sorted(rows, key=lambda row: row["throughput"], reverse=True)
        assert table.view.currentIndex().data() == "Wed"
        counts = removed.count(), inserted.count()
        table.set_rows(rows)
        settle(app)
        assert (removed.count(), inserted.count()) == counts and resets.count() == 0
        table.copy_csv()
        assert "Wed" in app.clipboard().text() and "Sun" not in app.clipboard().text()
        table.set_rows([])
        table.set_rows(data.rows)
        assert table.model.rowCount() == 7 and resets.count() == 0
        # Chart tables display a column subset but must retain the exact source row.
        projected = DataModel(data.columns[:1], data.rows[:1])
        changed = dict(data.rows[0], throughput=0)
        projected.set_rows([changed])
        assert projected.rows == [changed]
    finally:
        table.close()


def test_drag_coalesces_frames_keeps_table_height_and_flushes_final_value(app, tmp_path):
    response = InteractiveResponse(document())
    response.resize(760, response.sizeHint().height())
    response.show()
    try:
        settle(app)
        slider = response.controls["ceiling"][1]
        table = response.widgets["table"]
        plot = response.findChild(LinePlot)
        total = next(widget for node, widget in response.displays if node.id == "total")
        height = table.view.height()
        resets = QSignalSpy(table.model.modelReset)
        # Press the real handle, then feed a burst before the next UI frame.
        QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(slider.width() - 7, slider.height() // 2))
        assert slider.isSliderDown()
        for value in (90, 80, 70, 60, 50):
            slider.setValue(value)
        assert response.state["ceiling"] == 50 and total.text() == "322"
        QTest.qWait(35)
        settle(app)
        assert table.model.rowCount() == 4 and total.text() == "134"
        assert table.view.height() == height
        assert plot.rows == filtered_rows(response.document, "week", response.state)
        slider.setValue(0)
        QTest.qWait(35)
        settle(app)
        assert table.model.rowCount() == 0 and table.view.isVisible()
        assert table.view.height() == height
        slider.setValue(40)
        # Release before the next timer tick: the exact final state must win.
        QTest.mouseRelease(slider, Qt.MouseButton.LeftButton)
        assert not response._refresh_timer.isActive()
        assert table.model.rowCount() == 3 and total.text() == "86"
        assert plot.rows == filtered_rows(response.document, "week", response.state)
        settle(app)
        assert table.view.height() < height and resets.count() == 0
        response.grab().save(str(tmp_path / "slider-final.png"))
        # Keyboard input remains immediate; reset cancels a pending drag frame.
        QTest.keyClick(slider, Qt.Key.Key_Right)
        assert response.state["ceiling"] == 41
        slider.setSliderDown(True)
        slider.setValue(20)
        response.reset()
        QTest.qWait(35)
        assert total.text() == "322" and table.model.rowCount() == 7
        assert response.state["ceiling"] == 100 and not response._refresh_timer.isActive()
        slider.setSliderDown(False)
    finally:
        response.close()


def test_embedded_drag_keeps_slider_position_and_chat_scroll_still_in_both_themes(app, tmp_path):
    value = example()
    children = value["root"]["children"]
    value["root"]["children"] = [children[2]["children"][1],
                                 children[1]["children"][0], children[-1]]
    service = ConversationService(Replies([wire(value)]), ConversationStore(tmp_path / "chat.json"))
    service.select_interactive_responses(True)
    service.run("/ui show the weekly throughput")
    window = MainWindow(service, "SYNTHETIC")
    window.resize(1280, 1000)
    window.show()
    try:
        response = window.chat._messages[-1].interactive_response
        slider = response.controls["ceiling"][1]
        table = response.widgets["table"]
        for theme in ("original", "cyber2077"):
            response.reset()
            window.theme_controller.select(theme)
            settle(app)
            position = slider.mapTo(window.chat.viewport(), slider.rect().center())
            scroll = window.chat.verticalScrollBar().value()
            slider.setSliderDown(True)
            for value in (70, 40, 0):
                slider.setValue(value)
                QTest.qWait(35)
                settle(app)
                assert slider.mapTo(window.chat.viewport(), slider.rect().center()) == position
                assert window.chat.verticalScrollBar().value() == scroll
            window.grab().save(str(tmp_path / f"slider-drag-{theme}.png"))
            slider.setValue(40)
            slider.setSliderDown(False)
            settle(app)
            index = table.model.index(table.model.rowCount() - 1, 0)
            assert table.view.visualRect(index).bottom() < table.view.viewport().height()
            window.grab().save(str(tmp_path / f"slider-released-{theme}.png"))
    finally:
        window.close()
        service.shutdown()
        settle(app)


@pytest.mark.parametrize("reduced", [False, True])
def test_chart_transition_is_continuous_and_uses_existing_motion_policy(app, reduced):
    response = InteractiveResponse(document())
    response.motion_controller = MotionController(response)
    response.motion_controller.use_policy(MotionPolicy(reduced, 2.0))
    response.show()
    try:
        settle(app)
        plot = response.findChild(LinePlot)
        original = list(plot.rows)
        before = plot._visual_geometry()[3][0][1]
        plot.set_rows(original[:4], animate=True)
        target = plot.geometry_data()[3][0][1]
        if reduced:
            assert plot._transition.state() == QAbstractAnimation.State.Stopped
            assert plot._visual_geometry()[3][0][1] == target
        else:
            assert plot._transition.duration() == 70
            assert plot._visual_geometry()[3][0][1] == before
            plot._transition.setCurrentTime(35)
            halfway = plot._visual_geometry()[3][0][1]
            assert min(before.x(), target.x()) < halfway.x() < max(before.x(), target.x())
            # A new frame starts at the current visible position, not the old target.
            plot.set_rows(original[:3], animate=True)
            assert plot._visual_geometry()[3][0][1] == halfway
            response.motion_controller.use_policy(MotionPolicy(True, 2.0))
            assert plot._transition.state() == QAbstractAnimation.State.Stopped
            assert plot._visual_geometry() == plot.geometry_data()
        assert plot.rows == original[:4 if reduced else 3]
        plot.set_rows(original, animate=True)
        response.hide()
        assert plot._transition.state() == QAbstractAnimation.State.Stopped
        assert not response._refresh_timer.isActive()
    finally:
        response.close()
        response.motion_controller.release()
