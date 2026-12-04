"""Dropdown filtering animates presentation while exact linked data settles immediately."""
from copy import deepcopy

import pytest
from PySide6.QtCore import QAbstractAnimation
from PySide6.QtTest import QSignalSpy

from app.conversation.interactive import filtered_rows
from app.ui.interactive import InteractiveResponse, LinePlot
from app.ui.motion_runtime import MotionController, MotionPolicy
from tests.test_interactive_responses import app, document
from tests.test_interactive_ui_polish import settle


@pytest.fixture
def response(app):
    panel = InteractiveResponse(document())
    panel.motion_controller = MotionController(panel)
    panel.motion_controller.use_policy(MotionPolicy(False, 2.0))
    panel.resize(800, panel.sizeHint().height())
    panel.show()
    settle(app)
    yield panel
    panel.close()
    panel.motion_controller.release()
    settle(app)


def finish(table, plot):
    table._filter_transition.setCurrentTime(table._filter_transition.duration())
    plot._transition.setCurrentTime(plot._transition.duration())


def test_dropdown_eases_linked_chart_and_table_with_immediate_exact_data(response, app):
    combo = response.controls["status"][1]
    table = response.widgets["table"]
    plot = response.findChild(LinePlot)
    source = deepcopy(response.document.model_dump())
    old_height = table.view.height()
    old_point = plot._visual_geometry()[3][0][1]
    resets = QSignalSpy(table.model.modelReset)
    combo.setCurrentIndex(combo.findData("active"))
    expected = filtered_rows(response.document, "week", response.state)
    assert plot.rows == table.model.rows == expected
    assert resets.count() == 0
    assert plot._visual_geometry()[3][0][0] == old_point
    settle(app)
    assert plot._transition.state() == table._filter_transition.state() == QAbstractAnimation.State.Running
    assert plot._transition.duration() == table._filter_transition.duration() == 70
    table._filter_transition.setCurrentTime(35)
    plot._transition.setCurrentTime(35)
    assert table._height_target < table.view.height() < old_height
    assert .7 < table._filter_opacity.opacity() < 1
    point = plot._visual_geometry()[3][0][0]
    target = plot.geometry_data()[3][0][0]
    assert min(old_point.x(), target.x()) < point.x() < max(old_point.x(), target.x())
    finish(table, plot)
    assert table._filter_opacity.opacity() == 1 and not table._filter_opacity.isEnabled()
    assert response.document.model_dump() == source


def test_rapid_disjoint_choices_retarget_current_display_without_stale_data(response, app):
    combo = response.controls["status"][1]
    table = response.widgets["table"]
    plot = response.findChild(LinePlot)
    combo.setCurrentIndex(combo.findData("ready"))
    settle(app)
    table._filter_transition.setCurrentTime(35)
    old_height, old_opacity = table.view.height(), table._filter_opacity.opacity()
    combo.setCurrentIndex(combo.findData("active"))
    assert table.view.height() == old_height
    assert table._filter_opacity.opacity() == old_opacity
    expected = filtered_rows(response.document, "week", response.state)
    assert plot.rows == table.model.rows == expected
    assert plot._fade_transition and plot._visual_geometry() == plot.geometry_data()
    settle(app)
    finish(table, plot)
    assert table.view.height() == table.view.maximumHeight()
    assert not table._filter_pending and not plot._fade_transition


def test_empty_and_restored_results_transition_without_clearing_exact_state(response, app):
    combo = response.controls["status"][1]
    table = response.widgets["table"]
    plot = response.findChild(LinePlot)
    combo.setCurrentIndex(combo.findData("active"))
    response.controls["readyOnly"][1].setChecked(True)
    settle(app)
    assert table.model.rows == plot.rows == []
    assert table.view.isVisible() and not table.empty.isVisible()
    assert plot.summary.text() == "No data" and plot._fade_transition
    finish(table, plot)
    assert table.empty.isVisible() and not table.view.isVisible()
    combo.setCurrentIndex(0)
    settle(app)
    expected = filtered_rows(response.document, "week", response.state)
    assert table.view.isVisible() and table.model.rows == plot.rows == expected
    assert plot._fade_transition
    finish(table, plot)
    assert not table.empty.isVisible() and table._filter_opacity.opacity() == 1


def test_reduced_motion_and_hide_finish_pending_transitions(response, app):
    table = response.widgets["table"]
    plot = response.findChild(LinePlot)
    combo = response.controls["status"][1]
    combo.setCurrentIndex(combo.findData("active"))
    settle(app)
    response.motion_controller.use_policy(MotionPolicy(True, 2.0))
    assert table._filter_transition.state() == plot._transition.state() == QAbstractAnimation.State.Stopped
    assert table._filter_opacity.opacity() == 1 and not table._filter_opacity.isEnabled()
    combo.setCurrentIndex(combo.findData("ready"))
    settle(app)
    expected = filtered_rows(response.document, "week", response.state)
    assert table.model.rows == plot.rows == expected
    assert table._filter_transition.state() == plot._transition.state() == QAbstractAnimation.State.Stopped
    response.motion_controller.use_policy(MotionPolicy(False, 2.0))
    combo.setCurrentIndex(0)
    response.hide()  # Including the interval before the queued table-fit callback.
    assert not table._filter_pending and not table._fit_timer.isActive()
    assert table._filter_opacity.opacity() == 1
    assert table._filter_transition.state() == plot._transition.state() == QAbstractAnimation.State.Stopped
    response.show()
    settle(app)
    assert table.model.rowCount() == len(response.document.datasets[0].rows)


def test_reset_and_slider_press_cancel_pending_dropdown_motion(response, app):
    table = response.widgets["table"]
    combo = response.controls["status"][1]
    combo.setCurrentIndex(combo.findData("active"))
    settle(app)
    response.reset()
    assert table._filter_transition.state() == QAbstractAnimation.State.Stopped
    assert not table._filter_pending and table._filter_opacity.opacity() == 1
    combo.setCurrentIndex(combo.findData("ready"))
    settle(app)
    slider = response.controls["ceiling"][1]
    slider.setSliderDown(True)
    assert table._interacting and table._filter_transition.state() == QAbstractAnimation.State.Stopped
    slider.setSliderDown(False)
    settle(app)
    assert not table._interacting
