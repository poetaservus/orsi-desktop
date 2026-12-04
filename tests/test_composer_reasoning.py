"""Composer choices reach actual request construction and remain per-model preferences."""
import json
import os
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.inference.engine import InferenceUnavailable
from app.settings.motion import SPEEDS
from app.settings.openai_cloud import OpenAIModelCatalog
from app.ui.main_window import MainWindow
from tests.test_openai_selection import make_service


def test_reasoning_switch_reaches_wire_and_restores_sampling_and_history(monkeypatch, tmp_path):
    service, hybrid, cloud, client, requests = make_service(monkeypatch, tmp_path)
    before = cloud.config.model_dump_json()
    try:
        service.run("Synthetic baseline")
        history = service.store.messages()
        identity = hybrid.context_identity
        service.select_cloud_reasoning("medium")
        assert service.store.messages() == history
        assert service.reported_context_tokens() is None
        assert hybrid.context_identity != identity
        assert (hybrid.context_length, hybrid.max_response_tokens) == (32768, 4096)
        service.run("Synthetic reasoning turn")
        service.select_cloud_model("gpt-6.1-sol")
        service.select_cloud_reasoning("high")
        service.run("Synthetic alternate model")
        service.select_cloud_model("gpt-6-luna")
        assert cloud.catalog.current_profile.reasoning_effort == "medium"
        service.select_cloud_reasoning("none")
        service.run("Synthetic restored baseline")
        bodies = [json.loads(request.content) for request in requests]
        assert [body['reasoning']['effort'] for body in bodies] == ['none', 'medium', 'high', 'none']
        assert 'temperature' not in bodies[1] and 'temperature' not in bodies[2]
        assert bodies[0]['temperature'] == bodies[3]['temperature'] == .1
        assert [body['max_output_tokens'] for body in bodies] == [4096, 4096, 1024, 4096]
        assert cloud.config.model_dump_json() == before
        reloaded = OpenAIModelCatalog(cloud.config, tmp_path / 'selection.json')
        assert reloaded.current_profile.reasoning_effort == 'none'
        reloaded.select('gpt-6.1-sol')
        assert reloaded.current_profile.reasoning_effort == 'high'
    finally:
        service.shutdown()
    assert client.is_closed() and cloud._runner is None


def test_reasoning_selection_is_atomic_and_rejects_busy_local_closed(monkeypatch, tmp_path):
    service, hybrid, cloud, client, requests = make_service(monkeypatch, tmp_path)
    try:
        service._run_lock.acquire()
        try:
            with pytest.raises(RuntimeError, match='current response'):
                service.select_cloud_reasoning('medium')
        finally:
            service._run_lock.release()
        with pytest.raises(ValueError):
            service.select_cloud_reasoning('unsupported')
        monkeypatch.setattr(cloud.catalog._reasoning_store, 'save', Mock(side_effect=OSError('private-storage')))
        with pytest.raises(OSError):
            service.select_cloud_reasoning('medium')
        assert cloud.catalog.current_profile.reasoning_effort == 'none'
        hybrid.set_mode('local')
        with pytest.raises(InferenceUnavailable, match='Switch to Cloud'):
            service.select_cloud_reasoning('medium')
        assert not requests
    finally:
        service.shutdown()
    with pytest.raises(RuntimeError, match='closed'):
        service.select_cloud_reasoning('medium')


def test_composer_changes_model_and_reasoning_for_next_api_request(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    service, hybrid, cloud, client, requests = make_service(monkeypatch, tmp_path)
    window = MainWindow(service, 'SYNTHETIC-HOST', inference=hybrid)
    try:
        window.resize(760, 600)
        window.show()
        app.processEvents()
        models, reasoning = window.composer_model_selector, window.reasoning_selector
        assert models.currentText() == 'GPT-6 Luna'
        assert reasoning.current_effort == 'none'
        assert not window.microphone_placeholder.isEnabled()
        reasoning.slider.setValue(cloud.catalog.current_profile.supported_reasoning_efforts.index('medium'))
        service.run('Synthetic composer request')
        assert json.loads(requests[-1].content)['reasoning'] == {'effort': 'medium'}
        models.setCurrentIndex(models.findData('cloud:gpt-6.1-sol'))
        assert cloud.active_model == 'gpt-6.1-sol'
        assert reasoning.slider.maximum() == len(cloud.catalog.current_profile.supported_reasoning_efforts) - 1
        reasoning.slider.setValue(0)
        assert reasoning.current_effort == 'low'
        reasoning.slider.setValue(cloud.catalog.current_profile.supported_reasoning_efforts.index('xhigh'))
        service.run('Synthetic composer alternate model')
        body = json.loads(requests[-1].content)
        assert body['model'] == 'gpt-6.1-sol' and body['reasoning'] == {'effort': 'xhigh'}
        models.setCurrentIndex(models.findData('cloud:gpt-6-luna'))
        assert reasoning.current_effort == 'medium'
        window._set_busy(True)
        assert not models.isEnabled() and not reasoning.isEnabled()
        window._set_busy(False)
        assert models.isEnabled() and reasoning.isEnabled()
        for widget in (models, reasoning, window.microphone_placeholder, window.action_slot):
            rectangle = QRect(widget.mapTo(window.composer, QPoint()), widget.size())
            assert window.composer.rect().contains(rectangle)
            assert rectangle.top() > window.input.mapTo(window.composer, QPoint()).y()
        ordered = (window.composer_tools, models, reasoning, window.microphone_placeholder, window.action_slot)
        centers = [widget.mapTo(window.composer, widget.rect().center()).y() for widget in ordered]
        assert max(centers) - min(centers) <= 1
        for button in (window.send, window.stop):
            assert window.action_slot.rect().contains(button.geometry())
            assert button.geometry().center() == window.action_slot.rect().center()
        for left, right in zip(ordered, ordered[1:]):
            assert left.mapTo(window.composer, QPoint(left.width(), 0)).x() < right.mapTo(window.composer, QPoint()).x()
        assert window.microphone_placeholder.mapTo(window.composer, QPoint()).x() > window.composer.width() / 2
        monkeypatch.setattr(cloud.catalog._reasoning_store, 'save', Mock(side_effect=OSError('private-storage')))
        reasoning.slider.setValue(cloud.catalog.current_profile.supported_reasoning_efforts.index('high'))
        assert reasoning.current_effort == 'medium'
        assert reasoning.level_label.text() == 'Medium'
        assert 'private-storage' not in window.chat._messages[-1]._content
        hybrid.set_mode('local')
        window._sync_cloud_model_selector()
        assert not reasoning.isEnabled()
    finally:
        window.close()
        app.processEvents()


def test_clicking_the_effort_trigger_again_closes_and_cancels_preview(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    service, hybrid, cloud, _, _ = make_service(monkeypatch, tmp_path)
    window = MainWindow(service, 'SYNTHETIC-HOST', inference=hybrid)
    try:
        window.show()
        app.processEvents()
        reasoning = window.reasoning_selector
        QTest.mouseClick(reasoning, Qt.MouseButton.LeftButton)
        assert reasoning.popup.isVisible()
        trigger = reasoning.mapToGlobal(reasoning.rect().center())
        press = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(reasoning.popup.mapFromGlobal(trigger)),
                            QPointF(trigger), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                            Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(reasoning.popup, press)
        assert not reasoning.popup.isVisible()
        QTest.mouseClick(reasoning, Qt.MouseButton.LeftButton)
        assert reasoning.popup.isVisible()
        slider = reasoning.slider
        QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(slider.width() - 15, 15))
        assert slider.sliderPosition() == slider.maximum()
        QTest.mouseClick(reasoning, Qt.MouseButton.LeftButton)
        assert not reasoning.popup.isVisible()
        assert not slider.isSliderDown()
        assert slider.value() == slider.sliderPosition() == 0
        assert cloud.catalog.current_profile.reasoning_effort == 'none'
        QTest.mouseClick(reasoning, Qt.MouseButton.LeftButton)
        assert reasoning.popup.isVisible()
    finally:
        window.close()
        app.processEvents()


def test_composer_selector_animations_follow_appearance_controls(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    service, hybrid, cloud, _, _ = make_service(monkeypatch, tmp_path)
    window = MainWindow(service, 'SYNTHETIC-HOST', inference=hybrid)
    try:
        window.show()
        app.processEvents()
        models, reasoning = window.composer_model_selector, window.reasoning_selector
        window.animation_speed_slider.setValue(SPEEDS.index(0.5))
        models.addItems([f'Synthetic model {number}' for number in range(12)])
        models.showPopup()
        popup = models.view().window()
        model_fade = models.opening.animation
        assert model_fade.duration() == 360 and model_fade.state() == model_fade.State.Running
        model_fade.setCurrentTime(100)
        assert 0 < popup.windowOpacity() < 1
        assert models.view().verticalScrollBar().isVisible()
        QTest.keyClick(models.view(), Qt.Key.Key_Escape)
        assert model_fade.state() == model_fade.State.Stopped and popup.windowOpacity() == 1

        QTest.mouseClick(reasoning, Qt.MouseButton.LeftButton)
        effort_fade = reasoning.opening.animation
        assert effort_fade.duration() == 360 and effort_fade.state() == effort_fade.State.Running
        slider = reasoning.slider
        left, right = 15, slider.width() - 15
        y = slider.height() // 2
        near_end = right - 8
        QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(right, y))
        assert slider._position == slider.maximum()
        for x in (left + 20, right - 50, left + 40, near_end):
            QTest.mouseMove(slider, QPoint(x, y))
            assert slider._position == pytest.approx((x - left) / (right - left) * slider.maximum())
            assert slider.travel.state() == slider.travel.State.Stopped
        assert slider.power_up.state() == slider.power_up.State.Stopped
        assert reasoning.level_label.text() == 'Max'
        assert cloud.catalog.current_profile.reasoning_effort == 'none'
        QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(near_end, y))
        assert slider.travel.duration() == 180 and slider.travel.state() == slider.travel.State.Running
        slider.travel.setCurrentTime(60)
        assert slider.maximum() - 0.2 < slider._position < slider.maximum()
        assert cloud.catalog.current_profile.reasoning_effort == 'max'
        assert slider.power_up.duration() == 1040 and slider.power_up.state() == slider.power_up.State.Running
        slider.power_up.setCurrentTime(400)
        assert 0 < slider._charge < 1

        window.animation_speed_slider.setValue(SPEEDS.index(2.0))
        assert (effort_fade.duration(), slider.travel.duration(), slider.power_up.duration()) == (90, 45, 260)
        assert 0 < slider._charge < 1
        window.reduced_motion_toggle.click()
        assert reasoning.popup.windowOpacity() == 1
        assert slider._position == slider.maximum()
        assert slider.power_up.state() == slider.power_up.State.Stopped
        QTest.keyClick(slider, Qt.Key.Key_Home)
        assert slider._position == slider.minimum()
        QTest.keyClick(slider, Qt.Key.Key_End)
        assert slider._position == slider.maximum()
        assert slider.power_up.state() == slider.power_up.State.Stopped
        QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(near_end, y))
        assert slider._position < slider.maximum()
        QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(near_end, y))
        assert slider._position == slider.maximum()
        assert slider.travel.state() == slider.travel.State.Stopped
        reasoning.popup.hide()
        models.showPopup()
        assert popup.isVisible() and popup.windowOpacity() == 1
        assert model_fade.state() == model_fade.State.Stopped
    finally:
        window.close()
        app.processEvents()


def test_effort_power_up_uses_the_active_model_maximum_after_a_successful_save(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    service, hybrid, cloud, _, _ = make_service(monkeypatch, tmp_path)
    window = MainWindow(service, 'SYNTHETIC-HOST', inference=hybrid)
    try:
        window.show()
        app.processEvents()
        models, reasoning = window.composer_model_selector, window.reasoning_selector
        models.setCurrentIndex(models.findData('cloud:gpt-6.1-sol'))
        highest = cloud.catalog.current_profile.supported_reasoning_efforts[-1]
        QTest.mouseClick(reasoning, Qt.MouseButton.LeftButton)
        slider = reasoning.slider
        with monkeypatch.context() as patch:
            patch.setattr(cloud.catalog._reasoning_store, 'save', Mock(side_effect=OSError('private-storage')))
            QTest.keyClick(slider, Qt.Key.Key_End)
            assert reasoning.current_effort == 'medium'
            assert slider.power_up.state() == slider.power_up.State.Stopped
        QTest.keyClick(slider, Qt.Key.Key_End)
        assert reasoning.current_effort == highest
        assert slider.power_up.state() == slider.power_up.State.Running
        QTest.keyClick(slider, Qt.Key.Key_Escape)
        assert slider.power_up.state() == slider.power_up.State.Stopped
        QTest.mouseClick(reasoning, Qt.MouseButton.LeftButton)
        assert slider._position == slider.maximum()
        assert slider.power_up.state() == slider.power_up.State.Stopped
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize('size', [(760, 600), (1280, 800)])
@pytest.mark.parametrize('intro', [True, False])
def test_composer_popups_open_above_and_slider_commits_only_released_effort(monkeypatch, tmp_path, size, intro):
    app = QApplication.instance() or QApplication([])
    service, hybrid, cloud, client, requests = make_service(monkeypatch, tmp_path)
    window = MainWindow(service, 'SYNTHETIC-HOST', inference=hybrid)
    try:
        window.resize(*size)
        window.show()
        app.processEvents()
        if not intro:
            window._leave_intro_mode()
            window._intro_transition.setCurrentTime(window._intro_transition.duration())
            app.processEvents()
        models, reasoning = window.composer_model_selector, window.reasoning_selector
        frames = []

        class PopupObserver(QObject):
            def eventFilter(self, watched, event):  # noqa: N802
                if event.type() in (QEvent.Type.Show, QEvent.Type.Paint):
                    frames.append((event.type(), watched.frameGeometry()))
                return False

        observer = PopupObserver()
        model_popup = models.view().window()
        model_popup.installEventFilter(observer)
        animate = QApplication.isEffectEnabled(Qt.UIEffect.UI_AnimateCombo)
        try:
            QApplication.setEffectEnabled(Qt.UIEffect.UI_AnimateCombo, True)
            effect_enabled = QApplication.isEffectEnabled(Qt.UIEffect.UI_AnimateCombo)
            for attempt in range(2):
                frames.clear()
                models.showPopup()
                app.processEvents()
                assert QApplication.isEffectEnabled(Qt.UIEffect.UI_AnimateCombo) == effect_enabled
                assert model_popup.isVisible()
                assert any(kind == QEvent.Type.Show for kind, _ in frames)
                assert any(kind == QEvent.Type.Paint for kind, _ in frames)
                for _, frame in frames:
                    assert frame.bottom() < models.mapToGlobal(QPoint()).y()
                    assert models.screen().availableGeometry().contains(frame)
                if attempt == 0:
                    QTest.keyClick(models.view(), Qt.Key.Key_Escape)
                    assert not model_popup.isVisible()
                    assert cloud.active_model == 'gpt-6-luna'
                else:
                    QTest.keyClick(models.view(), Qt.Key.Key_Down)
                    QTest.keyClick(models.view(), Qt.Key.Key_Return)
                    assert not model_popup.isVisible()
                    assert cloud.active_model == 'gpt-6.1-sol'
        finally:
            QApplication.setEffectEnabled(Qt.UIEffect.UI_AnimateCombo, animate)
        models.setCurrentIndex(models.findData('cloud:gpt-6-luna'))
        QTest.mouseClick(reasoning, Qt.MouseButton.LeftButton)
        app.processEvents()
        assert reasoning.popup.isVisible()
        assert reasoning.popup.frameGeometry().bottom() < reasoning.mapToGlobal(QPoint()).y()
        assert reasoning.screen().availableGeometry().contains(reasoning.popup.frameGeometry())
        assert reasoning.model_label.text() == 'GPT-6 Luna'
        slider = reasoning.slider
        end = QPoint(slider.width() - 15, slider.height() // 2)
        QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=end)
        assert reasoning.level_label.text() == 'Max'
        assert cloud.catalog.current_profile.reasoning_effort == 'none'
        QTest.keyClick(slider, Qt.Key.Key_Escape)
        assert not reasoning.popup.isVisible()
        assert reasoning.current_effort == 'none' and slider.value() == 0
        QTest.mouseClick(reasoning, Qt.MouseButton.LeftButton)
        QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=end)
        assert cloud.catalog.current_profile.reasoning_effort == 'max'
        service.run('Synthetic slider request')
        assert json.loads(requests[-1].content)['reasoning'] == {'effort': 'max'}
        QTest.keyClick(slider, Qt.Key.Key_Home)
        assert cloud.catalog.current_profile.reasoning_effort == 'none'
        QTest.keyClick(slider, Qt.Key.Key_Right)
        assert cloud.catalog.current_profile.reasoning_effort == 'low'
        window._set_busy(True)
        assert not reasoning.popup.isVisible() and not reasoning.isEnabled()
        assert not models.isEnabled()
        window._set_busy(False)
        assert reasoning.isEnabled() and models.isEnabled()
        QTest.mouseClick(reasoning, Qt.MouseButton.LeftButton)
        assert reasoning.popup.isVisible()
        window.resize(size[0] + 20, size[1] + 20)
        app.processEvents()
        assert not reasoning.popup.isVisible()
    finally:
        window.close()
        app.processEvents()
    assert client.is_closed() and cloud._runner is None


@pytest.mark.parametrize('saved', [
    {'schema_version': 1, 'efforts': {'gpt-6.1-sol': 'none'}},
    {'schema_version': 1, 'efforts': {'unknown-model': 'high'}},
])
def test_invalid_saved_reasoning_is_rejected_without_rewriting(tmp_path, saved):
    from tests.test_openai_phase1 import config
    path = tmp_path / 'cloud_reasoning_selection_v1.json'
    original = json.dumps(saved)
    path.write_text(original)
    with pytest.raises(ValueError):
        OpenAIModelCatalog(config(), tmp_path / 'selection.json')
    assert path.read_text() == original


def test_selected_luna_reasoning_applies_to_native_tools(monkeypatch):
    from tests.test_openai_tools import scripted_sdk, response, function, capability_definition
    from app.inference.protocol import ModelResponseKind
    payload = response(output=[{'type': 'reasoning', 'id': 'rs_1', 'summary': [],
                               'encrypted_content': 'synthetic-opaque'}, function()])
    engine, client, bodies, _ = scripted_sdk(monkeypatch, [payload])
    try:
        engine.select_reasoning_effort('high')
        result = engine.respond_with_capabilities([{'role': 'user', 'content': 'Synthetic inspection'}], (capability_definition(),))
        assert result.kind == ModelResponseKind.CAPABILITY_CALLS
        assert bodies[0]['model'] == 'gpt-6-luna'
        assert bodies[0]['reasoning'] == {'effort': 'high'}
        assert 'temperature' not in bodies[0]
        assert result.openai_response.items() == payload['output']
    finally:
        engine.close()
