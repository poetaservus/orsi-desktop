"""General switch, existing profile persistence and the image-request boundary."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.inference.engine import InferenceUnavailable
from app.settings.images import ImageGenerationSettings, ImageSettingsStore
from app.state.storage import JsonStore
from app.ui.main_window import MainWindow
from tests.test_cloud_attachment_input import native_sdk
from tests.test_image_generation import image_payload
from tests.test_openai_phase1 import response
from tests.test_settings_panel import app


@pytest.mark.parametrize("protected", [False, True])
def test_enabled_uses_existing_image_preferences_and_survives_other_settings(tmp_path, protected):
    session = None
    if protected:
        from app.vault.engine import Vault
        from app.vault.session import ProfileSession
        session = ProfileSession(Vault.create(tmp_path / "profile", b"synthetic image preference password"))
        path = session.storage_path("state/image_generation_v1.json")
    else:
        path = tmp_path / "image_generation_v1.json"
    defaults = ImageGenerationSettings(quality="low", size="1536x1024")
    JsonStore(path).save(defaults.model_dump(mode="json"))  # Existing format, no flag.
    original = path.read_bytes()
    try:
        store = ImageSettingsStore(ImageGenerationSettings(), path)
        assert store.enabled and store.current == defaults and path.read_bytes() == original
        store.select_enabled(False)
        store.select(ImageGenerationSettings(quality="high"))
        reopened = ImageSettingsStore(defaults, path)
        assert not reopened.enabled and reopened.current.quality == "high"
        assert "enabled" not in reopened.current.tool("gpt-6-luna")
        reopened.select_enabled(True)
        assert ImageSettingsStore(defaults, path).enabled
        if session is not None:
            from app.vault.types import VaultLocked
            session.lock()
            with pytest.raises(VaultLocked):
                reopened.select_enabled(False)
    finally:
        if session is not None:
            session.lock()


def test_failed_or_invalid_preference_change_preserves_current_value(tmp_path, monkeypatch):
    store = ImageSettingsStore(ImageGenerationSettings(), tmp_path / "images.json")
    store.select_enabled(True)
    original = store.store.path.read_bytes()
    with pytest.raises(ValueError):
        store.select_enabled("off")
    def denied(*_):
        raise OSError("Synthetic write failure")
    monkeypatch.setattr(store.store, "save", denied)
    with pytest.raises(OSError):
        store.select_enabled(False)
    assert store.enabled and store.store.path.read_bytes() == original


def test_malformed_saved_switch_is_preserved(tmp_path):
    path = tmp_path / "images.json"
    JsonStore(path).save({**ImageGenerationSettings().model_dump(mode="json"), "enabled": "off"})
    original = path.read_bytes()
    with pytest.raises(ValueError):
        ImageSettingsStore(ImageGenerationSettings(), path)
    assert path.read_bytes() == original


def test_off_blocks_creation_and_edits_without_requests_and_on_restores_generation(native_sdk, tmp_path):
    engine, counts, bodies, _ = native_sdk(payloads=[response("Text still works"), image_payload()])
    service = ConversationService(engine, ConversationStore(tmp_path / "chat.json"))
    try:
        service.select_image_generation(False)
        for prompt in ("Generate an image of a blue circle", "/image Make the background blue"):
            assert not service.will_generate_images(prompt)
            with pytest.raises(InferenceUnavailable, match="disabled"):
                service.run(prompt)
        with pytest.raises(InferenceUnavailable, match="disabled"):
            engine.generate_images([])  # Direct callers cannot bypass the switch.
        from tests.test_attachment_processing import image_data
        ref = service.store.attachment_store.import_bytes(image_data(), name="reference.png")
        with pytest.raises(InferenceUnavailable, match="disabled"):
            service.run("/image Make the background blue", attachments=[ref])
        assert not bodies and not counts and not service.store.messages()
        assert service.run("Hello") == "Text still works"
        service._run_lock.acquire()
        try:
            with pytest.raises(RuntimeError, match="current request"):
                service.select_image_generation(True)
        finally:
            service._run_lock.release()
        assert not engine.image_settings.enabled
        service.select_image_generation(True)
        assert service.will_generate_images("Generate an image of a blue circle")
        assert service.run("Generate an image of a blue circle").generated_images
        assert len(bodies) == 2 and bodies[-1]["tools"][0]["type"] == "image_generation"
        assert "enabled" not in bodies[-1]["tools"][0]
    finally:
        service.shutdown()


@pytest.mark.parametrize("theme", ["original", "conformist", "cyber2077"])
def test_general_switch_saves_rolls_back_failures_and_disables_while_busy(app, native_sdk, tmp_path, monkeypatch, theme):
    from app.inference.hybrid import HybridInferenceEngine
    async def listed_models(*_):
        return ()
    monkeypatch.setattr("app.inference.model_discovery.fetch_openai_models", listed_models)
    engine, _, _, _ = native_sdk()
    engine.image_settings = ImageSettingsStore(ImageGenerationSettings(), tmp_path / "images.json")
    hybrid = HybridInferenceEngine(local=None, cloud=engine, default_mode="cloud", fallback_to_local=False)
    service = ConversationService(hybrid, ConversationStore(tmp_path / "chat.json"))
    window = MainWindow(service, "toggle", inference=hybrid)
    try:
        window.resize(1024, 900)
        window.theme_controller.select(theme)
        window.show()
        window.settings_button.click()
        scroll = window.settings_panel.pages.widget(0)
        toggle = window.image_generation_toggle
        scroll.ensureWidgetVisible(toggle)
        app.processEvents()
        assert toggle.isVisible() and toggle.isEnabled() and toggle.isChecked()
        assert toggle.size() == window.notification_toggle.size()
        QTest.mouseClick(toggle, Qt.MouseButton.LeftButton)
        assert not engine.image_settings.enabled and not toggle.isChecked()
        assert not ImageSettingsStore(ImageGenerationSettings(), engine.image_settings.store.path).enabled
        window._set_busy(True)
        assert not toggle.isEnabled()
        window._set_busy(False)
        assert toggle.isEnabled() and not toggle.isChecked()
        original_save = engine.image_settings.store.save
        def denied(*_):
            raise OSError("Synthetic preference write failure")
        monkeypatch.setattr(engine.image_settings.store, "save", denied)
        QTest.mouseClick(toggle, Qt.MouseButton.LeftButton)
        assert not toggle.isChecked() and not engine.image_settings.enabled
        assert "could not be changed" in window.settings_panel.image_generation_feedback.text()
        monkeypatch.setattr(engine.image_settings.store, "save", original_save)
        QTest.mouseClick(toggle, Qt.MouseButton.LeftButton)
        assert toggle.isChecked() and engine.image_settings.enabled
        assert not window.settings_panel.image_generation_feedback.text()
        QTest.qWait(180)
        window.grab().save(str(tmp_path / f"general-image-toggle-{theme}.png"))
        window._clear_profile_view()
        window._closing = True
        window._sync_image_settings()
        assert not toggle.isEnabled() and not toggle.isChecked()
    finally:
        window.close()
        service.shutdown()
