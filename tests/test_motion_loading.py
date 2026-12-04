"""Motion settings apply to startup and remain available while profiles are locked."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QAbstractAnimation
from PySide6.QtWidgets import QWidget

from app.settings.motion import MotionSettings
from app.state.storage import JsonStore
from app.ui.login_appearance import LoginAppearance, startup_motion_policy
from app.ui.motion_runtime import MotionPolicy
from app.ui.profile_application import ProfileApplication
from app.ui.profile_loading import ProfileLoadingCover, ProfileLoadingWindow, run_loading_helper
from app.vault.profiles import ProfileManager
from tests.test_profile_onboarding import close_controller
from tests.test_vault_controls import PASSWORD, build_synthetic, qt, wait_for_unlock


def test_reduced_loading_fallback_never_enters_fade_loop_and_freezes_logo(qt, monkeypatch):
    import app.ui.profile_loading as loading

    def unavailable(*args, **kwargs):
        raise OSError("Synthetic helper failure")

    def no_loop(*args, **kwargs):
        pytest.fail("Reduced loading must not enter a fade event loop")

    monkeypatch.setattr(loading.subprocess, "Popen", unavailable)
    monkeypatch.setattr(loading, "QEventLoop", no_loop)
    previous = QWidget()
    previous.resize(500, 400)
    cover = ProfileLoadingCover(previous, policy=MotionPolicy(True, 2.0))
    try:
        cover.present()
        assert cover.fallback.isVisible() and cover.fallback.windowOpacity() == 1.0
        assert cover.fallback.pulse.state() == QAbstractAnimation.State.Stopped
        assert cover.fallback._breath == 0.0
        cover.dismiss()
        assert cover.fallback is None and cover.process is None
    finally:
        cover.abort()
        cover.deleteLater()
        previous.close()


def test_loading_helper_receives_motion_policy_and_finishes_without_hanging(qt):
    previous = QWidget()
    previous.resize(500, 400)
    cover = ProfileLoadingCover(previous, policy=MotionPolicy(True, 4.0))
    try:
        cover.present()
        assert cover.fallback is None and cover.process.poll() is None
        process = cover.process
        assert process.args[-2:] == ["1", "4.0"]
        cover.dismiss()
        assert process.poll() == 0 and cover.process is None
    finally:
        cover.abort()
        cover.deleteLater()
        previous.close()


def test_loading_pulse_uses_selected_speed(qt):
    previous = QWidget()
    previous.resize(500, 400)
    loading = ProfileLoadingWindow(previous, policy=MotionPolicy(False, 4.0))
    try:
        loading.pulse.start()
        assert loading.pulse.duration() == 800
        assert loading.pulse.state() == QAbstractAnimation.State.Running
    finally:
        loading.pulse.stop()
        loading.close()
        previous.close()


@pytest.mark.parametrize("tail", [("2", "1"), ("1", "3"), ("true", "2"), ("0", "nan")])
def test_loading_helper_rejects_invalid_public_motion_arguments(tail):
    assert run_loading_helper(["0", "0", "500", "400", *tail]) == 2


def test_encrypted_motion_survives_lock_restart_unlock_and_profile_switch(qt, tmp_path):
    root = tmp_path / "application"
    root.mkdir()
    manager = ProfileManager(root)
    first = tmp_path / "first"
    manager.create(first, password=PASSWORD)
    owner = ProfileApplication(qt, root, build_synthetic, manager=manager)
    policy = MotionPolicy(True, 2.0)
    try:
        owner.start()
        owner.window.motion_controller.select(reduced_motion=True, speed=2.0)
        settings = owner.window.motion_controller.settings
        assert settings.session is manager.session
        cache = owner.login_appearance.store.load()
        assert cache["motion"] == {"reduced_motion": True, "speed": 2.0}
        assert set(cache) == {"version", "profile_id", "theme_id", "motion"}
        owner.transition(manager.lock)
        assert settings.closed and settings.store is None
        assert owner.window.service is None
        assert owner.window.motion_controller.snapshot() == policy
        assert owner.window.motion_controller.settings.store is None
        assert startup_motion_policy(manager, root / "state") == policy
    finally:
        close_controller(qt, owner)

    restarted = ProfileApplication(qt, root, build_synthetic)
    try:
        restarted.start()
        assert restarted.window.motion_controller.snapshot() == policy
        page = restarted.window.personal_profile_page
        page.password.setText(PASSWORD.decode())
        page._unlock()
        wait_for_unlock(restarted)
        assert restarted.manager.active
        assert restarted.window.motion_controller.snapshot() == policy
        restarted.transition(lambda: restarted.manager.create(tmp_path / "second", password=PASSWORD))
        assert restarted.window.motion_controller.snapshot() == MotionPolicy()
        assert "motion" not in restarted.login_appearance.store.load()
        restarted.transition(lambda: restarted.manager.select(first, password=PASSWORD))
        assert restarted.window.motion_controller.snapshot() == policy
        restarted.window.motion_controller.select(reduced_motion=False, speed=1.0)
        assert "motion" not in restarted.login_appearance.store.load()
    finally:
        close_controller(qt, restarted)


def test_startup_reads_only_selected_public_cache_or_legacy_motion(tmp_path):
    root = tmp_path / "application"
    root.mkdir()
    state = root / "state"
    manager = ProfileManager(root)
    settings = MotionSettings(JsonStore(state / "motion_v1.json"))
    settings.select(reduced_motion=True, speed=4.0)
    assert startup_motion_policy(manager, state) == MotionPolicy(True, 4.0)
    manager.create(tmp_path / "profile", password=PASSWORD)
    manager.lock()
    assert startup_motion_policy(manager, state) == MotionPolicy()
    cache = LoginAppearance(state / "login_appearance_v1.json")
    cache.store.save({"version": 1, "profile_id": manager.locator.profile_id, "theme_id": "original",
                      "motion": {"reduced_motion": True, "speed": 2.0}})
    assert startup_motion_policy(manager, state) == MotionPolicy(True, 2.0)
    assert cache.motion_for("00000000-0000-0000-0000-000000000001") == MotionPolicy()
    original = b'{"version":1,"motion":{"speed":true}}'
    cache.store.path.write_bytes(original)
    assert startup_motion_policy(manager, state) == MotionPolicy()
    assert cache.store.path.read_bytes() == original


@pytest.mark.parametrize("reduced,speed", [(True, 2.0), (False, 4.0)])
def test_generated_image_handoff_keeps_profile_motion_and_live_updates(qt, tmp_path, reduced, speed):
    from PySide6.QtWidgets import QVBoxLayout

    from app.conversation.attachments import AttachmentStore
    from app.ui.chat import ChatView
    from app.ui.motion_runtime import MotionController
    from tests.test_message_images import image_bytes, wait_for

    store = AttachmentStore(tmp_path / "attachments")
    reference = store.import_bytes(image_bytes("#6272ac"), name="generated.png")
    window = QWidget()
    window.motion_controller = MotionController(window, JsonStore(tmp_path / "ui.json"))
    window.motion_controller.select(reduced_motion=reduced, speed=speed)
    view = ChatView(window, attachment_store=store)
    layout = QVBoxLayout(window)
    layout.addWidget(view)
    window.resize(900, 800)
    window.show()
    frame = None
    try:
        # A cached result is available synchronously during the parentless handoff.
        view.image_loader.image(reference)
        wait_for(lambda: reference.id in view.image_loader._images)
        view.set_thinking(True)
        view.start_image_generation()
        qt.processEvents()
        frame = view.generation_frame
        view.set_thinking(False)
        moved = view.take_generation_frame((reference,))
        assert moved is frame and frame.parent() is None
        assert not frame.active and not frame.timer.isActive()
        assert frame.transition.duration() == (0 if reduced else round(650 / speed))
        if reduced:
            assert frame.transition.state() == QAbstractAnimation.State.Stopped
            assert frame.opacity == pytest.approx(1.0)
        else:
            assert frame.transition.state() == QAbstractAnimation.State.Paused

        message = view.add_message("Agent", "Image generated.", images=(reference,),
                                   generation_frame=moved).message
        assert message.image_strip is frame
        qt.processEvents()
        if reduced:
            assert frame.transition.state() == QAbstractAnimation.State.Stopped
            assert frame.opacity == pytest.approx(1.0)
        else:
            assert frame.transition.state() == QAbstractAnimation.State.Running
            window.motion_controller.select(speed=2.0)
            assert frame.transition.duration() == 325
            window.motion_controller.select(reduced_motion=True)
            assert frame.transition.state() == QAbstractAnimation.State.Stopped
            assert frame.opacity == pytest.approx(1.0)
    finally:
        view.image_loader.clear()
        wait_for(lambda: view.image_loader.pool.activeThreadCount() == 0)
        view.clear_messages()
        if frame is not None and frame.parent() is None:
            frame.deleteLater()
        window.close()
        window.motion_controller.release()
        window.deleteLater()
        qt.processEvents()


def test_reduced_image_viewer_opens_immediately_at_full_opacity(qt, tmp_path):
    from app.conversation.attachments import AttachmentStore
    from app.ui.image_viewer import ImageViewer
    from app.ui.motion_runtime import MotionController
    from tests.test_message_images import image_bytes, wait_for

    store = AttachmentStore(tmp_path / "attachments")
    reference = store.import_bytes(image_bytes("#6272ac"), name="generated.png")
    window = QWidget()
    window.motion_controller = MotionController(window, JsonStore(tmp_path / "ui.json"))
    window.motion_controller.select(reduced_motion=True)
    window.resize(500, 400)
    window.show()
    viewer = ImageViewer(store, (reference,), parent=window)
    try:
        viewer.show()
        assert viewer.isVisible() and viewer.windowOpacity() == pytest.approx(1.0)
        assert viewer.opening.animation.duration() == 0
        assert viewer.opening.animation.state() == QAbstractAnimation.State.Stopped
    finally:
        viewer.hide()
        viewer.loader.clear()
        wait_for(lambda: viewer.loader.pool.activeThreadCount() == 0)
        viewer.reject()
        window.close()
        window.motion_controller.release()
        window.deleteLater()
        qt.processEvents()
