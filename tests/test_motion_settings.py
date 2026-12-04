"""Essential persistence, validation and lifecycle checks for motion preferences."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from app.settings.motion import SPEEDS, MotionSettings
from app.state.storage import JsonStore


def test_defaults_are_read_only_and_selection_is_separate_and_profile_scoped(tmp_path):
    preferences = JsonStore(tmp_path / "first/ui.json")
    preferences.save({"theme_id": "original", "unrelated": {"keep": True}})
    original = preferences.path.read_bytes()
    settings = MotionSettings.for_preferences(preferences)
    assert (settings.reduced_motion, settings.speed, settings.load_error) == (False, 1.0, False)
    assert settings.store.path.name == "motion_v1.json"
    assert not settings.store.path.exists()
    for speed in SPEEDS:
        settings.select(speed=speed)
        restored = MotionSettings.for_preferences(preferences)
        assert restored.speed == speed and not restored.reduced_motion
    settings.select(reduced_motion=True)
    assert settings.store.load() == {"schema_version": 1, "reduced_motion": True, "speed": 4.0}
    settings.select(speed=2.0)
    restored = MotionSettings.for_preferences(preferences)
    assert restored.reduced_motion and restored.speed == 2.0
    assert preferences.path.read_bytes() == original
    other = MotionSettings.for_preferences(JsonStore(tmp_path / "second/ui.json"))
    assert not other.reduced_motion and other.speed == 1.0
    temporary = MotionSettings.for_preferences(None)
    temporary.select(reduced_motion=True, speed=0.5)
    assert temporary.store is None and temporary.reduced_motion and temporary.speed == 0.5


@pytest.mark.parametrize("data", [
    b"not JSON",
    b"[]",
    b'{"schema_version":1,"reduced_motion":false}',
    b'{"schema_version":1,"reduced_motion":false,"speed":1,"extra":true}',
    b'{"schema_version":true,"reduced_motion":false,"speed":1}',
    b'{"schema_version":2,"reduced_motion":false,"speed":1}',
    b'{"schema_version":1,"reduced_motion":0,"speed":1}',
    b'{"schema_version":1,"reduced_motion":false,"speed":true}',
    b'{"schema_version":1,"reduced_motion":false,"speed":"1"}',
    b'{"schema_version":1,"reduced_motion":false,"speed":3}',
])
def test_corrupt_or_invalid_saved_preferences_are_preserved(tmp_path, data):
    saved = tmp_path / "motion_v1.json"
    saved.write_bytes(data)
    settings = MotionSettings(JsonStore(saved))
    assert settings.load_error and not settings.reduced_motion and settings.speed == 1.0
    with pytest.raises(ValueError):
        settings.select(reduced_motion=True, speed=2.0)
    assert saved.read_bytes() == data


def test_unreadable_preferences_and_failed_saves_do_not_replace_effective_values(tmp_path, monkeypatch):
    store = JsonStore(tmp_path / "motion_v1.json")
    settings = MotionSettings(store)
    settings.select(reduced_motion=True, speed=1.5)
    original = store.path.read_bytes()

    def fail(_):
        raise OSError("Synthetic unavailable preference")

    monkeypatch.setattr(store, "save", fail)
    with pytest.raises(OSError):
        settings.select(reduced_motion=False, speed=4.0)
    assert settings.reduced_motion and settings.speed == 1.5
    monkeypatch.setattr(store, "load", fail)
    unreadable = MotionSettings(store)
    assert unreadable.load_error
    with pytest.raises(ValueError):
        unreadable.select(speed=2.0)
    assert store.path.read_bytes() == original


def test_invalid_selections_do_not_write_or_change_effective_values(tmp_path):
    store = JsonStore(tmp_path / "motion_v1.json")
    settings = MotionSettings(store)
    for selection in ({"reduced_motion": 1}, {"speed": True}, {"speed": "1"}, {"speed": 3.0}):
        with pytest.raises(ValueError):
            settings.select(**selection)
    assert not settings.reduced_motion and settings.speed == 1.0
    assert not store.path.exists()


def test_profile_session_owns_operations_and_releases_settings_on_close():
    class Session:
        def __init__(self):
            self.operations = 0
            self.callbacks = []

        @contextmanager
        def operation(self):
            self.operations += 1
            yield

        def register(self, *, clear):
            self.callbacks.append(clear)
            return lambda: self.callbacks.remove(clear)

    session = Session()
    saved = []
    store = SimpleNamespace(path=SimpleNamespace(session=session),
                            load=lambda missing: missing, save=saved.append)
    settings = MotionSettings(store)
    assert settings.session is session and session.operations == 1
    settings.select(reduced_motion=True, speed=4.0)
    assert session.operations == 2 and saved[-1]["speed"] == 4.0
    session.callbacks[0]()
    assert settings.closed and settings.store is None
    assert not settings.reduced_motion and settings.speed == 1.0
    assert session.callbacks == []
    settings.close()
    with pytest.raises(ValueError):
        settings.select(speed=2.0)
