from base64 import urlsafe_b64encode

import pytest

from app.settings.voice import VoiceSettings
from app.state.storage import JsonStore
from app.voice.models import ENGLISH_PACK, model_files, verified_model
from app.voice.recognizer import VoskRecognizer


def test_retired_language_hint_preserves_saved_voice_preferences(tmp_path):
    from app.voice.models import GPT_TRANSCRIBE

    store = JsonStore(tmp_path / "voice.json")
    store.save({"version": 2, "model": GPT_TRANSCRIBE, "input_language": "hu",
                "push_to_talk_shortcut": "F8", "input_device": "12ab"})
    before = store.path.read_bytes()
    settings = VoiceSettings(store)
    assert not settings.load_error
    assert settings.current.model == GPT_TRANSCRIBE
    assert settings.current.push_to_talk_shortcut == "F8"
    assert settings.current.input_device == "12ab"
    assert store.path.read_bytes() == before
    settings.select(push_to_talk_shortcut="F9")
    assert "input_language" not in store.load()


def test_live_voice_round_trips_through_existing_preferences(tmp_path):
    store = JsonStore(tmp_path / "voice.json")
    original = {"version": 2, "model": "gpt-live-1.1", "push_to_talk_shortcut": "F8", "input_device": "12ab"}
    store.save(original)
    before = store.path.read_bytes()
    settings = VoiceSettings(store)
    assert settings.current.live_voice == "marin" and store.path.read_bytes() == before
    settings.select(live_voice="quartz")
    assert VoiceSettings(store).current.live_voice == "quartz"
    assert store.load() == {**original, "live_voice": "quartz"}
    with pytest.raises(ValueError, match="Choose an available Live voice"):
        settings.select(live_voice="unknown")
    assert settings.current.live_voice == "quartz" and store.load()["live_voice"] == "quartz"
    settings.select(live_voice="marin")
    assert store.load() == original


@pytest.mark.parametrize("shortcut", ["Escape", "Return", "Ctrl+Enter", "Alt+F4", "Ctrl+K, Ctrl+C", "Ctrl+C"])
def test_reserved_shortcut_cannot_replace_preference(shortcut):
    settings = VoiceSettings()
    with pytest.raises(ValueError):
        settings.select(push_to_talk_shortcut=shortcut)
    assert settings.current.push_to_talk_shortcut == "Space"


def test_migration_preserves_legacy_bytes_and_writes_new_preferences(tmp_path):
    legacy = JsonStore(tmp_path / "voice_preferences_v1.json")
    current = JsonStore(tmp_path / "voice_preferences_v2.json")
    legacy.save({"version": 1, "push_to_talk_shortcut": "Ctrl+K", "input_language": "hu",
                 "input_device": urlsafe_b64encode(b"microphone").decode(), "voice": "shimmer"})
    before = legacy.path.read_bytes()
    settings = VoiceSettings(current, legacy_store=legacy)
    assert settings.current.model == ENGLISH_PACK
    assert settings.current.push_to_talk_shortcut == "Ctrl+K"
    assert settings.current.input_device == b"microphone".hex()
    assert not current.path.exists()
    settings.select(push_to_talk_shortcut="F8")
    assert legacy.path.read_bytes() == before
    assert VoiceSettings(current, legacy_store=legacy).current.push_to_talk_shortcut == "F8"
    assert set(current.load()) == {"version", "model", "push_to_talk_shortcut", "input_device"}


def test_missing_and_corrupt_model_stop_before_native_loading(tmp_path):
    with pytest.raises(RuntimeError, match="Install"):
        VoskRecognizer(ENGLISH_PACK, tmp_path).initialize()
    first_file = next(iter(model_files(ENGLISH_PACK, tmp_path).values()))
    first_file.parent.mkdir(parents=True)
    first_file.write_text("corrupt model file")
    with pytest.raises(RuntimeError, match="integrity"):
        verified_model(ENGLISH_PACK, tmp_path)


@pytest.mark.parametrize("old_model", [
    "vosk-model-small-en-us-0.15",
    "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
    "sherpa-onnx-streaming-zipformer-en-2023-06-26",
])
def test_vosk_replaces_old_model_without_rewriting_preferences(tmp_path, old_model):
    saved = JsonStore(tmp_path / "voice.json")
    saved.save({"version": 2, "model": old_model, "push_to_talk_shortcut": "F8",
                "input_device": "12ab"})
    before = saved.path.read_bytes()
    current = VoiceSettings(saved).current
    assert current.model == ENGLISH_PACK
    assert current.push_to_talk_shortcut == "F8"
    assert current.input_device == "12ab"
    assert saved.path.read_bytes() == before
