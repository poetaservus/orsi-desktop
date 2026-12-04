"""Profile-scoped voice input preferences with save-before-apply updates."""
from base64 import b64decode
from contextlib import nullcontext
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.ui.ptt_shortcut import ptt_shortcut
from app.voice.models import DEFAULT_LIVE_VOICE, ENGLISH_PACK, GPT_TRANSCRIBE, LIVE_MODELS, LIVE_VOICES, PACKS


class VoicePreferences(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)
    version: Literal[2] = 2
    model: str = ENGLISH_PACK
    live_voice: str = DEFAULT_LIVE_VOICE
    push_to_talk_shortcut: str = Field(default="Space", max_length=80)
    input_device: str | None = Field(default=None, max_length=512, repr=False)

    @field_validator("version", mode="before")
    @classmethod
    def strict_version(cls, value):
        if type(value) is not int:
            raise ValueError("Invalid voice preference version.")
        return value

    @field_validator("model")
    @classmethod
    def known_model(cls, value):
        if value != GPT_TRANSCRIBE and value not in PACKS and value not in LIVE_MODELS:
            raise ValueError("Choose an available speech model.")
        return value

    @field_validator("live_voice")
    @classmethod
    def known_live_voice(cls, value):
        if value not in LIVE_VOICES:
            raise ValueError("Choose an available Live voice.")
        return value

    @field_validator("push_to_talk_shortcut")
    @classmethod
    def single_shortcut(cls, value):
        return ptt_shortcut(value)[1]

    @field_validator("input_device")
    @classmethod
    def bounded_device(cls, value):
        if value is not None and (not value or not value.isascii() or len(value) % 2
                                  or any(char not in "0123456789abcdef" for char in value)):
            raise ValueError("Invalid microphone identifier.")
        return value


class VoiceSettings:
    def __init__(self, store=None, *, session=None, legacy_store=None):
        self._store = store
        self._session = session or getattr(getattr(store, "path", None), "session", None)
        self._current = VoicePreferences()
        self.load_error = False
        self._unregister = None
        with self._operation():
            try:
                missing = object()
                value = self._load(store, missing)
                if value is not missing:
                    if isinstance(value, dict) and "input_language" in value:
                        # Retain the other settings from builds that saved a language hint.
                        value = {key: item for key, item in value.items() if key != "input_language"}
                    if isinstance(value, dict) and value.get("model") in (
                        "vosk-model-small-en-us-0.15",
                        "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
                        "sherpa-onnx-streaming-zipformer-en-2023-06-26",
                    ):
                        value = {**value, "model": ENGLISH_PACK}
                    self._current = VoicePreferences.model_validate(value)
                else:
                    legacy = self._load(legacy_store, None)
                    if isinstance(legacy, dict) and legacy.get("version") == 1:
                        # Keep the original file intact. Invalid old shortcuts or
                        # device IDs fall back independently to the new defaults.
                        for key in ("input_device", "push_to_talk_shortcut"):
                            if key in legacy:
                                try:
                                    value = legacy[key]
                                    if key == "input_device" and value is not None:
                                        value = b64decode(value, altchars=b"-_", validate=True).hex()
                                    self._current = VoicePreferences.model_validate(
                                        {**self._current.model_dump(), key: value})
                                except (ValueError, TypeError):
                                    pass
            except (OSError, ValueError, TypeError):
                self.load_error = True
        if self._session is not None:
            self._unregister = self._session.register(clear=self.close)

    @staticmethod
    def _load(store, default):
        path = getattr(store, "path", None)
        if path is not None and path.exists() and path.stat().st_size > 16384:
            raise ValueError("Voice preference exceeds its bound.")
        return store.load(default) if store is not None else default

    def _operation(self):
        return self._session.operation() if self._session is not None else nullcontext()

    @property
    def current(self):
        with self._operation():
            if self._current is None:
                raise RuntimeError("Voice settings are closed.")
            return self._current

    def select(self, **changes):
        with self._operation():
            if self._current is None:
                raise RuntimeError("Voice settings are closed.")
            if self.load_error:
                raise ValueError("The existing voice preference was preserved.")
            proposed = VoicePreferences.model_validate({**self._current.model_dump(), **changes})
            if self._store is not None:
                exclude = {"live_voice"} if proposed.live_voice == DEFAULT_LIVE_VOICE else None
                self._store.save(proposed.model_dump(mode="json", exclude=exclude))
            self._current = proposed

    def close(self):
        self._current = self._store = None
        if self._unregister is not None:
            self._unregister()
            self._unregister = None
