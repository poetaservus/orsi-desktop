"""Explicit OpenAI model contracts; selection is separate from versioned profiles."""
from __future__ import annotations

from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.state.storage import JsonStore
from app.settings.images import ImageGenerationSettings, ImageModel
from app.settings.model_capabilities import CHAT_CONTRACTS, MODEL_ROLES, ReasoningEffort
from app.voice.models import GPT_TRANSCRIBE, LIVE_MODELS


REASONING_EFFORTS = get_args(ReasoningEffort)
# Documented ceilings live in model_capabilities; account access and live
# qualification remain separate from execution-contract validation.


class OpenAIModelProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    id: str
    context_length: int = Field(32_768, ge=1_024)
    max_input_tokens: int = Field(28_672, ge=1_024)
    max_output_tokens: int = Field(4_096, ge=32)
    reasoning_effort: ReasoningEffort = "none"
    temperature: float | None = Field(None, ge=0, le=2, allow_inf_nan=False)
    qualified: bool = False

    @model_validator(mode="after")
    def validate_contract(self):
        contract = CHAT_CONTRACTS.get(self.id)
        if contract is None:
            raise ValueError("OpenAI model is not in the explicit supported profile set.")
        context, output, efforts = contract.context, contract.output, contract.efforts
        if self.context_length > context or self.max_output_tokens > output:
            raise ValueError("OpenAI profile exceeds documented model limits.")
        if self.max_input_tokens + self.max_output_tokens > self.context_length:
            raise ValueError("OpenAI input and output reserves exceed the context limit.")
        if self.reasoning_effort not in efforts:
            raise ValueError("The selected reasoning effort is unsupported by this model.")
        if self.reasoning_effort != "none" and self.temperature is not None:
            raise ValueError("Temperature must be omitted when reasoning is enabled.")
        return self

    @property
    def effective_context_length(self) -> int:
        return min(self.context_length, self.max_input_tokens + self.max_output_tokens)

    @property
    def supported_reasoning_efforts(self) -> tuple[str, ...]:
        return CHAT_CONTRACTS[self.id].efforts


class OpenAIRateLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    requests_per_minute: int = Field(ge=1, le=1_000_000)
    tokens_per_minute: int = Field(ge=1, le=1_000_000_000)


class OpenAIAccountRateLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    schema_version: Literal[1] = 1
    models: dict[str, OpenAIRateLimits] = Field(default_factory=dict)


class OpenAICloudConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    schema_version: Literal[2] = 2
    api: Literal["responses"] = "responses"
    provider_name: Literal["OpenAI"] = "OpenAI"
    base_url: Literal["https://api.openai.com/v1"] = "https://api.openai.com/v1"
    api_key_environment: Literal["OPENAI_API_KEY"] = "OPENAI_API_KEY"
    default_model: str = "gpt-6-luna"
    profiles: tuple[OpenAIModelProfile, ...] = Field(min_length=1, max_length=128)
    timeout_seconds: int = Field(90, ge=5, le=1800)
    max_retries: int = Field(0, ge=0, le=5)
    default_mode: Literal["local", "cloud"] = "local"
    fallback_to_local: bool = False
    rate_limits: dict[str, OpenAIRateLimits] = Field(default_factory=dict)
    image_generation: ImageGenerationSettings = Field(default_factory=ImageGenerationSettings)

    @model_validator(mode="after")
    def validate_profiles(self):
        ids = [profile.id for profile in self.profiles]
        if len(ids) != len(set(ids)):
            raise ValueError("OpenAI profiles must have unique model IDs.")
        if self.default_model not in ids:
            raise ValueError("The default OpenAI model requires an explicit profile.")
        if set(self.rate_limits) - set(ids):
            raise ValueError("Rate limits require a configured OpenAI model.")
        return self

    def profile(self, model_id: str) -> OpenAIModelProfile:
        for profile in self.profiles:
            if profile.id == model_id:
                return profile
        raise ValueError("The selected OpenAI model has no configured profile.")

    @property
    def model_pool(self) -> tuple[str, ...]:
        """Compatibility metadata only; Responses never silently changes models."""
        return tuple(profile.id for profile in self.profiles)


class OpenAIModelSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)
    schema_version: Literal[1] = 1
    model: str


class OpenAIReasoningSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)
    schema_version: Literal[1] = 1
    efforts: dict[str, ReasoningEffort] = Field(default_factory=dict)


class OpenAIModelCatalog:
    def __getattribute__(self, name):
        if name == "current_id":
            from app.vault.session import PersonalPath
            store = object.__getattribute__(self, "_store")
            if store is not None and isinstance(store.path, PersonalPath):
                store.path.session.require_active()
        return object.__getattribute__(self, name)

    def __init__(self, config: OpenAICloudConfig, selection_path: Path | None = None, *, discovery=None):
        self.config = config
        self.discovery = discovery
        self.selection_notice = None
        self._store = JsonStore(selection_path) if selection_path is not None else None
        self._reasoning_store = JsonStore(selection_path.parent / "cloud_reasoning_selection_v1.json") if selection_path is not None else None
        self._reasoning_efforts = {}
        self.current_id = config.default_model
        stored = self._store.load() if self._store is not None else None
        retired_id = None
        if stored is not None:
            saved_id = OpenAIModelSelection.model_validate(stored).model
            if saved_id in CHAT_CONTRACTS:
                self.current_id = saved_id
            else:
                retired_id = saved_id
                self.selection_notice = "The saved model is no longer supported. The configured default is active; your saved preference was preserved."
        if self._reasoning_store is not None:
            saved = self._reasoning_store.load()
            if saved is not None:
                efforts = OpenAIReasoningSelection.model_validate(saved).efforts
                for model_id, effort in efforts.items():
                    if model_id == retired_id:
                        continue
                    self._profile_with_effort(model_id, effort)
                    self._reasoning_efforts[model_id] = effort

    def _base_profile(self, model_id):
        for profile in self.config.profiles:
            if profile.id == model_id:
                return profile
        contract = CHAT_CONTRACTS.get(model_id)
        if contract is None:
            raise ValueError("The selected model has no supported execution contract.")
        # Reserve the documented output allowance inside the model's context
        # window. Generic profile defaults must not limit discovered models.
        output_tokens = contract.output
        return OpenAIModelProfile(id=model_id, context_length=contract.context,
            max_input_tokens=min(contract.input, contract.context - output_tokens),
            max_output_tokens=output_tokens, reasoning_effort=contract.default_effort)

    @property
    def profiles(self):
        ids = [profile.id for profile in self.config.profiles]
        if self.current_id not in ids:
            ids.append(self.current_id)
        if self.discovery is not None:
            for model in self.discovery.snapshot(include_saved=True).models:
                if model.id in CHAT_CONTRACTS and model.id not in ids:
                    ids.append(model.id)
        return tuple(self._base_profile(model_id) for model_id in ids)

    def view(self, snapshot=None):
        if snapshot is None and self.discovery is not None:
            snapshot = self.discovery.snapshot()
        records = {model.id: model for model in snapshot.models} if snapshot is not None else {}
        configured = {profile.id for profile in self.config.profiles}
        image_models = get_args(ImageModel)
        ids = sorted(set(records) | configured | {self.current_id})
        entries = []
        for model_id in ids:
            contract = CHAT_CONTRACTS.get(model_id)
            record = records.get(model_id)
            profile = self._base_profile(model_id) if contract is not None else None
            if profile is not None and model_id in self._reasoning_efforts:
                profile = self._profile_with_effort(model_id, self._reasoning_efforts[model_id])
            if contract is not None:
                support = "Compatible chat"
            elif model_id in LIVE_MODELS or model_id == GPT_TRANSCRIBE:
                support = "Voice settings"
            elif model_id in image_models:
                support = "Image generation settings"
            else:
                support = "Not supported in Orsi yet" if model_id in MODEL_ROLES else "Compatibility unknown"
            entries.append({"id": model_id, "role": MODEL_ROLES.get(model_id, "Unknown"), "support": support,
                "listed": (model_id in records) if snapshot is not None and snapshot.complete else None,
                "configured": model_id in configured, "qualified": bool(profile and profile.qualified),
                "context_length": profile.effective_context_length if profile else None,
                "max_output_tokens": profile.max_output_tokens if profile else None,
                "shutdown_date": record.shutdown_date if record else None})
        return entries

    @property
    def current_profile(self) -> OpenAIModelProfile:
        model_id = self.current_id
        effort = self._reasoning_efforts.get(model_id)
        return self._base_profile(model_id) if effort is None else self._profile_with_effort(model_id, effort)

    def _profile_with_effort(self, model_id, effort):
        profile = self._base_profile(model_id)
        if effort == profile.reasoning_effort:
            return profile
        values = profile.model_dump()
        values.update(reasoning_effort=effort, qualified=False)
        if effort != "none":
            values["temperature"] = None
        return OpenAIModelProfile.model_validate(values)

    def select_reasoning_effort(self, effort: str) -> None:
        self._profile_with_effort(self.current_id, effort)
        efforts = {**self._reasoning_efforts, self.current_id: effort}
        if self._reasoning_store is not None:
            self._reasoning_store.save(OpenAIReasoningSelection(efforts=efforts).model_dump())
        self._reasoning_efforts = efforts

    def select(self, model_id: str) -> None:
        if model_id not in {profile.id for profile in self.profiles}:
            raise ValueError("The selected model is not a configured or discovered chat choice.")
        self._base_profile(model_id)
        if self._store is not None:
            self._store.save(OpenAIModelSelection(model=model_id).model_dump())
        self.current_id = model_id
        self.selection_notice = None
