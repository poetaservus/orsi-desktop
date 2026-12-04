"""Reviewed, immutable rate versions, independent of model execution profiles."""
from datetime import date
from decimal import Decimal
from functools import cached_property, lru_cache
from hashlib import sha256
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

Rate = Annotated[Decimal, Field(ge=0, le=1000000, allow_inf_nan=False, max_digits=24, decimal_places=12)]
Tier = Literal["default", "fast", "priority", "flex", "batch", "ultrafast"]


class PricingModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class UltrafastPromotion(PricingModel):
    multiplier: Rate
    ends_at: AwareDatetime


class ModelPrice(PricingModel):
    """USD per one million tokens; processing-tier values are multipliers."""
    input: Rate
    cached_input: Rate | None
    write_30m: Rate | None
    write_12h: Rate | None
    output: Rate
    tiers: dict[Tier, Rate]
    long_context: Literal["scaled", "flat", "unpublished"] = "scaled"
    published_through: date | None = None
    ultrafast_promotion: UltrafastPromotion | None = None


class PriceVersion(PricingModel):
    id: str = Field(pattern=r"^[a-z0-9-]{1,64}$")
    currency: Literal["USD"]
    verified_on: date
    source: str
    models: dict[str, ModelPrice] = Field(min_length=1, max_length=128)
    aliases: dict[str, str] = Field(default_factory=dict, max_length=128)
    reference_rates: dict[str, str] = Field(default_factory=dict, max_length=128)
    long_context_above: int = Field(ge=1)
    long_input_multiplier: Rate
    long_output_multiplier: Rate
    regional_multiplier: Rate

    @field_validator("source")
    @classmethod
    def official_source(cls, value):
        if value != "https://developers.openai.com/api/docs/pricing.md":
            raise ValueError("Pricing must name its reviewed official source.")
        return value

    @model_validator(mode="after")
    def known_alias_targets(self):
        if any(alias in self.models or target not in self.models and target not in self.reference_rates
               for alias, target in self.aliases.items()):
            raise ValueError("Pricing aliases must point to published model rates.")
        return self

    def for_model(self, model_id):
        return self.models.get(self.aliases.get(model_id, model_id)) if isinstance(model_id, str) else None

    @cached_property
    def revision(self):
        # Keep the revision of historical versions that predate optional fields.
        payload = json.dumps(self.model_dump(mode="json", exclude_defaults=True), sort_keys=True, separators=(",", ":"))
        return sha256(payload.encode()).hexdigest()


class PricingCatalog(PricingModel):
    schema_version: Literal[1]
    active_version: str
    versions: tuple[PriceVersion, ...] = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def unique_versions(self):
        ids = [version.id for version in self.versions]
        if len(set(ids)) != len(ids) or self.active_version not in ids:
            raise ValueError("Pricing versions must be unique and the active version must exist.")
        return self

    @property
    def active(self):
        return next(version for version in self.versions if version.id == self.active_version)

    @cached_property
    def fingerprint(self):
        return sha256((self.active_version + "|" + "".join(version.revision for version in self.versions)).encode()).hexdigest()

    @cached_property
    def by_revision(self):
        return {version.revision: version for version in self.versions}

    def find(self, revision):
        return self.by_revision.get(revision) if isinstance(revision, str) else None


def load_pricing(path: Path):
    """Missing/damaged pricing must never prevent ordinary inference or status."""
    try:
        if path.stat().st_size > 1024 * 1024:
            return None
        return PricingCatalog.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None


@lru_cache(maxsize=1)
def default_pricing():
    from app.settings.paths import PATHS
    return load_pricing(PATHS.config / "pricing.json")
