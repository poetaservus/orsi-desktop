"""Explicit voice skill selection and disposable installed packages."""

import os
from types import SimpleNamespace

import pytest

from app.runtime.skills import SkillActivationError, SkillActivationErrorCode, SkillRegistry
from app.voice.skills import resolve_spoken_skill
from tests.test_skill_activation import BODY, write_skill


@pytest.fixture
def installed_voice_skill(tmp_path):
    if os.name != "nt":
        pytest.skip("Native Windows skill installation")
    registry = SkillRegistry(global_root=tmp_path / "profile" / "skills")
    desktop = tmp_path / "Desktop"
    source = write_skill(desktop, "brand-kit")
    assert registry.installer().install(source.parent).installed == ("brand-kit",)
    write_skill(desktop, "brand-kit", "Uninstalled duplicate guidance.")
    write_skill(desktop, "external-only", "This skill was never installed.")
    assert registry.get("brand-kit").instructions == BODY
    return registry


def catalog(*names):
    return SimpleNamespace(list=lambda: tuple(SimpleNamespace(name=name) for name in names))


@pytest.mark.parametrize("speech", [
    "Could you please use the Brand Kit skill to write a welcome message?",
    "Use a skill called Brand Kit, then write a welcome message.",
    "Please write a welcome message using the brand–kit skill.",
    "Draft the welcome message with your installed brand kit.",
    "Apply the 'brand-kit' skill and draft a welcome message.",
])
def test_explicit_spoken_directives_match_the_exact_registry_id(speech):
    assert resolve_spoken_skill(speech, catalog("brand-kit", "other")) == "brand-kit"


@pytest.mark.parametrize("speech", [
    "Write a welcome message about a brand kit.",
    "Use the brief to explain the Brand Kit skill.",
    "Write a welcome message without using the Brand Kit skill.",
    "Don't use the Brand Kit skill.",
    "What can I do with the Brand Kit skill?",
])
def test_ordinary_speech_does_not_select_a_skill(speech):
    assert resolve_spoken_skill(speech, catalog("brand-kit")) is None


@pytest.mark.parametrize("speech,code", [
    ("Use the skill to write a welcome message.", SkillActivationErrorCode.INVALID_NAME),
    ("Use the Brand Kit skill.", SkillActivationErrorCode.INVALID_NAME),
    ("Use the External Only skill.", SkillActivationErrorCode.MISSING_SKILL),
    (r"Use the C:\Desktop\brand-kit skill to draft a message.", SkillActivationErrorCode.MISSING_SKILL),
])
def test_unresolved_spoken_selection_requires_clarification(speech, code):
    with pytest.raises(SkillActivationError) as exc:
        resolve_spoken_skill(speech, catalog("brand-kit", "brand_kit"))
    assert exc.value.code == code
    assert resolve_spoken_skill("Use the brand-kit skill.", catalog("brand-kit", "brand_kit")) == "brand-kit"
