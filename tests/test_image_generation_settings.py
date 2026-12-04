import pytest
from pydantic import ValidationError
from app.settings.images import ImageGenerationSettings, ImageSettingsStore


@pytest.mark.parametrize("model", ("gpt-image-2.5-flare", "gpt-image-2.6-flare", "gpt-image-2.6-sunburst"))
def test_image_settings_are_separate_and_restore(tmp_path, model):
    defaults = ImageGenerationSettings()
    path = tmp_path / "images.json"
    store = ImageSettingsStore(defaults, path)
    chosen = ImageGenerationSettings(model=model, size="1024x1536", quality="low")
    store.select(chosen)
    assert ImageSettingsStore(defaults, path).current == chosen
    assert defaults.size == "1024x1024"
    assert store.current.tool("gpt-6-luna")["model"] == model
    with pytest.raises(ValueError):
        defaults.tool("unsupported")


@pytest.mark.parametrize("update", [{"model": "unknown"}, {"size": "0x0"}, {"quality": "unknown"}, {"output_format": "bmp"}])
def test_invalid_image_settings_are_rejected(update):
    with pytest.raises(ValidationError):
        ImageGenerationSettings.model_validate(update)
