"""Reviewed OpenAI execution contracts, never inferred from a listing's model ID."""
from dataclasses import dataclass, replace
from typing import Literal, get_args

from app.settings.images import ImageModel

CONTRACT_VERSION = 2
VERIFIED_ON = "2026-11-22"
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
GPT5_EFFORTS = ("minimal", "low", "medium", "high")
PRO_EFFORTS = ("medium", "high", "xhigh")


@dataclass(frozen=True)
class ModelContract:
    name: str
    context: int
    output: int
    input: int
    efforts: tuple[ReasoningEffort, ...]
    source: str
    image_generation: bool = True
    attachments: bool = True
    stream: bool = True
    structured_output: bool = True

    @property
    def default_effort(self) -> ReasoningEffort:
        return "medium" if "medium" in self.efforts else self.efforts[0]


def _chat(model, name, efforts=EFFORTS, *, context=1_050_000, output=128_000, input_limit=None, **features):
    return ModelContract(name, context, output, input_limit if input_limit is not None else context - output,
                         efforts, "https://developers.openai.com/api/docs/models/" + model, **features)


CHAT_CONTRACTS = {
    "gpt-6.2-astra": _chat("gpt-6.2-astra", "GPT-6.2 Astra", EFFORTS[1:]),
    "gpt-6.2-sol": _chat("gpt-6.2-sol", "GPT-6.2 Sol", EFFORTS[1:]),
    "gpt-6.1-sol": _chat("gpt-6.1-sol", "GPT-6.1 Sol", EFFORTS[1:]),
    "gpt-6.1-terra": _chat("gpt-6.1-terra", "GPT-6.1 Terra", EFFORTS),
    "gpt-6-astra": _chat("gpt-6-astra", "GPT-6 Astra", EFFORTS[1:]),
    "gpt-6-sol": _chat("gpt-6-sol", "GPT-6 Sol"),
    "gpt-6-luna": _chat("gpt-6-luna", "GPT-6 Luna"),
    "gpt-5.6-sol": _chat("gpt-5.6-sol", "GPT-5.6 Sol"),
    "gpt-5.6-terra": _chat("gpt-5.6-terra", "GPT-5.6 Terra"),
    "gpt-5.6-luna": _chat("gpt-5.6-luna", "GPT-5.6 Luna"),
    "gpt-6-cyber": _chat("gpt-6-cyber", "GPT-6 Cyber", EFFORTS[1:]),
    "gpt-5.6-cyber": _chat("gpt-5.6-cyber", "GPT-5.6 Cyber", EFFORTS, context=400_000),
    "gpt-5.5": _chat("gpt-5.5", "GPT-5.5", EFFORTS[:-1]),
    "gpt-5.5-pro": _chat("gpt-5.5-pro", "GPT-5.5 Pro", PRO_EFFORTS, stream=False),
    "gpt-5.4": _chat("gpt-5.4", "GPT-5.4", EFFORTS[:-1]),
    "gpt-5.4-pro": _chat("gpt-5.4-pro", "GPT-5.4 Pro", PRO_EFFORTS, structured_output=False),
    "gpt-5.4-mini": _chat("gpt-5.4-mini", "GPT-5.4 mini", EFFORTS[:-1], context=400_000),
    "gpt-5.4-nano": _chat("gpt-5.4-nano", "GPT-5.4 nano", EFFORTS[:-1], context=400_000),
    "gpt-5.3-codex": _chat("gpt-5.3-codex", "GPT-5.3 Codex", EFFORTS[1:-1],
                          context=400_000, image_generation=False),
    "gpt-5.2": _chat("gpt-5.2", "GPT-5.2", EFFORTS[:-1], context=400_000),
    "gpt-5.2-pro": _chat("gpt-5.2-pro", "GPT-5.2 Pro", PRO_EFFORTS, context=400_000,
                       structured_output=False),
    "gpt-5.1": _chat("gpt-5.1", "GPT-5.1", EFFORTS[:4], context=400_000),
    "gpt-5": _chat("gpt-5", "GPT-5", GPT5_EFFORTS, context=400_000),
    "gpt-5-mini": _chat("gpt-5-mini", "GPT-5 mini", GPT5_EFFORTS, context=400_000, image_generation=False),
    "gpt-5-nano": _chat("gpt-5-nano", "GPT-5 nano", GPT5_EFFORTS, context=400_000, image_generation=False),
    "gpt-5-pro": _chat("gpt-5-pro", "GPT-5 Pro", ("high",), context=400_000, output=272_000),
    "o3": _chat("o3", "o3", EFFORTS[1:4], context=200_000, output=100_000),
    "o3-pro": _chat("o3-pro", "o3-pro", EFFORTS[1:4], context=200_000, output=100_000, stream=False),
    "gpt-4.1": _chat("gpt-4.1", "GPT-4.1", ("none",), context=1_047_576, output=32_768),
    "gpt-4.1-mini": _chat("gpt-4.1-mini", "GPT-4.1 mini", ("none",), context=1_047_576, output=32_768),
    "gpt-4o": _chat("gpt-4o", "GPT-4o", ("none",), context=128_000, output=16_384),
    "gpt-4o-mini": _chat("gpt-4o-mini", "GPT-4o mini", ("none",), context=128_000, output=16_384),
    "chat-latest": _chat("chat-latest", "Chat Latest", ("none",), context=400_000),
}

# Exact documented IDs. Family-name matching would admit unreviewed releases
# and could expose private fine-tune IDs in diagnostics.
MODEL_VARIANTS = {
    "gpt-5.5-2026-04-23": "gpt-5.5",
    "gpt-5.5-pro-2026-04-23": "gpt-5.5-pro",
    "gpt-5.4-2026-03-05": "gpt-5.4",
    "gpt-5.4-pro-2026-03-05": "gpt-5.4-pro",
    "gpt-5.4-mini-2026-03-17": "gpt-5.4-mini",
    "gpt-5.4-nano-2026-03-17": "gpt-5.4-nano",
    "gpt-5.2-2025-12-11": "gpt-5.2",
    "gpt-5.2-pro-2025-12-11": "gpt-5.2-pro",
    "gpt-5.1-2025-11-13": "gpt-5.1",
    "gpt-5-2025-08-07": "gpt-5",
    "gpt-5-mini-2025-08-07": "gpt-5-mini",
    "gpt-5-nano-2025-08-07": "gpt-5-nano",
    "gpt-5-pro-2025-10-06": "gpt-5-pro",
    "o3-2025-04-16": "o3",
    "o3-pro-2025-06-10": "o3-pro",
    "gpt-4.1-2025-04-14": "gpt-4.1",
    "gpt-4.1-mini-2025-04-14": "gpt-4.1-mini",
    "gpt-4o-2024-08-06": "gpt-4o",
    "gpt-4o-2024-11-20": "gpt-4o",
    "gpt-4o-mini-2024-07-18": "gpt-4o-mini",
    "gpt-daybreak-red-latest": "gpt-5.6-cyber",
    "gpt-daybreak-blue-latest": "gpt-5.6-sol",
    "gpt-image-2.5-flare-2026-09-08": "gpt-image-2.5-flare",
    "gpt-image-2.5-sunburst-2026-09-08": "gpt-image-2.5-sunburst",
    "gpt-image-2-2026-04-21": "gpt-image-2",
    "gpt-image-1.5-2025-12-16": "gpt-image-1.5",
    "omni-moderation-2024-09-26": "omni-moderation-latest",
    "gpt-realtime-2025-08-28": "gpt-realtime",
    "gpt-realtime-mini-2025-12-15": "gpt-realtime-mini",
    "gpt-audio-2025-08-28": "gpt-audio",
    "gpt-audio-mini-2025-12-15": "gpt-audio-mini",
    "gpt-4o-mini-tts-2025-03-20": "gpt-4o-mini-tts",
    "gpt-4o-mini-tts-2025-12-15": "gpt-4o-mini-tts",
    "gpt-4o-mini-transcribe-2025-03-20": "gpt-4o-mini-transcribe",
    "gpt-4o-mini-transcribe-2025-12-15": "gpt-4o-mini-transcribe",
}
CHAT_CONTRACTS.update({
    variant: replace(CHAT_CONTRACTS[family], name=variant)
    for variant, family in MODEL_VARIANTS.items() if family in CHAT_CONTRACTS
})

MODEL_ROLES = {
    **dict.fromkeys(CHAT_CONTRACTS, "Chat"),
    **dict.fromkeys(get_args(ImageModel), "Image"),
    **dict.fromkeys(("text-embedding-3-large", "text-embedding-3-small", "text-embedding-ada-002"), "Embedding"),
    **dict.fromkeys(("gpt-live-1", "gpt-live-1.1", "gpt-realtime-2.1", "gpt-realtime-2.1-mini",
        "gpt-realtime-2", "gpt-realtime-1.5", "gpt-realtime", "gpt-realtime-mini",
        "gpt-realtime-translate", "gpt-realtime-whisper", "gpt-live-transcribe",
        "gpt-audio-1.5", "gpt-audio", "gpt-audio-mini", "gpt-transcribe", "gpt-4o-transcribe",
        "gpt-4o-mini-transcribe", "gpt-4o-transcribe-diarize", "gpt-4o-mini-tts", "tts-1", "tts-1-hd",
        "whisper-1"), "Audio"),
    **dict.fromkeys(("gpt-oss-20b", "gpt-oss-120b"), "Open weight"),
    **dict.fromkeys(("gpt-6-rosalind", "gpt-rosalind-research", "gpt-rosalind-discovery",
        "gpt-6.2-astra-law", "gpt-6-astra-law", "gpt-5.5-cyber-preview"), "Specialized"),
    "gpt-5-search-api": "Search",
    "omni-moderation-latest": "Moderation",
}
MODEL_ROLES.update({variant: MODEL_ROLES[family] for variant, family in MODEL_VARIANTS.items()})


def model_label(model_id):
    contract = CHAT_CONTRACTS.get(model_id)
    return contract.name if contract is not None else model_id
