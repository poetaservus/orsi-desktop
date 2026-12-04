"""Cloud speech choices and integrity-checked local Vosk packs."""
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path


@dataclass(frozen=True)
class SpeechPack:
    label: str
    files: dict[str, str]


ENGLISH_PACK = "vosk-model-en-us-0.22-lgraph"
GPT_TRANSCRIBE = "gpt-transcribe"
LIVE_MODELS = ("gpt-live-1.1", "gpt-live-1")
DEFAULT_LIVE_VOICE = "marin"
# Built-in names from the OpenAI Live session startup schema.
LIVE_VOICES = (
    "alloy", "ash", "ballad", "beacon", "bossa", "brise", "calandria", "cedar",
    "cinder", "compas", "coral", "delta", "destello", "echo", "flitz", "gleam",
    "halo", "harema", "hornero", "juni", "luciernaga", "marin", "meridian", "nira",
    "noeul", "nuri", "pearl", "quartz", "ripple", "sage", "shida", "shimmer",
    "sillage", "stone", "tempo", "verse", "vesper", "willow",
)
PACKS = {
    ENGLISH_PACK: SpeechPack("English · Vosk (Larger)", {
        "am/final.mdl": "c8586dfa7f571b8b01bac8217ef96493690c65aa512b72e6ce5acde39c262afe",
        "am/tree": "cc3f3ecb42b3e4513575e7c43c922eb1cf48657f46414350cdb48c165b51be2b",
        "conf/mfcc.conf": "df62f0c23a628b6a2c2e030d43b72ca992fcbe9f2d6d768946579ae25898570f",
        "conf/model.conf": "f867cc746ce8633b747f723a8b78ea36a6e5db291e8c37bfefc5fb155420b10c",
        "graph/disambig_tid.int": "efbeb98e263f08d2de5477158854bd9e307a35600db4c58a935ccbaf4432e345",
        "graph/Gr.fst": "0edf01f3582de257e89415cd508c21790bb6f0e820e743d87adcafd2bcbd9545",
        "graph/HCLr.fst": "96981cf4a3d5fe9e8f4a5205b681fadec0e85221972c929192b121a9f7e7c175",
        "graph/phones/word_boundary.int": "9f63870f605d47e29a050117d255c4fc2cb1551d903883c0040aa16219856165",
        "graph/phones.txt": "6d01b4f94c7a161fc41a5573ace33f72d0c01b7b6e99cc7d14ffe9526d4fe4ca",
        "graph/words.txt": "2714049587071344be482fa0e6b7b33792020ba689f422f9895dde5bedbd667b",
        "ivector/final.dubm": "76309d6d4f4612de0e6e2c1e836811becaa9a0adc0e0bfff53a90371488a413d",
        "ivector/final.ie": "ed35fa2f46d8853370f89480a53d3e0184ceaab9afef7f112b43cdda492e5326",
        "ivector/final.mat": "29f411865e71494ff1ff03965b3a5812b5c38d3bcdff3e62aa80462978234f4f",
        "ivector/global_cmvn.stats": "3d7d721fa592c21136597955fd550b1f84568d32e4de7adc35d3b9a033e65afe",
        "ivector/online_cmvn.conf": "a2f3571754b64297cb7efb2e7ca3df61995c5a45fcbb97188f90613552bb2dfe",
        "ivector/splice.conf": "9f0c5f7c82d18eaf25d8bce470efa9f7741f88411fe428774bc0a9bb69a24756",
        "README": "722534312e1a64c449a02aa487b231f018c234ea238f19cfe921fcfe19278df4",
    }),
}


def model_files(model_id: str, root: Path | None = None):
    if root is None:
        # Cloud settings import the speech model identifiers during initialization.
        from app.settings.paths import PATHS

        root = PATHS.models / "stt"
    return {name: root / model_id / name for name in PACKS[model_id].files}


def verified_model(model_id: str, root: Path):
    directory = root / model_id
    for name, path in model_files(model_id, root).items():
        try:
            with path.open("rb") as file:
                digest = file_digest(file, "sha256").hexdigest()
        except OSError:
            raise RuntimeError("Install the selected speech pack in models/stt. See Settings → Voice.") from None
        if digest != PACKS[model_id].files[name]:
            raise RuntimeError("The selected speech pack failed its integrity check. Reinstall the pack.")
    # Vosk can open optional files by convention. Qualify the complete pack.
    if {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()} != set(PACKS[model_id].files):
        raise RuntimeError("The selected speech pack contains unexpected files. Reinstall the pack.")
    return directory
