import base64
from dataclasses import replace
import json
import os
from struct import pack
from threading import Event
from time import monotonic
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QAbstractAnimation, QObject, Qt, Signal
from PySide6.QtMultimedia import QAudioFormat, QtAudio
from PySide6.QtWidgets import QApplication

from app.agent.contracts import AgentRunStatus
from app.conversation.personality import get_personality
from app.conversation.prompt import CORE_BEHAVIOR
from app.inference.openai_backend import normalize_tool_response
from app.inference.protocol import ModelResponse
from app.runtime.semantic_progress import NarrativeEvent, NarrativeItem, OperationKind
from app.settings.voice import VoicePreferences
from app.ui import live_voice
from app.ui.main_window import MainWindow
from app.ui.motion_runtime import MotionPolicy
from app.voice.live import DEFAULT_LIVE_MODEL, LiveConnection, start_event
from app.voice import live_audio
from app.voice.live_audio import PcmConverter
from app.voice.models import DEFAULT_LIVE_VOICE, ENGLISH_PACK, LIVE_MODELS, LIVE_VOICES
from app.voice.orchestrator import Delegation, TaskState, TranscriptDelta, VoiceOrchestrator
from tests.test_api_model_discovery import install_listing
from tests.test_attachment_composer import wait_for
from tests.test_cloud_attachment_input import native_sdk
from tests.test_openai_selection import make_service
from tests.test_openai_tools import function
from tests.test_skill_activation import BODY, skill_payload
from tests.test_t3_orchestration import Replay, call, harness
from tests.test_voice_skills import installed_voice_skill


def propose(store, offset, name, text="Read answer.txt."):
    store.transcript(TranscriptDelta(text, offset - 800, offset))
    return store.propose(Delegation(name, offset))


def test_delegation_queue_and_reconnect_do_not_replay_tasks():
    tasks = VoiceOrchestrator()
    tasks.transcript(TranscriptDelta("Read", 900, 1100))
    tasks.transcript(TranscriptDelta("answer.txt.", 1250, 1400))
    task, reason = tasks.propose(Delegation("first", 1500))
    assert not reason and task.request == "Read answer.txt."
    assert tasks.propose(Delegation("first", 1500)) == (None, "")
    assert tasks.propose(Delegation("duplicate-speech", 1500))[0] is None
    assert tasks.start_next().id == task.id
    queued = [propose(tasks, i * 4000, str(i))[0] for i in range(1, 4)]
    assert all(queued) and tasks.start_next() is None
    assert "full" in propose(tasks, 16_000, "overflow")[1]
    assert tasks.cancel(queued[1].id).state == TaskState.CANCELLED
    tasks.begin_connection()
    assert [item.id for item in tasks.pending()] == [task.id, queued[0].id, queued[2].id]
    assert tasks.propose(Delegation("first", 1500))[0] is None
    assert tasks.settle(queued[0].id, AgentRunStatus.COMPLETED) is None
    finished = tasks.settle(task.id, AgentRunStatus.COMPLETED, "Verified result")
    assert finished.state == TaskState.COMPLETED and not finished.request
    assert tasks.start_next().id == queued[0].id


@pytest.mark.parametrize(("speech", "expected"), [
    (", you can ask the model to move them into the text folder in my documents",
     "Move them into the text folder in my documents"),
    ("Yes, could you ask the worker to read Report.TXT, but don't change it?",
     "Yes, read Report.TXT, but don't change it?"),
    ("yes", "yes"),
    ("same folder", "same folder"),
    ("Only if there are two copies, ask the worker to mark one for review.",
     "Only if there are two copies, ask the worker to mark one for review."),
])
def test_voice_delegation_cleans_the_handoff_without_changing_short_replies_or_scope(speech, expected):
    task, reason = propose(VoiceOrchestrator(), 2400, "handoff", speech)
    assert not reason and task.request == expected


def test_leading_transcript_punctuation_does_not_expose_a_chat_command():
    task, reason = propose(VoiceOrchestrator(), 2400, "handoff", ", /status")
    assert task is None and "could not be submitted" in reason


def test_unmatched_delegation_expires_without_reusing_its_late_transcript():
    tasks = VoiceOrchestrator()
    missing = Delegation("missing", 2400)
    assert tasks.propose(missing, wait_for_transcript=True) is None
    assert "Please repeat" in tasks.propose(missing)[1]
    tasks.transcript(TranscriptDelta("Read the original file.", 1400, 2400))
    assert tasks.propose(missing) == (None, "")
    task, status = propose(tasks, 4000, "follow-up", "Why didn’t the second task start?")
    assert task is None and "No voice tasks are waiting" in status
    task, _ = propose(tasks, 6600, "new-request", "Why did the build fail? Check the logs.")
    assert task.request == "Why did the build fail? Check the logs."


def test_control_actions_target_one_task_and_wait_for_safe_restart():
    tasks = VoiceOrchestrator()
    first, _ = propose(tasks, 2000, "first")
    tasks.start_next()
    second, _ = propose(tasks, 4000, "second")
    assert tasks.cancel("unknown") is None
    assert tasks.revise(second.id, "Read another file.").request == "Read another file."
    assert tasks.revise(first.id, "Read a different file.").state == TaskState.STOPPING
    assert len(tasks.pending()) == 2
    assert tasks.cancel(first.id) is None and tasks.start_next() is None
    assert tasks.settle(first.id, AgentRunStatus.CANCELLED).state == TaskState.CANCELLED
    revised = tasks.start_next()
    assert revised.id not in {first.id, second.id} and revised.request == "Read a different file."
    assert tasks.revise(revised.id, "Run this later.").state == TaskState.STOPPING
    assert tasks.settle(revised.id, AgentRunStatus.INCOMPLETE, "Unverified output").state == TaskState.FAILED
    assert tasks.start_next().id == second.id


def test_task_outcomes_and_credential_data_are_bounded():
    tasks = VoiceOrchestrator()
    blocked, reason = propose(tasks, 2000, "one", "Use sk-proj-abcdefghijklmnop as the key.")
    assert blocked is None and reason
    task, _ = propose(tasks, 4000, "two")
    tasks.start_next()
    done = tasks.settle(task.id, AgentRunStatus.COMPLETED, "Answer sk-proj-abcdefghijklmnop " * 90, needs_input=True)
    assert done.state == TaskState.INPUT_REQUIRED and "sk-" not in done.result
    assert len(done.result.encode()) < 500
    assert VoicePreferences().model == ENGLISH_PACK
    assert VoicePreferences(model=DEFAULT_LIVE_MODEL).model == DEFAULT_LIVE_MODEL


@pytest.mark.parametrize("speech", [
    "How do I create a picture of a forest?",
    "Do not create an image of the forest.",
    "Generate a prompt for an image of a forest.",
    '"Create an image of a forest."',
    "Generate an image of a forest after I confirm the prompt.",
    "Generate an image of a forest, but don't start yet.",
])
def test_image_fallback_admits_only_explicit_user_creation(speech):
    tasks = VoiceOrchestrator()
    tasks.transcript(TranscriptDelta("Create an image of a forest.", 500, 1000), assistant=True)
    tasks.transcript(TranscriptDelta(speech, 1800, 2400))
    assert tasks.propose_image_from_speech() == (None, "")
    assert not tasks.pending()


def test_image_task_cannot_finish_with_a_text_only_success_claim():
    tasks = VoiceOrchestrator()
    task, _ = propose(tasks, 2400, "image", "Create an image of a forest.")
    tasks.start_next()
    finished = tasks.settle(task.id, AgentRunStatus.COMPLETED, "Image generated.")
    assert finished.state == TaskState.FAILED and finished.result == "No generated image was saved in chat."


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


def test_wire_decodes_native_live_audio_and_never_forwards_raw_errors(qt):
    event = start_event(DEFAULT_LIVE_MODEL)
    assert event["type"] == "session.start" and event["session"]["delegation"]["type"] == "client"
    wire = LiveConnection()
    frames, requests, errors, closures, spoken = [], [], [], [], []
    wire.audio_received.connect(frames.append)
    wire.delegated.connect(requests.append)
    wire.failed.connect(errors.append)
    wire.closed.connect(closures.append)
    wire.assistant_transcript.connect(spoken.append)
    wire._started_at = monotonic()
    wire._receive('{"type":"session.started"}')
    chunk = pack("<h", 8000)
    wire._receive(json.dumps({"type": "session.output_audio.delta", "delta": base64.b64encode(chunk).decode()}))
    delegation = {"type": "session.delegation.created", "event_id": "evt-one", "offset_ms": 100,
                  "delegation": {"id": "task", "target": "client"}}
    wire._receive(json.dumps(delegation))
    wire._receive(json.dumps(delegation))
    assert frames == [chunk] and requests == [Delegation("task", 100)]
    wire._receive(json.dumps({"type": "session.output_transcript.delta", "delta": "The folder is Documents.",
                              "start_ms": 200, "end_ms": 900}))
    assert spoken == [TranscriptDelta("The folder is Documents.", 200, 900)]
    wire._receive('{"type":"error","error":{"code":"rate_limit_exceeded","message":"private"}}')
    assert len(errors) == len(closures) == 1 and "rate limited" in errors[0] and "private" not in errors[0]
    assert not wire.ready and not wire.timer.isActive()


@pytest.mark.parametrize("model", LIVE_MODELS)
@pytest.mark.parametrize("personality_id,language_code,language_instruction", [
    ("choom", "hu", "Preferred reply language: Hungarian (hu)."),
    ("original", "en", "Preferred reply language: English (en)."),
    ("choom", "auto", "Auto: use the language of the latest user's own request."),
])
def test_wire_sends_selected_voice_in_session_start(qt, monkeypatch, model, personality_id,
                                                      language_code, language_instruction):
    personality = get_personality(personality_id)
    wire = LiveConnection(voice="quartz", personality=personality, language_code=language_code)
    monkeypatch.setattr("app.voice.live.QSslSocket.supportsSsl", lambda: True)
    monkeypatch.setattr(wire.socket, "open", lambda _request: None)
    sent = []
    monkeypatch.setattr(wire, "_send", sent.append)
    try:
        wire.open("test-key-never-live", model)
        wire._connected()
        assert len(sent) == 1 and sent[0]["type"] == "session.start"
        assert sent[0]["session"]["audio"]["output"] == {"voice": "quartz"}
        assert sent[0]["session"]["model"] == model
        instructions = sent[0]["session"]["instructions"]
        assert instructions.startswith(CORE_BEHAVIOR + "\n\n")
        assert instructions.count(personality.guidance) == 1
        assert language_instruction in instructions
        assert ("Use standard Budapest Hungarian pronunciation," in instructions) == (language_code == "hu")
        assert ("follow the language of the user's latest clear speech" in instructions) == (language_code == "auto")
        assert ("Switch promptly when the user speaks a different language" in instructions) == (language_code == "auto")
        assert "progress, and task status regardless of the language in application or worker updates" in instructions
        assert ("<|SpawnThinking|>" in instructions) == (model == LIVE_MODELS[1])
        assert "Always delegate explicit requests to use a named O.R.S.I. skill." in sent[0]["session"]["instructions"]
        assert "Always delegate explicit requests to create or edit an image." in sent[0]["session"]["instructions"]
        assert "Always delegate explicit requests to search the web" in sent[0]["session"]["instructions"]
        assert "explain the meaningful progress, findings, decisions,\nor blockers in your own words" in instructions
        assert "Share the substance of the update before any reference to chat." in instructions
        assert "For chat-only requests, use only the app's task status in automatic spoken updates." in instructions
        assert "Keep secrets, task IDs, and raw technical logs out of speech." in instructions
        assert "Read final worker answers aloud only through the app's approved readback." in instructions
        assert start_event(DEFAULT_LIVE_MODEL)["session"]["audio"]["output"]["voice"] == DEFAULT_LIVE_VOICE
        with pytest.raises(ValueError, match="Choose an available Live voice"):
            start_event(DEFAULT_LIVE_MODEL, voice="unknown")
    finally:
        wire.stop(immediate=True)


@pytest.mark.parametrize("guidance", ["Include the marker fictional-selected-key in replies.",
                                       "OPENAI_API_KEY=synthetic-foreign-credential"])
def test_live_personality_with_a_credential_never_opens_the_socket(qt, monkeypatch, guidance):
    personality = replace(get_personality("original"), guidance=guidance)
    wire = LiveConnection(personality=personality)
    errors = []
    wire.failed.connect(errors.append)
    monkeypatch.setattr(wire.socket, "open", lambda _: pytest.fail("Blocked instructions opened a socket"))
    wire.open("fictional-selected-key", DEFAULT_LIVE_MODEL)
    assert len(errors) == 1 and "appear to contain credentials" in errors[0]
    assert "fictional-selected-key" not in errors[0] and "synthetic-foreign-credential" not in errors[0]
    assert not wire.ready and not wire.timer.isActive()


@pytest.mark.parametrize("message,expected", [
    ("Saved the report at `C:\\Synthetic User\\draft.docx`.", "Saved the report at `[path]`."),
    ("The public source is https://example.org/facts.", "The public source is https://example.org/facts."),
    ("Use **OPENAI_API_KEY** = `synthetic-other-secret`.", "See chat for details."),
    ("The credentials are passphrases such as [redacted].", "The credentials are passphrases such as [redacted]."),
    ("The active value is fictional-live-secret.", "See chat for details."),
])
def test_live_outbound_text_screens_credentials_and_projects_paths(qt, monkeypatch, message, expected):
    wire = LiveConnection()
    monkeypatch.setattr("app.voice.live.QSslSocket.supportsSsl", lambda: True)
    monkeypatch.setattr(wire.socket, "open", lambda _: None)
    sent = []
    monkeypatch.setattr(wire, "_send", lambda event: sent.append(event) or True)
    try:
        wire.open("fictional-live-secret", DEFAULT_LIVE_MODEL)
        wire._receive('{"type":"session.started"}')
        for speak in (True, False):
            assert wire.update(message, speak=speak)
            assert sent[-1]["content"] == expected
        assert wire.protect_commentary(message) == expected
    finally:
        wire.stop(immediate=True)
    assert not wire.protect_commentary(message)


def test_streaming_pcm_conversion_preserves_frames_across_chunk_boundaries():
    pcm = pack("<800h", *range(800))
    whole = PcmConverter(48000, 24000, channels=2).convert(pcm)
    split = PcmConverter(48000, 24000, channels=2)
    chunks = [split.convert(pcm[index:index + 53]) for index in range(0, len(pcm), 53)]
    assert b"".join(chunks) == whole and len(whole) == 400


def test_live_playback_prefills_then_preserves_pcm_order(qt, monkeypatch):
    clock = [1.0]
    monkeypatch.setattr(live_audio, "monotonic", lambda: clock[0])
    speaker = live_audio.LiveSpeaker()
    played = []
    processed = [0]
    speaker.sink = SimpleNamespace(state=lambda: QtAudio.State.IdleState,
                                   bytesFree=lambda: 16800, bufferSize=lambda: 16800,
                                   processedUSecs=lambda: processed[0])
    speaker.io = SimpleNamespace(write=lambda pcm: (played.append(pcm), len(pcm))[1])
    speaker.converter = PcmConverter(24000, 24000)
    speaker._format = QAudioFormat()
    speaker._format.setSampleRate(24000)
    speaker._format.setChannelCount(1)
    speaker._format.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    speaker._prefill = speaker._format.bytesForDuration(live_audio._PREFILL_US)
    speaker.limit = 96000
    first, second, third = (pack("<2400h", *([value] * 2400)) for value in (0, 2, 0))
    speaker.play(first)
    clock[0] += 0.125
    speaker.play(second, level=0.8)
    clock[0] += 0.075
    assert not played and speaker.timer.isActive()
    speaker.play(third)
    assert played == [first + second + third] and not speaker.timer.isActive()
    assert speaker.speech_pending
    assert speaker.output_level == 0.0  # Copying audio into the sink does not advance playback.
    processed[0] = 50_000
    assert speaker.output_level == 0.0
    processed[0] = 150_000
    assert speaker.output_level == 0.8
    processed[0] = 200_000
    assert not speaker.speech_pending  # The last 100 ms are silence.
    assert speaker.output_level == 0.0
    speaker.play(first)
    clock[0] += 0.36
    speaker._write()
    assert played[-1] == first and not speaker.timer.isActive()


class FakeMic(QObject):
    audio = Signal(bytes)
    failed = Signal(str)
    format = (24000, 1, "<i2")
    active = False

    def start(self, device, *, rate):
        assert rate == 24000
        self.active = True

    def stop(self):
        self.active = False


class FakeSpeaker(QObject):
    failed = Signal(str)
    active = False
    speech_pending = False
    output_level = 0.0
    played = 0

    def start(self):
        self.active = True

    def play(self, pcm, *, level=0.0):
        assert self.active
        self.played += 1
        self.output_level = level

    def stop(self):
        self.active = False
        self.output_level = 0.0


class FakeWire(QObject):
    started = Signal()
    audio_received = Signal(bytes)
    user_text = Signal(object)
    assistant_text = Signal(str)
    assistant_transcript = Signal(object)
    delegated = Signal(object)
    acknowledged = Signal(str)
    failed = Signal(str)
    closed = Signal(object)
    ready = False

    def __init__(self, parent, *, voice, personality=None, language_code="auto"):
        super().__init__(parent)
        self.voice = voice
        self.personality = personality
        self.language_code = language_code
        self.updates = []
        self.input_chunks = 0

    def open(self, _api_key, model):
        assert model == DEFAULT_LIVE_MODEL
        self.start_request = start_event(model, voice=self.voice, personality=self.personality,
                                         language_code=self.language_code)
        self.ready = True
        self.started.emit()

    def update(self, text, delegation_id=None, *, speak=False):
        event_id = str(len(self.updates))
        self.updates.append((event_id, text, delegation_id, speak))
        return event_id

    def protect_commentary(self, text, *, omit_blocked=False):
        return text

    def input_audio(self, _):
        self.input_chunks += 1

    def stop(self, *, immediate=False):
        if self.ready:
            self.ready = False
            self.closed.emit({})


@pytest.fixture
def live_media(monkeypatch):
    monkeypatch.setattr(live_voice, "Microphone", FakeMic)
    monkeypatch.setattr(live_voice, "LiveSpeaker", FakeSpeaker)
    monkeypatch.setattr(live_voice, "LiveConnection", FakeWire)


@pytest.fixture
def live_window(qt, harness, live_media):
    make, _, project, _, _ = harness
    windows = []

    def open_window(responses, *, first_send=False, worker_model="gpt-6.1-sol"):
        service, _, model = make(responses)
        service.select_voice_settings(model=DEFAULT_LIVE_MODEL)
        service.select_directory(project)
        backend = SimpleNamespace(active_model=worker_model, open_live_voice=lambda wire, model: wire.open(None, model))
        inference = SimpleNamespace(mode="cloud", available_modes=("cloud",), context_length=128000,
            cloud=backend, cloud_provider_name="OpenAI", cloud_has_api_key=True,
            consume_notice=lambda: None, close=lambda: None)
        window = MainWindow(service, "test", inference=inference)
        windows.append(window)
        window.resize(1280, 800)
        window.show()
        qt.processEvents()
        if first_send:
            window.create_new_session()
        window._view_directory = project
        window.input.setPlainText("preserve this typed draft")
        window._open_voice()
        assert window._live_voice.connected
        return window, model, project / "answer.txt"

    yield open_window
    for window in windows:
        window.close()
        wait_for(lambda: window.thread is None)
        window.close()


def delegate(wire, text, *, name="voice-1", time=2400):
    wire.user_text.emit(TranscriptDelta(text, time - 1000, time))
    wire.delegated.emit(Delegation(name, time))


def test_voice_picker_applies_to_the_next_live_session(live_window):
    window, _, _ = live_window([])
    live = window._live_voice
    page = window.voice_settings_page
    first_wire = live.transport
    assert first_wire.voice == DEFAULT_LIVE_VOICE

    window._toggle_settings()
    window.settings_panel.show_section("Voice")
    assert not live.connected and page.live_voice.isVisible()
    assert tuple(page.live_voice.itemData(i) for i in range(page.live_voice.count())) == LIVE_VOICES
    page.live_voice.setCurrentIndex(page.live_voice.findData("quartz"))
    page.model.setCurrentIndex(page.model.findData(ENGLISH_PACK))
    assert not page.live_voice.isVisible()
    page.model.setCurrentIndex(page.model.findData(DEFAULT_LIVE_MODEL))
    assert page.live_voice.isVisible() and page.live_voice.currentData() == "quartz"
    assert window.service.voice_settings.current.live_voice == "quartz"

    window._toggle_settings()
    window._open_voice()
    assert live.connected and live.transport is not first_wire and live.transport.voice == "quartz"


def test_live_reopens_with_profile_personality_and_reply_language(live_window, monkeypatch):
    from app.ui.main_window import BottomGlassPane

    monkeypatch.setattr(BottomGlassPane, "_soften", lambda self, pixmap: pixmap)
    window, _, _ = live_window([])
    live = window._live_voice
    first_wire = live.transport
    default = get_personality("orsi-default")
    auto_instructions = first_wire.start_request["session"]["instructions"]
    assert default.guidance in auto_instructions
    assert "follow the language of the user's latest clear speech" in auto_instructions
    assert "Use standard Budapest Hungarian pronunciation," not in auto_instructions

    window._toggle_settings()
    assert not live.connected and not live.microphone.active
    window.personality_selector.setCurrentIndex(window.personality_selector.findData("choom"))
    window.response_language_selector.setCurrentIndex(window.response_language_selector.findData("hu"))
    window._toggle_settings()
    window._open_voice()

    assert live.connected and live.transport is not first_wire
    instructions = live.transport.start_request["session"]["instructions"]
    assert get_personality("choom").guidance in instructions
    assert default.guidance not in instructions
    assert "Preferred reply language: Hungarian (hu)." in instructions
    assert "Use standard Budapest Hungarian pronunciation," in instructions


def test_live_delegates_to_selected_chat_only_model_across_switches(qt, live_media, monkeypatch, tmp_path):
    service, inference, cloud, client, requests = make_service(monkeypatch, tmp_path)
    discovered = "gpt-4.1-mini-2025-04-14"
    install_listing(monkeypatch, ("gpt-6-luna", discovered))
    cloud.catalog.discovery = cloud.model_discovery
    window = None
    try:
        assert cloud.model_discovery.refresh().wait(3)
        assert not service.agent_enabled
        service.select_voice_settings(model=DEFAULT_LIVE_MODEL)
        window = MainWindow(service, "test", inference=inference)
        window.resize(1280, 800)
        window.show()
        qt.processEvents()
        selector = window.composer_model_selector
        selector.setCurrentIndex(selector.findData(f"cloud:{discovered}"))
        window._open_voice()
        voice = window._live_voice
        wire = voice.transport
        assert voice.connected and voice.microphone.active

        sequence = ((discovered, 32_768), ("gpt-6-luna", 4_096), (discovered, 32_768))
        for index, (model, limit) in enumerate(sequence, start=1):
            selector.setCurrentIndex(selector.findData(f"cloud:{model}"))
            assert cloud.active_model == model and inference.max_response_tokens == limit
            assert voice.connected and voice.transport is wire
            voice._assistant_until = monotonic() + 20
            delegate(wire, f"Help me plan a study session for topic {index}.", name=f"voice-{index}", time=2400 * index)
            wait_for(lambda: len(voice.tasks.recent()) == index and window.thread is None)
            assert voice.tasks.recent()[-1].state == TaskState.COMPLETED
            voice._assistant_until = 0
            wait_for(lambda: sum(update[3] for update in wire.updates) == index)
            message = next(update for update in reversed(wire.updates) if update[3])
            assert message[2] == f"voice-{index}" and message[1].endswith("See chat for details.")
            wire.acknowledged.emit(message[0])

        bodies = [json.loads(request.content) for request in requests]
        assert [(body["model"], body["max_output_tokens"]) for body in bodies] == list(sequence)
        assert all(not body.get("tools") for body in bodies)
        runner_thread = cloud._runner._thread
    finally:
        if window is None:
            service.shutdown()
        else:
            window.close()
            wait_for(lambda: window._close_complete)
    assert client.is_closed() and not runner_thread.is_alive()
    assert voice.transport is None and not voice.microphone.active and not voice.speaker.active


def test_live_caption_replaces_one_line_after_a_fade_and_honors_reduced_motion(live_window):
    window, _, _ = live_window([])
    caption = window._live_caption
    voice = window._live_voice
    wire = voice.transport
    voice.speaker.speech_pending = True
    wire.audio_received.emit(pack("<h", 6000))
    caption._fade.setCurrentTime(caption._fade.duration())
    QApplication.processEvents()
    width = caption.contentsRect().width()
    assert width > 200
    assert not caption.wordWrap() and caption.height() >= caption.fontMetrics().height()

    first = "This line stays in place."
    while caption.fontMetrics().horizontalAdvance(first + " Steady") <= width:
        first += " Steady"
    wire.assistant_text.emit(first)
    wire.assistant_text.emit("\nContinuation appears after the fade.")
    assert caption.text() == first and not window.input.toPlainText()
    assert caption.isVisible() and not window._voice_hint.isVisible()

    caption._hold.start(0)
    wait_for(lambda: caption._fade.state() == QAbstractAnimation.State.Running)
    caption._fade.setCurrentTime(caption._fade.duration() // 2)
    assert 0 < caption._opacity.opacity() < 1 and caption.text() == first
    caption._fade.setCurrentTime(caption._fade.duration())
    assert caption.text() == "Continuation appears after the fade."
    assert caption._opacity.opacity() == 1

    caption._hold.start(0)
    wait_for(lambda: caption._fade.state() == QAbstractAnimation.State.Running)
    caption._fade.setCurrentTime(caption._fade.duration())
    assert caption.isHidden()
    assert window._voice_hint.isHidden() and window.voice_status.isHidden()
    wire.assistant_text.emit("Another phrase.")
    assert caption.text() == "Another phrase."

    window.motion_controller.use_policy(MotionPolicy(reduced_motion=True))
    caption._hold.start(0)
    wait_for(caption.isHidden)
    wire.assistant_text.emit("A final phrase.")
    window._close_voice_view()
    assert caption.isHidden() and not caption._hold.isActive()
    assert window.input.toPlainText() == "preserve this typed draft"


def test_live_listening_stays_for_the_user_and_orb_follows_both_speakers(live_window):
    window, _, _ = live_window([])
    caption = window._live_caption
    orb = window.voice_orb
    voice = window._live_voice
    wire = voice.transport
    assert caption.isVisible() and caption.text() == "Listening"
    assert caption.font().pixelSize() == 13
    center = caption.geometry().center()
    speech = pack("<960h", *([6000] * 960))
    voice.microphone.audio.emit(speech)
    wire.user_text.emit(TranscriptDelta("Hello", 100, 200))
    voice._tick()
    mic_level = orb._pending_level
    assert wire.input_chunks == 1 and mic_level > 0.5
    assert caption.text() == "Listening" and caption._opacity.opacity() == 1.0

    orb.reset_input_level()
    wire.audio_received.emit(pack("<h", 1600) * 960)
    voice.microphone.audio.emit(speech)
    voice._tick()
    assert voice.speaking and voice.speaker.played == 1 and wire.input_chunks == 2
    assert 0.5 < orb._pending_level == voice.speaker.output_level < mic_level
    assert caption._fade.state() == QAbstractAnimation.State.Running
    caption._fade.setCurrentTime(caption._fade.duration() // 2)
    assert caption.text() == "Listening" and 0 < caption._opacity.opacity() < 1
    wire.assistant_text.emit("Here is the result.")
    assert caption.text() == "Listening"
    caption._fade.setCurrentTime(caption._fade.duration())
    assert caption.text() == "Here is the result."
    assert caption.font().pixelSize() == 16 and caption.geometry().center() == center
    assert window._voice_hint.isHidden() and window.voice_status.isHidden()

    voice._assistant_until = 0
    voice.speaker.speech_pending = True
    voice._tick()
    assert voice.speaking
    voice.speaker.speech_pending = False
    voice.speaker.output_level = 0.0
    voice._tick()
    assert not voice.speaking and caption.text() == "Here is the result."
    caption._hold.stop()
    caption._fade.start()
    caption._fade.setCurrentTime(caption._fade.duration())
    assert caption.text() == "Listening" and caption._opacity.opacity() == 1.0
    assert window.input.accessibleDescription() == "OpenAI Live connected"
    orb.reset_input_level()
    voice.microphone.audio.emit(speech)
    assert orb._pending_level == mic_level and caption.text() == "Listening"

    window.motion_controller.use_policy(MotionPolicy(reduced_motion=True))
    wire.audio_received.emit(speech)
    assert caption.isHidden()
    voice._assistant_until = 0
    voice.speaker.output_level = 0.0
    voice._tick()
    assert caption.text() == "Listening"
    wire.failed.emit("Live disconnected. Reconnect to keep talking.")
    assert caption.isHidden()
    assert not window._voice_hint.isHidden()
    assert window._voice_hint.text() == "Live disconnected. Reconnect to keep talking."


def test_live_remains_responsive_during_delegated_work_and_reconnects(live_window):
    started, release = Event(), Event()
    holder = {}

    def read(_):
        started.set()
        assert release.wait(5)
        return call("filesystem.read_text", {"path": str(holder["path"])})

    window, model, path = live_window([read, ModelResponse.text("The disposable file says before.")], first_send=True)
    holder["path"] = path
    voice = window._live_voice
    first_wire = voice.transport
    try:
        first_wire.audio_received.emit(bytes(4800))
        assert not voice.speaking and voice.speaker.played == 1
        delegate(first_wire, "Read answer.txt and tell me what it says.")
        first_wire.delegated.emit(Delegation("voice-1", 2400))
        wait_for(started.is_set)
        assert window.thread is not None and len(voice.tasks.pending()) == 1
        active = voice.tasks.active_id
        first_wire.audio_received.emit(pack("<960h", *([6000] * 960)))
        assert voice.speaking and voice.speaker.played == 2
        first_wire.assistant_text.emit("I can explain circular imports while the task runs.")
        wait_for(lambda: "circular imports" in window._live_caption.text())
        voice.microphone.audio.emit(pack("<960h", *([6000] * 960)))
        first_wire.audio_received.emit(pack("<960h", *([6000] * 960)))
        assert voice.speaking and voice.speaker.played == 3 and first_wire.input_chunks > 0
        assert voice.tasks.active_id == active and not window.worker.voice_cancellation.token.is_cancelled

        first_wire.stop(immediate=True)
        assert not voice.microphone.active and not voice.speaker.active and voice.tasks.active_id == active
        window._start_live_voice(window.service.voice_settings.current)
        second_wire = voice.transport
        assert second_wire is not first_wire and any("Working" in item[1] for item in second_wire.updates)
        voice._user_until = monotonic() + 20
        release.set()
        wait_for(lambda: window.thread is None and voice.tasks.recent())
        assert voice.tasks.recent()[-1].state == TaskState.COMPLETED
        assert not any(item[3] for item in second_wire.updates)
        voice._user_until = 0
        wait_for(lambda: any(item[3] for item in second_wire.updates))
        delivery = next(item for item in second_wire.updates if item[3])
        assert delivery[1].endswith("See chat for details.") and delivery[2] is None
        assert "The disposable file says before." in voice.tasks.recent()[-1].result
        second_wire.acknowledged.emit(delivery[0])
        assert not voice._announcements
        window._close_voice_view()
        assert window.input.toPlainText() == "preserve this typed draft"
        assert len(model.requests) == 2 and len(window.service.store.turns()) == 1
        assert window.service.store.turns()[0].settled_calls[0].result.success
    finally:
        release.set()


def test_live_matches_a_late_second_request_and_runs_it_after_the_first(live_window, monkeypatch):
    from app.conversation.store import ConversationStore

    finish_first, release = Event(), Event()
    first_request = "Read answer.txt and tell me what it says."
    second_request = "When the first task finishes, check answer.txt again and tell me its contents."
    holder = {}

    def read(messages):
        request = next(message["content"] for message in reversed(messages) if message["role"] == "user")
        assert request.endswith(second_request)
        return call("filesystem.read_text", {"path": str(holder["path"])})

    def first_result(_):
        finish_first.set()
        assert release.wait(5)
        return ModelResponse.text("First read complete.")

    def first_read(_):
        return call("filesystem.read_text", {"path": str(holder["path"])})

    window, model, path = live_window([first_read, first_result, read, ModelResponse.text("The second read is complete.")])
    holder["path"] = path
    voice = window._live_voice
    wire = voice.transport
    voice.timer.stop()
    now = monotonic()
    monkeypatch.setattr(live_voice, "monotonic", lambda: now)

    def tick(seconds):
        nonlocal now
        now += seconds
        voice._tick()

    try:
        delegate(wire, first_request)
        tick(0.5)
        wait_for(finish_first.is_set)
        wire.delegated.emit(Delegation("voice-2", 6200))
        tick(0.6)
        assert "voice-2" in voice._proposals

        delegate(wire, "Why?", name="voice-3", time=9000)
        tick(0.5)
        assert "voice-3" in voice._proposals
        wire.user_text.emit(TranscriptDelta(second_request, 4500, 6200))
        tick(0.5)
        pending = voice.tasks.pending()
        assert [(task.request, task.state) for task in pending] == [
            (first_request, TaskState.RUNNING), (second_request, TaskState.QUEUED)]
        status = next(update for update in wire.updates if update[2] == "voice-3" and update[3])
        assert "One voice task is waiting to start" in status[1]
        wire.acknowledged.emit(status[0])
        tick(0.7)
        assert any(update[2] == "voice-2" and update[3] and "queued" in update[1] for update in wire.updates)
        assert len(model.requests) == 2

        release.set()
        wait_for(lambda: len(voice.tasks.recent()) == 2 and window.thread is None)
        completed = voice.tasks.recent()
        assert all(task.state == TaskState.COMPLETED for task in completed)
        assert voice.settle(completed[0].id, AgentRunStatus.INTERNAL_FAILURE, error=True) is None
        assert voice.tasks.recent() == completed
        assert len(model.requests) == 4
        history = ConversationStore(window.service.store.path)
        assert [item["role"] for item in history.messages()] == ["user", "assistant", "user", "assistant"]
        assert [item["content"] for item in history.messages() if item["role"] == "user"] == [first_request, second_request]
        assert [turn.outcome.status for turn in history.turns()] == [AgentRunStatus.COMPLETED] * 2
        delegate(wire, "Why?", name="after-tasks", time=12_000)
        tick(0.5)
        assert window.thread is None and not voice.tasks.pending()
    finally:
        release.set()


def test_minimize_keeps_audio_and_prior_references_in_the_same_session(live_window):
    request = "Read that file from that folder."
    holder = {}

    def read(messages):
        latest = next(message["content"] for message in reversed(messages) if message["role"] == "user")
        assert latest.endswith("Current user request:\n" + request)
        context = json.loads(latest.splitlines()[1])
        assert context == [{"speaker": "user", "text": "The file is answer.txt."},
                           {"speaker": "assistant", "text": "The folder is the selected project."}]
        return call("filesystem.read_text", {"path": str(holder["path"])})

    window, model, path = live_window([read, ModelResponse.text("The file says before.")], first_send=True)
    holder["path"] = path
    voice = window._live_voice
    wire = voice.transport
    wire.user_text.emit(TranscriptDelta("The file is answer.txt.", 950, 1450))
    wire.assistant_transcript.emit(TranscriptDelta("The folder is the selected project.", 1500, 2100))

    window.showMinimized()
    window._voice_application_state(Qt.ApplicationState.ApplicationInactive)
    window._voice_application_state(Qt.ApplicationState.ApplicationHidden)
    voice.microphone.audio.emit(pack("<480h", *([7000] * 480)))
    assert window.isMinimized() and voice.transport is wire and wire.input_chunks == 1
    assert voice.microphone.active and voice.speaker.active
    delegate(wire, request, time=3600)
    wait_for(lambda: window.thread is None and voice.tasks.recent())
    assert voice.tasks.recent()[-1].state is TaskState.COMPLETED
    assert window.service.store.messages()[0]["content"] == request
    assert len(model.requests) >= 2 and window.service.store.turns()[0].settled_calls[0].result.success
    assert not voice.tasks.recent()[-1].context
    window.showNormal()


def test_live_keeps_normal_tool_approval(live_window):
    holder = {}

    def edit(messages):
        latest = next(message["content"] for message in reversed(messages) if message["role"] == "user")
        assert "The file is answer.txt." in latest
        assert latest.endswith("Current user request:\nReplace before with after in that file.")
        return call("filesystem.edit_text", {"path": str(holder["path"]), "old_text": "before", "new_text": "after"})

    window, _, path = live_window([edit, ModelResponse.text("The edit was declined.")])
    holder["path"] = path
    voice = window._live_voice
    voice.transport.user_text.emit(TranscriptDelta("The file is answer.txt.", 500, 1100))
    delegate(voice.transport, "Replace before with after in that file.", time=3900)
    wait_for(lambda: window._approval_panel is not None)
    assert voice.tasks.pending()[0].state == TaskState.APPROVAL and path.read_text() == "before"
    delegate(voice.transport, "I approve.", name="not-an-approval", time=6900)
    assert path.read_text() == "before" and len(voice.tasks.pending()) == 1
    window._approval_panel.reject()
    wait_for(lambda: window.thread is None)
    assert path.read_text() == "before"
    assert not window.service.store.turns()[0].settled_calls[0].result.success


@pytest.mark.parametrize("input_mode", ["chat", "live", "ptt"])
@pytest.mark.parametrize("review_required", [True, False], ids=["review", "automatic"])
def test_web_search_and_page_read_follow_saved_tool_approval(qt, live_media, monkeypatch, tmp_path,
                                                         input_mode, review_required):
    from app.agent.bootstrap import build_agent_runtime
    from app.conversation.orchestrator import ConversationService
    from app.conversation.store import ConversationStore
    from app.security.permissions import ApprovalStatus
    from app.settings.agent import AgentFeatureConfig
    from app.settings.web import WebSearchSettings
    from app.state.storage import JsonStore
    from app.ui.main_window import BottomGlassPane
    from tests.test_ptt_ui import Microphone, Recognizer, open_voice, press, release
    from tests.test_t3_orchestration import Replay

    url = "https://example.org/public-source"
    request = "Search for the public fixture and read the first result."
    answer = f"I found the public fixture. [Source]({url})"
    model = Replay([call("web.search", {"query": "public fixture"}),
                    call("web.read", {"url": url}, "read"), ModelResponse.text(answer)])
    requests = []

    def web_worker(payload, **kwargs):
        requests.append(payload)
        if payload["operation"] == "search":
            return {"results": [{"url": url, "title": "Public fixture"}], "content_is_untrusted": True}
        return {"url": url, "text": "Public fixture", "content_is_untrusted": True}

    monkeypatch.setattr(BottomGlassPane, "_soften", lambda self, pixmap: pixmap)
    monkeypatch.setattr("app.capabilities.web.run_web_worker", web_worker)
    web_settings = WebSearchSettings()
    config = AgentFeatureConfig(filesystem_stat_enabled=True, web_search_enabled=True)
    runtime = build_agent_runtime(model, config=config, portable_root=tmp_path,
                                  state_directory=tmp_path / "state", web_settings=web_settings)
    store = ConversationStore(tmp_path / "chat.json")
    service = ConversationService(model, store, agent_runtime=runtime, portable_root=tmp_path,
                                  web_settings=web_settings)
    if input_mode == "live":
        service.select_voice_settings(model=DEFAULT_LIVE_MODEL)
    preferences = JsonStore(tmp_path / "ui.json")
    preferences.save({"tool_approval_required": review_required})
    backend = SimpleNamespace(active_model="gpt-6-luna", open_live_voice=lambda wire, model: wire.open(None, model))
    inference = SimpleNamespace(mode="cloud", available_modes=("cloud",), context_length=128000,
        cloud=backend, cloud_provider_name="OpenAI", cloud_has_api_key=True,
        consume_notice=lambda: None, close=lambda: None)
    window = MainWindow(service, "test", inference=inference, preferences_store=preferences)
    reviews, notifications = [], []
    window.approval_requested.connect(reviews.append)
    monkeypatch.setattr(window.notifications, "notify", notifications.append)
    try:
        window.show()
        assert runtime.tool_approval_required == review_required
        if input_mode == "live":
            window._open_voice()
            assert window._live_voice.connected
            delegate(window._live_voice.transport, request)
        elif input_mode == "ptt":
            microphone = Microphone()
            monkeypatch.setattr(window._ptt, "microphone", microphone)
            monkeypatch.setattr(window._ptt, "recognizer_factory", lambda _: Recognizer())
            microphone.audio.connect(window._ptt._audio)
            open_voice(window)
            press(window)
            microphone.audio.emit(request.encode())
            release(window)
        else:
            window.input.setPlainText(request)
            window.submit()

        if review_required:
            for index, preview_text in enumerate(("public fixture", url)):
                wait_for(lambda: window._approval_panel is not None)
                assert len(requests) == index
                assert preview_text in window._approval_panel._record.approval_preview
                window._approval_panel.finish(True)
        wait_for(lambda: bool(model.requests) and window.thread is None)
        assert window._approval_panel is None
        assert [record.capability for record in reviews] == (["web.search", "web.read"] if review_required else [])
        assert notifications.count("approval") == (2 if review_required else 0)
        assert [payload["operation"] for payload in requests] == ["search", "read"]
        assert requests[0]["arguments"]["query"] == "public fixture"
        assert requests[1]["arguments"]["url"] == url
        assert all(record.status == ApprovalStatus.CONSUMED for record in runtime.approval_manager.records)
        assert len(runtime.approval_manager.records) == 2
        assert all(settled.result.success for settled in store.turns()[0].settled_calls)
        assert store.messages()[-1]["content"] == answer
        if input_mode == "live":
            assert window._live_voice.tasks.recent()[-1].state is TaskState.COMPLETED
    finally:
        window.close()
        wait_for(lambda: window._close_complete)


def test_live_handoff_and_chat_use_the_same_clean_request(live_window):
    expected = "Read answer.txt from the selected folder, but leave it unchanged."
    holder = {}

    def read(messages):
        user_request = next(message["content"] for message in reversed(messages) if message["role"] == "user")
        assert user_request.endswith(expected)
        return call("filesystem.read_text", {"path": str(holder["path"])})

    window, _, path = live_window([read, ModelResponse.text("I read the file.")])
    holder["path"] = path
    voice = window._live_voice
    wire = voice.transport
    wire.user_text.emit(TranscriptDelta(", you can ask the model to read", 1100, 1750))
    wire.user_text.emit(TranscriptDelta("answer.txt from the selected folder", 1750, 2300))
    wire.user_text.emit(TranscriptDelta(", but leave it unchanged.", 2300, 2700))
    wire.delegated.emit(Delegation("read", 2800))
    wait_for(lambda: voice.tasks.recent() and window.thread is None)
    assert voice.tasks.recent()[-1].state == TaskState.COMPLETED
    assert window.chat._messages[0]._content == expected
    assert window.service.store.messages()[0]["content"] == expected
    assert path.read_text() == "before"
    user, assistant = window.chat._message_bands
    assert not user.isVisible() and assistant.isVisible()
    window.voice_exit.click()
    assert user.isVisible() and user.graphicsEffect().opacity() == 0.0
    assert window.composer.graphicsEffect().opacity() == 0.0


def test_live_spoken_skill_uses_catalog_and_expires_after_its_turn(live_window, installed_voice_skill):
    window, model, _ = live_window([ModelResponse.text("Welcome!"), ModelResponse.text("A follow-up.")])
    window.service.skill_registry = installed_voice_skill
    voice = window._live_voice
    spoken = "Draft a welcome message using the Brand Kit skill."

    delegate(voice.transport, spoken)
    wait_for(lambda: voice.tasks.recent() and window.thread is None)
    assert voice.tasks.recent()[-1].state == TaskState.COMPLETED
    assert len(model.requests) == 1
    skill_messages = [message for message in model.requests[0][0]
                      if message["role"] == "system" and "\nACTIVE SKILL\n" in message["content"]]
    assert len(skill_messages) == 1
    assert skill_payload(skill_messages) == {"name": "brand-kit", "instructions": BODY}
    user = window.service.store.visible_messages()[0]
    assert user.content == spoken and user.skill_name == "brand-kit"
    assert window.service.active_skill is None

    delegate(voice.transport, "Draft another message.", name="follow-up", time=5500)
    wait_for(lambda: len(voice.tasks.recent()) == 2 and window.thread is None)
    assert len(model.requests) == 2
    assert all("\nACTIVE SKILL\n" not in message["content"]
               for message in model.requests[1][0] if message["role"] == "system")


def test_live_requests_clarification_for_skill_outside_catalog(live_window, installed_voice_skill):
    window, model, _ = live_window([], first_send=True)
    window.service.skill_registry = installed_voice_skill
    voice = window._live_voice
    delegate(voice.transport, "Use the External Only skill to draft a welcome message.")

    wait_for(lambda: bool(voice.tasks.recent()))
    task = voice.tasks.recent()[-1]
    assert task.state == TaskState.INPUT_REQUIRED and "unavailable in this profile" in task.result
    wait_for(lambda: any(task.result in message and speak for _, message, _, speak in voice.transport.updates))
    assert not model.requests and not window.service.store.messages()
    assert window.thread is None and window._pending_new_chat


@pytest.mark.parametrize("response_variant", ["streaming", "sunburst", "malformed_sunburst", "no_delegation", "disabled"])
def test_live_delegated_image_results(qt, live_media, native_sdk, monkeypatch, tmp_path, response_variant):
    from app.conversation.orchestrator import ConversationService
    from app.conversation.store import ConversationStore
    from app.inference.hybrid import HybridInferenceEngine
    from app.settings.images import ImageGenerationSettings
    from tests.test_image_generation import image_payload

    payload = image_payload()
    if response_variant == "malformed_sunburst":
        payload["status"] = "in_progress"
    cloud, _, requests, factory = native_sdk(payloads=[payload])
    install_listing(monkeypatch, ("gpt-6-luna", "gpt-6.1-sol"))
    inference = HybridInferenceEngine(local=None, cloud=cloud, default_mode="cloud", fallback_to_local=False)
    store = ConversationStore(tmp_path / "chat.json")
    service = ConversationService(inference, store)
    service.select_voice_settings(model=DEFAULT_LIVE_MODEL)
    if response_variant != "streaming":
        service.select_image_settings(ImageGenerationSettings(model="gpt-image-2.6-sunburst",
                                                                size="1024x1536", quality="low"))
    if response_variant == "disabled":
        service.select_image_generation(False)
    window = MainWindow(service, "test", inference=inference)
    try:
        window.show()
        window.create_new_session()
        window.input.setPlainText("Keep my typed draft")
        window._open_voice()
        voice = window._live_voice
        wire = voice.transport
        assert voice.connected
        request = "Okay, could you create an image of a blue circle?"
        if response_variant in {"no_delegation", "disabled"}:
            wire.user_text.emit(TranscriptDelta("Okay, could you create an image", 1100, 1850))
            wire.user_text.emit(TranscriptDelta("of a blue circle?", 1950, 2400))
            voice._tick()
            assert not requests and window.thread is None
        else:
            delegate(wire, request)

        wait_for(lambda: voice.tasks.recent() and window.thread is None)
        if response_variant == "disabled":
            task = voice.tasks.recent()[-1]
            assert task.state == TaskState.INPUT_REQUIRED and "Enable Image generation" in task.result
            assert not requests and not store.visible_messages()
            return
        assert len(requests) == 1
        body = requests[0]
        assert body["tool_choice"] == {"type": "image_generation"}
        assert body["tools"][0]["model"] == cloud.image_settings.current.model
        assert body["tools"][0]["size"] == cloud.image_settings.current.size
        assert body["tools"][0]["quality"] == cloud.image_settings.current.quality
        assert body["stream"] is (response_variant == "streaming")
        assert body["input"][-1]["content"] == request
        if response_variant == "malformed_sunburst":
            message = window.chat._messages[-1]
            assert message.completion_label is not None and not message.image_strip.active
            assert not store.visible_messages()[-1].generated_images
            assert message.completion.failure_reason == "invalid_terminal"
            assert message.completion.request_metrics.request_phase == "image_generation"
            assert voice.tasks.recent()[-1].state == TaskState.FAILED
            return
        user, assistant = store.visible_messages()
        assert user.content == request and assistant.generated_images
        store.attachment_store.verify(assistant.generated_images[0])
        assert window.chat._messages[-1].image_strip is not None
        task = voice.tasks.recent()[-1]
        assert task.state == TaskState.COMPLETED and task.result == "Image generated."
        if response_variant == "no_delegation":
            assert task.delegation_id is None
            wire.user_text.emit(TranscriptDelta(request, 1100, 2550))
            assert voice._image_fallback_at is None
            wire.delegated.emit(Delegation("late-image", 2400))
            wait_for(lambda: not voice._proposals)
            assert len(requests) == 1 and not voice.tasks.pending()
        wait_for(lambda: any(task.result in message and speak for _, message, _, speak in wire.updates))
        assert voice.transport is wire and voice.microphone.active
        window.voice_exit.click()
        assert window.input.toPlainText() == "Keep my typed draft"
    finally:
        window.close()
        wait_for(lambda: window._close_complete)
        if requests:
            assert factory.return_value.is_closed()


@pytest.mark.parametrize("voice_mode", ["live", "ptt"])
def test_spoken_web_search_returns_grounded_results(qt, live_media, monkeypatch, tmp_path, voice_mode):
    from app.agent.bootstrap import build_agent_runtime
    from app.conversation.orchestrator import ConversationService
    from app.conversation.store import ConversationStore
    from app.settings.agent import AgentFeatureConfig
    from app.settings.web import WebSearchSettings
    from tests.test_ptt_ui import Microphone, Recognizer, open_voice, press, release

    url = "https://example.org/public-source"
    spoken = "Search the web for a public fixture and tell me what you find."
    answer = f"I found the public fixture. [Source]({url})"
    model = Replay([call("web.search", {"query": "public fixture"}), ModelResponse.text(answer)])
    requests = []

    def search(request, **kwargs):
        requests.append(request)
        return {"provider": "duckduckgo", "results": [{"url": url, "title": "Public fixture"}],
                "status": "ok", "content_is_untrusted": True}

    monkeypatch.setattr("app.capabilities.web.run_web_worker", search)
    web_settings = WebSearchSettings()
    config = AgentFeatureConfig(filesystem_stat_enabled=True, web_search_enabled=True)
    runtime = build_agent_runtime(model, config=config, portable_root=tmp_path,
                                  state_directory=tmp_path / "state", web_settings=web_settings)
    store = ConversationStore(tmp_path / "chat.json")
    service = ConversationService(model, store, agent_runtime=runtime, portable_root=tmp_path,
                                  web_settings=web_settings)
    backend = SimpleNamespace(active_model="gpt-6-luna", open_live_voice=lambda wire, model: wire.open(None, model))
    inference = SimpleNamespace(mode="cloud", available_modes=("cloud",), context_length=128000,
        cloud=backend, cloud_provider_name="OpenAI", cloud_has_api_key=True,
        consume_notice=lambda: None, close=lambda: None)
    window = MainWindow(service, "test", inference=inference)
    try:
        window.show()
        if voice_mode == "live":
            service.select_voice_settings(model=DEFAULT_LIVE_MODEL)
            window._open_voice()
            voice = window._live_voice
            assert voice.connected
            delegate(voice.transport, spoken)
        else:
            microphone = Microphone()
            monkeypatch.setattr(window._ptt, "microphone", microphone)
            monkeypatch.setattr(window._ptt, "recognizer_factory", lambda _: Recognizer())
            microphone.audio.connect(window._ptt._audio)
            open_voice(window)
            press(window)
            microphone.audio.emit(spoken.encode())
            release(window)

        wait_for(lambda: window._approval_panel is not None)
        assert not requests
        assert "public fixture" in window._approval_panel._record.approval_preview
        window._approval_panel.finish(True)
        wait_for(lambda: bool(model.requests) and window.thread is None)
        assert len(requests) == 1 and requests[0]["operation"] == "search"
        assert requests[0]["arguments"]["query"] == "public fixture"
        messages, tools = model.requests[0]
        assert any("Use web.search for explicit requests to look something up online" in message["content"]
                   for message in messages if message["role"] == "system")
        assert {tool.name for tool in tools} >= {"web.search", "web.read"}
        assert any(url in json.dumps(message["result"]) for message in model.requests[1][0]
                   if message["role"] == "capability")
        user, assistant = store.visible_messages()
        assert user.content == (spoken if voice_mode == "live" else spoken.upper())
        assert assistant.content == answer and str(window.chat._messages[-1]._content) == answer
        assert store.turns()[0].settled_calls[0].result.success
        if voice_mode == "live":
            task = voice.tasks.recent()[-1]
            assert task.state == TaskState.COMPLETED
            wait_for(lambda: any("See chat for details." in text and speak
                                 for _, text, _, speak in voice.transport.updates))
            assert all(url not in text and "I found the public fixture" not in text
                       for _, text, _, _ in voice.transport.updates)
            preview = voice.readback_preview(task.id)
            assert preview is not None and "I found the public fixture" in preview[1].result
            assert voice.send_approved_readback(preview)
            wait_for(lambda: any("I found the public fixture" in text and speak
                                 for _, text, _, speak in voice.transport.updates))
    finally:
        window.close()
        wait_for(lambda: window._close_complete)


def test_live_menu_cancels_the_selected_worker_before_tool_dispatch(live_window):
    started, release = Event(), Event()
    holder = {}

    def edit(_):
        started.set()
        assert release.wait(5)
        return call("filesystem.edit_text", {"path": str(holder["path"]), "old_text": "before", "new_text": "after"})

    window, _, path = live_window([edit])
    holder["path"] = path
    voice = window._live_voice
    try:
        delegate(voice.transport, "Replace before with after in answer.txt.")
        wait_for(started.is_set)
        window._populate_live_menu()
        task_menu = next(action.menu() for action in window._live_menu.actions() if action.menu() is not None)
        next(action for action in task_menu.actions() if action.text() == "Stop task").trigger()
        assert voice.tasks.pending()[0].state == TaskState.STOPPING
        assert window.worker.voice_cancellation.token.is_cancelled
        release.set()
        wait_for(lambda: window.thread is None)
        assert voice.tasks.recent()[-1].state == TaskState.CANCELLED
        assert path.read_text() == "before" and not window.service.store.turns()[0].settled_calls
    finally:
        release.set()


@pytest.mark.parametrize("worker_model, label", [("gpt-6-luna", "GPT-6 Luna"), ("gpt-6.1-sol", "GPT-6.1 Sol")])
def test_live_announces_the_selected_worker_without_model_narration(live_window, worker_model, label):
    started, release = Event(), Event()
    holder = {}

    def read(_):
        started.set()
        assert release.wait(5)
        return call("filesystem.read_text", {"path": str(holder["path"])})

    window, _, path = live_window([read, ModelResponse.text("The file says before.")], worker_model=worker_model)
    holder["path"] = path
    voice = window._live_voice
    wire = voice.transport
    voice.speaker.speech_pending = True
    try:
        delegate(wire, "Read answer.txt and tell me what it says.")
        assert wire.updates[0][1:] == ("", "voice-1", False)
        wait_for(started.is_set)
        assert not any(update[3] for update in wire.updates)
        voice.speaker.speech_pending = False
        wait_for(lambda: any(update[3] for update in wire.updates))
        handoff = next(update for update in wire.updates if update[3])
        assert handoff[1:3] == (f"I'm sending your request to {label}.", "voice-1")
        assert window.thread is not None
        voice._assistant_until = 0
        voice._tick()
        assert [update for update in wire.updates if update[3]] == [handoff]
        release.set()
        wait_for(lambda: sum(update[3] for update in wire.updates) == 2)
        assert wire.updates[-1][1].endswith("See chat for details.")
        assert "The file says before." in voice.tasks.recent()[-1].result
    finally:
        release.set()


@pytest.mark.parametrize("final_answer_in_batch", [False, True])
def test_live_speaks_public_progress_while_a_task_is_still_running(live_window, monkeypatch, final_answer_in_batch):
    monkeypatch.setenv("ORSI_ENABLE_SEMANTIC_PROGRESS", "0")
    reading, release = Event(), Event()
    holder = {}
    note = "I’ll read the requested file."
    final_answer = "Only the final answer may include this synthetic detail."

    def read(messages):
        prompt = "\n".join(message["content"] for message in messages if message["role"] == "system")
        assert "Before the first native tool batch of a multi-step task" in prompt
        assert "occasionally accompany native tool calls" not in prompt
        arguments = {"path": str(holder["path"])}
        if not final_answer_in_batch:
            request = call("filesystem.read_text", arguments)
            return ModelResponse.calls(request.capability_calls, assistant_text=note)
        definition = next(
            item for item in window.service.agent_runtime.registry.model_definitions()
            if item.name == "filesystem.read_text"
        )
        output = [
            {"type": "message", "role": "assistant", "status": "completed", "phase": phase,
             "content": [{"type": "output_text", "text": text}]}
            for phase, text in (("commentary", note), ("final_answer", final_answer))
        ]
        wire_arguments = dict.fromkeys(definition.input_schema["properties"]) | arguments
        response = normalize_tool_response(
            {"status": "completed", "output": [*output, function(definition, wire_arguments)]}, (definition,))
        assert response.capability_calls
        return response

    def finish(_):
        reading.set()
        assert release.wait(5)
        return ModelResponse.text("The file says before.")

    window, _, path = live_window([read, finish])
    holder["path"] = path
    QApplication.processEvents()
    button = window._live_actions
    assert button.height() == window._voice_model_button.height()
    assert button.width() >= button.fontMetrics().horizontalAdvance(button.text()) + 36

    voice = window._live_voice
    wire = voice.transport
    voice._assistant_until = monotonic() + 20
    try:
        delegate(wire, "Read answer.txt and tell me what it says.")
        wait_for(reading.is_set)
        assert voice._pending_progress is not None
        assert not any(update[3] for update in wire.updates)

        voice._assistant_until = 0
        voice._user_until = monotonic() + 20
        voice._tick()
        assert not any(update[3] for update in wire.updates)
        voice._user_until = 0
        wait_for(lambda: any(update[3] for update in wire.updates))
        handoff = next(update for update in wire.updates if update[3])
        assert "GPT-6.1 Sol" in handoff[1]
        wait_for(lambda: sum(update[3] for update in wire.updates) == 2)
        progress = next(update for update in reversed(wire.updates) if update[3])
        assert progress[1:3] == (f"Progress while the task is still running: {note}", "voice-1")
        assert window.thread is not None and voice.tasks.active_id is not None

        worker = window.worker
        window._receive_narrative(NarrativeEvent(worker.task_id, worker.run_id, NarrativeItem("duplicate", note)))
        window._receive_narrative(NarrativeEvent(worker.task_id, "stale-run", NarrativeItem("stale", "Stale update")))
        operation = NarrativeItem("tool-result", "Raw technical output", operation=OperationKind.READ)
        window._receive_narrative(NarrativeEvent(worker.task_id, worker.run_id, operation))
        window._receive_narrative(NarrativeEvent(worker.task_id, worker.run_id, NarrativeItem("empty", "  ")))
        assert voice._pending_progress is None

        finding = "I found two matching entries. I’ll compare them before choosing one."
        for text in ("I’m checking the remaining details.", finding):
            window._receive_narrative(NarrativeEvent(worker.task_id, worker.run_id, NarrativeItem(text, text)))
        voice._announce(monotonic())
        assert [update for update in wire.updates if update[3]] == [handoff, progress]
        voice._announce(voice._last_spoken_progress[0] + 12)
        assert wire.updates[-1][1:4] == (f"Progress while the task is still running: {finding}", "voice-1", True)

        pending = NarrativeItem("pending", "I’m preparing the reply.")
        window._receive_narrative(NarrativeEvent(worker.task_id, worker.run_id, pending))
        assert voice._pending_progress is not None
        release.set()
        wait_for(lambda: window.thread is None)
        assert voice._pending_progress is None
        voice._assistant_until = 0
        wait_for(lambda: sum(update[3] for update in wire.updates) == 4)
        assert wire.updates[-1][1].endswith("See chat for details.")
        assert all(final_answer not in text for _, text, _, _ in wire.updates)
        assert "The file says before." in voice.tasks.recent()[-1].result
    finally:
        release.set()


@pytest.mark.parametrize("task_request, expect_progress", [
    ("Put the insurance claim findings in chat only.", False),
    ("Keep the findings in the text chat.", False),
    ("Summarize report.txt in this chat.", False),
    ("Review the file. Don’t read the findings aloud.", False),
    ("Review the file. Do not speak the findings.", False),
    ("Az eredményt csak a chatben kérem.", False),
    ("Read the note I pasted in chat and tell me what it says.", True),
])
def test_live_respects_chat_only_worker_progress(live_media, qt, task_request, expect_progress):
    voice = live_voice.LiveVoiceController()
    wire = voice.transport = FakeWire(voice, voice=DEFAULT_LIVE_VOICE)
    wire.open(None, DEFAULT_LIVE_MODEL)
    note = "The synthetic claim notes say the customer was laid off."
    try:
        queued, reason = propose(voice.tasks, 2400, "worker-progress", task_request)
        assert queued is not None and not reason
        task = voice.begin_task()
        voice.narrate(task.id, note)
        voice._announce(monotonic())
        if expect_progress:
            assert any(note in text and speak for _, text, _, speak in wire.updates)
        else:
            assert all(note not in text for _, text, _, _ in wire.updates)
    finally:
        voice.stop(immediate=True)


@pytest.mark.parametrize("approval", ["none", "open", "opening"])
@pytest.mark.parametrize("fragments", [
    ("Do not", "speak the findings."),
    ("Actually, do not", "speak the findings."),
    ("Hold on.", "Do not speak the findings."),
    ("Please, no", "spoken updates."),
    ("Only show", "the findings in chat."),
    ("I want the findings", "in chat only."),
])
def test_live_discards_pending_progress_when_user_says_not_to_speak(live_media, qt, approval, fragments):
    voice = live_voice.LiveVoiceController()
    wire = voice.transport = FakeWire(voice, voice=DEFAULT_LIVE_VOICE)
    wire.open(None, DEFAULT_LIVE_MODEL)
    note = "The synthetic claim notes contain a private detail."
    try:
        queued, reason = propose(voice.tasks, 2400, "claim", "Read the synthetic claim notes.")
        assert queued is not None and not reason
        task = voice.begin_task()
        voice.narrate(task.id, note)
        assert voice._pending_progress == (task.id, note)

        if approval == "open":
            voice.approval(task.id, True)
        voice._transcript(TranscriptDelta(fragments[0], 4300, 4800))
        if approval == "opening":
            voice.approval(task.id, True)
        voice._transcript(TranscriptDelta(fragments[1], 4800, 5300))
        voice._announce(monotonic())
        assert voice._pending_progress is None
        assert all(note not in text for _, text, _, _ in wire.updates)
        assert voice.tasks.active_id == task.id
        voice.narrate(task.id, note)
        assert voice._pending_progress is None
        if approval != "none":
            voice.approval(task.id, False)
            assert voice.tasks.propose(Delegation("approval-speech", 5300), wait_for_transcript=True) is None
        assert voice.revise(task.id, "Check the revised claim notes.")
        voice.settle(task.id, AgentRunStatus.CANCELLED)
        revised = voice.begin_task()
        assert not voice.tasks.allows_worker_progress(revised.id)
        voice.settle(revised.id, AgentRunStatus.COMPLETED)
        next_task, reason = propose(voice.tasks, 8500, "new-claim", "Read a second claim.")
        assert next_task is not None and not reason
        assert voice.begin_task().id == next_task.id
        assert voice.tasks.allows_worker_progress(next_task.id)
    finally:
        voice.stop(immediate=True)


@pytest.mark.parametrize("fragments", [
    ("For this conversation,", "keep all findings in chat."),
    ("From now on.", "keep all findings in chat."),
    ("For all future requests,", "keep all findings in chat."),
    ("Always keep the findings", "and sources in chat."),
    ("Keep the findings in chat", "for the rest of this session."),
    ("For this conversation always", "keep all findings in chat."),
    ("Use English and from now on", "keep all findings in chat."),
    ("Use English and from now on always", "keep all findings in chat."),
    ("Always use the", "chat only."),
])
def test_live_honors_conversation_chat_only_without_a_delegation_and_across_reconnect(live_media, qt, fragments):
    voice = live_voice.LiveVoiceController()
    backend = SimpleNamespace(open_live_voice=lambda wire, model: wire.open(None, model))
    prefs = VoicePreferences(model=DEFAULT_LIVE_MODEL)
    note = "The synthetic claim notes contain a private detail."
    try:
        voice.start(backend, prefs)
        first_wire = voice.transport
        first_wire.user_text.emit(TranscriptDelta(fragments[0], 500, 1050))
        first_wire.user_text.emit(TranscriptDelta(fragments[1], 1050, 1850))
        first_wire.assistant_transcript.emit(TranscriptDelta("Understood.", 2050, 2400))
        task, reason = propose(voice.tasks, 5000, "first-claim", "Review the synthetic claim.")
        assert task is not None and not reason and task.request == "Review the synthetic claim."
        assert voice.begin_task().id == task.id
        voice.narrate(task.id, note)
        voice._announce(monotonic())
        assert all(note not in text for _, text, _, _ in first_wire.updates)
        assert voice._pending_progress is None

        voice.start(backend, prefs)
        second_wire = voice.transport
        assert second_wire is not first_wire and voice.tasks.active_id == task.id
        voice.narrate(task.id, note)
        voice._announce(monotonic())
        assert all(note not in text for _, text, _, _ in second_wire.updates)
        assert voice._pending_progress is None

        voice.reset_chat()
        voice.start(backend, prefs)
        third_wire = voice.transport
        third_wire.assistant_transcript.emit(TranscriptDelta("For this conversation, keep all findings in chat.", 500, 1800))
        task, reason = propose(voice.tasks, 5000, "new-claim", "Review the synthetic claim.")
        assert task is not None and not reason
        assert voice.begin_task().id == task.id
        voice.narrate(task.id, note)
        voice._announce(monotonic())
        assert any(note in text and speak for _, text, _, speak in third_wire.updates)
    finally:
        voice.stop(immediate=True)


def test_conversation_restriction_can_finish_transcribing_after_delegation():
    tasks = VoiceOrchestrator()
    tasks.transcript(TranscriptDelta("Review the claim. For this conversation,", 500, 1400))
    task, reason = tasks.propose(Delegation("claim", 1400))
    assert task is not None and not reason
    tasks.start_next()
    assert tasks.allows_worker_progress(task.id)

    tasks.transcript(TranscriptDelta("keep all findings in chat.", 1500, 2300))
    assert not tasks.allows_worker_progress(task.id)
    tasks.settle(task.id, AgentRunStatus.COMPLETED)
    next_task, reason = propose(tasks, 5300, "next-claim", "Read the second claim.")
    assert next_task is not None and not reason
    tasks.start_next()
    assert not tasks.allows_worker_progress(next_task.id)


@pytest.mark.parametrize("task_request", [
    "For this conversation, use English. Keep this claim in chat.",
    "For this conversation, use English and keep this claim in chat.",
    "For this conversation always use English and keep this claim in chat.",
    "Always answer in English and keep these findings in chat for this task.",
    "Always answer in English, keep these findings in chat for this task.",
    "Always answer in English, then keep these findings in chat for this task.",
])
def test_task_chat_only_does_not_inherit_the_scope_of_an_unrelated_instruction(task_request):
    tasks = VoiceOrchestrator()
    task, reason = propose(tasks, 2400, "claim", task_request)
    assert task is not None and not reason
    tasks.start_next()
    assert not tasks.allows_worker_progress(task.id)
    tasks.settle(task.id, AgentRunStatus.COMPLETED)
    next_task, reason = propose(tasks, 5300, "next", "Read a second claim.")
    assert next_task is not None and not reason
    tasks.start_next()
    assert tasks.allows_worker_progress(next_task.id)


@pytest.mark.parametrize("approval_opens", [False, True])
def test_live_chat_wide_restriction_survives_approval_transition(live_media, qt, approval_opens):
    voice = live_voice.LiveVoiceController()
    wire = voice.transport = FakeWire(voice, voice=DEFAULT_LIVE_VOICE)
    wire.open(None, DEFAULT_LIVE_MODEL)
    note = "I found a synthetic private detail in the claim."
    try:
        task, reason = propose(voice.tasks, 2400, "claim", "Review the synthetic claim.")
        assert task is not None and not reason
        assert voice.begin_task().id == task.id
        voice.approval(task.id, not approval_opens)
        voice._transcript(TranscriptDelta("For the rest of this session,", 4000, 4700))
        voice.approval(task.id, approval_opens)
        assert voice.tasks.propose(Delegation("scope-only", 4700), wait_for_transcript=True) is None
        voice._transcript(TranscriptDelta("keep all findings in chat.", 4700, 5600))
        assert not voice.tasks.allows_worker_progress(task.id)
        voice.settle(task.id, AgentRunStatus.COMPLETED)

        later, reason = propose(voice.tasks, 8500, "later", "Read a second claim.")
        assert later is not None and not reason and later.request == "Read a second claim."
        approval_speech = "keep all findings in chat." if approval_opens else "For the rest of this session,"
        assert ("user", approval_speech) not in later.context
        assert voice.begin_task().id == later.id
        voice.narrate(later.id, note)
        voice._announce_active_task(monotonic())
        assert voice._pending_progress is None
        assert all(note not in text for _, text, _, _ in wire.updates)
    finally:
        voice.stop(immediate=True)


@pytest.mark.parametrize(("target", "include_third"), [
    ("my second task", False), ("task 2", False), ("the next task", False), ("the queued task", True),
])
@pytest.mark.parametrize("word_order", ["target-first", "instruction-first"])
def test_live_chat_only_follows_the_named_queued_task(live_media, qt, target, include_third, word_order):
    voice = live_voice.LiveVoiceController()
    wire = voice.transport = FakeWire(voice, voice=DEFAULT_LIVE_VOICE)
    wire.open(None, DEFAULT_LIVE_MODEL)
    note = "I found a synthetic private detail in the second claim."
    try:
        first, reason = propose(voice.tasks, 2400, "first", "Read the first synthetic claim.")
        assert first is not None and not reason
        assert voice.begin_task().id == first.id
        second, reason = propose(voice.tasks, 4900, "second", "Read the second synthetic claim.")
        assert second is not None and not reason
        third, reason = propose(voice.tasks, 7500, "third", "Read the third synthetic claim.")
        assert third is not None and not reason
        if word_order == "target-first":
            fragments = (f"For {target},", "keep the findings in chat only.")
        else:
            fragments = ("Keep the findings from", f"{target} in chat only.")
        voice._transcript(TranscriptDelta(fragments[0], 9300, 9700))
        voice._transcript(TranscriptDelta(fragments[1], 9700, 10200))
        assert voice.tasks.allows_worker_progress(first.id)
        assert [task.id for task in voice.tasks.pending()] == [first.id, second.id, third.id]

        voice.settle(first.id, AgentRunStatus.COMPLETED)
        assert voice.begin_task().id == second.id
        voice._transcript(TranscriptDelta("Please.", 10200, 10400))
        voice.narrate(second.id, note)
        voice._announce_active_task(monotonic())
        assert voice._pending_progress is None
        assert all(note not in text for _, text, _, _ in wire.updates)
        voice.settle(second.id, AgentRunStatus.COMPLETED)
        assert voice.begin_task().id == third.id
        assert voice.tasks.allows_worker_progress(third.id) == (not include_third)
    finally:
        voice.stop(immediate=True)


@pytest.fixture
def native_commentary_boundary(qt, live_media, monkeypatch):
    voice = live_voice.LiveVoiceController()
    wire = voice.transport = LiveConnection()
    sent = []
    monkeypatch.setattr("app.voice.live.QSslSocket.supportsSsl", lambda: True)
    monkeypatch.setattr(wire.socket, "open", lambda _: None)
    monkeypatch.setattr(wire, "_send", lambda event: sent.append(event) or True)
    wire.user_text.connect(voice._transcript)
    wire.assistant_transcript.connect(voice._assistant_transcript)

    def speech(text, start_ms, end_ms, *, assistant=False):
        direction = "output" if assistant else "input"
        wire._receive(json.dumps({"type": f"session.{direction}_transcript.delta", "delta": text,
                                  "start_ms": start_ms, "end_ms": end_ms}))

    wire.open("fictional-live-secret", DEFAULT_LIVE_MODEL)
    wire._receive('{"type":"session.started"}')
    try:
        yield voice, speech, sent
    finally:
        voice.stop(immediate=True)


@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("transition", [
    "none", "approval-opens", "approval-closes", "assistant-handoff", "late-prefix",
    "new-clause-after-delegation", "this-task", "unpunctuated", "unpunctuated-approval",
    "unpunctuated-chat-only", "unpunctuated-chat-only-approval",
])
def test_chat_only_follows_the_request_when_transcription_crosses_delegation(
        native_commentary_boundary, busy, transition):
    voice, speech, sent = native_commentary_boundary
    if busy:
        first, reason = propose(voice.tasks, 2400, "first", "Read the first claim.")
        assert not reason and voice.begin_task().id == first.id
    prefix = "Review the selected claim. Do not"
    if transition in {"late-prefix", "new-clause-after-delegation"}:
        prefix = "Review the selected claim."
    elif transition.startswith("unpunctuated-chat-only"):
        prefix = "Review the selected claim keep the findings"
    elif transition.startswith("unpunctuated"):
        prefix = "Review the selected claim do not"
    speech(prefix, 4500, 5000)
    task, reason = voice.tasks.propose(Delegation("claim", 5000))
    assert task is not None and not reason
    if not busy:
        assert voice.begin_task().id == task.id
    if "approval" in transition:
        voice.approval(voice.tasks.active_id, True)
    if transition == "approval-closes":
        voice.approval(voice.tasks.active_id, False)
    if transition == "assistant-handoff":
        speech("I sent the request to the worker.", 5050, 5300, assistant=True)
    remainder = "in chat only." if transition.startswith("unpunctuated-chat-only") else {
        "new-clause-after-delegation": "Do not speak the findings.",
        "this-task": "speak the findings from this task.",
    }.get(transition, "speak the findings.")
    speech(remainder, 5400, 5700)
    if transition == "late-prefix":
        speech("Do not", 4900, 4920)
    assert sent  # The native transport is connected and emitted task status.

    if busy:
        assert voice.tasks.allows_worker_progress(first.id)
        voice.settle(first.id, AgentRunStatus.COMPLETED)
        assert voice.begin_task().id == task.id
    else:
        assert voice.tasks.active_id == task.id

    note = "I found a synthetic private detail in the selected claim."
    voice.narrate(task.id, note)
    voice._announce_active_task(monotonic())
    assert all(note not in event.get("content", "") for event in sent)
    assert task.id == voice.tasks.active_id

    voice.settle(task.id, AgentRunStatus.COMPLETED)
    later, reason = propose(voice.tasks, 8500, "later", "Read a public note.")
    assert later is not None and not reason and voice.begin_task().id == later.id
    positive = "I'm checking a public note for its date."
    voice.narrate(later.id, positive)
    voice._announce_active_task(monotonic())
    assert any(event["type"] == "session.commentary.append" and positive in event["content"] for event in sent)


@pytest.mark.parametrize("approval", [False, True])
@pytest.mark.parametrize(("punctuation", "later_start", "busy", "extra_queue"), [
    (".", 2940, False, False),
    (".", 2940, False, True),
    (".", 3100, False, False),
    (".", 4600, False, False),
    (".", 6300, False, False),
    ("", 4600, False, False),
    ("", 4600, True, False),
])
def test_late_privacy_fragment_stays_with_its_task_after_a_newer_delegation(
        native_commentary_boundary, approval, punctuation, later_start, busy, extra_queue):
    voice, speech, sent = native_commentary_boundary
    if busy:
        active, reason = propose(voice.tasks, 900, "active", "Read a public note.")
        assert not reason and voice.begin_task().id == active.id
    speech(f"Review the selected claim{punctuation} do not", 2350, 2700)
    restricted, reason = voice.tasks.propose(Delegation("restricted", 2700))
    assert restricted is not None and not reason
    if not busy:
        assert voice.begin_task().id == restricted.id

    if later_start == 6300:
        speech("I sent the claim to the worker.", 3100, 3300, assistant=True)
        speech("Okay.", 4000, 4500)
    speech("Read another public note.", later_start, later_start + 800)
    other, reason = voice.tasks.propose(Delegation("other", later_start + 800))
    assert other is not None and not reason
    if extra_queue:
        additional, reason = propose(voice.tasks, 8500, "additional", "Read a third public note.")
        assert additional is not None and not reason
    if approval:
        voice.approval(voice.tasks.active_id, True)
    secret_note = "The selected claim has a private detail."
    if not busy:
        voice.narrate(restricted.id, secret_note)
        assert voice._pending_progress == (restricted.id, secret_note)
    speech("speak the findings.", 2720, 3000)
    if busy:
        assert voice.tasks.allows_worker_progress(active.id)
        voice.settle(active.id, AgentRunStatus.COMPLETED)
        assert voice.begin_task().id == restricted.id
        voice.narrate(restricted.id, secret_note)
    voice._announce_active_task(monotonic())
    assert all(secret_note not in event.get("content", "") for event in sent)
    assert not voice.tasks.allows_worker_progress(restricted.id)

    voice.settle(restricted.id, AgentRunStatus.COMPLETED)
    assert voice.begin_task().id == other.id
    public_note = "I am checking the other public note."
    voice.narrate(other.id, public_note)
    voice._announce_active_task(monotonic())
    assert any(event["type"] == "session.commentary.append" and public_note in event["content"] for event in sent)


def test_older_privacy_prefix_can_arrive_after_its_suffix_and_a_newer_delegation(native_commentary_boundary):
    voice, speech, sent = native_commentary_boundary
    speech("Review the selected claim.", 2100, 2700)
    task, reason = voice.tasks.propose(Delegation("claim", 2700))
    assert task is not None and not reason and voice.begin_task().id == task.id
    other, reason = propose(voice.tasks, 5100, "other", "Read a public note.")
    assert other is not None and not reason
    speech("speak the findings.", 2720, 3000)
    speech("Do not", 2620, 2680)
    note = "I found a synthetic private detail in the selected claim."
    voice.narrate(task.id, note)
    voice._announce_active_task(monotonic())
    assert all(note not in event.get("content", "") for event in sent)
    assert not voice.tasks.allows_worker_progress(task.id)
    voice.settle(task.id, AgentRunStatus.COMPLETED)
    assert voice.begin_task().id == other.id
    assert voice.tasks.allows_worker_progress(other.id)


@pytest.mark.parametrize("approval", [False, True])
def test_late_privacy_for_latest_queued_task_survives_an_undelegated_exchange(native_commentary_boundary, approval):
    voice, speech, sent = native_commentary_boundary
    active, reason = propose(voice.tasks, 1400, "active", "Read a public note.")
    assert active is not None and not reason and voice.begin_task().id == active.id
    speech("Review the selected claim. Do not", 3800, 4600)
    queued, reason = voice.tasks.propose(Delegation("queued", 4600))
    assert queued is not None and not reason
    if approval:
        voice.approval(active.id, True)
    speech("I sent the claim to the worker.", 5050, 5550, assistant=True)
    speech("Okay.", 6400, 6800)
    speech("speak the findings.", 4700, 5000)
    assert voice.tasks.allows_worker_progress(active.id)
    assert [task.id for task in voice.tasks.pending()] == [active.id, queued.id]

    voice.settle(active.id, AgentRunStatus.COMPLETED)
    assert voice.begin_task().id == queued.id
    note = "I found a synthetic private detail in the selected claim."
    voice.narrate(queued.id, note)
    voice._announce_active_task(monotonic())
    assert all(note not in event.get("content", "") for event in sent)
    assert not voice.tasks.allows_worker_progress(queued.id)


def test_unpunctuated_work_instruction_does_not_mute_live(native_commentary_boundary):
    voice, speech, sent = native_commentary_boundary
    speech("Review the selected claim do not", 4500, 5000)
    task, reason = voice.tasks.propose(Delegation("claim", 5000))
    assert task is not None and not reason and voice.begin_task().id == task.id
    speech("change the source file.", 5200, 5700)
    note = "I am reviewing the selected file."
    voice.narrate(task.id, note)
    voice._announce_active_task(monotonic())
    assert any(event["type"] == "session.commentary.append" and note in event["content"] for event in sent)


def test_privacy_instruction_in_a_new_request_can_target_the_previous_task(native_commentary_boundary):
    voice, speech, sent = native_commentary_boundary
    active, reason = propose(voice.tasks, 2400, "active", "Read the first claim.")
    assert not reason and voice.begin_task().id == active.id
    speech("Read the public note and keep the findings from my first task in chat.", 4500, 5000)
    public, reason = voice.tasks.propose(Delegation("public", 5000))
    assert public is not None and not reason
    secret_note = "The first claim has a private detail."
    voice.narrate(active.id, secret_note)
    voice._announce_active_task(monotonic())
    assert all(secret_note not in event.get("content", "") for event in sent)

    voice.settle(active.id, AgentRunStatus.COMPLETED)
    assert voice.begin_task().id == public.id
    public_note = "I'm checking a public note for its date."
    voice.narrate(public.id, public_note)
    voice._announce_active_task(monotonic())
    assert any(event["type"] == "session.commentary.append" and public_note in event["content"] for event in sent)


@pytest.mark.parametrize("punctuation", ["", "."])
def test_a_late_task_qualifier_can_narrow_a_live_privacy_instruction(native_commentary_boundary, punctuation):
    voice, speech, sent = native_commentary_boundary
    active, reason = propose(voice.tasks, 2400, "active", "Read the first claim.")
    assert not reason and voice.begin_task().id == active.id
    waiting, reason = propose(voice.tasks, 4900, "waiting", "Read the second claim.")
    assert waiting is not None and not reason
    speech("Keep the findings in chat" + punctuation, 6700, 7100)
    assert not voice.tasks.allows_worker_progress(active.id)

    speech("for my second task.", 7100, 7600)
    public_note = "I'm checking a detail in the first claim."
    voice.narrate(active.id, public_note)
    voice._announce_active_task(monotonic())
    assert any(event["type"] == "session.commentary.append" and public_note in event["content"] for event in sent)

    voice.settle(active.id, AgentRunStatus.COMPLETED)
    assert voice.begin_task().id == waiting.id
    secret_note = "The second claim contains a private detail."
    voice.narrate(waiting.id, secret_note)
    voice._announce_active_task(monotonic())
    assert all(secret_note not in event.get("content", "") for event in sent)


@pytest.mark.parametrize("approval", [False, True])
@pytest.mark.parametrize(("target", "mute_revision", "mute_waiting"), [
    ("the next task", True, False), ("the queued task", True, True), ("my second task", False, True),
])
def test_chat_only_uses_the_execution_order_of_a_pending_revision(
        native_commentary_boundary, approval, target, mute_revision, mute_waiting):
    voice, speech, sent = native_commentary_boundary
    first, reason = propose(voice.tasks, 2400, "first", "Read the first claim.")
    assert not reason and voice.begin_task().id == first.id
    waiting, reason = propose(voice.tasks, 4900, "second", "Read the second claim.")
    assert waiting is not None and not reason
    if approval:
        voice.approval(first.id, True)
    assert voice.revise(first.id, "Read the updated first claim.")
    assert voice.begin_task() is None
    speech(f"For {target},", 6700, 7000)
    speech("keep the findings in chat.", 7000, 7600)

    voice.settle(first.id, AgentRunStatus.CANCELLED)
    revised = voice.begin_task()
    assert revised is not None and revised.request == "Read the updated first claim."
    speech("Please.", 7600, 7800)
    note = "I found a synthetic detail in the revised first claim."
    voice.narrate(revised.id, note)
    voice._announce_active_task(monotonic())
    assert any(note in event.get("content", "") for event in sent) == (not mute_revision)

    voice.settle(revised.id, AgentRunStatus.COMPLETED)
    assert voice.begin_task().id == waiting.id
    later_note = "I found a synthetic detail in the second claim."
    voice.narrate(waiting.id, later_note)
    voice._announce_active_task(monotonic())
    assert any(later_note in event.get("content", "") for event in sent) == (not mute_waiting)


@pytest.mark.parametrize("running", [False, True])
def test_revising_a_voice_task_preserves_its_chat_only_restriction(running):
    tasks = VoiceOrchestrator()
    task, reason = propose(tasks, 2400, "claim", "Read the claim and keep the findings in chat.")
    assert task is not None and not reason
    if running:
        assert tasks.start_next().id == task.id
    assert tasks.revise(task.id, "Review the updated claim.") is not None
    if running:
        assert not tasks.allows_worker_progress(task.id)
        tasks.settle(task.id, AgentRunStatus.CANCELLED)
    revised = tasks.start_next()
    assert revised is not None and revised.request == "Review the updated claim."
    assert not tasks.allows_worker_progress(revised.id)


@pytest.mark.parametrize("note, expected", [
    ("I found the report at `C:\\Synthetic User\\draft.docx`.", "I found the report at `[path]`."),
    ("The check found **OPENAI_API_KEY** = `synthetic-worker-secret`.", None),
    ("Reviewing the report. " + "a " * 175 + "fictional-live-secret", None),
], ids=["local-path", "credential-assignment", "active-key-at-cutoff"])
def test_live_screens_worker_progress_before_shortening(qt, live_media, monkeypatch, note, expected):
    voice = live_voice.LiveVoiceController()
    wire = voice.transport = LiveConnection()
    monkeypatch.setattr("app.voice.live.QSslSocket.supportsSsl", lambda: True)
    monkeypatch.setattr(wire.socket, "open", lambda _: None)
    sent = []
    monkeypatch.setattr(wire, "_send", lambda event: sent.append(event) or True)
    try:
        wire.open("fictional-live-secret", DEFAULT_LIVE_MODEL)
        wire._receive('{"type":"session.started"}')
        propose(voice.tasks, 2400, "worker-progress")
        task = voice.begin_task()

        voice.narrate(task.id, note)
        voice._announce(monotonic())

        updates = [event for event in sent if event["type"] == "session.commentary.append"]
        if expected is None:
            assert updates == []
        else:
            update, = updates
            assert update["delegation_id"] == "worker-progress"
            assert update["content"] == f"Progress while the task is still running: {expected}"
    finally:
        voice.stop(immediate=True)
