"""One chat's Live delegations. Called from the conversation owner's event loop."""
from collections import deque
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise
import re
from uuid import uuid4

from app.agent.contracts import AgentRunStatus
from app.inference.image_generation import image_intent
from app.runtime.semantic_progress import ProgressPhase


class TaskState(StrEnum):
    QUEUED = "Queued"
    RUNNING = "Working"
    APPROVAL = "Waiting for approval"
    STOPPING = "Stopping"
    COMPLETED = "Completed"
    INPUT_REQUIRED = "Needs your input"
    FAILED = "Unfinished"
    CANCELLED = "Stopped"


@dataclass(frozen=True, slots=True)
class Delegation:
    id: str
    offset_ms: int


@dataclass(frozen=True, slots=True)
class TranscriptDelta:
    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True, slots=True)
class VoiceTask:
    id: str
    connection: int
    delegation_id: str | None
    request: str
    number: int
    context: tuple[tuple[str, str], ...] = ()
    state: TaskState = TaskState.QUEUED
    phase: ProgressPhase | None = None
    result: str = ""
    suppress_progress: bool = False

    @property
    def label(self):
        return f"Task {self.id[:6]} · {self.state}"

    @property
    def chat_only(self):
        if self.suppress_progress:
            return True
        if _CHAT_ONLY_REQUEST.search(self.request) is None:
            return False
        rules = _output_restrictions(self.request)
        return not rules or any(
            not rule.targets or any(target in (self.number, "this", "current", "active") for target in rule.targets)
            for rule in rules
        )


_KEY = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|(?:Bearer\s+)[A-Za-z0-9._~-]{16,})", re.I)
_CHAT_OUTPUT_COMMAND = (
    r"(?:(?:only|just) )?(?:keep|put|post|send|write|show|leave|report|share|deliver|return|provide|give|answer|summarize)"
)
_CHAT_OUTPUT_PREFERENCE = r"I(?: (?:want|need|prefer|would like)|['’]d like)"
_CHAT_OUTPUT_OBJECT = r"(?:(?:all|the|these|those|your) )?(?:findings|results|updates|details|answers|it|this|that)"
_CHAT_LOCATION = r"(?:the |this )?(?:text )?chat\b"
_INLINE_CHAT_RESTRICTION = rf"\b{_CHAT_OUTPUT_COMMAND} {_CHAT_OUTPUT_OBJECT} (?:only |just )?in {_CHAT_LOCATION}"
_CHAT_ONLY_MODE = r"(?:use (?:the |this )?)?(?:chat|text)[\s\-‐‑–—]+only"
_NO_SPEECH = (
    r"\b(?:do not|don['’]t|never) (?:speak|say|announce)\b"
    r"|\b(?:do not|don['’]t|never) (?:read|tell|repeat)\b[^.!?;\n]{0,96}\b(?:out loud|aloud|over voice)\b"
)
_CHAT_ONLY_REQUEST = re.compile(
    rf"\b(?:{_CHAT_ONLY_MODE}|(?:only|just) in (?:the |this )?(?:text )?chat|"
    r"only in writing|in writing only|no (?:spoken|voice) (?:updates|details|findings))\b"
    rf"|\b{_CHAT_OUTPUT_COMMAND}\b"
    rf"(?:[^.!?;\n]|\.(?=\w)){{0,96}}\b(?:in|to|into) {_CHAT_LOCATION}"
    rf"|\b{_CHAT_OUTPUT_PREFERENCE} {_CHAT_OUTPUT_OBJECT} (?:only |just )?in {_CHAT_LOCATION}"
    rf"|{_NO_SPEECH}"
    r"|\b(?:csak (?:a )?(?:chatben|chatbe|csetben|csetbe|írásban)|ne (?:mondd ki|mondd el hangosan|olvasd fel))\b",
    re.IGNORECASE,
)
_CONVERSATION_SCOPE = (
    r"\b(?:(?:for|during|throughout) (?:the rest of )?(?:this|the) (?:whole |entire )?(?:conversation|chat|session)"
    r"|from now on|going forward|for all (?:future )?(?:tasks|requests)|always"
    r"|mostantól|ebben a (?:beszélgetésben|munkamenetben)|a (?:beszélgetés|munkamenet) végéig)\b"
)
_CONVERSATION_SCOPES = re.compile(rf"(?:{_CONVERSATION_SCOPE}[,\s:]+)*{_CONVERSATION_SCOPE}", re.IGNORECASE)
_SPOKEN_LEAD_IN = re.compile(
    r"^(?:(?:please|actually|wait|hold on|sorry|okay|ok)\b[\s,]*|no(?:,\s*|$))+", re.IGNORECASE,
)
_TASK_NUMBERS = {
    name: number for number, name in enumerate(
        ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"), 1)
}
_TASK_REFERENCE = (
    rf"\b(?:({'|'.join(_TASK_NUMBERS)}|current|active|next|queued|this) (?:task|request)"
    r"|(?:task|request) (?:number )?([1-9][0-9]{0,8}))\b"
)
_OUTPUT_TASK_REFERENCE = re.compile(_TASK_REFERENCE, re.IGNORECASE)
_OUTPUT_TASK_PREFIX = re.compile(rf"(?:for|regarding) (?:(?:the|my) )?{_TASK_REFERENCE}", re.IGNORECASE)
_OUTPUT_CLAUSE_BREAK = re.compile(
    rf"(?<=[.!?;])\s+|(?:,\s*|\s+(?:and(?: then)?|but|then)\s+)(?="
    rf"(?:(?:{_CONVERSATION_SCOPES.pattern}|{_OUTPUT_TASK_PREFIX.pattern})[,\s:]+)*(?:please )?"
    rf"(?:{_CHAT_OUTPUT_COMMAND}|{_CHAT_OUTPUT_PREFERENCE}|{_CHAT_ONLY_MODE}|do not|don['’]t|never)\b)"
    rf"|\s+(?={_NO_SPEECH})"
    # Keep an explicit output destination even when ASR omits the clause boundary.
    rf"|(?<!\s)(?<!\bonly)(?<!\bjust)\s+(?={_INLINE_CHAT_RESTRICTION})",
    re.IGNORECASE,
)
_TASK_STATUS = re.compile(
    r"(?:what happened to|what(?:'s| is) the status of|why (?:didn't|did not|hasn't|has not)) "
    r"(?:the |my |that )?(?:first |second |next |queued |previous )?(?:task|request)(?: (?:start|run|finish))?"
)
_WORKER_PREFACE = re.compile(
    r"(?P<reply>(?:yes|no),\s+)?(?:(?:you can|can you|could you|would you)\s+)?(?:please\s+)?"
    r"(?:ask|tell)\s+(?:the (?:model|working model|selected model|worker)|(?:GPT-6 )?Luna)\s+to\s+"
    r"(?=[^\W\d_]+\s+\S)",
    re.IGNORECASE,
)
_DEFERRED_IMAGE = re.compile(
    r"\b(?:if|unless|until|once|when|after)\s+(?:I|you|we)\b|"
    r"\b(?:do not|don['’]t)\s+(?:start|begin)\b|\bwait\s+(?:until|for)\b", re.IGNORECASE,
)


def redact(text):
    return _KEY.sub("[credential removed]", text)


def spoken_summary(text):
    summary = " ".join(redact(str(text)).split())
    # Leave room for the status and keep comfortably within Live's append limit.
    clipped = summary.encode()[:380].decode(errors="ignore")
    if len(clipped) < len(summary):
        clipped = clipped.rsplit(" ", 1)[0] + " … See chat for details."
    return clipped


def _join_request_fragments(segments):
    parts = []
    for delta in segments:
        fragment = delta.text.strip()
        if not fragment:
            continue
        if parts and not fragment.startswith((",", ";", ":", "!", "?", ". ")) and fragment != ".":
            parts.append(" ")
        parts.append(fragment)
    return re.sub(r"^[,;]+(?:\s+|$)", "", "".join(parts))


def _strip_output_lead_in(clause):
    return _SPOKEN_LEAD_IN.sub("", clause.strip(" ,.!?;:"), count=1)


def _output_clauses(speech):
    start = 0
    for boundary in _OUTPUT_CLAUSE_BREAK.finditer(speech):
        yield start, boundary.start(), _strip_output_lead_in(speech[start:boundary.start()])
        start = boundary.end()
    yield start, len(speech), _strip_output_lead_in(speech[start:])


def _task_reference(match):
    name, number = match.groups()
    return int(number) if number else _TASK_NUMBERS.get(name.casefold(), name.casefold())


@dataclass(frozen=True, slots=True)
class _OutputRestriction:
    start: int
    end: int
    preceding_work_end: int
    targets: tuple[str | int, ...]
    chat_wide: bool


@dataclass(frozen=True, slots=True)
class _SpeechHandoff:
    start_ms: int
    end_ms: int
    relative_tasks: dict[str, tuple[int, ...]]
    task_number: int | None = None


def _output_restrictions(speech):
    rules = []
    prefix_start = None
    targets = []
    chat_wide = False
    preceding_work_end = 0
    for start, end, clause in _output_clauses(speech):
        if not clause:
            continue
        # A scope may be in the same clause as its instruction or punctuated separately.
        while scope := _CONVERSATION_SCOPES.match(clause) or _OUTPUT_TASK_PREFIX.match(clause):
            if prefix_start is None:
                prefix_start = start
            if scope.re is _OUTPUT_TASK_PREFIX:
                targets.append(_task_reference(scope))
            else:
                chat_wide = True
            clause = _strip_output_lead_in(clause[scope.end():])
        if not clause:
            continue
        if instruction := _CHAT_ONLY_REQUEST.match(clause):
            targets.extend(_task_reference(ref) for ref in _OUTPUT_TASK_REFERENCE.finditer(clause))
            # A conversation scope can also follow the direction.
            trailing_scope = any(not _strip_output_lead_in(clause[scope.end():])
                                 for scope in _CONVERSATION_SCOPES.finditer(clause, instruction.end()))
            rules.append(_OutputRestriction(prefix_start if prefix_start is not None else start, end,
                                            preceding_work_end, tuple(targets),
                                            (chat_wide or trailing_scope) and not targets))
        else:
            preceding_work_end = end
        prefix_start, targets, chat_wide = None, [], False
    if targets and rules and rules[-1].end >= preceding_work_end and not rules[-1].chat_wide:
        # A final task qualifier can also clarify the preceding instruction.
        last = rules[-1]
        rules[-1] = replace(last, end=len(speech), targets=last.targets + tuple(targets))
    return rules


def _request_from_speech(segments):
    request = _join_request_fragments(segments)
    if (not request or len(request) > 2400 or "[credential removed]" in request
            or "[speech limit exceeded]" in request or request.startswith("/")):
        return None
    if preface := _WORKER_PREFACE.match(request):
        action = request[preface.end():]
        request = preface["reply"] + action if preface["reply"] else action[0].upper() + action[1:]
    return request


class VoiceOrchestrator:
    """Serial task admission, bounded tasks, and connection-local source attribution."""

    def __init__(self):
        self.connection = 0
        self.tasks: dict[str, VoiceTask] = {}
        self.active_id: str | None = None
        self._queue: deque[str] = deque()
        self._recent: deque[str] = deque()
        self._revision: str | None = None
        self._session_chat_only = False
        self._next_task_number = 1
        self._provisional_restrictions: set[int] = set()
        self.begin_connection()

    def begin_connection(self):
        self._retain_provisional_restrictions()
        self.connection += 1
        self._deltas: deque[TranscriptDelta] = deque(maxlen=48)
        self._restriction_deltas: deque[TranscriptDelta] = deque(maxlen=48)
        self._speech_handoffs: deque[_SpeechHandoff] = deque(maxlen=48)
        self._dialogue: deque[tuple[str, TranscriptDelta]] = deque(maxlen=96)
        self._seen: set[str] = set()
        self._consumed_ms = -1
        self._restriction_targets: tuple[int, dict[str, tuple[int, ...]]] | None = None
        self._local_images: deque[tuple[int, int]] = deque(maxlen=16)

    def transcript(self, delta: TranscriptDelta, *, assistant=False, privacy_only=False):
        if not assistant and any(start <= delta.start_ms < end for start, end in self._local_images):
            return False
        if not 0 <= delta.start_ms <= delta.end_ms:
            return False
        admitted = assistant or (not privacy_only and delta.end_ms > self._consumed_ms)
        observe_restrictions = not assistant and not self._session_chat_only
        if not (admitted or observe_restrictions):
            return False
        text = redact(delta.text) if len(delta.text) <= 2400 else "[speech limit exceeded]"
        cleaned = replace(delta, text=text)
        # Privacy can use speech discarded from task input when an approval opens.
        if observe_restrictions:
            self._restriction_deltas.append(cleaned)
            self._observe_output_restriction(cleaned)
        if not admitted:
            return False
        if not assistant:
            self._deltas.append(cleaned)
        self._dialogue.append(("assistant" if assistant else "user", cleaned))
        return True

    def clear_transcript(self):
        if self._deltas:
            self._consumed_ms = max(self._consumed_ms, max(delta.end_ms for delta in self._deltas))
            self._deltas.clear()

    def clear_dialogue(self):
        self._retain_provisional_restrictions()
        self.clear_transcript()
        self._dialogue.clear()
        self._restriction_deltas.clear()
        self._speech_handoffs.clear()
        self._restriction_targets = None

    def _prior_dialogue(self, before_ms):
        fragments = sorted(((role, delta) for role, delta in self._dialogue
                            if before_ms - 120_000 <= delta.end_ms <= before_ms),
                           key=lambda pair: (pair[1].start_ms, pair[1].end_ms))
        recent = []
        remaining = 1800
        for role, delta in reversed(fragments[-16:]):
            text = delta.text.strip()
            if not text or "[credential removed]" in text or "[speech limit exceeded]" in text:
                continue
            if len(text) > remaining:
                break
            recent.append((role, text))
            remaining -= len(text)
        return tuple(reversed(recent))

    def _recent_speech(self, offset_ms, *, privacy_source=None, bridge_at_ms=None, anchor=None):
        source = self._deltas if privacy_source is None else privacy_source
        segments = sorted((delta for delta in source
                           if (privacy_source is not None or self._consumed_ms < delta.end_ms)
                           and offset_ms - 20_000 <= delta.end_ms
                           and delta.start_ms <= offset_ms + 350),
                          key=lambda delta: (delta.start_ms, delta.end_ms))
        if not segments or segments[-1].end_ms < offset_ms - 3_000:
            return []
        if anchor is not None and anchor not in segments:
            return []
        pivot = len(segments) - 1 if anchor is None else segments.index(anchor)
        start, end = pivot, pivot + 1
        while start and self._speech_connected(segments[start - 1], segments[start], bridge_at_ms):
            start -= 1
        while end < len(segments) and self._speech_connected(segments[end - 1], segments[end], bridge_at_ms):
            end += 1
        return segments[start:end]

    def _speech_connected(self, previous, following, bridge_at_ms):
        if following.start_ms - previous.end_ms > 1_350:
            return False
        if bridge_at_ms is not None and previous.end_ms <= bridge_at_ms < following.end_ms:
            return True
        return not any(role == "assistant" and previous.end_ms <= delta.start_ms
                       and delta.end_ms <= following.start_ms for role, delta in self._dialogue)

    def _restriction_window(self, arrived):
        # Speech timestamps may overlap at a handoff. Assign by where the fragment starts.
        for later, earlier in pairwise(reversed(self._speech_handoffs)):
            if earlier.start_ms <= arrived.start_ms < later.start_ms:
                source = [delta for delta in self._restriction_deltas
                          if earlier.start_ms <= delta.start_ms < later.start_ms]
                return source, earlier, True
        handoff = self._speech_handoffs[-1] if self._speech_handoffs else None
        return self._restriction_deltas, handoff, False

    def _observe_output_restriction(self, arrived):
        source, handoff, historical = self._restriction_window(arrived)
        latest = max(source, key=lambda delta: (delta.start_ms, delta.end_ms))
        offset_ms = max(delta.end_ms for delta in source)
        segments = self._recent_speech(offset_ms, privacy_source=source, anchor=arrived)
        if not segments:
            return
        rules, matched_end = self._restriction_rules(segments, handoff)
        if matched_end == 0 and handoff is not None and handoff.task_number is not None:
            extended = self._recent_speech(offset_ms, privacy_source=source,
                                           bridge_at_ms=handoff.end_ms, anchor=arrived)
            if len(extended) > len(segments):
                bridged_rules, cut = self._restriction_rules(extended, handoff)
                # Only bridge an assistant handoff when an instruction actually spans it.
                if any(rule.start < cut < rule.end for rule in bridged_rules):
                    segments, rules, matched_end = extended, bridged_rules, cut
        # A newer exchange can make a fragment historical without creating a delegation.
        historical = historical or latest not in segments
        relative = None
        if historical:
            relative = handoff.relative_tasks if handoff is not None else self._relative_task_numbers()
        start_ms = segments[0].start_ms
        if not historical:
            if self._restriction_targets is not None and self._restriction_targets[0] != start_ms:
                self._retain_provisional_restrictions()
                self._restriction_targets = None
            self._provisional_restrictions.clear()
        for rule in rules:
            if rule.chat_wide:
                self._session_chat_only = True
                self._restriction_deltas.clear()
                return
            if not historical and rule.end <= matched_end:
                continue
            targets = tuple(target for target in rule.targets if target != "this")
            refers_to_utterance = not rule.targets or "this" in rule.targets
            provisional = False
            if refers_to_utterance and rule.preceding_work_end <= matched_end:
                if matched_end and handoff.task_number is not None:
                    # The request and its restriction belong to the same user utterance.
                    targets += (handoff.task_number,)
                elif rule.start >= matched_end:
                    # Keep an unqualified restriction effective while the user is still
                    # speaking, but allow a following qualifier to narrow it to another task.
                    if not rule.targets and not historical:
                        provisional = True
                    else:
                        targets += ("current",)
            if provisional:
                self._restrict_task_progress(("current",), start_ms, provisional=True)
            if targets:
                self._restrict_task_progress(targets, start_ms, relative=relative)

    def _restriction_rules(self, segments, handoff):
        # Locate the handoff within the same text without removing its incomplete privacy clause.
        matched = "" if handoff is None else _join_request_fragments(
            delta for delta in segments if delta.end_ms <= handoff.end_ms)
        return _output_restrictions(_join_request_fragments(segments)), len(matched)

    def _relative_task_numbers(self):
        active = self.tasks.get(self.active_id)
        current = (active.number,) if active is not None else ()
        queued = tuple(self.tasks[task_id].number for task_id in self._queue)
        # A pending revision keeps its task number and will be inserted at the queue head.
        if self._revision is not None:
            queued = current + queued
        return {"current": current, "active": current, "next": queued[:1], "queued": queued}

    def _restrict_task_progress(self, targets, start_ms, *, provisional=False, relative=None):
        # Keep relative references tied to the same tasks while this utterance transcribes.
        if relative is None:
            if self._restriction_targets is None or self._restriction_targets[0] != start_ms:
                self._restriction_targets = (start_ms, self._relative_task_numbers())
            _, relative = self._restriction_targets
        numbers = {number for target in targets for number in (relative[target] if isinstance(target, str) else (target,))}
        if provisional:
            self._provisional_restrictions.update(numbers)
        else:
            self._keep_task_numbers_in_chat(numbers)

    def _retain_provisional_restrictions(self):
        if self._provisional_restrictions:
            self._keep_task_numbers_in_chat(self._provisional_restrictions)
            self._provisional_restrictions.clear()

    def _keep_task_numbers_in_chat(self, numbers):
        for task in self.pending():
            if task.number in numbers and not task.suppress_progress:
                self._set(task.id, suppress_progress=True)

    def allows_worker_progress(self, task_id):
        task = self.tasks.get(task_id)
        return (task is not None and task_id == self.active_id
                and not (self._session_chat_only or task.chat_only or task.number in self._provisional_restrictions))

    def propose(self, delegation: Delegation, *, wait_for_transcript=False) -> tuple[VoiceTask | None, str] | None:
        """Return None while waiting for speech, or the admission outcome once resolved."""
        if delegation.id in self._seen:
            return None, ""
        if len(self._seen) >= 256:
            return None, "Delegation limit reached. Reconnect Live to take more tasks."
        # The provider supplies timeline metadata only. Use recent user speech once.
        segments = self._recent_speech(delegation.offset_ms)
        if any(start <= delegation.offset_ms <= end for start, end in self._local_images):
            self._seen.add(delegation.id)
            return None, ""
        if not segments:
            if wait_for_transcript:
                return None
            self._seen.add(delegation.id)
            if any(end < delegation.offset_ms <= end + 3_000 for _, end in self._local_images):
                return None, ""
            self._consumed_ms = max(self._consumed_ms, delegation.offset_ms)
            return None, "I could not match that delegation to your speech. Please repeat the last request."
        self._seen.add(delegation.id)
        self._remember_speech_handoff(segments)
        request = _request_from_speech(segments)
        if request is None:
            return None, "That speech could not be submitted as a task. Please restate it or use chat."
        question = request.casefold().replace("’", "'").rstrip(" ?.!")
        if question in {"why", "why not", "how come"} or _TASK_STATUS.fullmatch(question):
            return None, self._queue_status()
        return self._queue_request(request, segments[0].start_ms, delegation.id)

    def propose_image_from_speech(self) -> tuple[VoiceTask | None, str]:
        """Admit a clear creation request after a quiet interval when Live did not delegate."""
        latest_end = max((delta.end_ms for delta in self._deltas), default=-1)
        segments = self._recent_speech(latest_end)
        request = _request_from_speech(segments)
        if request is None or _DEFERRED_IMAGE.search(request) or image_intent(request).reason != "visual_creation":
            return None, ""
        start = segments[0].start_ms
        self._remember_speech_handoff(segments)
        self._local_images.append((start, latest_end))
        return self._queue_request(request, start, None)

    def _remember_speech_handoff(self, segments):
        self._retain_provisional_restrictions()
        self._consumed_ms = max(delta.end_ms for delta in segments)
        self._speech_handoffs.append(_SpeechHandoff(
            segments[0].start_ms, self._consumed_ms, self._relative_task_numbers()))

    def _queue_request(self, request, start_ms, delegation_id):
        if len(self._queue) + bool(self._revision) >= 3:
            return None, "The voice task queue is full. This request was not started."
        task = VoiceTask(uuid4().hex, self.connection, delegation_id, request, number=self._next_task_number,
                         context=self._prior_dialogue(start_ms))
        self._next_task_number += 1
        self.tasks[task.id] = task
        self._queue.append(task.id)
        handoff = self._speech_handoffs[-1]
        relative = handoff.relative_tasks
        if not relative["current"]:
            relative = {**relative, "current": (task.number,), "active": (task.number,)}
        self._speech_handoffs[-1] = replace(handoff, task_number=task.number, relative_tasks=relative)
        return task, ""

    def _queue_status(self):
        if self.active_id is not None:
            state = self.tasks[self.active_id].state.lower()
            status = f"The current voice task is {state}."
        elif self._recent:
            state = self.tasks[self._recent[-1]].state.lower()
            status = f"The last voice task's status is {state}."
        else:
            status = "There is no active voice task."
        count = len(self._queue) + bool(self._revision)
        if count == 1:
            return f"{status} One voice task is waiting to start."
        if count:
            return f"{status} {count} voice tasks are waiting to start."
        return f"{status} No voice tasks are waiting to start."

    def start_next(self):
        if self.active_id is not None or not self._queue:
            return None
        self.active_id = self._queue.popleft()
        return self._set(self.active_id, state=TaskState.RUNNING, phase=ProgressPhase.PREPARE)

    def progress(self, task_id, phase: ProgressPhase):
        if task_id == self.active_id and self.tasks[task_id].state == TaskState.RUNNING:
            return self._set(task_id, phase=phase)
        return None

    def approval(self, task_id, waiting):
        if task_id != self.active_id or self.tasks[task_id].state == TaskState.STOPPING:
            return None
        return self._set(task_id, state=TaskState.APPROVAL if waiting else TaskState.RUNNING)

    def cancel(self, task_id):
        if task_id in self._queue:
            self._queue.remove(task_id)
            return self._finish(task_id, TaskState.CANCELLED, "Stopped before execution.")
        if task_id == self.active_id and self.tasks[task_id].state != TaskState.STOPPING:
            return self._set(task_id, state=TaskState.STOPPING)
        return None

    def revise(self, task_id, request):
        request = request.strip()
        if not request or len(request) > 2400 or request.startswith("/") or redact(request) != request:
            return None
        if task_id in self._queue:
            return self._set(task_id, request=request, suppress_progress=self.tasks[task_id].chat_only)
        if (task_id == self.active_id and len(self._queue) < 3
                and self.tasks[task_id].state != TaskState.STOPPING):
            self._revision = request
            return self.cancel(task_id)
        return None

    def settle(self, task_id, status: AgentRunStatus | None, result="", *, error=False, needs_input=False,
               image_ready=False):
        if task_id != self.active_id:
            return None
        task = self.tasks[task_id]
        self.active_id = None
        revision, self._revision = self._revision, None
        if status == AgentRunStatus.CANCELLED:
            message = "Stopped. Earlier operations may have taken effect. See chat for details."
            if revision:
                replacement = VoiceTask(uuid4().hex, task.connection, task.delegation_id, revision,
                                        number=task.number, context=task.context, suppress_progress=task.chat_only)
                self.tasks[replacement.id] = replacement
                self._queue.appendleft(replacement.id)
                message += " The revised request is queued."
            return self._finish(task_id, TaskState.CANCELLED, message)
        suffix = " The requested revision did not start." if revision else ""
        if (status == AgentRunStatus.COMPLETED or (status is None and needs_input)) and not error:
            if not needs_input and not image_ready and image_intent(task.request).reason == "visual_creation":
                return self._finish(task_id, TaskState.FAILED, "No generated image was saved in chat." + suffix)
            note = spoken_summary(result) or "The reply is available in chat."
            state = TaskState.INPUT_REQUIRED if needs_input else TaskState.COMPLETED
            return self._finish(task_id, state, note + suffix)
        return self._finish(task_id, TaskState.FAILED, "This request did not complete. See chat for the outcome." + suffix)

    def pending(self):
        return [self.tasks[task_id] for task_id in ([self.active_id] if self.active_id else []) + list(self._queue)]

    def recent(self):
        return [self.tasks[task_id] for task_id in self._recent]

    def _set(self, task_id, **changes):
        task = replace(self.tasks[task_id], **changes)
        self.tasks[task_id] = task
        return task

    def _finish(self, task_id, state, result):
        task = self._set(task_id, state=state, result=result, request="", context=(), phase=None)
        self._recent.append(task_id)
        while len(self._recent) > 6:
            self.tasks.pop(self._recent.popleft())
        return task
