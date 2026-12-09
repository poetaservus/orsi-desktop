from __future__ import annotations

from datetime import datetime, timezone
from copy import deepcopy
import hashlib
import json
import re
from pathlib import Path
from threading import RLock
from typing import Annotated, Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_serializer, model_validator, field_validator

from app.state.storage import JsonStore
from app.security.confidentiality import scope_accepts
from app.conversation.attachments import AttachmentStore
from app.inference.attachments import AttachmentError, AttachmentReference, attachment_references
from app.inference.completion import CompletionMetadata, CompletionText
from app.conversation.retired_office import OfficeFailure, retired_office_tool
from app.conversation.questions import (
    QuestionBatch, present_questions, question_form_candidate, question_forms_allowed,
)
from app.agent.contracts import AgentRunResult, AgentRunStatus, SettledCall
from app.agent.goals import TaskGoal, observe_goal, finish_goal, replay_goal
from app.agent.completion_evidence import validate_review_evidence, screenshot_digests
from app.inference.openai_replay import OpenAIReplay, StoredOpenAIResponse, REPLAY_KEY
from app.inference.protocol import model_capability_calls_message, model_capability_result_message
from app.conversation.interactive import IRUIDocument, IRUIIssue, ISSUES, restored_document
from app.conversation.generated_files import GeneratedFile, committed_files


class TurnHistoryError(RuntimeError):
    """Durable history is unavailable; do not start another operation."""


class TurnRecallLimitError(RuntimeError):
    """An additional immutable snapshot would exceed the reader-turn budget."""


MAX_TURN_RECALL_SNAPSHOTS = 16
MAX_TURN_RECALL_BYTES = 64 * 1024 * 1024
HISTORY_PAGE_SIZE = 20
_MAX_CONVERSATION_BYTES = 64 * 1024 * 1024
_MAX_EVIDENCE_RECORDS = 512


class EvidenceHead(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Literal[1] = 1
    conversation_id: str
    base_revision: str
    count: int = Field(ge=1, le=_MAX_EVIDENCE_RECORDS)
    budget: int = Field(ge=1, le=_MAX_CONVERSATION_BYTES)


class SettledEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["settled"] = "settled"
    turn_id: str
    item: SettledCall


class ResponseEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["response"] = "response"
    turn_id: str
    item: StoredOpenAIResponse


_evidence = TypeAdapter(Annotated[SettledEvidence | ResponseEvidence, Field(discriminator="kind")])


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChatMessage(BaseModel):
    # Additive message metadata is opaque storage, never conversation/tool input.
    # Preserve it across versions instead of making the entire profile unusable.
    # Execution receipts, attachments and all recognized fields remain strict.
    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)
    __pydantic_extra__: dict[str, JsonValue] = Field(init=False)

    role: Literal["user", "assistant"]
    content: str
    attachments: tuple[AttachmentReference, ...] = ()
    generated_images: tuple[AttachmentReference, ...] = ()
    generated_files: tuple[GeneratedFile, ...] = ()
    timestamp: str = Field(default_factory=_now)
    completion: CompletionMetadata | None = None
    office_failure: OfficeFailure | None = None
    completion_history: list[CompletionMetadata] | None = None
    turn_id: str | None = None
    stopped: bool = False
    skill_name: str | None = Field(default=None, min_length=1)
    question_batch: QuestionBatch | None = None
    interactive_response: IRUIDocument | None = None
    interactive_issue: IRUIIssue | None = None

    @model_serializer(mode="wrap")
    def preserve_metadata(self, serialize, info):
        value = serialize(self)
        if not self.generated_files:
            value.pop("generated_files", None)
        # exclude_none applies to our optional fields, not opaque JSON metadata.
        # In particular an unknown explicit null must survive startup archiving.
        if info.include is None and info.exclude is None:
            value.update({key: None for key, item in (self.__pydantic_extra__ or {}).items() if item is None})
        return value

    @field_validator("interactive_issue", mode="before")
    @classmethod
    def tolerate_optional_ui_issue(cls, value):
        return value if isinstance(value, str) and value in ISSUES else None

    @field_validator("interactive_response", mode="before")
    @classmethod
    def tolerate_optional_ui(cls, value):
        return restored_document(value)

    @model_validator(mode="after")
    def validate_input(self):
        if self.generated_files and self.role != "assistant":
            raise ValueError("Generated document receipts belong to assistant messages only.")
        if self.role != "assistant" or self.stopped:
            self.interactive_response = None
            self.interactive_issue = None
        if self.interactive_response is not None:
            self.interactive_issue = None
        if self.question_batch is not None and (self.role != "assistant" or self.stopped):
            raise ValueError("Only completed assistant messages can carry question forms.")
        attachment_references(self.attachments)
        attachment_references(self.generated_images)
        if self.generated_images and (self.role != "assistant" or
                any(ref.kind != "image" for ref in self.generated_images)):
            raise ValueError("Generated images must belong to an assistant message.")
        if self.role != "user" and self.attachments:
            raise ValueError("Only user messages can carry input attachments.")
        if not self.content and not self.attachments and not self.generated_images:
            raise ValueError("Conversation messages cannot be empty.")
        return self

    def context_content(self) -> str:
        if self.role == "assistant" and self.completion is not None and self.completion.unverified_statements:
            categories = ", ".join(claim.replace("_", " ") for claim in self.completion.unverified_claims)
            return self.content + f"\n\nTool receipts did not verify all claims about {categories} in this reply."
        return self.content

    def input_message(self, *, qualify_claims=False) -> dict:
        value = {"role": self.role, "content": self.context_content() if qualify_claims else self.content}
        if self.attachments:
            value["attachments"] = [item.model_dump(mode="json") for item in self.attachments]
        return value


class RecoveredCall(BaseModel):
    """Content-free journal evidence when a crash interrupted trace persistence."""
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    call_id: str
    capability: str
    state: str
    result_success: bool | None = None
    error_code: str | None = None


class SkillReferenceScope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)
    package_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    version: str = Field(pattern=r"^[0-9a-f]{64}$")


class TurnRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True, allow_inf_nan=False)
    turn_id: str = Field(pattern=r"^turn-[1-9][0-9]*$")
    user_index: int = Field(ge=0)
    assistant_index: int | None = Field(default=None, ge=0)
    started_at: str = Field(default_factory=_now)
    ended_at: str | None = None
    outcome: AgentRunResult | None = None
    settled_calls: list[SettledCall] = Field(default_factory=list)
    recovered_calls: list[RecoveredCall] = Field(default_factory=list)
    provider_responses: list[StoredOpenAIResponse] = Field(default_factory=list, repr=False)
    reference_scope: SkillReferenceScope | None = None
    goal: TaskGoal | None = None
    # Compatibility with saved voice-capable histories. This checkout has no
    # voice task runtime: retain this exact JSON as opaque state, never authority.
    voice_task: JsonValue = None

    @model_serializer(mode="wrap")
    def preserve_voice_metadata(self, serialize, info):
        value = serialize(self)
        if (self.voice_task is None and "voice_task" in self.model_fields_set
                and info.include is None and info.exclude is None):
            value["voice_task"] = None
        return value


class Conversation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    conversation_id: str = Field(default_factory=lambda: str(uuid.uuid4()),
                                pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)
    messages: list[ChatMessage] = Field(default_factory=list)
    session_status: Literal["active", "closed"] = "active"
    working_directory: str | None = None
    workspace_context_start: int | None = Field(default=None, ge=0)
    processing_scope: str | None = Field(default=None, pattern=r"^(local|cloud:[0-9a-f]{64})$")
    turns: list[TurnRecord] = Field(default_factory=list, max_length=10_000)
    # Presentation/selection calls have usage, but no execution authority or task outcome.
    auxiliary_completions: list[CompletionMetadata] = Field(default_factory=list, max_length=10_000)

    @model_validator(mode="after")
    def validate_turns(self):
        if self.workspace_context_start is not None:
            if self.workspace_context_start > len(self.messages):
                raise ValueError("Workspace context starts beyond the conversation history.")
        if any(ref.conversation_id not in (None, self.conversation_id) for message in self.messages
               for ref in (*message.attachments, *message.generated_images)):
            raise ValueError("An attachment belongs to another conversation.")
        turn_ids, call_ids, provider_ids = set(), set(), set()
        for turn in self.turns:
            if turn.turn_id in turn_ids or turn.user_index >= len(self.messages):
                raise ValueError("Turn identities and message positions must be valid.")
            turn_ids.add(turn.turn_id)
            if self.messages[turn.user_index].role != "user":
                raise ValueError("Turns must start with a user message.")
            if turn.goal is None and turn.outcome is not None and turn.outcome.goal is not None:
                raise ValueError("An outcome goal requires its durable turn goal.")
            if turn.goal is not None:
                expected = replay_goal(TaskGoal(goal_id=turn.turn_id, objective=self.messages[turn.user_index].content,
                    evidence_version=turn.goal.evidence_version), turn.settled_calls)
                if turn.outcome is not None:
                    expected = finish_goal(expected, completed=turn.outcome.status == AgentRunStatus.COMPLETED)
                if turn.goal != expected or turn.outcome is not None and turn.outcome.goal != expected:
                    raise ValueError("Task goals must match the request and durable settled evidence.")
                if turn.goal.evidence_version == 2 and turn.outcome is not None and turn.outcome.completion_review is not None:
                    outcome = turn.outcome
                    count = outcome.completion_review_receipt_count
                    calls, review_goal, visuals = turn.settled_calls, expected, outcome.delivered_visuals
                    if count is None:
                        if outcome.completion_review_current is not None:
                            raise ValueError('Review freshness requires its settled evidence anchor.')
                    else:
                        current = count == len(calls)
                        if (count > len(calls) or outcome.completion_review_current is not current
                                or outcome.status == AgentRunStatus.COMPLETED and not current):
                            raise ValueError('Completion review anchors must match their original evidence prefix.')
                        known_visuals = set().union(*(screenshot_digests(item.result.output or {}) for item in calls
                            if item.call.capability == 'project.inspect' and item.result.success))
                        if not set(visuals) <= known_visuals:
                            raise ValueError('Visual delivery must match original inspection receipts.')
                        calls = calls[:count]
                        review_goal = replay_goal(TaskGoal(goal_id=turn.turn_id,
                            objective=self.messages[turn.user_index].content, evidence_version=2), calls)
                        prefix_visuals = set().union(*(screenshot_digests(item.result.output or {}) for item in calls
                            if item.call.capability == 'project.inspect' and item.result.success))
                        visuals = tuple(set(visuals) & prefix_visuals)
                    validate_review_evidence(outcome.completion_review, review_goal, calls, visuals)
            if (turn.outcome is None) != (turn.ended_at is None):
                raise ValueError("Terminal turns require a durable outcome and end time.")
            if turn.assistant_index is not None and (turn.assistant_index >= len(self.messages)
                    or self.messages[turn.assistant_index].role != "assistant"):
                raise ValueError("Turn output must reference an assistant message.")
            for settled in turn.settled_calls:
                identity = (settled.provider_message_id, settled.call.provider_call_id)
                if settled.result.call_id in call_ids or identity in provider_ids:
                    raise ValueError("Settled calls require unique internal and scoped provider identities.")
                call_ids.add(settled.result.call_id)
                provider_ids.add(identity)
            scopes = set()
            for response in turn.provider_responses:
                if response.provider_message_id in scopes:
                    raise ValueError("Provider response scopes must be unique.")
                scopes.add(response.provider_message_id)
                paired = [item for item in turn.settled_calls if item.provider_message_id == response.provider_message_id]
                if not set(item.call.provider_call_id for item in paired).issubset(response.replay.call_ids):
                    raise ValueError("Settled evidence must match its generating provider response.")
        return self


class ConversationStore:
    """Active session, visible messages, settled traces and durable turn outcomes.

    The crash journal remains the execution authority. History never replays a call.
    """

    def __init__(self, path: Path, *, start_fresh: bool = False, attachment_store: AttachmentStore | None = None,
                 preserve_pending: bool = False):
        from app.vault.session import preserve_storage_path, PersonalPath
        self.path = preserve_storage_path(path)
        storage_parent = self.path.parent.parent if self.path.parent.name == "archives" else self.path.parent
        if attachment_store is None and isinstance(self.path, PersonalPath):
            from app.vault.attachments import VaultAttachmentStore
            attachment_store = VaultAttachmentStore(storage_parent / "attachments")
        self.attachment_store = attachment_store or AttachmentStore(storage_parent / "attachments")
        self._store = JsonStore(self.path)
        self._lock = RLock()
        self._recall_snapshots: dict[tuple[str, str, bool], bytes] = {}
        self._archive_cache = {}
        self._status_cache = None
        self._archive_revision = 0
        self._saved_signature = None
        self._evidence_head = None
        self._settled_ids = set()
        self._provider_ids = set()
        self._staged_turn_id = None
        self._staged_calls = {}
        self._staged_responses = {}
        self._staged_replay_bytes = 0
        from app.vault.attachments import VaultAttachmentStore
        self._evidence_path = (self.path / "pending_evidence_v1"
            if isinstance(self.path, PersonalPath) and type(self.attachment_store) is VaultAttachmentStore else None)
        if isinstance(self.path, PersonalPath):
            self.path.session.register(clear=self.forget_protected_state)
        with self._lock:
            exists = self.path.is_file() if isinstance(self.path, PersonalPath) else self.path.exists()
            if exists and self.path.stat().st_size > 64 * 1024 * 1024:
                raise TurnHistoryError("Conversation outcomes exceed the safe storage limit. History was preserved.")
            if start_fresh:
                self._conversation = Conversation()
            else:
                try:
                    if exists:
                        value = self._store.load()
                        if not isinstance(value, dict) or "conversation_id" not in value:
                            raise ValueError("Existing history must retain its session identity.")
                        self._conversation = Conversation.model_validate_json(json.dumps(value))
                    else:
                        self._conversation = Conversation()
                except (TypeError, ValueError) as exc:
                    raise TurnHistoryError("Conversation outcomes could not be loaded safely. History was preserved.") from exc
            self._index_settled(self._conversation)
            self._recover_evidence(start_fresh=start_fresh)
            # A prior process never resumes or replays an unfinished turn.
            for turn in self._conversation.turns:
                if turn.outcome is None:
                    if preserve_pending and turn is self._conversation.turns[-1] and turn.goal is not None:
                        continue  # The runtime must validate its committed safe boundary before resuming.
                    if turn.goal is not None:
                        turn.goal = finish_goal(turn.goal, completed=False)
                    turn.outcome = AgentRunResult(status=AgentRunStatus.INTERNAL_FAILURE,
                        message="This turn was interrupted. Retained call outcomes remain valid; unknown mutations require review.",
                        steps=0, capability_calls=len(turn.settled_calls), protocol_failures=0, goal=turn.goal)
                    turn.ended_at = _now()
                    turn.assistant_index = len(self._conversation.messages)
                    self._conversation.messages.append(ChatMessage(role="assistant", turn_id=turn.turn_id,
                        content=self._stopped_text(turn.outcome), stopped=True))
            self._conversation.session_status = "active"
            self.attachment_store.conversation_id = self._conversation.conversation_id
            self._save()

    def __getattribute__(self, name):
        if name == "_conversation":
            from app.vault.session import PersonalPath
            path = object.__getattribute__(self, "path")
            if isinstance(path, PersonalPath):
                path.session.require_active()
        return object.__getattribute__(self, name)

    def forget_protected_state(self):
        with self._lock:
            self._discard_staged_evidence()
            self._status_cache = None
            self._recall_snapshots.clear()
            self._archive_cache.clear()
            self._archive_revision += 1
            self._saved_signature = None
            self._evidence_head = None
            self._settled_ids.clear()
            self._provider_ids.clear()
            self._conversation = None

    @property
    def session_id(self) -> str:
        return self._conversation.conversation_id

    def turns(self) -> list[TurnRecord]:
        with self._lock:
            return deepcopy(self._conversation.turns)

    def status_snapshot(self, *, pricing=None):
        """Scalar-only projection, cached by the adopted conversation revision.

        No archive scan, private receipt copy, disk read or persisted status entry.
        Called from the status worker rather than the GUI thread.
        """
        from app.conversation.status_dashboard import aggregate_conversation
        with self._lock:
            key = (self._conversation.conversation_id, self._conversation.updated_at,
                   pricing.fingerprint if pricing is not None else None)
            if self._status_cache is None or self._status_cache[0] != key:
                self._status_cache = (key, aggregate_conversation(self._conversation, pricing=pricing))
            return deepcopy(self._status_cache[1])

    def pending_turn(self):
        with self._lock:
            turn = self._conversation.turns[-1] if self._conversation.turns else None
            return deepcopy(turn) if turn is not None and turn.outcome is None else None

    def has_pending_questions(self) -> bool:
        """Continue only a pending clarification grounded in a task or interview."""
        with self._lock:
            messages = self._conversation.messages
            start = self._conversation.workspace_context_start or 0
            for index in range(len(messages) - 1, start, -2):
                request, reply = messages[index - 1], messages[index]
                if (request.role != "user" or reply.question_batch is None
                        or not question_forms_allowed(request.content)):
                    break
                if question_form_candidate(request.content):
                    return True
            return False

    def visible_messages(self, *, current_workspace_only: bool = False) -> list[ChatMessage]:
        with self._lock:
            start = self._conversation.workspace_context_start
            source = self._conversation.messages
            if current_workspace_only and start is not None:
                source = source[start:]
            messages = deepcopy(source)
        request = None
        for message in messages:
            if message.role == "user":
                request = message.content
            elif message.question_batch is not None and request is not None and not question_forms_allowed(request):
                # Older histories may contain a greeting form. Suppress controls
                # in the view without migrating or rewriting the saved evidence.
                message.question_batch = None
        return messages

    def set_answer_visualization(self, message, document, *, auxiliary_completions=()) -> None:
        """Attach validated presentation data without rewriting text or turn evidence."""
        from app.conversation.interactive import validate_document
        document = validate_document(document)
        with self._lock:
            proposed = self._conversation.model_copy(deep=True)
            matches = [item for item in proposed.messages if
                (item.timestamp, item.turn_id) == (message.timestamp, message.turn_id)]
            if (len(matches) != 1 or matches[0].content != message.content or matches[0].role != "assistant"
                    or matches[0].stopped or matches[0].completion is not None and matches[0].completion.incomplete
                    or message.role != "assistant"
                    or message.stopped or message.completion is not None and message.completion.incomplete):
                raise ValueError("This answer is no longer available to visualize.")
            matches[0].interactive_response = document
            matches[0].interactive_issue = None
            proposed.auxiliary_completions.extend(auxiliary_completions)
            self._commit(proposed)

    def record_auxiliary_completions(self, completions):
        """Account for helper failures even when no answer/turn was admitted."""
        if not completions:
            return
        with self._lock:
            proposed = self._conversation.model_copy(deep=True)
            proposed.auxiliary_completions.extend(completions)
            self._commit(proposed)

    def check_new_attachments(self, references):
        if any(reference.conversation_id != self.session_id for reference in references):
            raise AttachmentError("This attachment belongs to another conversation. Attach a reviewed copy here.")

    def begin_turn(self, text: str, *, attachments=(), cancellation=None, processing_scope=None) -> str:
        references = attachment_references(attachments)
        with self.attachment_store.protect_drafts(), self._lock:
            self._require_text_resumable(self._conversation)
            self.check_new_attachments(references)
            for reference in references:
                self.attachment_store.verify(reference, cancellation=cancellation)
            if any(turn.outcome is None for turn in self._conversation.turns):
                raise TurnHistoryError("An unfinished turn must be settled before another operation can run.")
            proposed = self._conversation.model_copy(deep=True)
            if processing_scope is not None:
                self._require_processing_scope(processing_scope)
                proposed.processing_scope = processing_scope
            turn_id = f"turn-{len(proposed.turns) + 1}"
            proposed.turns.append(TurnRecord(turn_id=turn_id, user_index=len(proposed.messages)))
            proposed.messages.append(ChatMessage(role="user", content=text, turn_id=turn_id, attachments=references))
            proposed.session_status = "active"
            self._commit(proposed)
            self._recall_snapshots.clear()
            self.attachment_store.retain_drafts(references)
            return turn_id

    def record_skill_usage(self, turn_id: str, name: str) -> None:
        """Retain display metadata without changing message content or model history."""
        with self._lock:
            proposed = self._conversation.model_copy(deep=True)
            turn = self._turn(proposed, turn_id)
            if turn.outcome is not None:
                raise TurnHistoryError("Finished messages cannot change their skill usage.")
            message = proposed.messages[turn.user_index]
            message.skill_name = name
            self._commit(proposed)

    def record_reference_scope(self, turn_id: str, scope: tuple[str, str] | None) -> None:
        """Bind opaque provider evidence even for a reference turn with no new read."""
        value = SkillReferenceScope(package_id=scope[0], version=scope[1]) if scope is not None else None
        with self._lock:
            proposed = self._conversation.model_copy(deep=True)
            turn = self._turn(proposed, turn_id)
            if turn.outcome is not None or turn.provider_responses or turn.settled_calls:
                raise TurnHistoryError("Reference scope must be recorded before model evidence.")
            turn.reference_scope = value
            self._commit(proposed)

    def start_goal(self, turn_id: str) -> None:
        with self._lock:
            proposed = self._conversation.model_copy(deep=True)
            turn = self._turn(proposed, turn_id)
            if turn.outcome is not None or turn.goal is not None or turn.settled_calls:
                raise TurnHistoryError("A task goal must start before settled work.")
            turn.goal = TaskGoal(goal_id=turn_id, objective=proposed.messages[turn.user_index].content, evidence_version=2)
            self._commit(proposed)

    def record_settled(self, turn_id: str, settled: SettledCall) -> None:
        with self._lock:
            if self._append_evidence(SettledEvidence(turn_id=turn_id, item=settled)):
                return
            proposed = self._conversation.model_copy(deep=True)
            turn = self._turn(proposed, turn_id)
            if turn.outcome is not None:
                raise TurnHistoryError("A stopped turn cannot execute or retain another call.")
            turn.settled_calls.append(settled)
            if turn.goal is not None:
                turn.goal = observe_goal(turn.goal, settled, prior_calls=turn.settled_calls[:-1])
            self._commit(proposed)

    def record_settled_batch(self, turn_id: str, settled) -> None:
        """Persist an independent read batch before publishing any of its rows."""
        events = tuple(_evidence.validate_json(SettledEvidence(turn_id=turn_id, item=item).model_dump_json())
                       for item in settled)
        if not events:
            return
        with self._lock:
            original = self._turn(self._conversation, turn_id)
            turn = original.model_copy(update={"settled_calls": list(original.settled_calls)})
            settled_ids, provider_ids = self._settled_ids.copy(), self._provider_ids.copy()
            payloads, growth = [], 0
            for event in events:
                _, goal = self._prepare_evidence(event, turn=turn,
                    settled_ids=settled_ids, provider_ids=provider_ids)
                payload = event.model_dump_json().encode()
                payloads.append(payload)
                growth += len(payload) + 4096
                if goal is not None:
                    growth += len(goal.model_dump_json().encode())
                turn.settled_calls.append(event.item)
                turn.goal = goal
                settled_ids.add(event.item.result.call_id)
                provider_ids.add((event.item.provider_message_id, event.item.call.provider_call_id))
            previous = self._evidence_head
            count = previous.count if previous is not None else 0
            budget = (previous.budget if previous is not None else 0) + growth
            if (self._evidence_path is None or self._saved_signature is None
                    or count + len(events) > _MAX_EVIDENCE_RECORDS
                    or self._saved_signature[0] + budget > _MAX_CONVERSATION_BYTES):
                proposed = self._conversation.model_copy(update={"turns": [
                    turn if item.turn_id == turn_id else item for item in self._conversation.turns]})
                self._commit(proposed)
                return
            from app.vault.types import RecordWrite
            writes = []
            for position, payload in enumerate(payloads, start=count):
                child = (self._evidence_path / str(position)).key
                prior = ((self._evidence_path / str(position - 1)).key,) if position else ()
                writes.append(RecordWrite(child, payload, retained=False, references=prior))
            head = EvidenceHead(conversation_id=self._conversation.conversation_id,
                base_revision=self._saved_signature[1], count=count + len(events), budget=budget)
            writes.append(RecordWrite(self._evidence_path.key, head.model_dump_json().encode(),
                                      references=(child,)))
            self._publish_evidence(writes, head, previous)
            for position, item in enumerate(self._conversation.turns):
                if item.turn_id == turn_id:
                    self._conversation.turns[position] = turn
                    break
            self._settled_ids, self._provider_ids = settled_ids, provider_ids

    def record_response(self, turn_id: str, provider_message_id: str, replay: OpenAIReplay) -> None:
        """Persist accepted output before permission evaluation or tool execution."""
        with self._lock:
            if self._append_evidence(ResponseEvidence(turn_id=turn_id,
                    item=StoredOpenAIResponse(provider_message_id=provider_message_id, replay=replay))):
                return
            proposed = self._conversation.model_copy(deep=True)
            turn = self._turn(proposed, turn_id)
            if turn.outcome is not None:
                raise TurnHistoryError("A stopped turn cannot retain another model response.")
            turn.provider_responses.append(StoredOpenAIResponse(provider_message_id=provider_message_id, replay=replay))
            self._commit(proposed)

    def _discard_staged_evidence(self):
        self._staged_turn_id = None
        self._staged_calls.clear()
        self._staged_responses.clear()
        self._staged_replay_bytes = 0

    def _stage_turn(self, turn_id):
        turn = self._turn(self._conversation, turn_id)
        if turn.outcome is not None or self._staged_turn_id not in (None, turn_id):
            raise TurnHistoryError("Only the active turn can stage conversation evidence.")
        self._staged_turn_id = turn_id

    def stage_settled(self, turn_id, items):
        with self._lock:
            self._stage_turn(turn_id)
            for item in items:
                self._staged_calls.setdefault(item.result.call_id, item)

    def stage_response(self, turn_id, scope, replay):
        with self._lock:
            self._stage_turn(turn_id)
            if scope in self._staged_responses:
                return
            stored = StoredOpenAIResponse(provider_message_id=scope, replay=replay)
            size = len(stored.model_dump_json().encode("utf-8"))
            if self._staged_replay_bytes + size <= _MAX_CONVERSATION_BYTES:
                self._staged_responses[scope] = stored
                self._staged_replay_bytes += size

    def _turn_calls(self, turn):
        calls = {item.result.call_id: item for item in turn.settled_calls}
        if turn.turn_id == self._staged_turn_id:
            for call_id, item in self._staged_calls.items():
                calls.setdefault(call_id, item)
        return calls

    def finish_turn(self, turn_id: str, outcome: AgentRunResult, answer: str | None = None, *, auxiliary_completions=()) -> str:
        """Publish the first terminal outcome and its assistant message together."""
        with self.attachment_store.protect_drafts(), self._lock:
            existing = self._turn(self._conversation, turn_id)
            if existing.outcome is not None:
                # Some older stopped records have no assistant message.
                if existing.assistant_index is None:
                    return existing.outcome.assistant_text or self._stopped_text(existing.outcome)
                saved = self._conversation.messages[existing.assistant_index]
                return CompletionText(saved.content, existing.outcome.completion, existing.outcome.completion_history,
                    generated_images=saved.generated_images, question_batch=saved.question_batch,
                    interactive_response=saved.interactive_response, interactive_issue=saved.interactive_issue,
                    office_failure=saved.office_failure, generated_files=saved.generated_files)
            images = attachment_references(getattr(answer, "generated_images", ()))
            for reference in images:
                self.attachment_store.verify(reference)
            proposed = self._conversation.model_copy(deep=True)
            turn = self._turn(proposed, turn_id)
            # The result also contains calls on an observer failure. Never lose that evidence.
            retained = {item.result.call_id: item for item in turn.settled_calls}
            for item in outcome.settled_calls:
                retained.setdefault(item.result.call_id, item)
            if turn_id == self._staged_turn_id:
                for call_id, item in self._staged_calls.items():
                    retained.setdefault(call_id, item)
            turn.settled_calls = list(retained.values())
            replay_start = len(turn.provider_responses)
            if outcome.status == AgentRunStatus.COMPLETED and turn_id == self._staged_turn_id:
                turn.provider_responses.extend(self._staged_responses.values())
            if turn.goal is not None or outcome.goal is not None:
                version = turn.goal.evidence_version if turn.goal is not None else outcome.goal.evidence_version
                goal = replay_goal(TaskGoal(goal_id=turn_id, objective=proposed.messages[turn.user_index].content,
                    evidence_version=version), turn.settled_calls)
                goal = finish_goal(goal, completed=outcome.status == AgentRunStatus.COMPLETED)
                turn.goal = goal
                outcome = outcome.model_copy(update={"goal": goal})
            turn.outcome = outcome.model_copy(update={"settled_calls": ()})
            turn.ended_at = _now()
            turn.assistant_index = len(proposed.messages)
            value = answer if answer is not None else outcome.assistant_text or self._stopped_text(outcome)
            value = CompletionText(value, outcome.completion, outcome.completion_history, office_failure=outcome.office_failure)
            value = present_questions(value, allow_forms=outcome.status == AgentRunStatus.COMPLETED)
            proposed.messages.append(ChatMessage(role="assistant", content=str(value), turn_id=turn_id,
                generated_images=images,
                generated_files=committed_files(turn.settled_calls),
                question_batch=getattr(value, "question_batch", None),
                interactive_response=getattr(value, "interactive_response", None),
                interactive_issue=getattr(value, "interactive_issue", None),
                stopped=outcome.status != AgentRunStatus.COMPLETED, office_failure=outcome.office_failure,
                completion=outcome.completion if outcome.completion != CompletionMetadata() else None,
                completion_history=list(outcome.completion_history) if outcome.completion_history else None))
            proposed.auxiliary_completions.extend(auxiliary_completions)
            replay_tail = (turn, replay_start) if len(turn.provider_responses) > replay_start else None
            if replay_tail is None:
                self._commit(proposed)
            else:
                self._commit(proposed, optional_replay_tail=replay_tail)
            if turn_id == self._staged_turn_id:
                self._discard_staged_evidence()
            self.attachment_store.retain_drafts(images)
            return value

    def reconcile_journal(self, records) -> None:
        """Recover outcome evidence across the journal/history write boundary, never arguments."""
        with self._lock:
            proposed = self._conversation.model_copy(deep=True)
            changed = False
            for turn in proposed.turns:
                known = {item.result.call_id for item in turn.settled_calls}
                recovered = {item.call_id for item in turn.recovered_calls}
                for record in records:
                    if (record.session_id != proposed.conversation_id or record.turn_id != turn.turn_id
                            or record.call_id in known or record.call_id in recovered):
                        continue
                    turn.recovered_calls.append(RecoveredCall(call_id=record.call_id, capability=record.capability,
                        state=record.state.value, result_success=record.result_success,
                        error_code=record.error_code.value if record.error_code else None))
                    changed = True
            if changed:
                self._commit(proposed)

    def agent_messages(self, *, capability_names: tuple[str, ...] | None = None, openai_replay: bool = False,
                       reference_scope: tuple[str, str] | None = None, summarize_completed: bool = False,
                       preserve_unfinished: bool = False, contains_secret=None) -> list[dict]:
        with self._lock:
            turns = {turn.user_index: turn for turn in self._conversation.turns}
            stopped = {turn.assistant_index: turn for turn in self._conversation.turns
                       if turn.outcome is not None and turn.outcome.partial_text is not None}
            history = []
            replayed_assistants = set()
            messages = self._conversation.messages
            start = self._conversation.workspace_context_start or 0
            for index in range(start, len(messages)):
                message = messages[index]
                if index in replayed_assistants:
                    continue
                if index in stopped:
                    history.append({"role": "assistant", "content": self._stopped_text(stopped[index].outcome)})
                history.append(message.input_message(qualify_claims=True))
                turn = turns.get(index)
                if turn is not None:
                    if preserve_unfinished and turn.outcome is not None and turn.outcome.status != AgentRunStatus.COMPLETED:
                        review = turn.outcome.completion_review
                        stale = turn.outcome.completion_review_current is False
                        history.append({"role": "assistant", "content": "Unresolved historical work: " + json.dumps({
                            "turn_id": turn.turn_id, "status": turn.outcome.status.value,
                            "remaining": list(review.remaining) if review is not None and not stale else [],
                            "earlier_assessment": list(review.remaining) if review is not None and stale else [],
                            "completion_review_current": turn.outcome.completion_review_current,
                            "stop_reason": turn.outcome.message,
                            "notice": ("The earlier assessment predates later tool results and requires reassessment. " if stale else "")
                                + "Retained unfinished work, not a replacement for the latest request. Original request and receipts remain available."},
                            ensure_ascii=False, separators=(",", ":"))})
                    if summarize_completed and turn.outcome is not None and turn.outcome.status == AgentRunStatus.COMPLETED:
                        from app.conversation.history_context import completed_turn_summary
                        answer = self._conversation.messages[turn.assistant_index].content if turn.assistant_index is not None else ""
                        history.append(completed_turn_summary(turn, answer, contains_secret=contains_secret))
                        if turn.assistant_index is not None:
                            replayed_assistants.add(turn.assistant_index)
                        continue
                    retained = set()
                    reference_notice = False
                    def append_settled(settled):
                        nonlocal reference_notice
                        if settled.call.capability == "skill.read_reference" and (
                                not self._reference_visible(settled, reference_scope)
                                or capability_names is not None and settled.call.capability not in capability_names):
                            if reference_notice:
                                return
                            reference_notice = True
                        history.extend(self._settled_messages(settled, capability_names, reference_scope))
                    scope_valid = ((turn.reference_scope is None or reference_scope == (
                        turn.reference_scope.package_id, turn.reference_scope.version))
                        and all(self._reference_visible(item, reference_scope) for item in turn.settled_calls))
                    if openai_replay:
                        for response in turn.provider_responses:
                            replay = response.replay
                            paired = [item for item in turn.settled_calls
                                      if item.provider_message_id == response.provider_message_id]
                            complete = tuple(item.call.provider_call_id for item in paired) == replay.call_ids
                            visible = (scope_valid and all(not retired_office_tool(item.call.capability)
                                and (capability_names is None or item.call.capability in capability_names) for item in paired))
                            if replay.call_ids and complete and visible:
                                calls = tuple(item.call for item in paired)
                                value = model_capability_calls_message(calls, provider_message_id=response.provider_message_id,
                                    assistant_text=replay.text.strip() or None)
                                value[REPLAY_KEY] = replay.model_dump(mode="python")
                                history.append(value)
                                history.extend(model_capability_result_message(item.call, item.result.model_dump(mode="json"),
                                    provider_message_id=response.provider_message_id) for item in paired)
                                retained.update(item.result.call_id for item in paired)
                            elif not replay.call_ids and replay.text.strip() and scope_valid:
                                if response == turn.provider_responses[-1] and turn.assistant_index is not None:
                                    saved = self._conversation.messages[turn.assistant_index]
                                    from app.conversation.interactive import present_interactive
                                    projected_ui = present_interactive(replay.text, requested=True, diagnostics=False)
                                    if (str(projected_ui) != replay.text and saved.content.strip() == projected_ui.strip()):
                                        # Preserve raw provider evidence in the turn, but project
                                        # only readable text into subsequent model requests.
                                        continue
                                    if saved.content.strip() == replay.text.strip():
                                        replayed_assistants.add(turn.assistant_index)
                                    else:
                                        projected = present_questions(replay.text)
                                        if (projected.question_batch is not None
                                                and saved.content.strip() == projected.strip()):
                                            if saved.question_batch is None:
                                                # A suppressed form stays in provider evidence only.
                                                continue
                                            if projected.question_batch == saved.question_batch:
                                                replayed_assistants.add(turn.assistant_index)
                                history.append({"role": "assistant", "content": replay.text,
                                                REPLAY_KEY: replay.model_dump(mode="python")})
                            else:
                                for settled in paired:
                                    append_settled(settled)
                                    retained.add(settled.result.call_id)
                            # Incomplete/unadvertised batches remain durable evidence.
                            # Only their settled neutral pairs are eligible on a later user turn.
                    for settled in turn.settled_calls:
                        if settled.result.call_id in retained:
                            continue
                        append_settled(settled)
                    for recovered in turn.recovered_calls:
                        history.append({"role": "assistant", "content":
                            f"Retained call outcome: {recovered.capability}, call {recovered.call_id}, "
                            f"state {recovered.state}, success {recovered.result_success}. "
                            "Detailed trace was interrupted. Do not replay this operation automatically."})
            return history

    def recall_turn(self, turn_id: str) -> dict | None:
        """Neutral history only: never restore expired skill bodies or opaque provider state."""
        with self._lock:
            turn = next((item for item in self._conversation.turns if item.turn_id == turn_id), None)
            if turn is None:
                return None
            return {"turn_id": turn.turn_id, "request": self._conversation.messages[turn.user_index].input_message(),
                "assistant": self._conversation.messages[turn.assistant_index].input_message(qualify_claims=True)
                    if turn.assistant_index is not None else None,
                "status": turn.outcome.status.value if turn.outcome else "active",
                "remaining": list(turn.outcome.completion_review.remaining) if turn.outcome and turn.outcome.completion_review
                    and turn.outcome.completion_review_current is not False else [],
                "earlier_assessment": list(turn.outcome.completion_review.remaining) if turn.outcome and turn.outcome.completion_review
                    and turn.outcome.completion_review_current is False else [],
                "completion_review_current": turn.outcome.completion_review_current if turn.outcome else None,
                "settled_calls": [{
                    "call_id": item.result.call_id, "capability": item.call.capability,
                    "success": item.result.success,
                    "error": item.result.error.code.value if item.result.error else None,
                    "notice": "Recall output omitted to prevent recursively embedding history pages."}
                    if item.call.capability == "conversation.read_turn" else
                    item.model_dump(mode="json") if item.call.capability != "skill.read_reference" else {
                    "call_id": item.result.call_id, "capability": "skill.read_reference", "notice": "Expired skill body omitted; read the active package instead."}
                    for item in self._turn_calls(turn).values()]}
    def earlier_workspace_messages(self, *, processing_scope: str) -> list[dict[str, str]]:
        with self._lock:
            if self._conversation is None:
                raise TurnHistoryError("Conversation history is unavailable.")
            self._require_processing_scope(processing_scope)

            start = self._conversation.workspace_context_start
            if start is None:
                return []

            return [
                {"role": message.role, "content": message.context_content()}
                for message in self._conversation.messages[:start]
                if message.content.strip()
            ]
    def recall_turn_snapshot(self, turn_id: str, expected_revision: str | None = None, *,
                             project=None, check_source=None) -> tuple[str, bytes] | None:
        """Retain immutable, revision-addressed pages for this reader turn.

        Recording a read's own receipt, subsequent work, or finishing its target
        must not invalidate the next page. Snapshots are memory-only, bounded,
        and cleared on the next user turn, session replacement or vault lock.
        A new initial read can include later work without invalidating an older
        chain. Existing snapshots are never evicted mid-read to admit another.
        """
        with self._lock:
            # Enforce the vault lifetime even when returning cached bytes.
            if self._conversation is None:
                raise TurnHistoryError("Conversation history is unavailable.")
            start = self._conversation.workspace_context_start
            if start is not None and not any(
                turn.turn_id == turn_id and turn.user_index >= start
                for turn in self._conversation.turns
            ):
                return None
            key = (turn_id, expected_revision, project is not None)
            if expected_revision is not None and key in self._recall_snapshots:
                raw = self._recall_snapshots[key]
                if check_source is not None:
                    # The selected credential can change, even on an existing revision.
                    check_source(json.loads(raw))
                return expected_revision, raw
            value = self.recall_turn(turn_id)
            if value is None:
                return None
            if check_source is not None:
                check_source(value)
            if project is not None:
                value = project(value)
            raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            revision = hashlib.sha256(raw).hexdigest()
            if expected_revision is not None and expected_revision != revision:
                # Let the capability report a stale token, without consuming
                # snapshot capacity for a read it will reject.
                return revision, raw
            key = (turn_id, revision, project is not None)
            if key in self._recall_snapshots:
                return revision, self._recall_snapshots[key]
            if (len(self._recall_snapshots) >= MAX_TURN_RECALL_SNAPSHOTS
                    or len(raw) + sum(len(item) for item in self._recall_snapshots.values()) > MAX_TURN_RECALL_BYTES):
                raise TurnRecallLimitError("History snapshot budget reached. Continue an existing snapshot or use the current settled results.")
            self._recall_snapshots[key] = raw
            return revision, raw

    @staticmethod
    def _reference_visible(settled, reference_scope):
        if settled.call.capability != "skill.read_reference":
            return True
        output = settled.result.output
        return (reference_scope is not None and settled.result.success and isinstance(output, dict)
                and (output.get("package_id"), output.get("version")) == reference_scope)

    @staticmethod
    def _settled_messages(settled, capability_names, reference_scope=None):
        if retired_office_tool(settled.call.capability):
            return [{"role": "assistant", "content":
                f"A prior call to retired tool {settled.call.capability} is retained in history."}]
        if ((capability_names is None or settled.call.capability in capability_names)
                and ConversationStore._reference_visible(settled, reference_scope)):
            return settled.messages()
        if settled.call.capability == "skill.read_reference":
            # Even hidden-tool summaries must not carry old reference text, calls
            # or opaque provider reasoning back into a different package scope.
            return [{"role": "assistant", "content":
                "A prior skill reference exchange is unavailable in the active package scope. "
                "Earlier answers are history, not the current skill specification. "
                "Read the current inventory if reference knowledge is required."}]
        history = []
        if settled.assistant_text is not None:
            history.append({"role": "assistant", "content": settled.assistant_text})
        result = settled.result
        output = json.dumps(result.output, ensure_ascii=False)[:2_000]
        history.append({"role": "assistant", "content":
            f"Retained settled call: {result.capability}, call {result.call_id}, "
            f"success {result.success}, error {result.error.code.value if result.error else None}. "
            f"Reported output (bounded): {output}. Do not replay this operation automatically."})
        return history

    def close_session(self) -> None:
        with self._lock:
            proposed = self._conversation.model_copy(deep=True)
            proposed.session_status = "closed"
            self._commit(proposed)

    @staticmethod
    def _turn(conversation: Conversation, turn_id: str) -> TurnRecord:
        return next(turn for turn in conversation.turns if turn.turn_id == turn_id)

    @staticmethod
    def _stopped_text(outcome: AgentRunResult) -> str:
        return f"Turn stopped ({outcome.status.value}). {outcome.message or 'The response was stopped.'}"

    def _index_settled(self, document):
        if self._evidence_path is None:
            return
        self._settled_ids = {item.result.call_id for turn in document.turns for item in turn.settled_calls}
        self._provider_ids = {(item.provider_message_id, item.call.provider_call_id)
                              for turn in document.turns for item in turn.settled_calls}

    def _prepare_evidence(self, event, *, turn=None, settled_ids=None, provider_ids=None):
        # Current-turn writes are the hot path; recovery may also replay older open turns.
        turns = self._conversation.turns
        if turn is None:
            turn = turns[-1] if turns and turns[-1].turn_id == event.turn_id else self._turn(self._conversation, event.turn_id)
        if turn.outcome is not None:
            raise TurnHistoryError("A stopped turn cannot retain more evidence.")
        item = event.item
        if isinstance(event, SettledEvidence):
            identity = (item.provider_message_id, item.call.provider_call_id)
            if (item.result.call_id in (self._settled_ids if settled_ids is None else settled_ids)
                    or identity in (self._provider_ids if provider_ids is None else provider_ids)):
                raise TurnHistoryError("Settled calls require unique identities.")
            response = next((response for response in turn.provider_responses
                             if response.provider_message_id == item.provider_message_id), None)
            if response is not None and item.call.provider_call_id not in response.replay.call_ids:
                raise TurnHistoryError("Settled evidence must match its provider response.")
            goal = (observe_goal(turn.goal, item, prior_calls=turn.settled_calls)
                    if turn.goal is not None else None)
            return turn, goal
        if any(response.provider_message_id == item.provider_message_id for response in turn.provider_responses):
            raise TurnHistoryError("Provider response scopes must be unique.")
        if any(call.provider_message_id == item.provider_message_id
               and call.call.provider_call_id not in item.replay.call_ids for call in turn.settled_calls):
            raise TurnHistoryError("Settled evidence must match its provider response.")
        return turn, None

    def _apply_evidence(self, turn, goal, event):
        item = event.item
        if isinstance(event, SettledEvidence):
            turn.settled_calls.append(item)
            turn.goal = goal
            self._settled_ids.add(item.result.call_id)
            self._provider_ids.add((item.provider_message_id, item.call.provider_call_id))
        else:
            turn.provider_responses.append(item)

    def _recover_evidence(self, *, start_fresh):
        if self._evidence_path is None:
            return
        try:
            with self.path.session.operation() as vault:
                if not vault.record_exists(self._evidence_path.key):
                    return
                self._evidence_head = EvidenceHead.model_validate_json(self._evidence_path.read_bytes(limit=4096))
                if start_fresh:
                    return
                head = self._evidence_head
                if (head.conversation_id != self._conversation.conversation_id
                        or head.base_revision != vault.record_version(self.path.key)
                        or vault.size_bytes(self.path.key) + head.budget > _MAX_CONVERSATION_BYTES):
                    raise ValueError("Evidence does not match its conversation checkpoint.")
                remaining = head.budget
                for index in range(head.count):
                    raw = (self._evidence_path / str(index)).read_bytes(limit=remaining)
                    remaining -= len(raw)
                    event = _evidence.validate_json(raw)
                    turn, goal = self._prepare_evidence(event)
                    self._apply_evidence(turn, goal, event)
        except (OSError, ValueError, TypeError, StopIteration) as exc:
            raise TurnHistoryError("Pending conversation evidence could not be recovered safely.") from exc

    def _append_evidence(self, event):
        if self._evidence_path is None or self._saved_signature is None:
            return False
        from app.vault.types import RecordWrite
        payload = event.model_dump_json().encode()
        event = _evidence.validate_json(payload)
        turn, goal = self._prepare_evidence(event)
        previous = self._evidence_head
        count = previous.count if previous is not None else 0
        # Count the entire next goal and event envelope as growth, even when they
        # replace earlier data, so recovery cannot outgrow the checkpoint limit.
        budget = (previous.budget if previous is not None else 0) + len(payload) + 4096
        if goal is not None:
            budget += len(goal.model_dump_json().encode())
        if count >= _MAX_EVIDENCE_RECORDS or self._saved_signature[0] + budget > _MAX_CONVERSATION_BYTES:
            return False
        head = EvidenceHead(conversation_id=self._conversation.conversation_id,
                            base_revision=self._saved_signature[1], count=count + 1, budget=budget)
        child = (self._evidence_path / str(count)).key
        prior_link = ((self._evidence_path / str(count - 1)).key,) if count else ()

        self._publish_evidence((
            RecordWrite(child, payload, retained=False, references=prior_link),
            RecordWrite(self._evidence_path.key, head.model_dump_json().encode(), references=(child,)),
        ), head, previous)
        self._apply_evidence(turn, goal, event)
        return True

    def _publish_evidence(self, writes, head, previous):
        writes = tuple(writes)

        def save():
            with self.path.session.operation() as vault:
                if vault.record_version(self.path.key) != head.base_revision:
                    raise TurnHistoryError("The conversation checkpoint changed during settlement.")
                current = (EvidenceHead.model_validate_json(self._evidence_path.read_bytes(limit=4096))
                           if vault.record_exists(self._evidence_path.key) else None)
                if current != previous:
                    raise TurnHistoryError("Conversation evidence changed during settlement.")
                vault.write_batch(writes, recover_receipt=True)
        self._save_with_display_capacity(self.path, self._conversation.conversation_id, save)
        self._evidence_head = head

    def _commit(self, proposed: Conversation, *, delete_records=(), optional_replay_tail=None) -> None:
        proposed.updated_at = _now()
        encoded = proposed.model_dump_json(exclude_none=True)
        size = len(encoded.encode("utf-8"))
        if optional_replay_tail is not None and size > _MAX_CONVERSATION_BYTES:
            # The completed answer and neutral tool receipts take priority over opaque replay.
            turn, start = optional_replay_tail
            del turn.provider_responses[start:]
            encoded = proposed.model_dump_json(exclude_none=True)
            size = len(encoded.encode("utf-8"))
        if size > _MAX_CONVERSATION_BYTES:
            raise TurnHistoryError("Conversation outcomes exceed the safe storage limit. Start a new session after review.")
        # Validate and save before adopting the new state.
        validated = Conversation.model_validate_json(encoded)
        try:
            if delete_records:
                self._save_document(self.path, validated, delete_records=delete_records)
            else:
                self._save_document(self.path, validated)
        except OSError as exc:
            raise TurnHistoryError("Conversation outcomes could not be persisted safely. Review settled calls before retrying.") from exc
        self._conversation = validated
        self.attachment_store.conversation_id = validated.conversation_id
        self._index_settled(validated)

    def _persist_document(self, path, document, value, *, delete_records=()):
        if hasattr(self.attachment_store, "commit_document"):
            references = tuple(ref for message in document.messages
                for ref in (*message.attachments, *message.generated_images))
            if path == self.path and self._evidence_path is not None:
                with self.attachment_store.protect_drafts(), path.session.operation() as vault:
                    if self._saved_signature is not None and vault.record_version(path.key) != self._saved_signature[1]:
                        raise TurnHistoryError("The conversation checkpoint changed before publication.")
                    current = (EvidenceHead.model_validate_json(self._evidence_path.read_bytes(limit=4096))
                               if vault.record_exists(self._evidence_path.key) else None)
                    if current != self._evidence_head:
                        raise TurnHistoryError("Conversation evidence changed before checkpointing.")
                    delete = (*delete_records, self._evidence_path.key) if current is not None else delete_records
                    self.attachment_store.commit_document(path, value, references, delete=delete, recover_receipt=True)
                    self._evidence_head = None
            else:
                self.attachment_store.commit_document(path, value, references, delete=delete_records)
        elif path == self.path and self._saved_signature is not None:
            self._store.save_recoverable(value, expected=document, previous=self._conversation,
                                         decode=Conversation.model_validate_json)
        else:
            JsonStore(path).save(value)

    def _save_with_display_capacity(self, path, session_id, save):
        from app.vault.session import PersonalPath
        from app.vault.types import QuotaExceeded
        try:
            save()
        except QuotaExceeded:
            if not isinstance(path, PersonalPath):
                raise
            # Display projections must yield encrypted capacity to canonical history.
            prefix = self._display_path(session_id).parent.key + "/"
            with path.session.operation() as vault:
                cached = tuple(key for key in vault.list_paths() if key.startswith(prefix))
                if not cached:
                    raise
                vault.delete(cached)
            save()

    def _record_saved(self, path, document):
        signature = self._archive_signature(path)
        key = self._archive_key(path)
        self._archive_cache.pop(key, None)
        self._archive_revision += 1
        if path == self.path:
            self._saved_signature = signature
        if path.parent.name == "archives":
            self._archive_cache[key] = (signature, self._session_summary(document))

    def _save_document(self, path, document, *, delete_records=()):
        # A bounded status prefix lets archiving reuse the committed bytes. The
        # JSON schema is unchanged; startup re-saves older layouts as usual.
        value = {"session_status": document.session_status,
                 **document.model_dump(mode="json", exclude_none=True)}
        options = {"delete_records": delete_records} if delete_records else {}
        self._save_with_display_capacity(path, document.conversation_id,
                                        lambda: self._persist_document(path, document, value, **options))
        self._record_saved(path, document)

    def _archive_current(self):
        from app.vault.session import PersonalPath
        from app.vault.types import OriginalChanged
        if self._evidence_head is not None:
            self._commit(self._conversation)
        document = self._conversation.model_copy(update={"session_status": "closed"})
        path = self._archive_path(document.conversation_id)
        opening = b'{"session_status": "' if isinstance(self.path, PersonalPath) else b'{\n  "session_status": "'
        prefix = opening + self._conversation.session_status.encode("ascii") + b'",'
        replacement = opening + b'closed",'
        try:
            self._save_with_display_capacity(path, document.conversation_id,
                lambda: self._store.snapshot(path, signature=self._saved_signature,
                                            prefix=prefix, replacement=replacement))
        except (OSError, ValueError, OriginalChanged) as exc:
            raise TurnHistoryError(
                "The previous conversation could not be archived safely. History was preserved."
            ) from exc
        self._record_saved(path, document)

    def append(self, role: Literal["user", "assistant"], content: str) -> None:
        completion = getattr(content, "completion", None) if role == "assistant" else None
        history = getattr(content, "completion_history", None) if role == "assistant" else None
        text = str(content) if completion and completion.incomplete else str(content).strip()
        if not text:
            raise ValueError("Conversation messages cannot be empty.")
        with self._lock:
            proposed = self._conversation.model_copy(deep=True)
            informative = completion is not None and (completion != CompletionMetadata()
                or any(item != CompletionMetadata() for item in history or ()))
            proposed.messages.append(ChatMessage(role=role, content=text,
                completion=completion if informative else None,
                completion_history=list(history) if informative and history else None))
            self._commit(proposed)

    def messages(self) -> list[dict]:
        with self._lock:
            return [
                message.input_message()
                for message in self._conversation.messages
            ]

    def new_session(self, *, preserve_history: bool = False, directory=None,
                    processing_scope=None, session_id=None) -> None:
        """Start empty; startup archives the prior session before replacing it."""
        with self._lock:
            options = {"conversation_id": session_id} if session_id is not None else {}
            proposed = Conversation(working_directory=str(directory) if directory is not None else None,
                                    processing_scope=processing_scope, **options)
            if (proposed.conversation_id == self.session_id
                    or self._archive_path(proposed.conversation_id).exists()):
                raise TurnHistoryError("The new conversation identity is already in use.")
            delete_records = ()
            if preserve_history and (self._conversation.messages or self._conversation.turns):
                self._archive_current()
            elif not preserve_history:
                delete_records = self._unarchived_run_paths()
            self._commit(proposed, delete_records=delete_records)
            self._discard_staged_evidence()
            self._recall_snapshots.clear()

    def _unarchived_run_paths(self):
        from app.orchestration.store import command_identity
        from app.vault.session import PersonalPath

        if (not isinstance(self.path, PersonalPath) or self.path.key != "state/conversation_v1/conversation.json"
                or not self._conversation.turns):
            return ()
        archive = self._archive_path(self.session_id)
        archived = set()
        with self.path.session.operation() as vault:
            if vault.record_exists(archive.key):
                try:
                    document = self._read_archive(archive)
                    if document.conversation_id != self.session_id:
                        raise ValueError("Archive identity mismatch.")
                    archived = {turn.turn_id for turn in document.turns}
                except (OSError, ValueError) as exc:
                    raise TurnHistoryError("The previous conversation archive could not be verified. History was preserved.") from exc
        # The same vault commit drops unarchived run roots (and their owned nodes)
        # and replaces the current history. An older archive can still own earlier turns.
        return tuple(f"state/runs_v2/{command_identity(self.session_id, turn.turn_id)}.json"
                     for turn in self._conversation.turns if turn.turn_id not in archived)

    def _archive_path(self, session_id):
        return self.path.parent / "archives" / (hashlib.sha256(session_id.encode()).hexdigest() + ".json")

    @staticmethod
    def _archive_key(path):
        return getattr(path, "key", str(path))

    @staticmethod
    def _archive_signature(path):
        from app.vault.session import PersonalPath
        stat = path.stat()
        if isinstance(path, PersonalPath):
            with path.session.operation() as vault:
                return [stat.st_size, vault.record_version(path.key)]
        return [stat.st_size, stat.st_mtime_ns]

    def _display_path(self, session_id):
        root = self.path.parent.parent if self.path.parent.name == "archives" else self.path.parent
        return root / "display_v1" / hashlib.sha256(session_id.encode()).hexdigest()

    def _write_display_pages(self, source, value, *, cancelled=None):
        """Publish a disposable, paged UI projection, excluding all tool traces."""
        session_id = value["conversation_id"]
        # Validate identity before deriving any cache path; metadata is never authority.
        Conversation(conversation_id=session_id)
        raw = value["messages"]
        if not isinstance(raw, list) or len(raw) > 100000:
            raise ValueError("Invalid display messages.")
        folder = self._display_path(session_id)
        signature = self._archive_signature(source)
        generation = uuid.uuid4().hex
        messages, request = [], None
        for message in raw:
            if cancelled is not None and cancelled.is_set():
                raise TurnHistoryError("Conversation display loading stopped.")
            if not isinstance(message, dict):
                raise ValueError("Invalid display message.")
            message = {key: item for key, item in message.items() if key in ChatMessage.model_fields}
            if message.get("role") == "user":
                request = message.get("content", "")
            elif message.get("question_batch") and request is not None and not question_forms_allowed(request):
                message = dict(message, question_batch=None)
            messages.append(message)
        pages = [(folder / f"{page}.json", messages[max(0, end - HISTORY_PAGE_SIZE):end])
            for page, end in enumerate(range(len(messages), 0, -HISTORY_PAGE_SIZE))]
        if self._archive_signature(source) != signature:
            raise TurnHistoryError("Conversation changed while preparing its display.")
        context_start = value.get("workspace_context_start")
        latest_in_current_workspace = bool(messages) and (
            context_start is None
            or (type(context_start) is int and 0 <= context_start < len(messages))
        )
        header = {
            "version": 1,
            "generation": generation,
            "session_id": session_id,
            "signature": signature,
            "count": len(messages),
            "page_size": HISTORY_PAGE_SIZE,
            "working_directory": value.get("working_directory"),
            "latest_in_current_workspace": latest_in_current_workspace,
        }
        from app.vault.session import PersonalPath
        if isinstance(folder, PersonalPath):
            from app.vault.types import RecordWrite
            writes = [RecordWrite(path.key, json.dumps(page, ensure_ascii=False).encode()) for path, page in pages]
            writes.append(RecordWrite((folder / "header.json").key, json.dumps(header).encode()))
            if cancelled is not None and cancelled.is_set():
                raise TurnHistoryError("Conversation display loading stopped.")
            with folder.session.operation() as vault:
                vault.write_batch(tuple(writes))
        else:
            for path, page in pages:
                if cancelled is not None and cancelled.is_set():
                    raise TurnHistoryError("Conversation display loading stopped.")
                JsonStore(path).save(page)
            JsonStore(folder / "header.json").save(header)  # Publish last, after every page is durable.
        return header

    def history_cursor_before(self, key):
        with self._lock:
            generation = hashlib.sha256((self.session_id + self._conversation.updated_at).encode()).hexdigest()[:32]
            if isinstance(key, tuple) and len(key) == 2 and key[0] == self.session_id:
                index = key[1]
                if type(index) is int and 0 <= index < len(self._conversation.messages):
                    return f"{generation}/{index}" if index else None
        return None

    def _rebuild_display_pages(self, source, session_id, cancelled):
        if source.stat().st_size > 64 * 1024 * 1024:
            raise TurnHistoryError("Conversation exceeds the history size limit.")
        value = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("conversation_id") != session_id:
            raise TurnHistoryError("Conversation identity changed.")
        return self._write_display_pages(source, value, cancelled=cancelled)

    @staticmethod
    def _read_display_messages(folder, count, start, end):
        first, last = (count - end) // HISTORY_PAGE_SIZE, (count - start - 1) // HISTORY_PAGE_SIZE
        values = []
        for page in reversed(range(first, last + 1)):
            path = folder / f"{page}.json"
            if not path.exists():
                raise FileNotFoundError("Conversation display page is unavailable.")
            if path.stat().st_size > 64 * 1024 * 1024:
                raise ValueError("Display page exceeds the history size limit.")
            chunk = JsonStore(path).load()
            expected = min(HISTORY_PAGE_SIZE, count - page * HISTORY_PAGE_SIZE)
            if not isinstance(chunk, list) or len(chunk) != expected:
                raise ValueError("Invalid display page.")
            values.extend(chunk)
        base = max(0, count - (last + 1) * HISTORY_PAGE_SIZE)
        return [ChatMessage.model_validate_json(json.dumps(value)) for value in values[start - base:end - base]]

    def read_session_page(self, session_id, *, cursor=None, limit=6, cancelled=None):
        """Read newest-first UI pages without resuming or rewriting model state."""
        with self._lock:
            if type(limit) is not int or not 1 <= limit <= 50:
                raise TurnHistoryError("Invalid history page size.")
            if cancelled is not None and cancelled.is_set():
                raise TurnHistoryError("Conversation display loading stopped.")
            if session_id == self.session_id:
                generation = hashlib.sha256((session_id + self._conversation.updated_at).encode()).hexdigest()[:32]
                raw = self._conversation.messages
                count = len(raw)
                directory = self.working_directory
                source = None
            else:
                selected = self._archived_conversations(cancelled=cancelled).get(session_id)
                if selected is None:
                    raise TurnHistoryError("This conversation is unavailable.")
                source = selected[0]
                folder = self._display_path(session_id)
                header = None
                try:
                    header_path = folder / "header.json"
                    if header_path.exists() and header_path.stat().st_size <= 8192:
                        header = JsonStore(header_path).load()
                    valid = (isinstance(header, dict) and header.get("version") == 1
                        and header.get("session_id") == session_id and header.get("page_size") == HISTORY_PAGE_SIZE
                        and type(header.get("count")) is int and 0 <= header["count"] <= 100000
                        and type(header.get("latest_in_current_workspace")) is bool
                        and isinstance(header.get("generation"), str)
                        and re.fullmatch(r"[a-f0-9]{32}", header["generation"])
                        and header.get("signature") == self._archive_signature(source))
                except (OSError, ValueError, TypeError):
                    valid = False
                if not valid:
                    if cursor is not None:
                        raise TurnHistoryError("Conversation changed. Reopen it to read earlier messages.")
                    header = self._rebuild_display_pages(source, session_id, cancelled)
                generation, count = header["generation"], header["count"]
                directory = header.get("working_directory")
            end = count
            if cursor is not None:
                if not isinstance(cursor, str) or len(cursor) > 64 or not re.fullmatch(r"[a-f0-9]{32}/[1-9][0-9]*", cursor):
                    raise TurnHistoryError("Invalid history cursor.")
                token, position = cursor.split("/")
                end = int(position)
                if token != generation or end >= count:
                    raise TurnHistoryError("History cursor expired. Reopen the conversation.")
            start = max(0, end - limit)
            if source is None:
                messages = deepcopy(raw[start:end])
                request = next((raw[index].content for index in range(start - 1, -1, -1)
                    if raw[index].role == "user"), None)
                for message in messages:
                    if message.role == "user":
                        request = message.content
                    elif message.question_batch and request is not None and not question_forms_allowed(request):
                        message.question_batch = None
            elif count:
                try:
                    messages = self._read_display_messages(folder, count, start, end)
                except (OSError, ValueError, TypeError):
                    # A disposable projection can be rebuilt, never adopted as engine state.
                    JsonStore(folder / "header.json").save({"version": 0})
                    if cursor is not None:
                        raise TurnHistoryError("Display cache expired. Reopen the conversation.") from None
                    header = self._rebuild_display_pages(source, session_id, cancelled)
                    generation, count = header["generation"], header["count"]
                    directory, end = header.get("working_directory"), count
                    start = max(0, end - limit)
                    messages = self._read_display_messages(folder, count, start, end) if count else []
                if header["signature"] != self._archive_signature(source):
                    raise TurnHistoryError("Conversation changed while reading its display.")
            else:
                messages = []
            latest_in_current_workspace = (
                count > (self._conversation.workspace_context_start or 0)
                if source is None
                else header["latest_in_current_workspace"]
            )
            return {
                "session_id": session_id,
                "messages": messages,
                "working_directory": directory,
                "latest_in_current_workspace": latest_in_current_workspace,
                "message_start": start,
                "next_cursor": f"{generation}/{start}" if start else None,
            }

    @staticmethod
    def _session_summary(document):
        return {"session_id": document.conversation_id,
            "title": next((" ".join(message.content.split())[:90] or "Attached files"
                for message in document.messages if message.role == "user"), "New conversation"),
            "updated_at": document.updated_at}

    @staticmethod
    def _read_archive(path):
        if path.stat().st_size > 64 * 1024 * 1024:
            raise ValueError("Archive exceeds the history size limit.")
        return Conversation.model_validate_json(path.read_text(encoding="utf-8"))

    @classmethod
    def _read_archive_summary(cls, path):
        if path.stat().st_size > 64 * 1024 * 1024:
            raise ValueError("Archive exceeds the history size limit.")
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or not isinstance(value.get("messages"), list):
            raise ValueError("Invalid archive metadata.")
        header = Conversation(conversation_id=value["conversation_id"], updated_at=value["updated_at"])
        summary = cls._session_summary(header)
        for message in value["messages"]:
            if isinstance(message, dict) and message.get("role") == "user":
                if not isinstance(message.get("content"), str):
                    raise ValueError("Invalid archive title.")
                summary["title"] = " ".join(message["content"].split())[:90] or "Attached files"
                break
        # Listing metadata is not execution evidence. Restore validates the
        # complete selected transcript from storage before adopting any state.
        return summary

    def _archived_conversations(self, cancelled=None):
        """Cache only titles/IDs/paths, never transcript bodies or tool results."""
        from app.vault.session import PersonalPath
        directory = self.path.parent / "archives"
        if isinstance(directory, PersonalPath):
            with directory.session.operation() as vault:
                prefix = directory.key + "/"
                paths = [PersonalPath(directory.session, key) for key in vault.list_paths()
                    if key.startswith(prefix) and "/" not in key[len(prefix):] and key.endswith(".json")]
        else:
            paths = [path for path in directory.glob("*.json") if path.is_file() and not path.is_symlink()]
        conversations = {}
        seen = set()
        for path in paths:
            if cancelled is not None and cancelled.is_set():
                raise TurnHistoryError("Conversation listing stopped.")
            key = self._archive_key(path)
            seen.add(key)
            try:
                revision = self._archive_revision
                signature = self._archive_signature(path)
                cached = self._archive_cache.get(key)
                if cached is not None and cached[0] == signature:
                    summary = cached[1]
                else:
                    summary = self._read_archive_summary(path)
                    with self._lock:
                        if self._conversation is None:
                            raise TurnHistoryError("Conversation listing stopped.")
                        if revision == self._archive_revision:
                            self._archive_cache[key] = (signature, summary)
            except (OSError, ValueError, TypeError, KeyError):
                continue  # Preserve unavailable/corrupt archives without adopting them.
            previous = conversations.get(summary["session_id"])
            if previous is None or summary["updated_at"] > previous[1]["updated_at"]:
                conversations[summary["session_id"]] = (path, summary)
        with self._lock:
            self._archive_cache = {key: value for key, value in self._archive_cache.items() if key in seen}
        return conversations

    def list_sessions(self, *, cancelled=None):
        documents = {key: summary for key, (_, summary) in self._archived_conversations(cancelled).items()}
        with self._lock:
            documents[self.session_id] = self._session_summary(self._conversation)
            return [dict(summary, current=summary["session_id"] == self.session_id)
                for summary in sorted(documents.values(), key=lambda item: item["updated_at"], reverse=True)]

    @property
    def working_directory(self):
        return self._conversation.working_directory

    @property
    def processing_scope(self):
        return self._conversation.processing_scope

    @property
    def has_processing_history(self):
        return bool(self._conversation.messages or self._conversation.turns)

    def bind_processing_scope(self, scope):
        with self._lock:
            self._require_processing_scope(scope)
            if self.processing_scope != scope:
                proposed = self._conversation.model_copy(update={"processing_scope": scope})
                self._commit(proposed)

    def _require_processing_scope(self, scope):
        if not scope_accepts(self.processing_scope, scope, has_history=self.has_processing_history):
            raise TurnHistoryError("This conversation is outside the selected processing scope.")

    def set_working_directory(self, directory):
        with self._lock:
            proposed = self._conversation.model_copy(deep=True)
            target = str(directory) if directory is not None else None
            if target != proposed.working_directory and self.has_processing_history:
                raise TurnHistoryError("Start a new conversation before changing workspaces.")
            proposed.working_directory = target
            self._commit(proposed)

    def switch_working_directory(self, directory):
        with self._lock:
            target = str(directory) if directory is not None else None
            if target == self.working_directory:
                return
            if any(turn.outcome is None for turn in self._conversation.turns):
                raise TurnHistoryError("Finish the current turn before changing workspaces.")

            proposed = self._conversation.model_copy(deep=True)
            proposed.working_directory = target
            proposed.workspace_context_start = len(proposed.messages)
            self._commit(proposed)
            self._recall_snapshots.clear()

    def restore_session(self, session_id):
        with self._lock:
            if session_id == self.session_id:
                self._require_text_resumable(self._conversation)
                return
            selected = self._archived_conversations().get(session_id)
            if selected is None:
                raise TurnHistoryError("This conversation is unavailable. Your current conversation was preserved.")
            try:
                proposed = self._read_archive(selected[0])
            except (OSError, ValueError, TypeError):
                raise TurnHistoryError("This conversation could not be validated safely. Current history was preserved.") from None
            if proposed.conversation_id != session_id:
                raise TurnHistoryError("This conversation changed before it could be opened. History was preserved.")
            self._require_text_resumable(proposed)
            # Restoring context never resumes an unfinished operation.
            if any(turn.outcome is None for turn in proposed.turns):
                raise TurnHistoryError("This conversation contains unfinished work and cannot be reopened safely.")
            if self._conversation.messages or self._conversation.turns:
                self._archive_current()
            proposed.session_status = "active"
            self._commit(proposed)
            self._discard_staged_evidence()
            self._recall_snapshots.clear()

    @staticmethod
    def _require_text_resumable(conversation):
        if any(turn.voice_task is not None for turn in conversation.turns):
            raise TurnHistoryError(
                "Saved voice-task state can be viewed but cannot be continued in this version. "
                "Start a new conversation; saved history was preserved.")

    def _save(self) -> None:
        self._commit(self._conversation)
