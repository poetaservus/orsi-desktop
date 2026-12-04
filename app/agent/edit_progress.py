"""Turn-local file revision evidence and feedback from settled results, never new authority."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
import re

from app.agent.feedback import edit_recovery_feedback
from app.capabilities.contracts import CapabilityErrorCode, CapabilityResult
from app.capabilities.filesystem_edit_text import FilesystemEditTextArguments
from app.inference.protocol import ModelCapabilityCall


def _path(value):
    return os.path.normcase(os.path.normpath(value)) if isinstance(value, str) and value else None


def _digest(value):
    return value if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) else None


@dataclass(frozen=True)
class EditRejection:
    reason: str
    message: str


@dataclass(frozen=True)
class EditObservation:
    feedback: str | None = None


@dataclass
class _Target:
    recovery: bool = False
    rejected: ModelCapabilityCall | None = None
    error: str = ""
    # Only current-turn returned text is retained; no extra read or persistence.
    read: tuple[str, str | None, bool, int] | None = None
    digest: str | None = None
    last_mutation_digest: str | None = None
    revisions: set[str] = field(default_factory=set)
    recovery_blocked: bool = False
    unresolved_mutation: bool = False
    mutation_blocked: bool = False


class EditProgressTracker:
    def __init__(self):
        self._targets: dict[str, _Target] = {}

    def pending_recovery(self) -> str | None:
        pending = [state for state in self._targets.values()
            if state.recovery and not state.recovery_blocked and not state.mutation_blocked
            and not self._already_present(state)]
        if not pending:
            return None
        return ("A rejected edit still needs a fresh source read and a corrected patch. "
            "Receive the read before planning its patch. Continue in this turn within existing limits and approvals.")

    def completion_blocker(self) -> str | None:
        for state in self._targets.values():
            if (state.unresolved_mutation and (state.recovery_blocked or state.mutation_blocked)
                    and not self._already_present(state)):
                return ("The requested edit remains undone. " + (state.error[:230] or
                    "Approval was denied or its source is unavailable.") +
                    " Resolve the reported tool failure before completing this request.")
        return None

    def before(self, call: ModelCapabilityCall, *, step: int) -> EditRejection | None:
        if call.capability != "filesystem.edit_text":
            return None
        state = self._targets.get(_path(call.arguments.get("path")))
        if state is None or not state.recovery:
            return None
        try:
            args = FilesystemEditTextArguments.model_validate(call.arguments)
        except ValueError:
            # Return schema errors through the regular tool host.
            return None
        prior = f"Prior edit rejected: {state.error[:230]} "
        if state.read is None:
            return EditRejection("fresh_source_required", prior +
                "Read current target source before attempting another edit.")
        text, digest, _, read_step = state.read
        if read_step >= step:
            return EditRejection("read_before_patch_required", prior +
                "A recovery patch cannot be planned in the same batch as its source read. Receive the read result first.")
        if args.old_text not in text:
            return EditRejection("target_not_in_read", prior +
                "The proposed target is absent from the fresh read. Obtain sufficient source within supported read limits.")
        if args.expected_sha256 is not None and args.expected_sha256 != digest:
            return EditRejection("read_digest_mismatch", prior +
                "The proposed digest is not the fresh read's complete-file digest. Read sufficient current source.")
        if args.old_text == args.new_text:
            return EditRejection("already_applied", "The requested edit makes no change. "
                "The proposed text is already present in the fresh read; inspect task completion before another mutation.")
        return None

    @staticmethod
    def _already_present(state):
        if state.read is None or state.rejected is None:
            return False
        text, _, complete, _ = state.read
        old, new = (state.rejected.arguments.get(key) for key in ("old_text", "new_text"))
        if not isinstance(old, str) or not isinstance(new, str) or not new or text.count(new) != 1:
            return False
        return old == new or complete and old not in text

    def observe(self, call: ModelCapabilityCall, result: CapabilityResult, *, step: int) -> EditObservation:
        if call.capability not in {"filesystem.read_text", "filesystem.edit_text", "filesystem.write_text"}:
            return EditObservation()
        output = result.output or {}
        path = _path(output.get("path") if result.success else call.arguments.get("path"))
        if path is None:
            return EditObservation()
        state = self._targets.setdefault(path, _Target())
        if call.capability == "filesystem.read_text":
            if not result.success or not isinstance(output.get("text"), str):
                if result.error is not None and result.error.code in {
                        CapabilityErrorCode.NOT_FOUND, CapabilityErrorCode.PERMISSION_DENIED,
                        CapabilityErrorCode.INACCESSIBLE, CapabilityErrorCode.DISABLED_CAPABILITY}:
                    state.recovery_blocked = True
                    state.read = None
                return EditObservation()
            state.recovery_blocked = False
            digest = _digest(output.get("sha256"))
            complete = (output.get("source_complete") is True or digest is not None and
                not output.get("truncated_by_bytes", False) and not output.get("truncated_by_lines", False))
            state.read = (output["text"], digest, complete, step)
            state.digest = digest
            if digest is not None:
                state.revisions.add(digest)
            return EditObservation(feedback=edit_recovery_feedback(already_present=self._already_present(state))) \
                if state.recovery else EditObservation()
        if not result.success:
            state.error = result.error.message
            if result.error.code in {CapabilityErrorCode.PERMISSION_DENIED, CapabilityErrorCode.OUTCOME_UNKNOWN}:
                state.recovery_blocked = True
                state.mutation_blocked = True
                state.unresolved_mutation = True
                state.rejected = call
            if result.error.code in {CapabilityErrorCode.NOT_FOUND, CapabilityErrorCode.INACCESSIBLE}:
                state.recovery_blocked = True
                state.unresolved_mutation = True
                state.rejected = call
            if call.capability != "filesystem.edit_text" or result.error.code != CapabilityErrorCode.INVALID_ARGUMENTS:
                return EditObservation()
            # A recovery prerequisite refusal did not inspect or change the file.
            if "edit_recovery" not in result.metadata:
                state.read = None
                state.rejected = call
                state.recovery = any(part in state.error for part in (
                    "exact search text was not found", "source digest does not match", "requested edit makes no change"))
                state.unresolved_mutation = state.recovery
            return EditObservation(feedback=edit_recovery_feedback(already_present=self._already_present(state))) \
                if state.recovery else EditObservation()

        digest = _digest(output.get("sha256"))
        state.read = None
        state.recovery = False
        state.unresolved_mutation = False
        state.mutation_blocked = False
        state.rejected = None
        if digest is not None:
            state.digest = digest
            state.last_mutation_digest = digest
            state.revisions.add(digest)
        return EditObservation()
