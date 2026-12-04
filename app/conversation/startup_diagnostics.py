"""Fixed diagnostic codes for refused history startup; never format stored data."""
import json
import re

from pydantic import ValidationError


_REASONS = {
    "Task goals must match the request and durable settled evidence.": "GOAL",
    "An outcome goal requires its durable turn goal.": "GOAL",
    "Review freshness requires its settled evidence anchor.": "REVIEW-ANCHOR",
    "Completion review anchors must match their original evidence prefix.": "REVIEW-ANCHOR",
    "Visual delivery must match original inspection receipts.": "VISUALS",
    "Terminal turns require a durable outcome and end time.": "TURN-OUTCOME",
    "Turn identities and message positions must be valid.": "TURN-POSITION",
    "Turn output must reference an assistant message.": "TURN-POSITION",
    "Turns must start with a user message.": "TURN-POSITION",
    "Settled calls require unique internal and scoped provider identities.": "CALL-IDENTITY",
    "Provider response scopes must be unique.": "CALL-IDENTITY",
    "Settled evidence must match its generating provider response.": "PROVIDER-PAIR",
    "Settled results must match their generating call.": "CALL-PAIR",
    "Existing history must retain its session identity.": "SESSION-IDENTITY",
    "Conversation outcomes exceed the safe storage limit. History was preserved.": "SIZE",
    "Conversation outcomes exceed the safe storage limit. Start a new session after review.": "SIZE",
}
_SCHEMA_TYPES = {"extra_forbidden": "EXTRA", "missing": "MISSING", "json_invalid": "JSON",
                 "literal_error": "CHOICE", "enum": "CHOICE", "value_error": "VALUE"}
# Field names in validation locations may be user-controlled dictionary keys.
# Only these source-defined names can be included in the display code.
_FIELDS = frozenset(("messages", "turns", "outcome", "goal", "settled_calls", "provider_responses",
    "completion_review", "verification", "artifacts", "attachments", "generated_images",
    "assistant_index", "user_index", "turn_id", "session_status", "conversation_id",
    "completion", "completion_history", "usage", "request_metrics", "office_failure", "question_batch"))


def _fixed_reason(error):
    if isinstance(error, ValueError) or isinstance(error, RuntimeError):
        args = error.args
        if len(args) == 1 and isinstance(args[0], str):
            return _REASONS.get(args[0])
    return None


def history_startup_code(error, *, stage):
    """Return a bounded content-free code, following explicit wrapper causes."""
    if stage not in {"load", "reconcile"}:
        raise ValueError("Unknown history startup stage.")
    prefix = "H1-" + stage.upper() + "-"
    seen = set()
    for _ in range(8):
        if id(error) in seen:
            break
        seen.add(id(error))
        reason = _fixed_reason(error)
        if reason:
            return prefix + reason
        if isinstance(error, ValidationError):
            details = error.errors(include_input=False, include_url=False)
            for detail in details:
                reason = _fixed_reason(detail.get("ctx", {}).get("error"))
                if reason:
                    return prefix + reason
            first = details[0] if details else {}
            kind = _SCHEMA_TYPES.get(first.get("type"), "TYPE")
            fields = [part for part in first.get("loc", ()) if isinstance(part, str) and part in _FIELDS]
            return prefix + "SCHEMA-" + kind + ("-" + fields[-1].upper() if fields else "")
        if isinstance(error, json.JSONDecodeError):
            return prefix + "JSON"
        if isinstance(error, OSError):
            code = "ACCESS" if isinstance(error, PermissionError) else "IO"
            return prefix + code
        cause = error.__cause__
        if cause is None:
            break
        error = cause
    return prefix + "UNKNOWN"


def history_schema_details(error):
    """User-visible schema locations only; never values, messages or error context.

    Unlike the fixed logging code, this report intentionally identifies unknown
    field names. Non-identifier keys (including paths/URLs/key-like strings) are
    redacted. Indices are normalized so repeated fields fit in one report.
    """
    seen = set()
    for _ in range(8):
        if id(error) in seen:
            break
        seen.add(id(error))
        if isinstance(error, ValidationError):
            fields = []
            for detail in error.errors(include_input=False, include_context=False, include_url=False):
                path = ""
                for part in detail.get("loc", ()):
                    if type(part) is int:
                        path += "[]"
                    else:
                        name = part if isinstance(part, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,47}", part) else "REDACTED"
                        path += ("." if path else "") + name
                kind = _SCHEMA_TYPES.get(detail.get("type"), "TYPE").lower()
                field = (path[:256] or "conversation") + " [" + kind + "]"
                if field not in fields:
                    fields.append(field)
                if len(fields) == 12:
                    break
            return "Rejected fields (names only, up to 12): " + "; ".join(fields) + "." if fields else ""
        if error.__cause__ is None:
            break
        error = error.__cause__
    return ""


def history_startup_message(code, *, error=None):
    message = ("Conversation outcomes could not be restored safely. History was preserved; "
               "review it before continuing. History check: " + code + ".")
    details = history_schema_details(error) if error is not None else ""
    return message + ("\n\n" + details if details else "")
