"""Request-local smaller file operations after a cloud generation cutoff."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import json

_LEVEL = ContextVar("orsi_tool_generation_recovery", default=0)
_KEEP_REJECTIONS = ContextVar("orsi_keep_argument_rejections", default=False)
_TEXT_FIELDS = {"filesystem.write_text": ("text",), "filesystem.edit_text": ("old_text", "new_text")}


def recovery_level():
    return _LEVEL.get()


def keeps_argument_rejections():
    return _KEEP_REJECTIONS.get()


def text_limit(level):
    return 1024 if level == 1 else 512


def argument_limit(level):
    return 4096 if level == 1 else 2048


@contextmanager
def recovering_tool_generation(level, *, keep_argument_rejections=False):
    if type(level) is not int or level not in {0, 1, 2}:
        raise ValueError("Invalid generation recovery level.")
    token = _LEVEL.set(level)
    rejection_token = _KEEP_REJECTIONS.set(keep_argument_rejections)
    try:
        yield
    finally:
        _KEEP_REJECTIONS.reset(rejection_token)
        _LEVEL.reset(token)


def bounded_definitions(definitions, level):
    if not level:
        return tuple(definitions)
    values = []
    for definition in definitions:
        fields = _TEXT_FIELDS.get(definition.name, ())
        schema = deepcopy(definition.input_schema)
        for field in fields:
            item = schema.get("properties", {}).get(field)
            if isinstance(item, dict) and item.get("type") == "string":
                item["maxLength"] = min(item.get("maxLength", text_limit(level)), text_limit(level))
        values.append(definition.model_copy(update={"input_schema": schema}))
    return tuple(values)


def bounded_calls_fit(calls, level):
    if not level:
        return True
    if len(calls) != 1:
        return False
    call = calls[0]
    if len(json.dumps(call.arguments, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > argument_limit(level):
        return False
    return all(not isinstance(call.arguments.get(field), str) or len(call.arguments[field]) <= text_limit(level)
               for field in _TEXT_FIELDS.get(call.capability, ()))


def recovery_feedback(level):
    return {"role": "system", "content": (
        "Generation recovery now requires one smaller complete operation per response, with at most "
        f"{argument_limit(level)} UTF-8 bytes of JSON arguments. File text, old_text and new_text each have "
        f"a {text_limit(level)}-character limit. Use small exact edits and unique short anchors. "
        "Create new files in small complete stages, then extend them with exact edits. Read files as needed. "
        "Never shorten existing files or insert placeholders to fit the limit. Keep the original task scope, "
        "wait for every tool result, and continue until the requested work is complete or concretely blocked. "
        "All prior incomplete proposals were discarded and never executed; do not repeat settled changes."
    )}
