"""Deterministic request projections; durable history remains the original evidence.

No model-generated summaries or additional inference requests. User requirements,
system policy, call arguments and scoped call/result identities are never trimmed.
"""
from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256

from app.conversation.context import ContextBudget, calculate_context_budget


@dataclass(frozen=True, slots=True)
class RecoveredContext:
    messages: list[dict]
    budget: ContextBudget
    projected_results: int = 0
    compacted: bool = False


def _encoded(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _text_excerpt(text: str, limit: int, anchors: tuple[str, ...]) -> str:
    if len(text) <= limit:
        return text
    # Explicit boundaries prevent excerpts from looking like contiguous file content.
    windows = [(0, limit // 4), (len(text) - limit // 4, len(text))]
    remaining = limit // 2
    for anchor in anchors:
        match = re.search(re.escape(anchor), text, re.IGNORECASE)
        position = match.start() if match is not None else -1
        if position < 0 or any(start <= position < end for start, end in windows):
            continue
        width = min(remaining, max(256, len(anchor) + 128))
        if width <= 0:
            break
        start = max(0, position - 64)
        windows.append((start, min(len(text), start + width)))
        remaining -= width
    windows.sort()
    parts, previous_end = [], 0
    for start, end in windows:
        start = max(start, previous_end)
        if start >= end:
            continue
        if start > previous_end:
            parts.append(f"\n[Context projection: {start - previous_end} characters omitted]\n")
        parts.append(text[start:end])
        previous_end = end
    return "".join(parts)


def _project_value(value, *, text_limit: int, item_limit: int, anchors: tuple[str, ...], depth=0):
    if isinstance(value, str):
        return _text_excerpt(value, text_limit, anchors)
    if isinstance(value, list):
        if depth >= 8:
            return {"context_projection_excerpt": _text_excerpt(_encoded(value).decode("utf-8"), text_limit, anchors)}
        if len(value) > item_limit:
            half = max(1, item_limit // 2)
            values = [*value[:half], {"context_projection_omitted_items": len(value) - 2 * half}, *value[-half:]]
        else:
            values = value
        return [_project_value(item, text_limit=text_limit, item_limit=item_limit, anchors=anchors,
                               depth=depth + 1) for item in values]
    if isinstance(value, dict):
        if depth >= 8:
            return {"context_projection_excerpt": _text_excerpt(_encoded(value).decode("utf-8"), text_limit, anchors)}
        return {key: (item if key in {"path", "source", "destination", "name", "sha256", "call_id"}
                      or key.endswith("_path") else
                      _project_value(item, text_limit=text_limit, item_limit=item_limit, anchors=anchors,
                                     depth=depth + 1)) for key, item in value.items()}
    return value


def _anchors(messages: list[dict]) -> tuple[str, ...]:
    from app.inference.local_images import image_text
    requirements = "\n".join(image_text(m.get("content", "")) for m in messages if m.get("role") == "user")
    # Quoted snippets, selectors and identifiers are literal hints, never routing decisions.
    quoted = re.findall(r'[`"\']([^`"\'\n]{3,200})[`"\']', requirements)
    tokens = re.findall(r"[.#]?[\w-]{4,}(?:[./\\][\w.-]+)*", requirements)
    return tuple(dict.fromkeys([*quoted[-8:], *tokens[-24:]]))


def _project_result(message: dict, *, text_limit: int, item_limit: int, anchors: tuple[str, ...]) -> bool:
    result = message.get("result")
    if message.get("role") != "capability" or not isinstance(result, dict):
        return False
    output = result.get("output")
    if output is None:
        return False
    raw = _encoded(output)
    if len(raw) <= text_limit:
        return False
    paged = result.get("capability") in {"skill.read_reference", "conversation.read_turn"}
    source_page = result.get("capability") == "filesystem.read_text" and isinstance(output, dict) and "text_offset" in output
    if (paged or source_page) and isinstance(output, dict) and isinstance(output.get("text"), str):
        # This reader has contiguous byte offsets. Preserve its provenance and
        # continuation contract when projecting, rather than joining head/tail
        # snippets and leaving a misleading complete_document flag.
        projected = deepcopy(output)
        codec = output.get("page_encoding", "utf-8") if source_page else "utf-8"
        text = output["text"].encode(codec)[:text_limit].decode(codec, errors="ignore")
        start = output["text_offset"] if source_page else output["offset"]
        total = output["total_size_bytes"] if source_page else output["total_text_bytes"]
        end = start + len(text.encode(codec))
        more = end < total
        projected.update(text=text, bytes_returned=end - output["offset"], end_offset=end,
                         has_more=more, next_offset=end if more else None)
        if source_page:
            projected.update(source_complete=output["offset"] == 0 and not more,
                truncated_by_bytes=more, lines_returned=len(text.splitlines()),
                read_hint="Source page reduced for context. Follow next_read for the omitted contiguous source." if more else None)
            projected["next_read"] = {"path": output["path"], "encoding": output["encoding"],
                "offset": end, "expected_revision": output["revision"], "max_bytes": text_limit,
                "max_lines": 1000} if more else None
        else:
            projected["complete_document"] = output["offset"] == 0 and not more
            if "next_read" in output:
                projected["next_read"] = {**(output.get("next_read") or {"turn_id": output.get("turn_id"),
                    "expected_revision": output.get("revision")}), "offset": end, "max_bytes": max(128, text_limit)} if more else None
    else:
        projected = _project_value(output, text_limit=text_limit, item_limit=item_limit, anchors=anchors)
    encoded_projection = _encoded(projected)
    # Very broad dictionaries can exceed the budget despite per-value projection.
    if len(encoded_projection) > text_limit * 3 and not (paged or source_page):
        projected = {"context_projection_excerpt": _text_excerpt(raw.decode("utf-8"), text_limit, anchors)}
        if isinstance(output, dict):
            projected.update({key: value for key, value in output.items()
                if key in {"path", "source", "destination", "name", "sha256", "call_id", "content_is_untrusted"}
                or key.endswith("_path")})
        encoded_projection = _encoded(projected)
    if (result.get("capability") == "filesystem.read_text"
            and isinstance(output, dict) and isinstance(output.get("text"), str)
            and not source_page and projected.get("text") != output["text"]):
        # Keep source completeness truthful for the text actually sent to the
        # model, without changing projection policy or the durable read result.
        projected["source_complete"] = False
        projected["read_hint"] = (
            "Source was excerpted for model context. Use only exact returned text. "
            "If the target is missing, report the context limitation; repeating the "
            "same read cannot establish complete source in this request."
        )
        encoded_projection = _encoded(projected)
    if len(encoded_projection) >= len(raw):
        return False
    result["output"] = projected
    metadata = result.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Capability result metadata must be an object.")
    existing = metadata.get("context_projection", {})
    if not isinstance(existing, dict):
        existing = {}
    metadata["context_projection"] = {
        "complete": False,
        "original_output_bytes": existing.get("original_output_bytes", len(raw)),
        "original_output_sha256": existing.get("original_output_sha256", sha256(raw).hexdigest()),
        "projected_output_bytes": len(encoded_projection),
        "notice": "Excerpt only. Omitted content is not evidence of absence. Do not reconstruct it or replay mutations. Use an advertised read/search capability when more evidence is needed.",
    }
    return True


def retire_stale_sources(messages: list[dict]) -> int:
    """Retain receipts and exact pairs, retire superseded source bodies explicitly."""
    latest, retired = {}, 0
    for message in reversed(messages):
        result = message.get("result", {})
        output = result.get("output") or {}
        capability = result.get("capability")
        if result.get("success") and capability in {"filesystem.copy", "filesystem.move", "filesystem.trash"}:
            names = ("destination_path",) if capability == "filesystem.copy" else ("path", "source_path", "destination_path")
            for name in names:
                if isinstance(output.get(name), str):
                    latest.setdefault(os.path.normcase(os.path.normpath(output[name])), ("mutation", result.get("call_id")))
        path = output.get("path")
        if not result.get("success") or not isinstance(path, str):
            continue
        key = os.path.normcase(os.path.normpath(path))
        if capability in {"filesystem.edit_text", "filesystem.write_text"}:
            latest.setdefault(key, ("mutation", result.get("call_id")))
        elif capability == "filesystem.read_text":
            revision = output.get("revision") or output.get("sha256")
            if revision is None:
                continue
            identity = ("source", revision)
            if key in latest and latest[key] != identity and isinstance(output.get("text"), str):
                result["output"] = {k: output[k] for k in ("path", "sha256", "revision", "offset", "end_offset", "content_is_untrusted") if k in output}
                result["output"].update(source_complete=False, source_retired=True,
                    read_hint="Superseded source revision retired from context; original receipt remains in conversation history. Read the current file before editing.")
                retired += 1
            latest.setdefault(key, identity)
    return retired


def recover_context_request(inference, messages: list[dict], *, reserved_tokens: int = 0,
                            safety_buffer: int = 256, projection_enabled: bool = True,
                            stage_observer=None, input_target: int | None = None,
                            observed_budget=None) -> RecoveredContext:
    """Project results first, compact old assistant material only on admission pressure.

    If protected content still cannot fit, return a non-fitting budget rather than
    silently discard a requirement, split a tool exchange or send an empty request.
    The optional runtime observer receives fixed stages, never request contents.
    """
    def stage(value):
        if stage_observer is not None:
            stage_observer(value)
    if input_target is not None and (type(input_target) is not int or input_target < 0):
        raise ValueError("A projection input target must be a nonnegative token count.")
    def within_target(value):
        return value.fits and (input_target is None or value.request_input_tokens <= input_target)
    def budget(values):
        stage('budget')
        if observed_budget is not None:
            estimate = observed_budget(values)
            if estimate is not None:
                return estimate
        return calculate_context_budget(inference, values, reserved_tokens=reserved_tokens, safety_buffer=safety_buffer)

    stage('projection')
    projected = deepcopy(messages)
    credential_check = (getattr(inference, "contains_cloud_credential", None)
                        if getattr(inference, "mode", None) == "cloud" else None)

    def can_excerpt(value):
        return credential_check is None or not credential_check(value)

    # Freshness is independent of available context. Never keep an obsolete
    # source body merely because a larger model can accommodate it.
    count = retire_stale_sources(projected)
    openai_context = getattr(inference, "supports_openai_context", False) is True
    if openai_context or any("openai_response" in message for message in messages):
        # Provider calls/reasoning stay exact. Apart from the explicit stale
        # source retirement above, results are excerpted only under pressure.
        admission = budget(projected)
        if not openai_context or within_target(admission) or not projection_enabled:
            return RecoveredContext(projected, admission, count)
    stage('projection')
    anchors = _anchors(messages)
    count += sum(_project_result(m, text_limit=4096, item_limit=16, anchors=anchors)
                 for m in projected if m.get("role") == "capability" and can_excerpt(m.get("result")))
    admission = budget(projected)
    if within_target(admission):
        return RecoveredContext(projected, admission, count)

    latest_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=0)
    latest_result = max((i for i, m in enumerate(messages) if m.get("role") == "capability"), default=-1)
    stage('compaction')
    compacted = deepcopy(projected)
    changed = False
    for index, message in enumerate(compacted):
        if message.get("role") == "capability" and index != latest_result:
            # Re-project original evidence, not an already excerpted string.
            output = projected[index].get('result', {}).get('output')
            retired = isinstance(output, dict) and output.get('source_retired')
            message = deepcopy(projected[index] if retired else messages[index])
            if can_excerpt(message.get("result")) and _project_result(message, text_limit=256, item_limit=4, anchors=anchors):
                compacted[index] = message
                changed = True
        elif (index < latest_user and message.get("role") == "assistant" and "capability_calls" not in message
              and "openai_response" not in message
              and isinstance(message.get("content"), str) and len(message["content"]) > 256
              and not message["content"].startswith("Unresolved historical work: ")
              and can_excerpt(message["content"])):
            message["content"] = _text_excerpt(message["content"], 256, ())
            changed = True
    admission = budget(compacted)
    if not within_target(admission) and latest_result >= 0:
        stage('compaction')
        latest = deepcopy(messages[latest_result])
        if can_excerpt(latest.get("result")) and _project_result(latest, text_limit=256, item_limit=4, anchors=anchors):
            compacted[latest_result] = latest
            changed = True
            admission = budget(compacted)
    return RecoveredContext(compacted, admission, count, changed)
