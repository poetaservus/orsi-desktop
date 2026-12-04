"""Classify a denied rollback from settled, same-turn file evidence."""
from hashlib import sha256

from app.agent.source_evidence import path_key, shell_may_mutate
from app.capabilities.contracts import CapabilityErrorCode, CapabilityExecutionError
from app.capabilities.filesystem_edit_text import FilesystemEditTextArguments, plan_edit


_TEXT_MUTATIONS = {"filesystem.edit_text", "filesystem.write_text"}


def _denied_reversal(item):
    reason = item.call.arguments.get("reversal_reason")
    return (item.call.capability in _TEXT_MUTATIONS and isinstance(reason, str) and bool(reason.strip())
            and item.result.error is not None and item.result.error.code == CapabilityErrorCode.PERMISSION_DENIED
            and item.result.metadata.get("authorization_denied") is True)


def _restored_digest(call, read):
    try:
        if call.capability == "filesystem.write_text":
            return sha256(call.arguments["text"].encode("utf-8")).hexdigest()
        if read.get("page_encoding") == "utf-8" and read.get("text_offset") in (0, 3):
            text = read["text"].encode("utf-8-sig" if read["text_offset"] else "utf-8")
            if sha256(text).hexdigest() == read["sha256"]:
                return sha256(plan_edit(text, FilesystemEditTextArguments.model_validate(call.arguments)).data).hexdigest()
    except (CapabilityExecutionError, KeyError, ValueError, AttributeError):
        return None
    return None


def unresolved_denied_reversal(settled):
    """Require a reason-bearing denial of an exact return to a witnessed revision.

    A newer revision supersedes the rollback basis. Unrelated failures, reads
    of unchanged bytes, and approval-free refusals do not settle a rollback.
    """
    if not any(_denied_reversal(item) for item in settled):
        return False
    revisions, previous, reads, denied = {}, {}, {}, set()

    def forget(path):
        revisions.pop(path, None)
        previous.pop(path, None)
        reads.pop(path, None)
        denied.discard(path)

    for item in settled:
        call, result = item.call, item.result
        name, output = call.capability, result.output or {}
        error = result.error.code if result.error is not None else None
        if shell_may_mutate(call) and (result.success or error == CapabilityErrorCode.OUTCOME_UNKNOWN):
            revisions.clear()
            previous.clear()
            reads.clear()
            denied.clear()
            continue
        if name in {"filesystem.copy", "filesystem.move", "filesystem.trash"} and (
                result.success or error == CapabilityErrorCode.OUTCOME_UNKNOWN):
            paths = output if result.success else call.arguments
            destination = path_key(paths.get("destination_path"))
            if not result.success or output.get("sha256") != revisions.get(destination):
                forget(destination)
            if name == "filesystem.move":
                forget(path_key(paths.get("source_path")))
            if name == "filesystem.trash":
                forget(path_key(paths.get("path")))
            continue
        if name not in _TEXT_MUTATIONS and name != "filesystem.read_text":
            continue
        path = path_key(output.get("path") if result.success else call.arguments.get("path"))
        if path is None:
            continue
        if result.success:
            digest = output.get("sha256")
            if not isinstance(digest, str) or (name == "filesystem.read_text" and not output.get("source_complete")):
                continue
            before = revisions.get(path)
            if digest != before:
                forget(path)
                revisions[path] = digest
                if name in _TEXT_MUTATIONS and before is not None:
                    previous[path] = before
            if name == "filesystem.read_text":
                reads[path] = output
        elif error in {CapabilityErrorCode.NOT_FOUND, CapabilityErrorCode.OUTCOME_UNKNOWN}:
            forget(path)
        elif path in previous and path in reads and _denied_reversal(item):
            if _restored_digest(call, reads[path]) == previous[path]:
                denied.add(path)
    return bool(denied)
