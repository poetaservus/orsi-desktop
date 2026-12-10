"""Honest progress at a work-budget stop, without another model request."""
from collections import Counter
from pathlib import PureWindowsPath

from app.agent.contracts import AgentRunResult, AgentRunStatus
from app.capabilities.contracts import CapabilityErrorCode
from app.conversation.generated_files import committed_file


WORK_BUDGET_STATUSES = frozenset({AgentRunStatus.STEP_LIMIT,
    AgentRunStatus.MODEL_REQUEST_LIMIT, AgentRunStatus.CAPABILITY_CALL_LIMIT})
WORK_BUDGET_MESSAGE = "Task paused at its cloud work budget; completed operations are retained."
RECOVERY_STOP_STATUSES = frozenset({AgentRunStatus.REPEATED_CALL, AgentRunStatus.SEMANTIC_CORRECTION_LIMIT,
                                   AgentRunStatus.PROTOCOL_FAILURE_LIMIT})
_PREREQUISITES = {
    "source_read_required": "A complete current source read is still required before this retry.",
    "repair_diagnosis_required": "A valid repair diagnosis tied to the inspection receipt is still required.",
    "current_evidence_required": "The retry still requires current supporting evidence.",
    "unchanged_recovery_state": "No relevant recovery prerequisite changed since the earlier attempts.",
}
_OFFICE_STOP_REASONS = {
    "no_progress_observed": "The bounded repeat allowance was exhausted; no further qualifying Office progress was observed for this retry.",
    "current_revision_already_saved": "The current observed Office document revision already has a confirmed save.",
    "snapshot_required": "A complete current Office document snapshot is still required before this retry.",
    "session_blocked": "The Office session remains blocked; its access or recovery prerequisite has not been satisfied.",
    "connection_changed": "The Office connection changed; current document discovery is required before this retry.",
    "retry_allowance_exhausted": "The one bounded retry after fresh Office evidence was already consumed.",
    "export_already_committed": "The original Office export has a committed publication receipt. This attempt did not recheck the destination.",
}
_OPERATIONS = {
    "filesystem.stat": ("metadata check", "metadata checks"),
    "filesystem.list": ("folder listing", "folder listings"),
    "filesystem.find": ("file lookup", "file lookups"),
    "filesystem.search": ("text search", "text searches"),
    "filesystem.read_text": ("file read", "file reads"),
    "filesystem.mkdir": ("folder creation", "folder creations"),
    "filesystem.write_text": ("file write", "file writes"),
    "filesystem.edit_text": ("file edit", "file edits"),
    "filesystem.copy": ("file copy", "file copies"),
    "filesystem.move": ("file move", "file moves"),
    "filesystem.trash": ("file trash operation", "file trash operations"),
    "office.files.export": ("Office export", "Office exports"),
    "application.launch": ("application launch", "application launches"),
    "shell.run": ("shell command", "shell commands"),
    "skill.read_reference": ("skill reference read", "skill reference reads"),
    "office.excel_edit": ("Excel patch", "Excel patches"),
    "office.word_edit": ("Word edit", "Word edits"),
    "office.word_compose": ("Word edit", "Word edits"),
    "office.revert": ("Office restoration", "Office restorations"),
    "office.save": ("Office document save", "Office document saves"),
}


def recorded_tool_results(settled):
    """Summarize receipts for an execution stop without interpreting a reply."""
    if not settled:
        return "No tool results were recorded for this turn."
    lines = ["**Recorded tool results**", "", f"- Tool results recorded: {len(settled)}."]
    failed = sum(not item.result.success for item in settled)
    if failed:
        lines.append(f"- Tool results with errors: {failed}.")
    nonzero = sum(item.call.capability in {"shell.run", "project.verify"}
                  and type(code := (item.result.output or {}).get("exit_code")) is int and code != 0
                  for item in settled)
    if nonzero:
        lines.append(f"- Command receipts with nonzero exit codes: {nonzero}.")
    return "\n".join(lines)


def work_budget_progress(result: AgentRunResult) -> str:
    counts = Counter(item.call.capability for item in result.settled_calls if item.result.success)
    lines = ["Task paused before completion because its cloud work budget was reached."]
    if counts:
        lines.extend(["", "Completed operations:"])
        for name, count in sorted(counts.items()):
            labels = _OPERATIONS.get(name, (name + " operation", name + " operations"))
            lines.append(f"- {count} {labels[0] if count == 1 else labels[1]}")
    else:
        lines.extend(["", "No successful tool operations were recorded in this turn."])
    failures = sum(not item.result.success for item in result.settled_calls)
    if failures:
        lines.extend(["", f"Unsuccessful operations: {failures}."])
    lines.extend(["", "Completed file changes and tool results are retained. Ask me to continue; "
                  "the next turn can use the recorded results."])
    return "\n".join(lines)


def _target_name(path) -> str | None:
    if not isinstance(path, str):
        return None
    name = PureWindowsPath(path).name
    return "".join(c for c in name if c >= " " and c not in "`*[]").strip()[:180] or None


def recovery_stop_progress(result: AgentRunResult) -> str:
    """Report settled evidence locally, without another request or inferred success."""
    lines = ["Task stopped before completion.", "", result.message or "Repeated recovery did not converge."]
    blocked = result.blocked_attempt
    if blocked is not None:
        lines.extend(["", f"Blocked attempt: {blocked.capability}; repetition count {blocked.repetition_count}. "
            "This call was not dispatched."])
        office_attempt = blocked.capability.startswith("office.")
        if office_attempt:
            # Old outcomes did not compare Office state. Their generic reason
            # must not be displayed as proof that the workbook was unchanged.
            lines.append(_OFFICE_STOP_REASONS[blocked.office_state_reason] if blocked.office_state_reason
                else "The bounded repeat allowance was exhausted; no Office progress comparison was recorded for this stop.")
            if blocked.office_progress_revision is not None:
                lines.append(f"Observed Office progress revision: {blocked.office_progress_revision}.")
        elif blocked.prerequisite_reason is not None:
            lines.append(_PREREQUISITES[blocked.prerequisite_reason])
        if blocked.evidence_receipt is not None:
            label = "Office evidence" if office_attempt else "inspection"
            if blocked.capability == "project.verify":
                label = "verification"
            lines.append(f"Related {label} receipt: {blocked.evidence_receipt}.")
    changes = Counter()
    for item in result.settled_calls:
        if item.result.success and item.call.capability in {
                "filesystem.edit_text", "filesystem.write_text", "filesystem.copy", "filesystem.move",
                "filesystem.mkdir", "filesystem.trash"}:
            output = item.result.output or {}
            path = output.get("destination") or output.get("path") or item.call.arguments.get("path")
            name = _target_name(path) or "requested target"
            changes[name, item.call.capability] += 1
        elif item.result.success and item.call.capability in {"office.excel_edit", "office.word_edit", "office.word_compose", "office.revert", "office.save"}:
            output = item.result.output or {}
            if item.call.capability == "office.save" or output.get("outcome") == "applied":
                changes["attached Office document", item.call.capability] += 1
        elif item.call.capability == "office.files.export":
            artifact = committed_file(item.call, item.result)
            if artifact is not None:
                changes[_target_name(artifact.filename) or "requested target", item.call.capability] += 1
    if changes:
        lines.extend(["", "Settled file operations (task completion is unverified):"])
        for (name, capability), count in list(changes.items())[:8]:
            labels = _OPERATIONS[capability]
            lines.append(f"- {name}: {count} {labels[0] if count == 1 else labels[1]}.")
        if len(changes) > 8:
            lines.append(f"- {len(changes) - 8} additional changed targets are retained in the tool history.")
    elif any(item.call.capability == "shell.run" for item in result.settled_calls):
        lines.extend(["", "Shell commands do not enumerate file changes. Review their recorded output and exit status; "
            "changes may remain after a failed or interrupted command."])
    else:
        lines.extend(["", "No successful file changes were recorded in this turn."])
    latest = next((item for item in reversed(result.settled_calls)
                   if item.result.error is not None and item.result.error.code not in {
                       CapabilityErrorCode.NOT_DISPATCHED, CapabilityErrorCode.CALL_REPLAYED}), None)
    if latest is not None:
        name = _target_name(latest.call.arguments.get("destination") or latest.call.arguments.get("path"))
        target = f" on {name}" if name else ""
        lines.extend(["", f"Latest settled tool failure (recorded before the stop): {latest.call.capability}{target} "
            f"({latest.result.error.code.value}).",
            latest.result.error.message])
    if result.proposed_answer is not None:
        candidate = result.proposed_answer[:24_000]
        if len(result.proposed_answer) > len(candidate):
            candidate += "\n[Proposal display shortened; the full proposal remains in the recorded outcome.]"
        lines.extend(["", "Proposed answer retained from before the stop (completion is unverified):", candidate])
    lines.extend(["", "Remaining work: the requested task has not been verified complete. Review the stop reason "
        "and recorded results before continuing. Settled changes are retained and will not be replayed automatically."])
    return "\n".join(lines)
