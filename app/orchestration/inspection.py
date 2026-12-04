"""Closed, bounded guidance for a rejected browser-inspection request."""
from app.capabilities.contracts import CapabilityErrorCode


INSPECTION_REPAIR_GUIDANCE = (
    "A requested browser check did not complete: its arguments were rejected or no preview server was started. "
    "This is not evidence that browser inspection is unavailable. Correct the request in this task. "
    "server_executable requires a canonical absolute .exe path (use Host locations.python_executable), "
    "or the supported npm alias; keep command arguments separate and match the server port to url. "
    "Computed properties allow only opacity, transform, visibility, display, position and --custom-properties. "
    "Every corrected command still needs its normal approval. Do not replay settled changes or uncertain operations. "
    "Respect cancellation, denied permission and any user instruction to skip checks. If correction is genuinely blocked, "
    "report the concrete blocker and leave visual verification explicitly unfinished."
)


def needs_inspection_repair(call, result):
    if call.capability != "project.inspect" or call.arguments.get("kind") != "browser":
        return False
    if not result.success:
        return result.error is not None and result.error.code in {
            CapabilityErrorCode.INVALID_ARGUMENTS, CapabilityErrorCode.NOT_FOUND}
    output = result.output or {}
    return (output.get("failure_kind") == "preview_navigation_failed"
            and output.get("preview_server_started") is False)
