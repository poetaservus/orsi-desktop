"""Verify explicitly named file outputs against authorized, settled tool evidence."""
from pathlib import PureWindowsPath
import re

from app.agent.source_evidence import shell_may_mutate
from app.capabilities.contracts import CapabilityErrorCode


_SUFFIX = (
    r"(?:xlsx|xlsm|docx|pptx|pdf|csv|tsv|jsonl?|md|txt|zip|7z|gz|png|jpe?g|svg|"
    r"py|js|ts|html|css|sql|ya?ml|toml)"
)
_FILENAME = re.compile(
    rf'(?P<quoted>[\x60"\'])(?P<name>[^\x60"\'\r\n<>*?|]+?\.{_SUFFIX})(?P=quoted)'
    rf'|(?P<absolute>(?:[a-z]:[\\/]|\\\\|/(?!/))[^\x60"\'\r\n<>*?|,;]+?\.{_SUFFIX})\b(?![\\/]|[.-]\w)'
    rf'|(?<![\w./\\])(?P<relative>[\w-]+(?:[./\\][\w-]+)*\.{_SUFFIX})\b',
    re.IGNORECASE,
)
_OUTPUT_VERBS = r"create|write|save|export|produce|generate|deliver|publish|build|copy|move"
_ACTION = re.compile(
    rf"\b(?:(?P<output>{_OUTPUT_VERBS})|read(?:ing)?|open|inspect|review|use|using|load|"
    r"run|check|verify|test|compare|download|delete|remove|keep)\b", re.IGNORECASE,
)
_OUTPUT_HEADING = re.compile(
    r"^\s*(?:[#*\d.)-]+\s*)?(?:required\s+|final\s+|expected\s+)?"
    r"(?:deliverables|output files|deliverable files|files to deliver)\s*(?::\s*(.*)|$)", re.IGNORECASE,
)
_LIST = re.compile(r"^\s*(?:[-*]\s+|\d+[.)]\s+)")
_NEGATION = re.compile(r"\b(?:do not|don't|never|without|must not|should not)\b", re.IGNORECASE)
_SOURCE_SUFFIX = re.compile(r"\b(?:from|using|based on|against)\s*(?:the\s+)?$", re.IGNORECASE)
_ALT = re.compile(r"\bor\b", re.IGNORECASE)
_EXCLUDED_LITERAL = re.compile(r"^(?:https?://|file:|python\s|powershell\s|npm\s|git\s)", re.IGNORECASE)


def requested_deliverables(request):
    """Freeze named destinations from affirmative instructions and deliverable lists."""
    names = {}
    in_list = False
    fence = None
    for line in request.splitlines():
        left = line.lstrip()
        marker = left[:3]
        if marker in ("~~~", "\x60\x60\x60"):
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            continue
        if fence or not left or left.startswith(">"):
            continue
        heading = _OUTPUT_HEADING.match(line)
        if heading:
            in_list = True
            line = heading.group(1) or ""
        elif not _LIST.match(line):
            in_list = False
        line = re.sub(r"https?://[^\s\])>]+", "", line, flags=re.IGNORECASE)
        actions = iter(_ACTION.finditer(line))
        action, next_action = None, next(actions, None)
        previous_end = 0
        for candidate in _FILENAME.finditer(line):
            while next_action is not None and next_action.start() < candidate.start():
                action, next_action = next_action, next(actions, None)
            before = line[previous_end:candidate.start()]
            previous_end = candidate.end()
            if _SOURCE_SUFFIX.search(before) or _ALT.search(before):
                continue
            if action is not None:
                scope_start = max(line.rfind(";", 0, action.start()), line.rfind(". ", 0, action.start())) + 1
                verb = action.group("output")
                scope = line[action.end():candidate.start()]
                if (verb is None or _NEGATION.search(line[scope_start:action.start()])
                        or re.search(r";|\.\s", scope)):
                    continue
                if verb.lower() in {"copy", "move"} and not re.search(r"\b(?:to|into|as)\b", scope, re.IGNORECASE):
                    continue
            elif not in_list:
                continue
            raw = (candidate["name"] or candidate["absolute"] or candidate["relative"]).strip()
            if _EXCLUDED_LITERAL.search(raw):
                continue
            path = PureWindowsPath(raw)
            if path.name and ".." not in path.parts and ":" not in path.name:
                names.setdefault(path, raw)
    return tuple(names.values())


def settled_file_paths(settled, *, require_publication=False, include_earlier=False):
    """Track file receipts, optionally retaining older observations for a qualified handover."""
    present = set()
    path_evidence = {
        "filesystem.read_text", "filesystem.write_text", "filesystem.edit_text", "filesystem.stat",
    }

    for item in settled:
        call, result = item.call, item.result
        output = result.output or {}
        error = result.error.code if result.error is not None else None
        if not include_earlier and shell_may_mutate(call) and (result.success or error == CapabilityErrorCode.OUTCOME_UNKNOWN):
            present.clear()
        if result.success:
            name = call.capability
            path = output.get("path")
            if name in path_evidence and isinstance(path, str):
                if name == "filesystem.stat" and output.get("type") != "file":
                    present.discard(PureWindowsPath(path))
                elif not require_publication or (name == "filesystem.write_text" and output.get("written") is True
                        and output.get("sha256")):
                    present.add(PureWindowsPath(path))
            elif name in {"filesystem.copy", "filesystem.move"}:
                if name == "filesystem.move" and isinstance(source := output.get("source_path"), str):
                    present.discard(PureWindowsPath(source))
                if isinstance(destination := output.get("destination_path"), str) and output.get("sha256"):
                    present.add(PureWindowsPath(destination))
            elif name == "filesystem.trash" and output.get("trashed") is True and isinstance(path, str):
                removed = PureWindowsPath(path)
                present.difference_update(candidate for candidate in tuple(present)
                    if candidate == removed or (output.get("type") == "directory" and removed in candidate.parents))
        elif error == CapabilityErrorCode.NOT_FOUND and call.capability in path_evidence:
            if isinstance(path := call.arguments.get("path"), str):
                present.discard(PureWindowsPath(path))
        elif error == CapabilityErrorCode.OUTCOME_UNKNOWN:
            present.clear()

    return present


def matches_output(value, candidate):
    path = PureWindowsPath(value)
    if path.anchor:
        return path == candidate
    return (len(candidate.parts) >= len(path.parts)
            and PureWindowsPath(*candidate.parts[-len(path.parts):]) == path)


def unfulfilled_deliverables(required, settled, *, require_publication=False):
    """Return requested files without current settled evidence."""
    if not required:
        return ()
    present = settled_file_paths(settled, require_publication=require_publication)
    return tuple(path for path in required if not any(matches_output(path, candidate) for candidate in present))
