"""Reject specific operation claims without receipts; never judge task semantics."""
import re
import shlex
from pathlib import PureWindowsPath

from app.capabilities.contracts import CapabilityErrorCode
from app.orchestration.deliverables import matches_output, settled_file_paths
from app.security.tool_result_paths import HANDOVER_FILE_HEADING

_FILE_MUTATIONS = {"filesystem.edit_text", "filesystem.write_text", "filesystem.copy",
                   "filesystem.move", "filesystem.mkdir", "filesystem.trash"}
_NEGATIVE = re.compile(r"\b(?:not|never|cannot|can't|couldn't|haven't|hasn't|didn't|wasn't|weren't|"
                       r"unverified|unrun|unable|failed|blocked|pending|would|could|should|will|if|when)\b")
_NEGATED_CHECK = re.compile(
    r"\bno\s+(?:(?:automated|additional|focused|unit|integration|browser|visual|ui|desktop)\s+)*"
    r"(?:tests?|checks?|builds?|verification|inspection)\s+"
    r"(?:(?:were|was|are|is|have\s+been|has\s+been)\s+)?(?:run|ran|pass(?:ed)?|complete(?:d)?|finished)\b")
_CHANGE = re.compile(
    r"^(?:(?:i|we)\s+(?:have\s+)?)?(?:updated|changed|edited|saved|created|deleted|removed|fixed|implemented)\b|"
    r"\b(?:file\s+changes|changes\s+to\s+\S+|requested\s+changes)\b.{0,100}\b(?:complete|completed|saved|done)\b")
_CHECK = re.compile(
    r"\b(?:tests?|checks?|build|verification)\b.{0,80}\b(?:pass(?:ed)?|successful(?:ly)?|succeeded|complete(?:d)?|finished)\b|"
    r"\b(?:ran|run|passed)\s+(?:all\s+|the\s+|requested\s+|focused\s+)*(?:tests?|checks?|build)\b")
_GIT_CLONE_PASS = re.compile(r"(?:the\s+)?git clone(?:\s+(?:check|command|verification|probe))?\s+"
                            r"(?:passed|succeeded|completed successfully)\.?")
_RECORDED_COMMAND = re.compile(r"earlier in this run, the (test|build|verification) command (passed|completed)\.?")
_COMMAND_KINDS = {"test": "test", "build": "build", "verification": "checks"}
_VERIFICATION_KINDS = frozenset(_COMMAND_KINDS.values())
_VISUAL = re.compile(r"\b(?:browser|visual|ui|desktop)\s+(?:checks?|verification|inspection)\b|\b(?:inspection|screenshot)\b")
_PASS_ASSERTION = re.compile(
    r"\b(?:pass(?:ed)?|success(?:ful(?:ly)?)?|succeeded|all\s+green)\b|"
    r"\b(?:no|zero|0|without(?:\s+any)?)\s+(?:errors?|failures?)\b")
_SHELL_SEPARATORS = ";&|\r\n"
_NON_EXECUTION_OPTIONS = {"--collect-only", "--co", "--dry-run", "--help", "--version", "-h"}


def _shell_tokens(command):
    lexer = shlex.shlex(command.strip(), posix=False, punctuation_chars=_SHELL_SEPARATORS)
    lexer.whitespace = " \t"
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:
        return []


def _shell_separator(token):
    return bool(token) and all(char in _SHELL_SEPARATORS for char in token)


def _python_module(options):
    remaining = iter(options)
    for option in remaining:
        if option == "-m":
            return next(remaining, None)
        if not option.startswith("-") or option in {"-", "--"} or option.startswith("-c"):
            break  # Subsequent arguments belong to the script, not the launcher.
        if option in {"-w", "-x"}:
            next(remaining, None)
    return None


def _invocation_check(tokens):
    # Match executable/argument positions, rather than names in paths or quoted examples.
    args = [token.strip("\"'").casefold() for token in tokens]
    if args[:1] == ["call"]:
        args = args[1:]
    if not args or _NON_EXECUTION_OPTIONS.intersection(args[1:]):
        return None
    executable = re.split(r"[\\/]", args[0])[-1]
    executable = re.sub(r"\.(?:exe|cmd|bat)$", "", executable)
    if executable in {"pytest", "ctest"}:
        return "test"
    if executable in {"npm", "pnpm", "yarn"}:
        script = args[2:3] if args[1:2] == ["run"] else args[1:2]
        if script and (match := re.fullmatch(r"(test|build)(?::[\w:.-]+)?", script[0])):
            return match[1]
    if executable in {"cargo", "dotnet", "go"} and args[1:2] in (["test"], ["build"]):
        return args[1]
    if executable == "node" and args[1:2] == ["--test"]:
        return "test"
    if executable == "npx" and args[1:3] in (["playwright", "test"], ["vitest", "run"]):
        return "test"
    if re.fullmatch(r"(?:python[\d.]*|pythonw|py)", executable) or args[0].startswith("$"):
        module = _python_module(args[1:])
        if module in {"pytest", "unittest"}:
            return "test"
        if module in {"py_compile", "compileall"}:
            return "checks"
    if executable == "git":
        if args[1:2] == ["clone"] and len(args) > 2:
            return "clone"
        if args[1:2] == ["diff"]:
            options_end = args.index("--") if "--" in args else len(args)
            if "--check" in args[2:options_end]:
                return "checks"
    return None


def _test_command(command):
    # Keep recognizing explicit test invocations in existing Windows setup scripts.
    current = []
    for token in _shell_tokens(command):
        if _shell_separator(token):
            if _invocation_check(current) == "test":
                return True
            current = []
        else:
            current.append(token)
    return _invocation_check(current) == "test"


def _direct_check(command):
    # A compound script reports its overall exit status, not each command's outcome.
    tokens = _shell_tokens(command)
    if tokens[:1] == ["&"]:
        tokens = tokens[1:]
    if any(_shell_separator(token) for token in tokens):
        return None
    return _invocation_check(tokens)


def _denied(item):
    return (not item.result.success and item.result.error is not None
            and item.result.error.code == "permission_denied")


def _check_process_exited(output, *, require_zero_exit=False):
    return (type(output.get("exit_code")) is int and "stop_reason" in output
            and output["stop_reason"] in (None, "exited")
            and output.get("owned_processes_released") is True
            and (not require_zero_exit or output["exit_code"] == 0))


def _shell_checked(item, successful_commands, *, require_pass, recorded_only):
    output = item.result.output or {}
    if recorded_only and not _check_process_exited(output, require_zero_exit=require_pass):
        return False
    if item in successful_commands:
        return True
    return (not require_pass and item.result.success and output.get("command_completed") is True
            and _check_process_exited(output))


def _verified_check(settled, successful_commands, kind, *, require_pass, recorded_only=False):
    verified = False
    check_session = check_root = None
    for item in settled:
        name, output = item.call.capability, item.result.output or {}
        error = item.result.error
        if _denied(item) or (error is not None and error.code in {
                CapabilityErrorCode.NOT_DISPATCHED, CapabilityErrorCode.CALL_REPLAYED}):
            continue  # An undispatched repeat cannot replace the prior verification result.
        if not recorded_only:
            if name in _FILE_MUTATIONS:
                verified = False
                check_session = check_root = None
        if kind in {"inspection", "visual"}:
            if name == "project.inspect":
                root = output.get("project_path") or item.call.arguments.get("project_path")
                check_root = PureWindowsPath(root) if isinstance(root, str) else None
                verified = (item.result.success and output.get("inspection_complete") is True
                    and output.get("owned_processes_released") is True
                    and (kind == "inspection" or output.get("passed") is True))
            continue
        if name in {"project.verify", "project.inspect"}:
            if kind == "clone":
                continue  # Only a recorded standalone shell clone can support a clone claim.
            if kind in {"test", "build"} and (name != "project.verify" or item.call.arguments.get("kind") != kind):
                continue
            if recorded_only and name == "project.inspect":
                continue
            if name == "project.inspect" and "passed" not in output:
                continue  # Completion alone is neither a new pass nor a failed build/test verdict.
            check_session = None
            root = output.get("project_path") or item.call.arguments.get("project_path")
            check_root = PureWindowsPath(root) if isinstance(root, str) else None
            if recorded_only and not _check_process_exited(output, require_zero_exit=require_pass):
                verified = False
                continue
            verified = item.result.success and (output.get("passed") is True
                or (name == "project.verify" and not require_pass and _check_process_exited(output)))
        elif name == "shell.run":
            action = item.call.arguments.get("action", "run")
            if action in ("status", "stop"):
                if check_session and item.call.arguments.get("session_id") == check_session:
                    verified = _shell_checked(item, successful_commands, require_pass=require_pass, recorded_only=recorded_only)
                continue
            if action != "run":
                continue
            command = str(item.call.arguments.get("command", ""))
            if kind == "test":
                if not _test_command(command):
                    continue
                if recorded_only and _direct_check(command) != "test":
                    # A compound command's last exit is not a test verdict.
                    verified, check_session = False, None
                    continue
            else:
                check = _direct_check(command)
                allowed = {kind} if kind in {"build", "clone"} else _VERIFICATION_KINDS
                if check not in allowed:
                    continue
            session = output.get("session_id")
            check_session = session if isinstance(session, str) and session else None
            root = output.get("workdir") or item.call.arguments.get("workdir")
            check_root = PureWindowsPath(root) if isinstance(root, str) else None
            verified = _shell_checked(item, successful_commands, require_pass=require_pass, recorded_only=recorded_only)
    return verified


def _successful_commands(settled):
    return [item for item in settled if item.call.capability == "shell.run"
        and item.result.success and (item.result.output or {}).get("command_completed") is True
        and (item.result.output or {}).get("command_succeeded") is True]


def unsupported_claims(text, settled, *, request_text=""):
    # A question about earlier operations does not assert that new work ran in
    # this turn. Never send the model to repeat historical changes or tests.
    if re.search(r"^\s*what\s+(?:did|have)\s+(?:you|we)\s+(?:change|fix|update|run|test)\b",
                 request_text, flags=re.I):
        return ()
    # Quoted examples and code are not operation claims. Keep this deliberately
    # narrow; this is neither a language-wide truth detector nor a scope router.
    prose = re.sub(r"```.*?```|~~~.*?~~~", "", text or "", flags=re.S)
    clauses = [re.sub(r"^[\s*#\-\d.)]+", "", line).casefold().replace("’", "'")
               for line in re.split(r"[\n;]|(?<=[.!?])\s+|(?:,\s*|\s+)(?:but|whereas)\s+|,\s+while\s+", prose, flags=re.I)
               if not line.lstrip().startswith(('>', '"', '“'))]
    # Remove only an explicitly negated check assertion. A bare "no" must not
    # hide "tests passed with no failures" or another positive claim beside it.
    clauses = [_NEGATED_CHECK.sub("", line) for line in clauses]
    clauses = [line for line in clauses if not _NEGATIVE.search(line)]
    changes = any(_CHANGE.search(line) for line in clauses)
    missing = []
    successful_commands = _successful_commands(settled)
    if changes and not (any(item.result.success and item.call.capability in _FILE_MUTATIONS for item in settled)
                        or successful_commands):
        missing.append("saved changes")
    kinds = {}
    for line in clauses:
        if _GIT_CLONE_PASS.fullmatch(line.replace("`", "").replace("*", "").strip()):
            kinds["clone", True] = True
            continue
        check = _CHECK.search(line)
        if check is None:
            continue
        recorded = _RECORDED_COMMAND.fullmatch(line.strip())
        if recorded:
            key = _COMMAND_KINDS[recorded[1]], True
            kinds[key] = recorded[2] == "passed" or kinds.get(key, False)
            continue
        assertion = check.group(0)
        require_pass = _PASS_ASSERTION.search(line) is not None
        if re.search(r"\btests?\b", assertion):
            kind = "test"
        elif re.search(r"\bbuild\b", assertion):
            kind = "build"
        elif _VISUAL.search(line):
            kind = "visual" if require_pass else "inspection"
        else:
            kind = "checks"
        key = kind, False
        kinds[key] = require_pass or kinds.get(key, False)
    # Evaluate distinct claims independently; a passing test cannot invent a
    # browser inspection, and an inspection completion is not a pass verdict.
    for kind in ("test", "build", "checks", "inspection", "visual", "clone"):
        for recorded_only in (False, True):
            key = kind, recorded_only
            if key not in kinds or _verified_check(settled, successful_commands, kind,
                    require_pass=kinds[key], recorded_only=recorded_only):
                continue
            label = {"test": "completed tests", "inspection": "completed inspection"}.get(kind)
            if label is None:
                label = "completed checks" if kind == "checks" and not kinds[key] else "passed checks"
            if label not in missing:
                missing.append(label)
    return tuple(missing)


def recorded_results_summary(settled):
    """Present settled operation facts without copying model text or command output."""
    if not settled:
        return "No tool results were recorded for this turn."


    lines = ["**Recorded tool results**", "", f"- Tool results recorded: {len(settled)}."]
    failed = file_operations = inspections = zero_exits = nonzero_exits = 0
    for item in settled:
        if not item.result.success:
            failed += 1
            continue
        name, arguments = item.call.capability, item.call.arguments
        output = item.result.output or {}
        if name in _FILE_MUTATIONS:
            file_operations += 1
        elif name == "project.inspect" and (output.get("inspection_complete") is True
                                               and output.get("owned_processes_released") is True):
            inspections += 1
        elif _check_process_exited(output) and (
            name == "project.verify" or (name == "shell.run" and arguments.get("action", "run") == "run"
                and output.get("command_completed") is True
                and _direct_check(str(arguments.get("command", ""))) in _VERIFICATION_KINDS)
        ):
            if output["exit_code"] == 0:
                zero_exits += 1
            else:
                nonzero_exits += 1

    if file_operations:
        lines.append(f"- Successful file operations: {file_operations}.")
    if inspections:
        lines.append(f"- Completed inspections: {inspections}. Visual conclusions require review.")
    if zero_exits or nonzero_exits:
        lines.append(f"- Recorded verification command exits: {zero_exits} zero, {nonzero_exits} nonzero.")
    if failed:
        lines.append(f"- Tool results with errors: {failed}.")
    return "\n".join(lines)


def handover_files(settled, required=(), *, answer=""):
    """Render authorized destinations locally. Command output and draft prose cannot supply paths."""
    saved = set()
    for item in settled:
        output = item.result.output or {}
        name = item.call.capability
        if item.result.success and output.get("sha256"):
            path = (output.get("destination_path") if name in {"filesystem.copy", "filesystem.move"}
                    else output.get("path") if name in {"filesystem.write_text", "filesystem.edit_text"} else None)
            if isinstance(path, str):
                saved.add(PureWindowsPath(path))

    current = settled_file_paths(settled)
    files = sorted(path for path in settled_file_paths(settled, include_earlier=True)
        if (path in saved or any(matches_output(value, path) for value in required))
        and path.is_absolute() and re.fullmatch(r"[a-zA-Z]:", path.drive) and ".." not in path.parts
        and len(str(path)) <= 2048 and str(path).isprintable() and "`" not in str(path))
    shown = files[:8]
    answer = answer.casefold().replace("/", "\\")
    lines = [f"- `{path}`" + (" (recorded earlier, current state unverified)" if path not in current else "")
             for path in shown if str(path).casefold() not in answer]
    if len(files) > len(shown):
        lines.append(f"- {len(files) - len(shown)} more file locations are available in the tool results.")
    sections = ["\n".join(lines)] if lines else []
    launchers = [path for path in files if path.suffix.casefold() in {".cmd", ".bat", ".exe"}]
    if len(launchers) == 1:
        launcher, = launchers
        if not (launcher.name.casefold() in answer and re.search(r"\b(?:launch|run|open|double-click)\b", answer)):
            prefix = "To launch, double-click" if launcher in current else "If the recorded launcher is still present, double-click"
            sections.append(f"{prefix} `{launcher}` in File Explorer.")
    return HANDOVER_FILE_HEADING + "\n\n".join(sections) if sections else ""


def _github_rate_limit(settled):
    for item in settled:
        output = item.result.output or {}
        args = item.call.arguments
        if (item.call.capability != "shell.run" or args.get("action", "run") != "run"
                or not item.result.success or not _check_process_exited(output) or output["exit_code"] == 0):
            continue
        tokens = _shell_tokens(str(args.get("command", "")))
        if tokens[:1] == ["&"]:
            tokens = tokens[1:]
        if (len(tokens) >= 2 and not any(map(_shell_separator, tokens))
                and PureWindowsPath(tokens[0].strip("\"'")).stem.casefold() == "gh"
                and tokens[1].casefold() == "api" and isinstance(text := output.get("output"), str)
                and re.search(r"\b(?:api rate limit exceeded|secondary rate limit|rate limit exceeded)\b", text, re.I)):
            return True
    return False


def handover_limits(missing, settled, *, answer=""):
    topics = {"completed tests": "test outcomes", "passed checks": "passing checks",
              "completed checks": "check completion", "completed inspection": "inspection results"}
    limits = "The original claims about " + " and ".join(
        topics.get(label, label) for label in missing) + " remain unverified."
    if _github_rate_limit(settled):
        if not re.search(r"\bgit\s*hub\b.{0,100}\brate[- ]limit", answer, re.I):
            limits += " A GitHub API command reported a rate limit."
    return "**Verification limits**\n" + limits


def completion_handover(missing, settled, required=()):
    summary = recorded_results_summary(settled)
    # Keep useful receipt counts, without putting a generic status dump ahead of the handover.
    work = "\n".join(summary.splitlines()[3:]) if settled else summary
    return "\n\n".join(section for section in (
        handover_files(settled, required), handover_limits(missing, settled), work) if section)


def claim_feedback(missing, settled=()):
    successful_commands = _successful_commands(settled)
    relevant = {"test": "completed tests" in missing,
                "build": "passed checks" in missing,
                "checks": "passed checks" in missing or "completed checks" in missing}
    recorded = [f"Earlier in this run, the {name} command passed."
        for name, kind in _COMMAND_KINDS.items()
        if relevant[kind]
        and _verified_check(settled, successful_commands, kind, require_pass=True, recorded_only=True)
        and not _verified_check(settled, successful_commands, kind, require_pass=True)]
    earlier_results = (" Preserve supported deliverables and distinguish earlier recorded outcomes from current "
        "verification. If relevant, use the exact wording: " + " ".join(recorded)) if recorded else ""
    return {"role": "system", "content":
        "The proposed answer claims " + " and ".join(missing) + " without supporting current tool receipts. "
        "Write one final handover using the settled evidence. Preserve supported completed work, artifact locations, "
        "and launch instructions. State failed, blocked, unrun, or unverified checks and the observed reason when available. "
        "Report each qualifying success at its actual scope. Return final text only. Do not call tools, repeat work, "
        "or use an unsupported claim from the proposal as evidence."
        + earlier_results}
