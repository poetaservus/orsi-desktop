from __future__ import annotations

from pathlib import PureWindowsPath
import re
from app.conversation.language_messages import notice


_FILE_LANGUAGES = {
    ".html": "html", ".htm": "html", ".xhtml": "html",
    ".css": "css", ".scss": "scss", ".less": "less",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "jsx",
    ".ts": "typescript", ".tsx": "tsx",
    ".json": "json", ".py": "python", ".pyw": "python",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".ini": "ini",
    ".xml": "xml", ".svg": "xml", ".md": "markdown",
    ".ps1": "powershell", ".sh": "bash", ".bat": "batch", ".cmd": "batch",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp",
    ".cs": "csharp", ".rs": "rust", ".go": "go", ".sql": "sql",
}
_FILE_CHANGES = frozenset({
    "filesystem.edit_text", "filesystem.write_text", "filesystem.copy",
    "filesystem.move", "filesystem.mkdir", "filesystem.trash",
})
_REPORT_OPERATIONS = _FILE_CHANGES | {"shell.run", "project.verify", "project.inspect"}


def grounded_text_read_answer(
    user_text: str,
    assistant_text: str,
    observed_results: list[tuple],
    *, locale: str = "en", display_requested: bool | None = None,
) -> str | None:
    """Return exact read output when a direct-read answer is missing or misleading."""
    report_task = any(call.capability in _REPORT_OPERATIONS for call, _ in observed_results)
    paths = {str(call.arguments.get("path", "")).casefold() for call, result in observed_results
             if call.capability == "filesystem.read_text" and result.success}
    # Replacing an answer with one file cannot satisfy a multi-file request.
    if len(paths) != 1:
        return None
    if report_task and not (display_requested if display_requested is not None else _explicit_content_display(user_text)):
        # Source reads supporting edits or execution are evidence for the report, not
        # an instruction to replace completion/failure details with the last file.
        return None
    call_and_result = _latest_successful_text_read(observed_results)
    if call_and_result is None:
        return None
    call, result = call_and_result
    output = result.output or {}
    file_text = output.get("text")
    if not isinstance(file_text, str):
        return None
    if report_task and file_text and file_text in assistant_text:
        return None
    if not report_task and not (display_requested if display_requested is not None else
                                _should_ground_text_read_answer(user_text, assistant_text, file_text)):
        return None
    rendered = _render_text_result(call, result, locale=locale)
    return f"{assistant_text}\n\n{rendered}" if report_task else rendered


def _explicit_content_display(text: str) -> bool:
    lowered = " ".join(str(text).casefold().split())
    return re.search(
        r"\b(?:show|display|print|paste)\s+(?:me\s+)?(?:the\s+)?"
        r"(?:(?:its|this|that|full|complete|entire|current|updated|saved)\s+)*"
        r"(?:contents?|source|text|file)\b",
        lowered,
    ) is not None


def _latest_successful_text_read(observed_results: list[tuple]) -> tuple | None:
    for call, result in reversed(observed_results):
        if call.capability != "filesystem.read_text" or not result.success:
            continue
        output = result.output or {}
        if isinstance(output.get("text"), str):
            return call, result
    return None


def _should_ground_text_read_answer(
    user_text: str,
    assistant_text: str,
    file_text: str,
) -> bool:
    lowered_answer = " ".join(str(assistant_text).casefold().split())
    if re.search(
        r"\b(?:cannot|can't|can\s+not)\s+show\s+the\s+full\s+content\b",
        lowered_answer,
    ):
        return True
    if re.search(r"\bcapability restrictions?\b", lowered_answer):
        return True
    if file_text and file_text in assistant_text:
        return False
    return _is_direct_content_read_request(user_text)


def _is_direct_content_read_request(text: str) -> bool:
    lowered = " ".join(str(text).casefold().split())
    if re.search(
        r"\b(?:summari[sz]e|summary|analy[sz]e|explain|review|classify|compare|extract|parse|"
        r"report|tell|which|why|whether|then|identify|determine|find|answer|check|test)\b",
        lowered,
    ):
        return False
    if re.match(
        r"(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?"
        r"(?:read|show|display|print|paste|open)\b",
        lowered,
    ):
        return True
    if re.search(
        r"\b(?:read|show|display|print|paste)\b.{0,120}"
        r"\b(?:contents?|content|file|it|this|that)\b",
        lowered,
    ):
        return True
    return re.search(
        r"\bwhat\s+does\s+(?:it|this|that|the\s+file)\s+say\b",
        lowered,
    ) is not None


def _render_text_result(call, result, *, locale="en") -> str:
    output = result.output or {}
    text = output.get("text")
    if not isinstance(text, str):
        return "The text-file read returned an invalid result."
    path = PureWindowsPath(str(call.arguments.get("path", "file")))
    name = _safe_filename(path.name)
    if not text:
        answer = notice(locale, "empty", name=name)
    else:
        fence = _markdown_code_fence(text)
        # The fence is presentation metadata only. Preserve the read text exactly
        # and keep unknown/plain-text files neutral instead of guessing from content.
        language = _FILE_LANGUAGES.get(path.suffix.casefold(), "text")
        closing_prefix = "" if text.endswith(("\n", "\r")) else "\n"
        answer = (
            notice(locale, "contents", name=name) + "\n\n"
            f"{fence}{language}\n{text}{closing_prefix}{fence}"
        )
    if output.get("truncated_by_bytes") is True or output.get("truncated_by_lines") is True:
        answer += "\n\n" + notice(locale, "truncated")
    return answer


def _markdown_code_fence(text: str) -> str:
    longest_run = max(
        (len(match.group(0)) for match in re.finditer(r"`+", text)),
        default=0,
    )
    return "`" * max(3, longest_run + 1)


def _safe_filename(value: str) -> str:
    return _safe_text(value).replace("\\", "\\\\").replace("`", "\\`").replace("*", "\\*")


def _safe_text(value: str) -> str:
    return "".join(character if character >= " " else "�" for character in str(value))
