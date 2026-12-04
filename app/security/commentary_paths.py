"""Project local filesystem references from commentary while keeping its syntax."""
from pathlib import PurePosixPath, PureWindowsPath
import re


_WINDOWS_ROOT = r"(?:[A-Za-z]:[\\/]|\\\\)"
_ROOT = rf"(?:{_WINDOWS_ROOT}|/(?!/))"
_TOKEN = re.compile(
    rf"""(?<![\w:/\\])(?P<url>(?:https?|file)://[^\s"'`<>]+)"""
    rf"""|(?<![\w./\\:~])(?:(?P<quote>`+|["'“‘<])(?=[ \t]*{_ROOT})"""
    rf"""|(?P<windows>{_WINDOWS_ROOT})|(?P<posix>/(?!/)[^\s"'“”‘’`<>|,;()\[\]{{}}]*))""",
    re.IGNORECASE,
)
_QUOTES = {"“": "”", "‘": "’", "<": ">"}
_PART = re.compile(
    r"""(?:[^\s\\/:"'“”‘’`<>|,;!?()\[\]{}.]+"""
    r"""|(?<=\w)['’](?=\w)|\.(?![ \t\r\n]|$)|\([\w-]+(?:[ \t]+[\w-]+)*\))+"""
)
_SEPARATORS = re.compile(r"[\\/]+")
_SPACE = re.compile(r"[ \t]+")
_FILE_SUFFIX = re.compile(r"\.[A-Za-z0-9][\w-]*$")
_PROSE_WORD = re.compile(
    r"(?:and|or|then|see|is|are|was|to|for|at|from|in|after|before|has|will|contains|exists|"
    r"passed|failed|finished|completed)\b", re.IGNORECASE,
)
# A backslash after a space within a component can resolve the apparent prose
# boundary. A forward slash there can also belong to a separate relative path.
_BACKSLASH_COMPONENT = re.compile(r"""[^\r\n"'“”‘’`<>|,;!?()\[\]{}\\/]+\\""")
_PROSE_PUNCTUATION = ".,;:!?"
_URL_PUNCTUATION = _PROSE_PUNCTUATION + ")]}"


def _quoted_end(text, start, opening):
    closing = _QUOTES.get(opening, opening)
    end = start
    while (end := text.find(closing, end)) != -1:
        if "\n" in text[start:end] or "\r" in text[start:end]:
            return None
        following = end + len(closing)
        apostrophe = (closing in ("'", "’") and end > start and following < len(text)
                      and (text[following] in "\\/"
                           or text[end - 1].isalnum() and text[following].isalnum()))
        longer_code_run = closing[0] == "`" and (
            end > start and text[end - 1] == "`" or following < len(text) and text[following] == "`")
        if not apostrophe and not longer_code_run:
            return end
        end = following
    return None


def _windows_end(text, start):
    end = cursor = start
    while part := _PART.match(text, cursor):
        end = part.end()
        if separators := _SEPARATORS.match(text, end):
            end = cursor = separators.end()
            continue
        space = _SPACE.match(text, end)
        if not space or _FILE_SUFFIX.search(part[0]):
            break
        cursor = space.end()
        if _PROSE_WORD.match(text, cursor) and not _BACKSLASH_COMPONENT.match(text, cursor):
            break
    return end


def project_commentary_paths(text):
    """Replace only the source spans occupied by recognizable local paths."""
    output, cursor, copied = [], 0, 0
    while (match := _TOKEN.search(text, cursor)) is not None:
        start, cursor = match.span()
        if url := match["url"]:
            if not url.lower().startswith("file:"):
                continue
            end, replacement = start + len(url.rstrip(_URL_PUNCTUATION)), "[local file URL]"
        elif quote := match["quote"]:
            end = _quoted_end(text, cursor, quote)
            if end is None:
                continue
            span = text[cursor:end]
            path = span.strip()
            if not (PureWindowsPath(path).is_absolute() or PurePosixPath(path).is_absolute()):
                continue
            start = cursor + len(span) - len(span.lstrip())
            end, cursor = cursor + len(span.rstrip()), end + len(quote)
            replacement = "[path]"
        elif match["windows"]:
            end = _windows_end(text, cursor)
            cursor = end
            end = start + len(text[start:end].rstrip(_PROSE_PUNCTUATION))
            replacement = "[path]"
        else:
            path = match["posix"].rstrip(_PROSE_PUNCTUATION)
            # A single slash word can be a command or a switch.
            if "/" not in path[1:] and "." not in path:
                continue
            end, replacement = start + len(path), "[path]"
        output.extend((text[copied:start], replacement))
        copied = end
    output.append(text[copied:])
    return "".join(output)
