"""Build private classification views of commentary without changing its wording."""
from html import unescape
import re
from string import punctuation
from unicodedata import category, normalize


_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
_FENCE = re.compile(r"^[ \t]*(?:>[ \t]*)*(?P<marker>`{3,}|~{3,})(?P<info>[^\r\n]*)")
_QUOTE_PREFIX = re.compile(r"^[ \t]*(?:>[ \t]*)+")
_MARKUP_ESCAPE = re.compile(rf"\\([{re.escape(punctuation)}])")
_DELIMITERS = re.compile(r"`+|\*+|_+|~+")


def _fence_bodies(text):
    marker, lines = "", []
    for line in text.splitlines(keepends=True):
        fence = _FENCE.match(line)
        if not marker and fence:
            marker = fence["marker"]
        elif marker:
            if (fence and fence["marker"][0] == marker[0] and len(fence["marker"]) >= len(marker)
                    and not fence["info"].strip()):
                yield "".join(lines)
                marker, lines = "", []
            else:
                lines.append(_QUOTE_PREFIX.sub("", line))
    if marker:
        yield "".join(lines)


def _unformat_line(line):
    matches = tuple(_DELIMITERS.finditer(line))
    pending, paired = {}, set()
    for match in matches:
        start, end = match.span()
        marker = match[0]
        left = line[start - 1] if start else " "
        right = line[end] if end < len(line) else " "
        if marker[0] == "`":
            opens = closes = True
        elif marker in ("*", "**", "***", "_", "__", "___", "~~"):
            # Underscores inside words belong to identifiers such as api_key.
            opens = not right.isspace() and (marker[0] != "_" or not left.isalnum())
            closes = not left.isspace() and (marker[0] != "_" or not right.isalnum())
        else:
            continue
        if closes and marker in pending:
            paired.update((pending.pop(marker), start))
        elif opens:
            pending[marker] = start

    pieces, start = [], 0
    for match in matches:
        if match.start() in paired:
            pieces.append(line[start:match.start()])
            start = match.end()
    pieces.append(line[start:])
    return "".join(pieces)


def unformat_commentary(text):
    text = _MARKUP_ESCAPE.sub(r"\1", text)
    return "".join(_unformat_line(line) for line in text.splitlines(keepends=True))


def commentary_views(text):
    """Yield original, canonical, and fenced views for screening only."""
    canonical = normalize("NFKC", unescape(text)).translate(_QUOTES)
    canonical = "".join(char for char in canonical if category(char) != "Cf")
    yield text
    yield from _fence_bodies(text)
    if canonical != text:
        yield canonical
        yield from _fence_bodies(canonical)
    plain = unformat_commentary(canonical)
    if plain != canonical:
        yield plain
