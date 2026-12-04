"""Resolve explicit spoken skill requests against the active profile's catalog."""

import re

from app.runtime.skills.activation import SkillActivationError, SkillActivationErrorCode


_DIRECTIVE = re.compile(
    r"^(?:(?:ok(?:ay)?|yes|sure)[\s,]+)?(?:please[\s,]+)?"
    r"(?:(?:can|could|would|will)\s+you\s+|I\s+want\s+you\s+to\s+)?"
    r"(?:please\s+)?(?:use|apply)\s+", re.IGNORECASE,
)
_INLINE = re.compile(
    r"(?<!without )(?<!not )\b(?:using|with)\s+(?=(?:the|my|your|installed)\s)", re.IGNORECASE,
)
_INQUIRY = re.compile(r"^(?:what|which|who|when|where|why|how)\b", re.IGNORECASE)
_MODIFIERS = re.compile(r"^(?:(?:the|my|your|an?)\s+)?(?P<installed>(?:already\s+)?installed\s+)?", re.IGNORECASE)
_CLAUSE_END = re.compile(r"\s+(?:to|for|and|using|with)\s+|[,;!?\n]|[.:](?=\s|$)", re.IGNORECASE)
_PREFIX = re.compile(r"^skills?\b(?:\s+(?:called|named)\b)?", re.IGNORECASE)
_SUFFIX = re.compile(r"(?:^|\s+)skills?$", re.IGNORECASE)
_SEPARATORS = re.compile(r"[\s_\-\u2010-\u2015]+")


def _spoken_name(phrase: str) -> str | None:
    modifiers = _MODIFIERS.match(phrase)
    clause = _CLAUSE_END.split(phrase[modifiers.end():], maxsplit=1)[0].strip()
    if prefix := _PREFIX.match(clause):
        name = clause[prefix.end():]
    elif suffix := _SUFFIX.search(clause):
        name = clause[:suffix.start()]
    elif modifiers["installed"]:
        name = clause
    else:
        return None
    return name.strip(" \t\"'“”‘’")


def resolve_spoken_skill(request: str, registry) -> str | None:
    """Return the exact installed name for a spoken directive, without file discovery."""
    names = set()
    if directive := _DIRECTIVE.match(request):
        name = _spoken_name(request[directive.end():])
        if name is not None:
            names.add(name)
    if not _INQUIRY.match(request):
        for modifier in _INLINE.finditer(request):
            name = _spoken_name(request[modifier.end():])
            if name:
                names.add(name)
    if not names:
        return None

    installed = tuple(skill.name for skill in registry.list()) if registry is not None else ()
    matches = set()
    for name in sorted(names - {""}):
        if name in installed:
            matches.add(name)
            continue
        key = _SEPARATORS.sub(" ", name.casefold())
        candidates = {item for item in installed if _SEPARATORS.sub(" ", item.casefold()) == key}
        if not candidates:
            raise SkillActivationError(SkillActivationErrorCode.MISSING_SKILL,
                                       "That skill is unavailable in this profile. Repeat the request with a name from Settings → Skills.")
        matches.update(candidates)
    if len(matches) == 1 and "" not in names:
        return matches.pop()
    raise SkillActivationError(SkillActivationErrorCode.INVALID_NAME,
                               "Repeat the request with the exact name of one installed skill.")
