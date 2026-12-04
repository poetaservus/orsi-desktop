"""Guard common credential locations and recognizable secrets at network boundaries."""
import json
from pathlib import PureWindowsPath
import re

from app.security.commentary_text import commentary_views, unformat_commentary


_PRIVATE_DIRECTORIES = {
    ".aws", ".azure", ".ssh", ".gnupg", ".kube", ".docker", ".oci", ".codex",
    ".git", ".config/gcloud", ".config/gh", ".config/azure", ".config/op",
}
_PRIVATE_NAMES = {
    ".env", ".netrc", "_netrc", ".npmrc", ".pypirc", "pip.ini", "pip.conf",
    ".git-credentials", "credentials", "credentials.json", "auth.json",
    "application_default_credentials.json", "login data", "login data for account",
    "cookies", "local state", "web data", "logins.json", "key4.db",
    "id_rsa", "id_ed25519", "id_ecdsa",
}
_PRIVATE_SUFFIXES = {".key", ".pfx", ".p12", ".kdbx"}
_SECRET = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(?:sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{24,}|AKIA[A-Z0-9]{16}"
    r"|gh[pousr]_[A-Za-z0-9_]{30,}|github_pat_[A-Za-z0-9_]{30,})\b"
)
_LABEL = (r"[\w-]*(?:api[_-]?key|client[_-]?secret|access[_-]?token|"
          r"refresh[_-]?token|secret_access_key|password)")
_SECRET_FIELD = re.compile(_LABEL, re.IGNORECASE)
_ASSIGNMENT = re.compile(
    rf"""^[ \t]*(?:(?:export|set)[ \t]+|\$env:)?["']?{_LABEL}["']?[ \t]*[:=][ \t]*"""
    r"""(?:"([^"\r\n]+)"|'([^'\r\n]+)'|([^\s"',;{}<>]+))"""
    r"""[ \t]*(?=[#;,]|\r?$)""", re.IGNORECASE | re.MULTILINE,
)
_INLINE_ASSIGNMENT = re.compile(
    rf"""(?<![\w.-])["']?{_LABEL}["']?[ \t]*(?P<operator>[:=])[ \t]*"""
    r"""(?:"(?P<double>[^"\r\n]+)"|'(?P<single>[^'\r\n]+)'|(?P<bare>[^\s"'=,;{}`<>\)]+))""",
    re.IGNORECASE,
)
_BEARER = re.compile(
    r"\b(?P<header>authorization\s*:\s*)?bearer\s+"
    r"(?P<token>[A-Za-z0-9._~+/-]+={0,2})(?![\w._~+/=-])",
    re.IGNORECASE,
)
_COMMENTARY_OPENAI_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b", re.IGNORECASE)
_PLACEHOLDERS = {"redacted", "[redacted]", "placeholder", "changeme", "your-api-key", "your_api_key",
                 "your_token_here", "********"}
_PLACEHOLDER_NAME = r"(?:your[ _-])?(?:api[ _-]?key|client[ _-]?secret|(?:access|refresh)[ _-]?token|token|password)"
_COMMENTARY_PLACEHOLDER = re.compile(rf"\*+|<{_PLACEHOLDER_NAME}>|\[{_PLACEHOLDER_NAME}\]")


def _assigned_secret(candidate, *, commentary=False):
    if commentary:
        candidate = unformat_commentary(candidate)
    candidate = candidate.strip().casefold()
    return (len(candidate) >= 8 and candidate not in _PLACEHOLDERS
            and not (commentary and _COMMENTARY_PLACEHOLDER.fullmatch(candidate))
            and not candidate.startswith(("$", "os.environ", "os.getenv(", "process.env")))


def _commentary_credential(text):
    if _COMMENTARY_OPENAI_KEY.search(text):
        return True
    for match in _BEARER.finditer(text):
        token = match["token"].rstrip(".")
        if _assigned_secret(token, commentary=True) and (match["header"] or len(token) >= 16 or not token.isalpha()):
            return True
    for match in _INLINE_ASSIGNMENT.finditer(text):
        bare = match["bare"]
        value = bare.rstrip(".)!?") if bare else match["double"] or match["single"]
        # A colon followed by an ordinary word in prose can be a description.
        if bare and match["operator"] == ":" and value.isalpha():
            continue
        if _assigned_secret(value, commentary=True):
            return True
    return False


def credential_path(path):
    parts = tuple(part.casefold().rstrip(" .") for part in PureWindowsPath(path).parts)
    if not parts:
        return False
    name = parts[-1]
    return (
        any(part in _PRIVATE_DIRECTORIES for part in parts)
        or any("/".join(parts[i:i + 2]) in _PRIVATE_DIRECTORIES for i in range(len(parts) - 1))
        or name in _PRIVATE_NAMES
        or (name.startswith(".env.") and name.rsplit(".", 1)[-1] not in {"example", "sample", "template", "dist"})
        or PureWindowsPath(name).suffix in _PRIVATE_SUFFIXES
        or bool(re.fullmatch(r"(?:credentials|service[-_]account)(?:[-_][\w-]+)?\.(?:json|txt|ini|ya?ml)", name))
    )


def contains_credential(value, *, active_key="", exact_substring=False, commentary=False):
    """Check text and structured payloads without logging or retaining any match."""
    pending = [value]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if any(_SECRET_FIELD.fullmatch(key) and _assigned_secret(item, commentary=commentary)
                   for key, item in value.items() if isinstance(key, str) and isinstance(item, str)):
                return True
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
        elif isinstance(value, str):
            for view in commentary_views(value) if commentary else (value,):
                if active_key and (active_key == view.strip()
                        or (exact_substring or len(active_key) >= 8) and active_key in view):
                    return True
                if _SECRET.search(view) or any(
                        _assigned_secret(m[1] or m[2] or m[3], commentary=commentary)
                        for m in _ASSIGNMENT.finditer(view)):
                    return True
                if commentary and _commentary_credential(view):
                    return True
                # Keep duplicate JSON fields in the commentary view so a later
                # field cannot hide an earlier value in the serialized text.
                if view.lstrip().startswith(("{", "[")):
                    try:
                        pairs = _keep_json_fields if commentary else None
                        pending.append(json.loads(view, object_pairs_hook=pairs))
                    except (ValueError, RecursionError):
                        pass
    return False


def _keep_json_fields(pairs):
    return [{key: item} for key, item in pairs]
