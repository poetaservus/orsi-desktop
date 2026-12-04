"""Project local paths out of cloud tool evidence while keeping receipts local."""
from hashlib import sha256
import json
from pathlib import PurePosixPath, PureWindowsPath
import re

from app.security.commentary_paths import project_commentary_paths


_PATH_FIELDS = {"directory", "file", "filename", "cwd", "workdir", "workdir_display",
                "executable", "root", "full_name", "path"}
_PATH_START = r"(?:[A-Za-z]:[\\/]|\\\\|/(?!/))"
_PATH_IN_TEXT = re.compile(
    rf"""(?<![\w:/\\<])(?P<quote>["'])(?P<quoted>{_PATH_START}[^"'\r\n]+)(?P=quote)"""
    rf"""|(?<![\w:/\\<])(?P<bare>{_PATH_START}[^\s"'<>|,;()\[\]{{}}]*)"""
)
_URL = re.compile(r"""\b(?:https?|file)://[^\s"'<>]+""", re.IGNORECASE)
_REFERENCE = re.compile(r"^(local-path:[0-9a-f]{24})(?:[/\\](.+))?$")
_LITERAL_OUTPUT_FIELDS = {
    "filesystem.read_text": frozenset({"text"}),
    "filesystem.search": frozenset({"snippet"}),
    "skill.read_reference": frozenset({"text"}),
}
HANDOVER_FILE_HEADING = "**Artifact locations**\n"


def _path_field(key):
    return key in _PATH_FIELDS or key.endswith(("_path", "_root", "_executable", "_directory"))


def _absolute(value):
    return PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute()


def _prose_path(value):
    # A lone slash segment in prose can be an HTTP route or a switch.
    return not (value.startswith("/") and "/" not in value[1:] and "." not in value)


class ToolResultPaths:
    """References resolve only to paths observed in this conversation's evidence."""
    def __init__(self, conversation_id=""):
        self.conversation_id = conversation_id
        self._paths = {}

    def _reference(self, path):
        if PureWindowsPath(path).is_absolute():
            path = str(PureWindowsPath(path))
        identity = sha256((self.conversation_id + "\0" + path).encode()).hexdigest()[:24]
        reference = "local-path:" + identity
        self._paths[reference] = path
        return reference

    def _project(self, value, disclosed, *, key="", literal_fields=(), commentary=False):
        if isinstance(value, dict):
            capability = value.get("capability")
            source_fields = (_LITERAL_OUTPUT_FIELDS.get(capability, ())
                             if not commentary and isinstance(capability, str) else ())
            return {self._project(name, disclosed, commentary=commentary): item if name in literal_fields else
                    self._project(item, disclosed, key=name, commentary=commentary,
                                  literal_fields=source_fields if name == "output" else literal_fields)
                    for name, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._project(item, disclosed, key=key, literal_fields=literal_fields, commentary=commentary)
                    for item in value]
        if not isinstance(value, str) or not value:
            return value
        if value in disclosed:
            return value
        if HANDOVER_FILE_HEADING in value or key == "assistant_claim_excerpt":
            value = project_commentary_paths(value)
        if _path_field(key) and not any(c in value for c in "\r\n") and _absolute(value):
            return "[path]" if commentary or key == "workdir_display" else self._reference(value)
        if value.lstrip().startswith(("{", "[")):
            try:
                decoded = json.loads(value)
            except (ValueError, RecursionError):
                pass
            else:
                projected = self._project(decoded, disclosed, commentary=commentary)
                return value if projected == decoded else json.dumps(projected, ensure_ascii=False)

        if commentary:
            return project_commentary_paths(value)

        def replace(match):
            path = match["quoted"] or match["bare"]
            if path in disclosed:
                return match[0]
            if not _prose_path(path):
                return match[0]
            quote = match["quote"] or ""
            replacement = self._reference(path) if match[0] == value else "[path]"
            return quote + replacement + quote

        # Public URLs and citation fragments are not filesystem paths.
        parts, start = [], 0
        for match in _URL.finditer(value):
            parts.append(_PATH_IN_TEXT.sub(replace, value[start:match.start()]))
            parts.append("[local file URL]" if match[0].lower().startswith("file:") else match[0])
            start = match.end()
        parts.append(_PATH_IN_TEXT.sub(replace, value[start:]))
        return "".join(parts)

    def commentary(self, text):
        """Project commentary for a separate recipient with no tool or source context."""
        return self._project(text, (), commentary=True)

    def result(self, value, arguments=None):
        disclosed = {item for key, item in (arguments if isinstance(arguments, dict) else {}).items()
                     if _path_field(key) and isinstance(item, str) and _absolute(item)}
        output = value.get("output")
        if value.get("capability") == "conversation.read_turn" and isinstance(output, dict):
            # A partial JSON page cannot safely be scrubbed or re-encoded on its
            # own. The recall tool projects the whole snapshot before paging.
            checked = (output.get("local_paths_projected") is True
                       and output.get("cloud_source_screened") is True)
            if not checked:
                return self._project(self.omit_recall_page(value), disclosed)
            result = self._project({**value, "output": {k: v for k, v in output.items() if k != "text"}}, disclosed)
            result["output"]["text"] = output["text"]
            return result
        return self._project(value, disclosed)

    @staticmethod
    def omit_recall_page(result):
        output = result.get("output")
        if result.get("capability") == "conversation.read_turn" and isinstance(output, dict):
            return {**result, "output": {"turn_id": output.get("turn_id"), "source_retired": True,
                "read_hint": "Earlier recall page omitted. Read this turn again from offset zero."}}
        return result

    def retire_prior_recall(self, messages):
        # A prior run may have screened its pages with a different selected key.
        for message in messages:
            if message.get("role") == "capability" and isinstance(message.get("result"), dict):
                message["result"] = self.omit_recall_page(message["result"])

    def messages(self, messages):
        calls = {}
        projected = []
        for message in messages:
            if not isinstance(message, dict):
                projected.append(message)
                continue
            message_id = message.get("provider_message_id")
            if not isinstance(message_id, str):
                message_id = None
            proposed = message.get("capability_calls", ())
            if isinstance(proposed, (tuple, list)):
                for call in proposed:
                    if isinstance(call, dict):
                        call_id, arguments = call.get("provider_call_id"), call.get("arguments")
                    else:
                        call_id = getattr(call, "provider_call_id", None)
                        arguments = getattr(call, "arguments", None)
                    if isinstance(call_id, str):
                        calls[message_id, call_id] = arguments
            if message.get("role") == "capability" and isinstance(message.get("result"), dict):
                call_id = message.get("provider_call_id")
                arguments = calls.get((message_id, call_id)) if isinstance(call_id, str) else None
                result = self.result(message["result"], arguments)
                if result != message["result"]:
                    metadata = result.get("metadata", {})
                    if isinstance(metadata, dict) and isinstance(result.get("output"), dict):
                        result["metadata"] = {**metadata,
                            "local_path_references": "Reuse local-path: references in tool path fields. "
                                                     "For a child, append / and its relative name."}
                message = {**message, "result": result}
            elif (message.get("role") == "assistant" and isinstance(message.get("content"), str)
                    and "openai_response" not in message):
                content = message["content"]
                if content.startswith(("{\"turn_id\"", "{\"task_context_checkpoint\"")):
                    try:
                        value = json.loads(content)
                    except (ValueError, RecursionError):
                        projected.append(message)
                        continue
                    if isinstance(value.get("receipts"), list) or isinstance(value.get("settled_receipts"), list):
                        message = {**message, "content": json.dumps(self.result(value), ensure_ascii=False,
                            separators=(",", ":"))}
                elif HANDOVER_FILE_HEADING in content:
                    # Completion handovers show local paths in chat; cloud history still projects them.
                    message = {**message, "content": self._project(content, ())}
            projected.append(message)
        return projected

    def arguments(self, arguments):
        """Resolve a previously observed reference before normal authorization."""
        return {key: self._argument(value) if _path_field(key) and isinstance(value, str) else value
                for key, value in arguments.items()}

    def _argument(self, value):
        match = _REFERENCE.fullmatch(value)
        if match is None or match[1] not in self._paths:
            return value
        base = self._paths[match[1]]
        if match[2] is None:
            return base
        path_type = PureWindowsPath if PureWindowsPath(base).is_absolute() else PurePosixPath
        child = path_type(match[2])
        if child.anchor or ".." in child.parts:
            return value
        return str(path_type(base) / child)
