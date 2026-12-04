"""Receipt-based input changes for repeated commands; no execution or storage.

An identical command can check a new source revision. Rereads, elapsed time,
no-op writes and changes outside its directory cannot authorize a replay.
Rebuild this small index from original settled receipts after restart.
"""
import os
from bisect import bisect_right
from pathlib import Path, PureWindowsPath
import re

from app.agent.feedback import call_fingerprint
from app.capabilities.contracts import CapabilityArgumentError

_UNKNOWN = object()
_REPLAY_PATH_FIELDS = {
    "filesystem.write_text": ("path",), "filesystem.edit_text": ("path",),
    "filesystem.copy": ("source_path", "destination_path"), "filesystem.move": ("source_path", "destination_path"),
    "filesystem.mkdir": ("path",), "filesystem.trash": ("path",),
    "project.verify": ("project_path", "executable"),
    "shell.run": ("workdir",),
}
TRACKED_EFFECTS = frozenset(_REPLAY_PATH_FIELDS)


def replay_fingerprint(call, registry):
    """Normalize reviewed equivalents for suppression only. Approval still uses the exact call."""
    fields = _REPLAY_PATH_FIELDS.get(call.capability)
    if fields is None:
        return call_fingerprint(call)
    try:
        arguments = registry.resolve(call.capability).validate_arguments(call.arguments).model_dump(mode="json")
    except CapabilityArgumentError:
        return call_fingerprint(call)
    for key in fields:
        value = arguments.get(key)
        if isinstance(value, str):
            path = PureWindowsPath(value)
            if path.is_absolute() and path.drive.endswith(":") and ".." not in path.parts:
                arguments[key] = str(path).lower()
    return call_fingerprint(call.model_copy(update={"arguments": arguments}))


def is_shell_observation(call):
    return call.capability == "shell.run" and call.arguments.get("action", "run") in ("status", "list")


def _path(value):
    if not isinstance(value, str) or not Path(value).is_absolute():
        return None
    return os.path.normcase(os.path.normpath(value))


def _inside(path, root):
    return Path(path).is_relative_to(Path(root))


class CommandReplayGuard:
    def __init__(self):
        self.sources = {}
        self.changes = []
        self.commands = {}
        self._history = {}
        self._revision = 0

    def _update(self, raw_path, after, *, changed=False, before_hint=_UNKNOWN):
        path = _path(raw_path)
        if path is None:
            return
        before = self.sources.get(path, before_hint)
        if path not in self.sources or self.sources[path] != after:
            self._revision += 1
            self._history.setdefault(path, []).append((self._revision, after))
        self.sources[path] = after
        if changed and before != after:
            self.changes.append((path, before, after))

    def may_repeat(self, call, *, fingerprint=None):
        previous = self.commands.get(fingerprint or call_fingerprint(call))
        if previous is None:
            return False
        root, position, revision = previous
        first = {}
        for path, before, _ in self.changes[position:]:
            if _inside(path, root):
                first.setdefault(path, before)
        for path, before in first.items():
            history = self._history[path]
            index = bisect_right(history, revision, key=lambda item: item[0]) - 1
            baseline = history[index][1] if index >= 0 else before
            if self.sources[path] != baseline:
                return True
        return False

    def observe(self, call, result, *, fingerprint=None):
        if not result.success or not isinstance(result.output, dict):
            return
        output, name = result.output, call.capability
        sha = output.get("sha256")
        hashed = isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha) is not None
        if name == "filesystem.read_text" and hashed:
            # A read establishes a baseline. It cannot prove that a command's
            # own side effects were a separate, intentional source mutation.
            self._update(output.get("path"), sha)
        elif name in {"filesystem.write_text", "filesystem.edit_text"} and hashed:
            path = _path(output.get("path"))
            created = output.get("operation") == "created"
            known = path in self.sources
            edited = name == "filesystem.edit_text" and output.get("replacements", 0) > 0
            self._update(output.get("path"), sha, changed=known or created or edited,
                before_hint=None if created else _UNKNOWN)
        elif name in {"filesystem.copy", "filesystem.move"} and hashed:
            if name == "filesystem.move":
                self._update(output.get("source_path"), None, changed=True, before_hint=sha)
            destination = output.get("destination_path")
            created = output.get("operation") == "created"
            self._update(destination, sha, changed=created or _path(destination) in self.sources,
                before_hint=None if created else _UNKNOWN)
        elif name == "filesystem.mkdir" and output.get("created") is True:
            self._update(output.get("path"), "directory", changed=True, before_hint=None)
        elif name == "filesystem.trash" and output.get("trashed") is True:
            path = _path(output.get("path"))
            if path is not None and output.get("type") == "directory":
                for child in tuple(self.sources):
                    if _inside(child, path):
                        self._update(child, None, changed=True)
            self._update(output.get("path"), None, changed=True,
                before_hint=sha if hashed else "directory")

        root = None
        if name == "project.verify" and output.get("stop_reason") is None and output.get("owned_processes_released") is True:
            root = _path(output.get("project_path"))
        elif name == "project.inspect" and output.get("inspection_complete") is True and output.get("owned_processes_released") is True:
            root = _path(output.get("project_path"))
        elif (name == "shell.run" and call.arguments.get("action", "run") == "run"
                and not call.arguments.get("background", False) and output.get("command_completed") is True
                and output.get("owned_processes_released") is True):
            root = _path(output.get("workdir"))
        if root is not None:
            # Store a revision cursor, not a copy of every observed file for
            # every command. Space grows with receipts, not commands * files.
            self.commands[fingerprint or call_fingerprint(call)] = (root, len(self.changes), self._revision)
        elif name in {"project.verify", "project.inspect", "shell.run"} and not is_shell_observation(call):
            self.commands.pop(fingerprint or call_fingerprint(call), None)
