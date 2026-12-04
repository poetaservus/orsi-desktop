"""Bound interleaved reads that return no new evidence, within the root run."""
from hashlib import sha256
import json
import os

from app.agent.feedback import call_fingerprint


class ReadProgress:
    def __init__(self, repeat_limit):
        self.limit = repeat_limit
        self.seen = set()
        self.repeats = 0
        self.revisions = {}

    def observe(self, call, result, *, is_read):
        output = result.output if isinstance(result.output, dict) else {}
        path, revision = output.get("path"), output.get("sha256") or output.get("revision")
        if result.success and isinstance(path, str) and isinstance(revision, str):
            path = os.path.normcase(os.path.normpath(path))
            previous = self.revisions.get(path)
            self.revisions[path] = revision
            if not is_read and (previous is not None and previous != revision or
                                output.get("operation") == "created" and previous is None):
                self.seen.clear()
                self.repeats = 0
        if not is_read:
            return False
        # Exclude receipt timing/IDs; capability output (including page/revision)
        # is evidence. A failed read contributes its fixed error code, not prose.
        evidence = output if result.success else {"error": result.error.code.value if result.error else "failed"}
        if result.success and call.capability == "shell.run" and call.arguments.get("action", "run") in ("status", "list"):
            remaining = output.get("expires_in_seconds")
            if (call.arguments.get("action") == "status" and output.get("running") is True
                    and output.get("background_processes_retained") is True
                    and type(remaining) is int and remaining > 0):
                # Waiting on owned, deadline-bounded live work is not a replay
                # or proof of progress. Do not renew any task/read budgets.
                return False
            # Session lifetime ticks are not new evidence. Actual output,
            # lifecycle transitions and different owned sessions remain visible.
            evidence = {key: value for key, value in output.items() if key != "expires_in_seconds"}
            if isinstance(evidence.get("sessions"), list):
                evidence["sessions"] = [{key: value for key, value in session.items() if key != "expires_in_seconds"}
                    if isinstance(session, dict) else session for session in evidence["sessions"]]
        encoded = json.dumps(evidence, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        identity = (call_fingerprint(call), sha256(encoded.encode("utf-8")).digest())
        if identity in self.seen:
            self.repeats += 1
        else:
            self.seen.add(identity)
            self.repeats = 0
        return self.repeats >= self.limit
