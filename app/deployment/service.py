"""Freeze, approve, revalidate and apply bounded deployment plans."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import stat
from threading import RLock
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4
from zipfile import ZipFile

from app.deployment.ftps import DeploymentError, connect, digest, verify_https
from app.deployment.profiles import MAX_BYTES, MAX_FILES, canonical, relative_path
from app.runtime.activity import report_activity
from app.runtime.cancellation import TaskCancelled
from app.vault import files
from app.vault.types import VaultError


_EXCLUDED = {"node_modules", "venv", "env", "virtualenv", "cache", "caches", "__pycache__",
             "runtime", "state", "orsi-profile", "config", "credentials", "secrets", "tests",
             "package.json", "package-lock.json", "pyproject.toml", "requirements.txt",
             "dockerfile", "compose.yaml", "compose.yml", "id_rsa", "id_ed25519",
             "web.config", "wp-config.php", "appsettings.json", "auth.json"}
_PRIVATE_SUFFIXES = {".pem", ".key", ".pfx", ".p12", ".ppk", ".kdbx", ".sqlite", ".db",
                     ".log", ".bak", ".swp", ".map", ".ini", ".toml",
                     ".zip", ".7z", ".rar", ".tar", ".tgz", ".gz"}
_SERVER_EXTENSIONS = {"php", "php3", "php4", "php5", "php7", "php8", "phtml", "phar", "cgi", "pl",
                      "asp", "aspx", "jsp", "py", "rb", "sh", "cmd", "bat", "ps1", "exe", "dll"}


def excluded(name):
    lower = name.casefold()
    return ((lower.startswith(".") and lower != ".well-known") or lower in _EXCLUDED
            or lower.startswith(("_orsi_upload_", "credential", "secret", "password", "venv", "env."))
            or Path(lower).suffix in _PRIVATE_SUFFIXES
            or bool(_SERVER_EXTENSIONS.intersection(lower.split(".")[1:])))


def local_manifest(root, cancellation):
    result, aliases = {}, set()
    pending = [root]
    total = seen = 0
    try:
        files.ordinary(root)
        while pending:
            cancellation.raise_if_cancelled()
            directory = pending.pop()
            files.ordinary(directory)
            with os.scandir(directory) as entries:
                for entry in entries:
                    cancellation.raise_if_cancelled()
                    seen += 1
                    if seen > 4096:
                        raise DeploymentError("The build directory exceeds the deployment inventory limit.")
                    if excluded(entry.name):
                        continue
                    path = Path(entry.path)
                    relative = relative_path(path.relative_to(root).as_posix())
                    alias = relative.casefold()
                    if alias in aliases:
                        raise DeploymentError("The build contains ambiguous case-insensitive names.")
                    aliases.add(alias)
                    info = entry.stat(follow_symlinks=False)
                    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                        raise DeploymentError("The build contains a symlink or junction.")
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(path)
                        continue
                    if not stat.S_ISREG(info.st_mode):
                        raise DeploymentError("The build contains a non-regular file.")
                    if len(result) >= MAX_FILES or info.st_size > MAX_BYTES - total:
                        raise DeploymentError("The build exceeds 256 files or 64 MiB.")
                    if os.name == "nt":
                        from app.execution.windows_filesystem import pinned_parent, open_file_snapshot
                        with pinned_parent(path, cancellation), open_file_snapshot(path, MAX_BYTES - total, cancellation) as (stream, _):
                            if os.fstat(stream.fileno()).st_nlink != 1:
                                raise DeploymentError("The build contains a hard-linked file.")
                            content = stream.read(MAX_BYTES - total + 1)
                    else:
                        with files.snapshot(path, MAX_BYTES - total) as stream:
                            before = os.fstat(stream.fileno())
                            content = stream.read(MAX_BYTES - total + 1)
                            if before.st_nlink != 1 or before != os.fstat(stream.fileno()):
                                raise DeploymentError("A local file changed while preparing the deployment.")
                    total += len(content)
                    if total > MAX_BYTES:
                        raise DeploymentError("The build exceeds the 64 MiB limit.")
                    result[relative] = content
    except (OSError, ValueError):
        raise DeploymentError("The configured build is unavailable or contains an unsafe path.") from None
    if not result:
        raise DeploymentError("The build contains no deployable files.")
    return result


@dataclass(frozen=True)
class Plan:
    operation: str
    profile: str
    target: str
    configuration: str
    delete: bool
    before: dict
    after: dict
    base_attempt: str | None
    directories: tuple[str, ...]

    @property
    def identity(self):
        return sha256(canonical(self.__dict__)).hexdigest()

    def changes(self):
        return {path: "delete" if value is None else "create" if self.before[path] is None else "update"
                for path, value in sorted(self.after.items()) if value != self.before[path]}


class DeploymentService:
    def __init__(self, root, store, *, transport=connect, public_check=verify_https, desktop=None):
        self.workspace = root / "workspace"
        self.desktop = Path.home() / "Desktop" if desktop is None else desktop
        self.store = store
        self.configured = bool(store.names())
        self.transport = transport
        self.public_check = public_check
        self._plans = OrderedDict()
        self._lock = RLock()

    def profile(self, name):
        if name not in self.store.names():
            raise DeploymentError("No deployment profile with that name is configured. Use deploy.status to list profiles.")
        return self.store.profile(name)

    def source(self, profile):
        parts = profile.source.split("/")
        if any(excluded(part) for part in parts):
            raise DeploymentError("The configured build points into an excluded directory.")
        base = self.desktop if profile.source_scope == "desktop" else self.workspace
        source = base.joinpath(*parts)
        if any(source.is_relative_to(root) or root.is_relative_to(source)
               for root in self.store.session.protected_roots):
            raise DeploymentError("The build overlaps protected profile storage.")
        return source

    def configure(self, profile, username, password, *, website_login=None):
        with self._lock:
            source = self.source(profile)
            try:
                files.ordinary(source)
                if not source.is_dir():
                    raise ValueError()
            except (OSError, ValueError, VaultError):
                raise DeploymentError("Choose an existing website folder without links.") from None
            self.store.configure(profile, username, password, website_login=website_login)
            self.configured = True

    def configuration(self, profile):
        return self._fingerprint(profile)

    def _scope(self, profile):
        return self._fingerprint(profile, {"backup", "allow_delete", "public_url"})

    def _fingerprint(self, profile, exclude=()):
        # Workspace was the original implicit source scope.
        exclude = set(exclude)
        if profile.source_scope == "workspace":
            exclude.add("source_scope")
        target = profile.model_dump(mode="json", exclude=exclude)
        return sha256(canonical([target, self.store.account(profile)])).hexdigest()

    def state(self, profile):
        state = self.store.state(profile)
        if state.get("scope") != self._scope(profile):
            return {}
        if state.get("managed") == "previous_managed":
            attempt = state.get("attempt", {})
            state["managed"] = attempt.get("previous_managed", {})
            attempt["restored"] = True
        return state

    def _remote(self, profile, cancellation):
        login = self.store.login(profile)
        return self.transport(profile, login, cancellation)

    @staticmethod
    def _read(remote, paths, progress):
        files, remaining = {}, MAX_BYTES
        for index, path in enumerate(sorted(paths), 1):
            content = remote.read(path, remaining)
            files[path] = content
            if content is not None:
                remaining -= len(content)
            progress(index)
        return files

    @staticmethod
    def _file_progress(context, label, total):
        report_activity(context.activity_observer, f"{label} 0 of {total} website files…")
        last = monotonic()

        def update(count):
            nonlocal last
            now = monotonic()
            if count == total or now - last >= 1:
                report_activity(context.activity_observer, f"{label} {count} of {total} website files…")
                last = now

        return update

    def _backup_contents(self, profile, attempt):
        expected = {path: attempt["before"][path] for path in attempt["changed"]
                    if attempt["before"][path] is not None}
        with ZipFile(BytesIO(self.store.backup(profile))) as archive:
            if sorted(archive.namelist()) != sorted(expected):
                raise DeploymentError("The rollback snapshot does not match its manifest.")
            files = {path: archive.read(path) for path in expected}
        if any(digest(data) != expected[path] for path, data in files.items()):
            raise DeploymentError("The rollback snapshot failed checksum verification.")
        return files

    def _desired(self, profile, state, operation, delete, cancellation):
        attempt = state.get("attempt")
        if operation == "rollback":
            if not attempt or not attempt["backup"]:
                raise DeploymentError("There is no verified rollback snapshot for this deployment target.")
            backup = self._backup_contents(profile, attempt)
            contents = {path: backup.get(path) for path in attempt["changed"]}
        else:
            if delete and not profile.allow_delete:
                raise DeploymentError("This profile does not allow deletion.")
            contents = local_manifest(self.source(profile), cancellation)
            if delete:
                contents.update(dict.fromkeys(state.get("managed", {}).keys() - contents.keys()))
        if len(contents) > MAX_FILES:
            raise DeploymentError("The deployment plan exceeds 256 targeted files.")
        if operation == "publish" and len((state.get("managed", {}).keys() | contents.keys()) -
                                          {path for path, data in contents.items() if data is None}) > MAX_FILES:
            raise DeploymentError("This profile already tracks too many files. Review a deletion-inclusive preview to free managed entries.")
        return contents

    def _prepare(self, profile, state, remote, operation, delete, contents, context):
        attempt = state.get("attempt")
        previous = self._read(remote, contents, self._file_progress(context, "Compared", len(contents)))
        before = {path: digest(data) for path, data in previous.items()}
        after = {path: digest(data) for path, data in contents.items()}
        if operation == "rollback":
            if any(value not in (attempt["before"][path], attempt["after"][path])
                   for path, value in before.items()):
                raise DeploymentError("A rollback target changed independently. Inspect the live files before recovery.")
            if any(value is None and before[path] is not None for path, value in after.items()) and not (
                delete and profile.allow_delete
            ):
                raise DeploymentError("Rollback would remove files. Enable deletion in the profile and request a deletion-inclusive rollback preview.")
        elif delete and any(after[path] is None and value not in (None, state["managed"][path])
                            for path, value in before.items()):
            raise DeploymentError("A previously deployed file changed independently. Its deletion was refused.")
        directories = set()
        for path, value in after.items():
            if value is not None and before[path] is None:
                directories.update(remote.missing_directories(path))
        # Keep the exact full approval preview within the trusted panel's limit.
        if sum(len(path) + 20 for path in (*directories, *after)) > 60_000:
            raise DeploymentError("The planned paths exceed the approval preview limit.")
        plan = Plan(operation, profile.name, profile.target, self.configuration(profile), delete, before, after,
                    attempt["id"] if operation == "rollback" else None, tuple(sorted(directories)))
        return plan

    def preview(self, name, operation, delete, context):
        with self._lock:
            profile = self.profile(name)
            state = self.state(profile)
            report_activity(context.activity_observer, "Preparing website files…")
            contents = self._desired(profile, state, operation, delete, context.cancellation)
            report_activity(context.activity_observer, "Connecting to the website host over FTPS…")
            with self._remote(profile, context.cancellation) as remote:
                plan = self._prepare(profile, state, remote, operation, delete, contents, context)
            key = (context.session_id, plan.identity)
            self._plans[key] = plan
            self._plans.move_to_end(key)
            if len(self._plans) > 16:
                self._plans.popitem(last=False)
            changes = plan.changes()
            return {"profile": name, "target": plan.target, "operation": operation, "dry_run": True,
                    "plan_id": plan.identity, "counts": self._counts(changes, len(plan.after)),
                    "changes_sample": dict(list(changes.items())[:20]), "directories_to_create": len(plan.directories),
                    "backup_policy": profile.backup}

    @staticmethod
    def _counts(changes, total):
        return {**{kind: sum(value == kind for value in changes.values())
                   for kind in ("create", "update", "delete")}, "unchanged": total - len(changes)}

    def plan(self, name, identity, operation, context):
        with self._lock:
            plan = self._plans.get((context.session_id, identity))
            profile = self.profile(name)
            if (plan is None or (plan.profile, plan.operation, plan.configuration) !=
                    (name, operation, self.configuration(profile))):
                raise DeploymentError("Run deploy.preview for this profile and operation again.")
            return plan, profile

    def approval(self, name, identity, operation, context):
        plan, profile = self.plan(name, identity, operation, context)
        changes = plan.changes()
        lines = [f"{operation.capitalize()} {name} on {plan.target}",
                 f"Plan SHA-256 {plan.identity}", f"Backup policy {profile.backup}"]
        lines.extend(f"CREATE DIRECTORY  {path}" for path in plan.directories)
        lines.extend(f"{verb.upper()}  {path}" for path, verb in changes.items())
        if not changes:
            lines.append("No remote changes.")
        return "\n".join(lines), plan.identity

    def apply(self, name, identity, operation, context):
        with self._lock:
            plan, profile = self.plan(name, identity, operation, context)
            if context.authorized_resource_identity != plan.identity or context.authorized_resource != str(self.source(profile)):
                raise DeploymentError("This deployment plan needs explicit approval.")
            self._plans.pop((context.session_id, identity))
            cancellation = context.cancellation
            state = self.state(profile)
            changes = plan.changes()
            receipt = {"id": uuid4().hex, "plan_sha256": plan.identity, "profile": name, "target": plan.target,
                       "operation": operation, "timestamp": datetime.now(timezone.utc).isoformat(),
                       "counts": self._counts(changes, len(plan.after)), "files_verified": 0,
                       "files_compared_in_preview": len(plan.after), "backup": False,
                       "https": "not_checked", "served_build": "not_checked", "status": "interrupted"}
            started = False
            settled = False
            try:
                report_activity(context.activity_observer, "Checking the approved website files…")
                contents = self._desired(profile, state, operation, plan.delete, cancellation)
                if ({path: digest(data) for path, data in contents.items()} != plan.after
                        or (operation == "rollback" and state["attempt"]["id"] != plan.base_attempt)):
                    raise DeploymentError("The approved build or rollback snapshot changed. Run a new preview and approve it again.")
                if changes:
                    try:
                        report_activity(context.activity_observer, "Connecting to the website host over FTPS…")
                        with self._remote(profile, cancellation) as remote:
                            previous = self._recheck_changes(remote, plan, changes, context)
                            cancellation.raise_if_cancelled()
                            if profile.backup == "required":
                                report_activity(context.activity_observer, "Saving and checking the encrypted website backup…")
                            state = self._checkpoint(profile, state, plan, changes, previous, receipt)
                            started = True
                            progress = self._file_progress(context, "Verified changes to", len(changes))
                            for path in changes:
                                remote.replace(path, contents[path], plan.before[path], MAX_BYTES, plan.directories)
                                receipt["files_verified"] += 1
                                progress(receipt["files_verified"])
                    except DeploymentError:
                        if not started or not self._matches_after_reconnect(profile, plan, context):
                            raise
                        receipt["files_verified"] = len(changes)
                        receipt["ftps_recovered"] = True
                receipt["status"] = "verified" if changes else "no_changes"
                if operation == "rollback":
                    key = "restore_managed" if started else "previous_managed"
                    state["managed"] = state["attempt"][key]
                    if not started:
                        state["attempt"]["restored"] = True
                elif operation == "publish":
                    state["managed"] = {**state.get("managed", {}), **plan.after}
                    state["managed"] = {path: value for path, value in state["managed"].items() if value is not None}
                settled = True
                try:
                    receipt.update(self._verify_website(profile, context, contents))
                except DeploymentError:
                    receipt["https"] = "failed"
                    raise
                self._record(profile, state, receipt)
                return receipt
            except TaskCancelled:
                if started or settled:
                    receipt["error"] = ("Cancelled after FTPS finished." if settled
                                        else "Cancelled after remote changes may have started.")
                    self._record(profile, state, receipt)
                raise
            except DeploymentError as exc:
                if not settled:
                    receipt["status"] = "partial_or_unverified" if started else "failed"
                receipt["error"] = str(exc)
                self._record(profile, state, receipt)
                if settled and receipt["https"] == "failed":
                    raise DeploymentError(f"FTPS finished. {receipt['files_verified']} changes were verified. HTTPS check failed. {exc}") from None
                if started and not settled:
                    raise DeploymentError(f"Deployment may be partial. {receipt['files_verified']} changes were verified. {exc}") from None
                raise

    def _recheck_changes(self, remote, plan, changes, context):
        progress = self._file_progress(context, "Rechecked", len(changes))
        previous = self._read(remote, changes, progress)
        directories = set()
        for path, action in changes.items():
            if action == "create":
                directories.update(remote.missing_directories(path))
        if (any(digest(data) != plan.before[path] for path, data in previous.items())
                or directories != set(plan.directories)):
            raise DeploymentError("The approved remote targets changed. Run a new preview and approve it again.")
        return previous

    def _matches_after_reconnect(self, profile, plan, context):
        # A write can succeed before its response or readback fails. Never replay
        # a mutation. Require the entire approved manifest on a new connection.
        context.cancellation.raise_if_cancelled()
        report_activity(context.activity_observer, "Reconnecting to check which website files landed…")
        try:
            with self._remote(profile, context.cancellation) as remote:
                remote.probe()
                progress = self._file_progress(context, "Reconciled", len(plan.after))
                found = self._read(remote, plan.after, progress)
            return {path: digest(content) for path, content in found.items()} == plan.after
        except DeploymentError:
            return False

    def _checkpoint(self, profile, state, plan, changes, previous, receipt):
        prior_managed = state.get("managed", {})
        restore_managed = state["attempt"]["previous_managed"] if plan.operation == "rollback" else None
        attempt = {"id": receipt["id"], "before": plan.before, "after": plan.after,
                   "changed": list(changes), "backup": profile.backup == "required",
                   "previous_managed": prior_managed, "restore_managed": restore_managed}
        updated = {**state, "attempt": attempt}
        if attempt["backup"]:
            buffer = BytesIO()
            with ZipFile(buffer, "w") as archive:
                for path in changes:
                    if previous[path] is not None:
                        archive.writestr(path, previous[path])
            receipt["backup"] = True
            try:
                self._record(profile, updated, receipt, buffer.getvalue())
                state.update(updated)
                self._backup_contents(profile, attempt)
            except Exception:
                attempt["backup"] = False
                receipt["backup"] = False
                raise DeploymentError("The required encrypted backup could not be saved and verified. No remote writes were attempted.") from None
        else:
            self._record(profile, updated, receipt)
        return updated

    def _record(self, profile, state, receipt, backup=None):
        recent = [item for item in state.get("recent", []) if item["id"] != receipt["id"]]
        updated = {**state, "scope": self._scope(profile), "recent": [receipt.copy(), *recent[:7]]}
        try:
            self.store.save(profile, updated, backup)
        except Exception:
            raise DeploymentError("The deployment receipt could not be saved securely. Inspect the remote files before retrying.") from None
        state.update(updated)

    def verify(self, name, context):
        with self._lock:
            profile = self.profile(name)
            state = self.state(profile)
            attempt = state.get("attempt")
            receipt = next((item for item in state.get("recent", []) if attempt and item["id"] == attempt["id"]), None)
            partial = (receipt is not None and not attempt.get("restored")
                       and receipt["status"] in {"interrupted", "partial_or_unverified"})
            expected = attempt["after"] if partial else state.get("managed", {})
            report_activity(context.activity_observer, "Connecting to the website host over FTPS…")
            with self._remote(profile, context.cancellation) as remote:
                remote.probe()
                contents = self._read(remote, expected, self._file_progress(context, "Checked", len(expected)))
            found = {path: digest(content) for path, content in contents.items()}
            if not partial and found != expected:
                raise DeploymentError("The live files differ from the last verified deployment manifest.")
            result = {"files_verified": sum(value == expected[path] for path, value in found.items())}
            if partial:
                previous = sum(value != expected[path] and value == attempt["before"][path]
                               for path, value in found.items())
                result.update(manifest_status="matches_unsettled_attempt" if found == expected else "partial_or_changed",
                              files_checked=len(found), paths_matching_previous=previous,
                              unexpected_paths=len(found) - result["files_verified"] - previous)
            return {"profile": name, "target": profile.target, "connection": "verified",
                    **result, **self._verify_website(profile, context,
                                                   {path: data for path, data in contents.items()
                                                    if found[path] == expected[path]})}

    def _verify_website(self, profile, context, contents):
        context.cancellation.raise_if_cancelled()
        if not profile.public_url:
            return {"https": "not_configured", "served_build": "not_checked"}
        report_activity(context.activity_observer, "Checking the public HTTPS page…")
        path = urlsplit(profile.public_url).path.lstrip("/")
        content = contents.get(path + "index.html" if not path or path.endswith("/") else path)
        return self.public_check(profile.public_url, context.cancellation,
                                 login=lambda: self.store.website_login(profile),
                                 expected=None if content is None else (len(content), digest(content)))

    def status(self, name):
        with self._lock:
            if name is None:
                profiles = list(self.store.names())
                if not profiles:
                    return {"profiles": profiles, "setup_required": True,
                            "setup": "Open Settings → Personal profile → Storage → Set up website publishing. "
                                     "Choose your website folder and enter the hosting connection privately."}
                return {"profiles": profiles}
            profile = self.profile(name)
            state = self.state(profile)
            attempt = state.get("attempt")
            return {"profile": name, "target": profile.target, "recent": state.get("recent", []),
                    "managed_files": len(state.get("managed", {})),
                    "rollback_snapshot": bool(attempt and attempt["backup"]),
                    "deletion_enabled": profile.allow_delete}
