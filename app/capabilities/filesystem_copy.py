from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.capabilities.contracts import (Capability, CapabilityContext, CapabilityErrorCode,
    CapabilityExecutionError, CapabilityResult, ExecutionIsolation, PermissionClass)
from app.execution.windows_filesystem import file_identity, open_file_snapshot, pinned_parent
from app.security.path_policy import resolve_read_path
from app.security.write_policy import HostWritePolicy


_MAX_COPY_BYTES = 16 * 1024 * 1024


class FilesystemCopyArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source_path: str = Field(min_length=1, max_length=32767,
                            description="Exact absolute local-drive path of the regular file to copy.")
    destination_path: str = Field(min_length=1, max_length=32767,
                                 description="Exact absolute local-drive destination file path.")
    on_collision: Literal["fail", "replace"] = Field(
        default="fail",
        description="Use fail to refuse an existing destination, or replace to replace that exact file.",
    )


class FilesystemCopyCapability(Capability[FilesystemCopyArguments]):
    name = "filesystem.copy"
    description = "Copy one bounded regular file to an exact destination after approval."
    arguments_model = FilesystemCopyArguments
    permission = PermissionClass.WRITE
    execution_isolation = ExecutionIsolation.IN_PROCESS_COOPERATIVE
    timeout_seconds = 6.0

    def __init__(self, policy: HostWritePolicy):
        if not isinstance(policy, HostWritePolicy):
            raise TypeError("File copying requires a separate HostWritePolicy.")
        self.policy = policy

    def permission_resource(self, arguments, context) -> Path:
        context.cancellation.raise_if_cancelled()
        source, destination = self._paths(arguments, context)
        _ensure_distinct(source, destination)
        return destination

    def permission_resource_identity(self, arguments, context) -> str:
        source, destination = self._paths(arguments, context)
        _ensure_distinct(source, destination)
        try:
            source_snapshot = _source_snapshot(source, context.cancellation)
            with pinned_parent(destination, context.cancellation) as (_, parent_identity):
                destination_state = _destination_state(destination)
                if destination_state != "missing" and arguments.on_collision == "fail":
                    raise FileExistsError()
                return _precondition_digest(source_snapshot, parent_identity,
                                            destination_state, arguments.on_collision)
        except OSError as exc:
            _raise_path_error(exc, source=source, destination=destination)

    def approval_preview(self, arguments, context) -> str:
        source, destination = self._paths(arguments, context)
        _ensure_distinct(source, destination)
        return "\n".join((
            f"Source: {source}",
            f"Destination: {destination}",
            f"Collision policy: {arguments.on_collision}",
            "Source content will not be displayed in this preview.",
        ))

    def matches_receipt(self, arguments: FilesystemCopyArguments, context: CapabilityContext,
                        prior: CapabilityResult) -> bool:
        """Validate a prior effect using two bounded, read-only snapshots."""
        output = prior.output
        if not prior.success or prior.capability != self.name or not output or output.get("copied") is not True:
            return False
        size = output.get("bytes_copied")
        expected_sha = output.get("sha256")
        identity = output.get("identity")
        if (type(size) is not int or not 0 <= size <= _MAX_COPY_BYTES
                or not isinstance(expected_sha, str) or not isinstance(identity, str)
                or output.get("collision_policy") != arguments.on_collision):
            return False
        try:
            source, destination = self._paths(arguments, context)
            if any(not isinstance(output.get(field), str) or Path(output[field]) != path
                   for field, path in (("source_path", source), ("destination_path", destination))):
                return False
            for path in (source, destination):
                if context.host_access_policy is not None:
                    readable = context.host_access_policy.resolve_read(str(path))
                else:
                    readable = resolve_read_path(str(path), portable_root=context.portable_root,
                                                 allowed_roots=context.allowed_read_roots)
                if readable.resolved != path:
                    return False
            token = context.cancellation
            with (
                pinned_parent(source, token),
                pinned_parent(destination, token),
                open_file_snapshot(source, size, token) as (source_stream, _),
                open_file_snapshot(destination, size, token) as (destination_stream, destination_identity),
            ):
                if destination_identity != identity:
                    return False
                source_sha = hashlib.file_digest(source_stream, "sha256").hexdigest()
                token.raise_if_cancelled()
                destination_sha = hashlib.file_digest(destination_stream, "sha256").hexdigest()
                token.raise_if_cancelled()
                return source_sha == destination_sha == expected_sha
        except (OSError, ValueError, CapabilityExecutionError):
            # Verification is optional. A new proposal must pass the usual
            # preparation and approval path if current evidence is unavailable.
            return False

    def execute(self, arguments: FilesystemCopyArguments, context: CapabilityContext) -> dict:
        source, destination = self._paths(arguments, context)
        _ensure_distinct(source, destination)
        if (context.authorized_resource is None or destination != Path(context.authorized_resource)
                or context.authorized_resource_identity is None):
            raise CapabilityExecutionError(CapabilityErrorCode.PERMISSION_DENIED,
                                           "File copying requires exact runtime authorization.")
        try:
            source_snapshot = _source_snapshot(source, context.cancellation)
            with pinned_parent(destination, context.cancellation) as (_, parent_identity):
                destination_state = _destination_state(destination)
                binding = _precondition_digest(source_snapshot, parent_identity,
                                               destination_state, arguments.on_collision)
                if binding != context.authorized_resource_identity:
                    raise CapabilityExecutionError(CapabilityErrorCode.PERMISSION_DENIED,
                        "The source or destination changed after the preview. Request a new approval.")
                if destination_state != "missing" and arguments.on_collision == "fail":
                    raise CapabilityExecutionError(CapabilityErrorCode.INVALID_ARGUMENTS,
                        "An entry already exists at the destination path.")
                context.cancellation.raise_if_cancelled()
                identity = atomic_copy_file(source, destination, source_snapshot["sha256"],
                                            arguments.on_collision, context.cancellation)
                context.cancellation.raise_if_cancelled()
                if _file_sha256(destination, context.cancellation) != source_snapshot["sha256"]:
                    raise RuntimeError("The copied file content could not be verified.")
                return {"source_path": str(source), "destination_path": str(destination),
                        "copied": True, "operation": ("replaced" if destination_state != "missing" else "created"),
                        "collision_policy": arguments.on_collision,
                        "bytes_copied": source_snapshot["size_bytes"],
                        "sha256": source_snapshot["sha256"], "identity": identity}
        except OSError as exc:
            _raise_path_error(exc, source=source, destination=destination)

    def _paths(self, arguments: FilesystemCopyArguments, context) -> tuple[Path, Path]:
        source = self.policy.resolve_copy_source(arguments.source_path)
        destination = self.policy.resolve_copy_destination(arguments.destination_path)
        from app.security.confidentiality import inside_workspace
        workspace = getattr(context.host_access_policy, "workspace_root", None)
        if not all(inside_workspace(path, workspace) for path in (source, destination)):
            raise CapabilityExecutionError(CapabilityErrorCode.PERMISSION_DENIED,
                "Both paths must be inside this conversation’s workspace.")
        return source, destination


def atomic_copy_file(source: Path, destination: Path, expected_sha256: str,
                     on_collision: str, cancellation) -> str:
    temp_path = _temporary_path(destination)
    created = False
    placed = False
    try:
        digest = hashlib.sha256()
        total = 0
        from contextlib import nullcontext
        with (nullcontext(source) if hasattr(source,'read') else open(source,"rb")) as src, open(temp_path, "xb") as dst:
            created = True
            while True:
                cancellation.raise_if_cancelled()
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_COPY_BYTES:
                    raise CapabilityExecutionError(CapabilityErrorCode.OUTPUT_LIMITED,
                        "File copying is limited to 16 MiB in this checkpoint.")
                digest.update(chunk)
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        if digest.hexdigest() != expected_sha256:
            raise CapabilityExecutionError(CapabilityErrorCode.PERMISSION_DENIED,
                "The source file changed after the preview. Request a new approval.")
        cancellation.raise_if_cancelled()
        if on_collision == "replace":
            os.replace(temp_path, destination)
        else:
            os.rename(temp_path, destination)
        placed = True
        try:
            return file_identity(destination)
        except OSError as exc:
            raise RuntimeError("The copied file could not be verified.") from exc
    except BaseException:
        if created and not placed and os.path.lexists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError as exc:
                raise RuntimeError("The temporary copy file could not be removed safely.") from exc
        raise


def _source_snapshot(path: Path, cancellation) -> dict[str, object]:
    identity = file_identity(path)
    digest = hashlib.sha256()
    total = 0
    with open(path, "rb") as handle:
        while True:
            cancellation.raise_if_cancelled()
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_COPY_BYTES:
                raise CapabilityExecutionError(CapabilityErrorCode.OUTPUT_LIMITED,
                    "File copying is limited to 16 MiB in this checkpoint.")
            digest.update(chunk)
    if file_identity(path) != identity:
        raise CapabilityExecutionError(CapabilityErrorCode.PERMISSION_DENIED,
            "The source file changed while it was being inspected.")
    return {"identity": identity, "size_bytes": total, "sha256": digest.hexdigest()}


def _destination_state(path: Path) -> str:
    if not os.path.lexists(path):
        return "missing"
    if path.is_dir():
        raise IsADirectoryError("The destination is a directory, not a file path.")
    return f"file:{file_identity(path)}"


def _precondition_digest(source_snapshot: dict[str, object], parent_identity: str,
                         destination_state: str, collision: str) -> str:
    return hashlib.sha256(json.dumps({
        "collision": collision,
        "destination_parent": parent_identity,
        "destination_state": destination_state,
        "source": source_snapshot,
    }, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()


def _file_sha256(path: Path, cancellation) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            cancellation.raise_if_cancelled()
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _temporary_path(path: Path) -> Path:
    for _ in range(8):
        candidate = path.with_name(f".orsi-copy-{uuid4().hex}.tmp")
        if not os.path.lexists(candidate):
            return candidate
    raise FileExistsError("A unique temporary copy file name could not be reserved.")


def _ensure_distinct(source: Path, destination: Path) -> None:
    if os.path.normcase(str(source)) == os.path.normcase(str(destination)):
        raise CapabilityExecutionError(CapabilityErrorCode.INVALID_ARGUMENTS,
            "The source and destination must be different file paths.")


def _raise_path_error(exc: OSError, *, source: Path, destination: Path):
    if isinstance(exc, FileNotFoundError):
        missing_source = not os.path.lexists(source)
        message = "The source file does not exist." if missing_source else "The destination parent folder does not exist."
        code = CapabilityErrorCode.NOT_FOUND
    elif isinstance(exc, FileExistsError) or getattr(exc, "winerror", None) in {80, 183}:
        code, message = CapabilityErrorCode.INVALID_ARGUMENTS, "An entry already exists at the destination path."
    elif (isinstance(exc, IsADirectoryError) or getattr(exc, "winerror", None) == 267
          or source.is_dir() or destination.is_dir()):
        code, message = CapabilityErrorCode.INVALID_ARGUMENTS, "The source or destination is not a regular file path."
    else:
        code, message = CapabilityErrorCode.INACCESSIBLE, "The source or destination path is protected, redirected, or unavailable."
    raise CapabilityExecutionError(code, message) from exc
