"""Read and validate generated file receipts retained in conversation history."""
from __future__ import annotations

from pathlib import Path, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


_MEDIA_TYPES = {
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "pdf": "application/pdf",
}


class GeneratedFile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)
    path: str = Field(min_length=1, max_length=4096)
    filename: str = Field(min_length=1, max_length=255)
    identity: str = Field(pattern=r"^[a-f0-9]+:[a-f0-9]+:[a-f0-9]+$")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    bytes: int = Field(ge=1, le=16 * 1024 * 1024)
    format: Literal["xlsx", "docx", "pptx", "pdf"]
    media_type: str = Field(min_length=1, max_length=128)
    verification: Literal['bytes','structure'] = 'bytes'
    calculation: Literal['not_checked','native','libreoffice'] = 'not_checked'
    layout: Literal['not_checked','rendered'] = 'not_checked'

    @model_validator(mode="after")
    def safe_path(self):
        path = PureWindowsPath(self.path)
        if (not path.is_absolute() or not path.drive.endswith(":") or path.name != self.filename
                or path.suffix.lower() != "." + self.format
                or any(":" in x or x in {".", ".."} or x.endswith((".", " ")) for x in path.parts[1:])
                or any(ord(x) < 32 for x in self.path)):
            raise ValueError("Invalid generated document path.")
        if self.media_type != _MEDIA_TYPES[self.format]:
            raise ValueError("Generated document media type does not match its format.")
        return self

    def checked_path(self):
        from hashlib import sha256
        from app.execution.windows_filesystem import open_file_snapshot, pinned_parent
        from app.runtime.cancellation import CancellationToken
        path = Path(self.path)
        token = CancellationToken()
        with pinned_parent(path, token), open_file_snapshot(path, self.bytes, token) as (stream, identity):
            if identity != self.identity:
                raise ValueError("The output file was replaced.")
            data = stream.read(self.bytes + 1)
            if len(data) != self.bytes or sha256(data).hexdigest() != self.sha256:
                raise ValueError("The output file changed.")
        return path


class PublishedFile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)
    contract_version: Literal["orsi.office-files.v1"]
    status: Literal["committed"]
    operation_id: str = Field(min_length=1, max_length=128)
    plan_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    output_revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    destination_operation: Literal["created", "replaced"] | None = None
    previous_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    preservation: Literal["byte_identical"]
    layout: Literal["not_checked","rendered"]
    calculation: Literal["not_checked","native","libreoffice"]
    artifact: GeneratedFile
    recovery_copy: str | None = Field(None, min_length=1, max_length=4096)

    @model_validator(mode="after")
    def same_bytes(self):
        if self.source_revision != self.output_revision or self.artifact.sha256 != self.output_revision:
            raise ValueError("The committed copy revision does not match its artifact.")
        if self.destination_operation is not None and (
                (self.destination_operation == "replaced") != (self.previous_revision is not None)):
            raise ValueError("The publication must identify the previous revision for a replacement.")
        return self


def publication_receipt(call, result):
    """Return the committed receipt bound to the requested revision and destination."""
    if call.capability != "office.files.export" or result.capability != call.capability or not result.success:
        return None
    try:
        receipt = PublishedFile.model_validate(result.output)
    except ValueError:
        return None
    requested_path = call.arguments.get("path")
    operation = "replaced" if call.arguments.get("overwrite") is True else "created"
    if (receipt.source_revision == call.arguments.get("revision") and receipt.operation_id == result.call_id
            and (receipt.previous_revision is None or call.arguments.get("overwrite") is True)
            and (receipt.destination_operation is None or receipt.destination_operation == operation)
            and isinstance(requested_path, str) and PureWindowsPath(receipt.artifact.path) == PureWindowsPath(requested_path)):
        return receipt
    return None


def committed_file(call, result):
    receipt = publication_receipt(call, result)
    return receipt.artifact if receipt is not None else None


def committed_files(settled):
    return tuple(dict.fromkeys(artifact for item in settled if (artifact := committed_file(item.call, item.result)) is not None))
