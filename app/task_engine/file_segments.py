"""Model content segments are private data, never partial user-file writes."""
from uuid import uuid4
from pydantic import Field
from app.task_engine.contracts import Contract, StagedSource
from app.inference.protocol import ModelCapabilityDefinition
from app.capabilities.contracts import CapabilityArgumentError, CapabilityFailure, CapabilityErrorCode


class FileSegment(Contract):
    file: str = Field(min_length=1, max_length=1024)
    text: str = Field(max_length=4096)
    continuation: str | None = Field(max_length=96)
    final: bool


SEGMENT = ModelCapabilityDefinition(name="task.stage_file", description="Provide exactly one source-file segment per response, at most 4096 characters. file must be a declared relative file name. First continuation=null; thereafter copy the exact next_continuation from the host result. Never repeat accepted text. final=false stages privately; final=true requests one atomic approved write of the entire assembled file. No partial user file is written. Use this instead of filesystem.write_text for project sources.",input_schema=FileSegment.model_json_schema())


def assemble(snapshot, raw):
    part = FileSegment.model_validate(raw)
    previous = next((s for s in snapshot.staged_sources if s.name == part.file),None)
    if snapshot.spec.domain_scope is None or part.file not in snapshot.spec.domain_scope.files:
        raise ValueError("Source file exceeds the frozen manifest.")
    if part.continuation != (previous.continuation if previous is not None else None):
        raise CapabilityArgumentError(CapabilityFailure(code=CapabilityErrorCode.INVALID_ARGUMENTS,
            message="Use the exact last next_continuation for this file; do not replay accepted source text.",details=[]))
    text = (previous.text if previous else "") + part.text
    if len(text.encode("utf-8")) > 65536 or text.count("\n") >= 1000 or (not part.text and not part.final):
        raise ValueError("Assembled source exceeds the file writer's bound or adds no text.")
    return part, StagedSource(name=part.file,text=text,continuation=uuid4().hex,segments=(previous.segments if previous else 0)+1)
