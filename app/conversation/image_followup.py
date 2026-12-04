"""Resolve source identity within the current visual task, keeping history intact."""
from dataclasses import dataclass
from app.inference.attachments import AttachmentReference, attachment_references
from app.inference.image_generation import image_intent


@dataclass(frozen=True)
class ImageRouteDecision:
    route: str
    reason: str
    references: tuple[AttachmentReference, ...]
    source: str
    skill_name: str | None


def image_route(text, *, attachments=(), messages=(), supported=True, skill_name=None, intent=None, implicit_sources=None):
    references = attachment_references(attachments)
    if not supported:
        return ImageRouteDecision("agent", "unsupported_backend", references, "submitted", skill_name)
    # Generic edit language needs a current image-creation/editing task. A new
    # reference picture cannot borrow that task's permission to change pixels.
    edit_sources = latest_generated_sources(messages, for_edit=True)
    submitted_images = tuple(ref for ref in references if ref.kind == "image")
    edit_ids = {ref.id for ref in edit_sources}
    image_task = bool(edit_sources) and (not references or bool(submitted_images)
        and all(ref.id in edit_ids for ref in submitted_images))
    current = image_intent(text, has_image=True, skill_name=skill_name, image_task=image_task)
    # Semantic presentation can clarify an ambiguous request, but cannot
    # replace an established editable-document deliverable with a raster image.
    intent = current if intent is None or current.reason == "editable_document" else intent
    source = "submitted" if references else "none"
    if not references and intent.followup:
        references = latest_generated_sources(messages) if implicit_sources is None else implicit_sources
        if references:
            source = "current_visual_task"
    if intent.reason == "visual_edit" and not any(ref.kind == "image" for ref in references):
        return ImageRouteDecision("agent", "no_visual_source", references, source, skill_name)
    return ImageRouteDecision(intent.route, intent.reason, references, source, skill_name)


def visual_followup(text):
    return image_intent(text, has_image=True).followup


def latest_generated_sources(messages, *, for_edit=False):
    for message in reversed(messages):
        if message.role == "assistant" and message.generated_images:
            return message.generated_images
        if message.role == "user":
            intent = image_intent(message.content, has_image=True)
            images = tuple(ref for ref in message.attachments if ref.kind == "image")
            if images and intent.followup:
                return images if not for_edit or intent.route == "image_generation" else ()
            if for_edit or not intent.followup:
                return ()
    return ()
