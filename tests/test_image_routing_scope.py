"""Focused attachment-intent regressions; all SDK traffic uses MockTransport."""
from types import SimpleNamespace
import base64
import pytest
from app.inference.attachments import AttachmentReference
from app.inference.image_generation import image_intent
from app.conversation.image_followup import image_route
from tests.test_cloud_attachment_input import native_sdk, inputs
from tests.test_attachment_processing import image_data
from tests.test_image_generation import image_payload
from tests.test_openai_phase1 import response
from tests.test_routing_intent_fix import make_service

REPORTED = "rename this section to simply 'What', change all the whites for the on we've been using. give the section a flat colored background - #090C15. the copy can stay for now"
REFERENCE_TASKS = [REPORTED, "Give the section a flat colored background - #090C15.",
    "Change the background color in styles.css", "Change the background color in index.html",
    "Change the background of this spreadsheet", "Change the style of this document",
    "Make the heading larger", "Make the table smaller", "Change this file",
    "Make it darker", "Make the background darker", "Resize it", "Remove the hat",
    "Create a dashboard using this screenshot", "Inspect this screenshot and explain the error",
    "Make a website based on this screenshot", "Create a landing page from this image",
    "Make a website with this image", "Create a web page showing the image",
    "Create an image gallery using this screenshot", "Make the button in this screenshot bigger"]

def picture(number):
    return AttachmentReference(id="att-"+str(number)*32,name="reference.png",kind="image",
        media_type="image/png",size_bytes=1,sha256=str(number)*64)

def message(role, *, text="", images=(), attachments=()):
    return SimpleNamespace(role=role,content=text,generated_images=images,attachments=attachments)

@pytest.mark.parametrize("text", REFERENCE_TASKS, ids=[f"reference-{i}" for i in range(len(REFERENCE_TASKS))])
@pytest.mark.parametrize("has_image", [False, True])
def test_reference_picture_is_not_image_edit_permission(text, has_image):
    assert image_intent(text,has_image=has_image).route == "agent"

@pytest.mark.parametrize("text", ["Generate an image of a forest", "/image a blue circle",
    "Edit this screenshot to remove the extra button", "Remove the extra button from this image",
    "Change the background of this photograph", "Make this image darker", "Crop this image",
    "Edit an article illustration.", "Create a poster using this image",
    "Create a Word document cover image", "Generate an image showing a photo gallery",
    "Make this screenshot darker"])
def test_explicit_image_requests_still_work(text):
    assert image_route(text,attachments=(picture(1),)).route == "image_generation"


@pytest.mark.parametrize("text,expected", [
    ("Create a handheld smartphone snapshot of a boat", "image_generation"),
    ("Generate two camera snapshots with soft daylight", "image_generation"),
    ("Create a financial snapshot of the business", "agent"),
    ("Create a backup snapshot of the smartphone", "agent"),
    ("Create a dashboard using this smartphone snapshot", "agent"),
    ("Create a smartphone snapshot prompt for a lake scene", "agent"),
    ("Create a smartphone snapshot processing script", "agent"),
    ("Don't create a smartphone snapshot. Describe the scene.", "agent"),
])
def test_snapshot_routing_respects_the_requested_output(text, expected):
    decision = image_route(text, skill_name="photography-flagship")
    assert decision.route == expected and not decision.references


FOLLOWUPS = ["Make it darker", "Make the background darker", "Change the background color to red",
    "Crop it", "Resize it", "Remove the hat", "Make her wear sunglasses", "Generate some bokeh",
    "Adjust the depth of field", "Generate a side view", "Generate it again"]

@pytest.mark.parametrize("text", FOLLOWUPS)
@pytest.mark.parametrize("selected", [False, True])
def test_current_generated_image_supports_implicit_edits(text, selected):
    original=picture(1)
    history=(message("assistant",images=(original,)),)
    decision=image_route(text,messages=history,attachments=(original,) if selected else ())
    assert decision.route == "image_generation" and decision.references == (original,)

@pytest.mark.parametrize("text", FOLLOWUPS)
def test_new_reference_cannot_borrow_an_older_image_task(text):
    history=(message("assistant",images=(picture(1),)),)
    assert image_route(text,messages=history,attachments=(picture(2),)).route == "agent"

@pytest.mark.parametrize("text", [REPORTED,"Make the heading larger","Change the background color in styles.css",
    "Change the background color in index.html","Make the table smaller","Fix this error"],
    ids=["reported","heading","css","html","table","error"])
def test_non_image_task_does_not_become_an_image_followup(text):
    assert image_route(text,messages=(message("assistant",images=(picture(1),)),)).route == "agent"


def test_analysis_of_a_new_reference_does_not_establish_pixel_editing():
    ref=picture(1)
    history=(message("user",text="Analyze this image",attachments=(ref,)),message("assistant",text="Analysis"))
    assert image_route("Make the background darker",messages=history).route == "agent"
    assert image_route("Describe this image",messages=history).references == (ref,)


def test_unrelated_task_closes_implicit_image_context():
    history=(message("assistant",images=(picture(1),)),message("user",text="Fix this file"),message("assistant",text="Done"))
    assert image_route("Make it darker",messages=history).route == "agent"


def test_previous_explicit_image_edit_still_establishes_context():
    ref=picture(1)
    history=(message("user",text="Edit this image to remove the hat",attachments=(ref,)),message("assistant",text="Stopped"))
    assert image_route("Make it darker",messages=history).route == "image_generation"

@pytest.mark.parametrize("text", [REPORTED,"Change the background color in styles.css",
    "Change the background of this spreadsheet","Make the heading larger","Make it darker",
    "Create a landing page from this image"],
    ids=["reported","css","spreadsheet","heading","ambiguous","image-as-reference"])
def test_reference_tasks_keep_file_tools_and_image_bytes_over_sdk(native_sdk,tmp_path,text):
    engine,_,bodies,_=native_sdk(payloads=[response("Done")])
    service=make_service(engine,tmp_path)
    ref=service.store.attachment_store.import_bytes(image_data(),name="reference.png")
    try:
        assert not service.will_generate_images(text,attachments=(ref,))
        answer=service.run(text,attachments=(ref,))
        assert not answer.generated_images and len(bodies)==1
        body=bodies[-1]
        assert body["tool_choice"] == "auto"
        assert body["tools"] and all(tool["type"]=="function" for tool in body["tools"])
        assert any("edit_text" in tool["name"] for tool in body["tools"])
        assert base64.b64decode(inputs(body,"input_image")[-1]["image_url"].split(",",1)[1])==image_data()
    finally:
        service.shutdown()

@pytest.mark.parametrize("text", ["Make the background darker","Crop it","Generate some bokeh"])
def test_generated_image_followups_still_force_image_tool_over_sdk(native_sdk,tmp_path,text):
    engine,_,bodies,_=native_sdk(payloads=[image_payload(),image_payload()])
    service=make_service(engine,tmp_path)
    try:
        original=service.run("Generate an image of a blue circle").generated_images
        assert service.will_generate_images(text)
        answer=service.run(text)
        assert answer.generated_images and bodies[-1]["tool_choice"]=={"type":"image_generation"}
        assert service.store.visible_messages()[-2].attachments==original
        assert inputs(bodies[-1],"input_image")
    finally:
        service.shutdown()


def test_explicit_edit_of_new_reference_still_uses_image_tool(native_sdk,tmp_path):
    engine,_,bodies,_=native_sdk(payloads=[image_payload()])
    service=make_service(engine,tmp_path)
    ref=service.store.attachment_store.import_bytes(image_data(),name="reference.png")
    try:
        assert service.will_generate_images("Edit this image to darken the background",attachments=(ref,))
        assert service.run("Edit this image to darken the background",attachments=(ref,)).generated_images
        assert bodies[-1]["tool_choice"]=={"type":"image_generation"}
    finally:
        service.shutdown()
