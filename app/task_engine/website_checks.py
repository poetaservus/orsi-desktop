"""Semantic browser checks; the host owns preview addresses and processes."""
import socket
import sys
from typing import Literal
from pydantic import Field
from app.task_engine.contracts import Contract
from app.inference.protocol import ModelCapabilityDefinition


class WebsiteCheck(Contract):
    action: Literal["visible", "text", "click", "fill", "select_option"]
    selector: str = Field(min_length=1,max_length=256)
    value: str = Field(default="",max_length=1000)


class WebsiteInspection(Contract):
    checks: list[WebsiteCheck] = Field(default_factory=list,max_length=12)
    width: int = Field(default=1280,ge=320,le=1920)
    height: int = Field(default=800,ge=240,le=1080)


INSPECT = ModelCapabilityDefinition(name="task.inspect_website",description="Check the actual declared static website and its interactions. Every call opens a NEW browser and discards earlier DOM/input state: include all prerequisite interactions and assertions together in one self-contained call. Supply simple visible/text/click/fill/select_option checks with UNIQUE CSS selectors and expected values; use an exact attribute or :nth-of-type to distinguish repeated controls. text checks visible text or an input's current value. The preview permits same-origin resources only: use local/system fonts and local assets, without external font/CDN references. The host selects the project, Python, loopback address, server lifecycle and source fingerprints. It captures the browser and verifies served files. No checkpoint/label/expectation or server arguments are needed.",input_schema=WebsiteInspection.model_json_schema())


def arguments(root, inspection, environment):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        port=listener.getsockname()[1]
    checks=inspection.checks or [WebsiteCheck(action="visible",selector="body")]
    return {"project_path":str(root),"kind":"browser","url":f"http://127.0.0.1:{port}/",
        "server_executable":environment.get("python_executable",sys.executable),
        "server_arguments":["-m","http.server",str(port),"--bind","127.0.0.1"],
        "width":inspection.width,"height":inspection.height,
        "steps":[{"action":c.action,"target":c.selector,"value":c.value} for c in checks]}
