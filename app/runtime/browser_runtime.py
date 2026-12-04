"""Paths for the Playwright browser revision installed with portable Python."""

import json
from pathlib import Path


BROWSER_BUNDLE = "playwright-browsers"
BROWSER_REGISTRY = Path("Lib/site-packages/playwright/driver/package/browsers.json")
HEADLESS_SHELL = "chromium-headless-shell"
WINDOWS_EXECUTABLES = {
    HEADLESS_SHELL: "chrome-headless-shell-win64/chrome-headless-shell.exe",
    "ffmpeg": "ffmpeg-win64.exe",
    "winldd": "PrintDeps.exe",
}


def browser_revisions(registry):
    entries = json.loads(registry.read_text(encoding="utf-8"))["browsers"]
    revisions = {item["name"]: item["revision"] for item in entries
                 if item["name"] in WINDOWS_EXECUTABLES}
    if HEADLESS_SHELL not in revisions or any(
        not isinstance(revision, str) or not revision.isascii() or not revision.isdecimal()
        or len(revision) > 8 for revision in revisions.values()
    ):
        raise ValueError("Invalid Playwright browser revisions.")
    return revisions


def browser_subdirectory(name, revision):
    return f"{name.replace('-', '_')}-{revision}"


def browser_executable(directory, name, revision):
    return directory / browser_subdirectory(name, revision) / WINDOWS_EXECUTABLES[name]
