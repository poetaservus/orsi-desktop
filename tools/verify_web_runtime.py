"""Offline import, data-file, license and extraction gate for portable web tools."""
from importlib.metadata import distribution, version
import json
from pathlib import Path


def verify_web_runtime(root=None):
    root = root or Path(__file__).resolve().parents[1]
    pins = {}
    for line in (root / "requirements-web.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, expected = line.split("==")
            if version(name) != expected:
                raise RuntimeError("The portable web dependency versions do not match their manifest.")
            package = distribution(name)
            notices = [entry for entry in package.files or ()
                if "license" in str(entry).lower() or "copying" in str(entry).lower()]
            if name == "primp" and not notices:
                # Upstream's Windows wheel omits its MIT notice; the public
                # application notice ships the complete text for this package.
                if "Copyright (c) 2024 deedy5" not in (root / "THIRD_PARTY_NOTICES.md").read_text():
                    raise RuntimeError("The PRIMP notice is missing.")
            elif not notices or any(not package.locate_file(entry).is_file() for entry in notices):
                raise RuntimeError("A portable web dependency is missing its license files.")
            pins[name] = expected
    from ddgs.engines.duckduckgo import Duckduckgo
    from trafilatura import bare_extraction
    engine = Duckduckgo(timeout=1, verify=True)
    rows = engine.extract_results('<div class="body"><h2>Example</h2><a href="https://example.org/">Example</a></div>')
    if len(rows) != 1 or rows[0].href != "https://example.org/":
        raise RuntimeError("The pinned search parser failed its offline fixture.")
    paragraph = "A synthetic portable article verifies that bundled extraction data remains available. " * 12
    document = bare_extraction("<html><head><title>Portable fixture</title></head><body><article><p>"
        + paragraph + "</p></article></body></html>", with_metadata=True, include_comments=False)
    if document is None or "synthetic portable article" not in document.text:
        raise RuntimeError("The portable HTML extractor failed its offline fixture.")
    return {"passed": True, "dependencies": pins, "network_requests": 0}


if __name__ == "__main__":
    print(json.dumps(verify_web_runtime()))
