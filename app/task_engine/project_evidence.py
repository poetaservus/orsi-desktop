"""Bounded current-file evidence; model prose is never project completion."""
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
import re
from urllib.parse import unquote, urlsplit

from app.security.path_policy import resolve_read_path
from app.task_engine.contracts import fingerprint


class ProjectEvidenceError(RuntimeError):
    pass


def manifest(root, files):
    path = Path(root)
    if not path.is_absolute() or not files or len(files) > 32:
        raise ProjectEvidenceError("A bounded absolute project scope is required.")
    root = path.resolve(strict=False)
    result = {}
    for name in files:
        relative = PurePosixPath(name.replace("\\", "/"))
        if relative.is_absolute() or ":" in name or not relative.parts or any(p in {"..", "."} for p in relative.parts):
            raise ProjectEvidenceError("Project file names must stay inside the frozen project.")
        target = root.joinpath(*relative.parts)
        if not target.resolve(strict=False).is_relative_to(root) or target.is_symlink():
            raise ProjectEvidenceError("Project links cannot expand the frozen scope.")
        if target in result.values():
            raise ProjectEvidenceError("Project file names must be unique.")
        result[str(relative)] = target
    return root, result


def capture(files, context):
    result, total = {}, 0
    for name, path in files.items():
        context.cancellation.raise_if_cancelled()
        if not path.exists():
            result[name] = None
            continue
        checked = (context.host_access_policy.resolve_read(str(path)) if context.host_access_policy is not None
            else resolve_read_path(str(path), portable_root=context.portable_root, allowed_roots=context.allowed_read_roots)).resolved
        frozen_root = path.parents[len(PurePosixPath(name).parts)-1]
        if not checked.is_file() or not checked.is_relative_to(frozen_root) or checked != path.resolve() or path.is_symlink():
            raise ProjectEvidenceError("A project file was replaced or redirected.")
        with checked.open("rb") as source:
            data = source.read(262145)
        total += len(data)
        if len(data) > 262144 or total > 2 * 1024 * 1024:
            raise ProjectEvidenceError("Project verification exceeded its acquisition bound.")
        result[name] = sha256(data).hexdigest()
    return result


class _References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references, self.title, self.body = [], False, False
    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        self.title |= tag == "title"
        self.body |= tag == "body"
        if tag == "base":
            raise ProjectEvidenceError("A base URL needs explicit project verification support.")
        for name in ("src", "poster"):
            if name in values:
                self.references.append(values[name])
        if tag == "link" and "href" in values:
            self.references.append(values["href"])
        if values.get("srcset"):
            self.references.extend(part.strip().split()[0] for part in values["srcset"].split(",") if part.strip())


def verify(files, context, expected):
    current = capture(files, context)
    if current != expected:
        raise ProjectEvidenceError("Project files changed after the last settled operation.")
    if any(value is None for value in current.values()):
        raise ProjectEvidenceError("Requested project files are missing.")
    names, references, entry = set(files), [], False
    for name, path in files.items():
        if path.stat().st_size == 0:
            raise ProjectEvidenceError("A requested project file is empty.")
        if path.suffix.lower() not in {".html", ".htm", ".css", ".js", ".mjs"}:
            continue
        text = path.read_text(encoding="utf-8")
        found = []
        if path.suffix.lower() in {".html", ".htm"}:
            parser = _References()
            parser.feed(text)
            if not parser.title or not parser.body:
                raise ProjectEvidenceError("HTML verification requires a title and body.")
            entry = True
            found.extend(parser.references)
        found.extend(re.findall(r"url\(\s*['\"]?([^)'\"]+)", text))
        found.extend(re.findall(r"(?:from\s*|import\s*)['\"]([^'\"]+)['\"]", text))
        found.extend(re.findall(r"@import\s+['\"]([^'\"]+)['\"]", text))
        for reference in found:
            target = urlsplit(reference)
            if target.scheme or target.netloc or reference.startswith("//"):
                if target.scheme not in {"data", "http", "https"}:
                    raise ProjectEvidenceError("Unsupported project resource scheme.")
                continue  # Browser acceptance must qualify any loaded remote reference.
            local = unquote(target.path)
            if not local:
                continue
            resolved = (PurePosixPath(name).parent / local).as_posix() if not local.startswith("/") else local[1:]
            from posixpath import normpath
            resolved = normpath(resolved)
            if resolved not in names or current[resolved] is None:
                raise ProjectEvidenceError("A referenced local asset is missing from the verified project scope.")
            references.append(resolved)
    if not entry:
        raise ProjectEvidenceError("Website verification requires an HTML entry point.")
    if capture(files, context) != current:
        raise ProjectEvidenceError("Project changed during verification.")
    return {"file_count": len(files), "reference_count": len(references), "fingerprint": fingerprint(current)}


def verify_served(url, files, expected, context):
    """Bind a static preview to these exact files, not an unrelated local page."""
    from urllib.request import build_opener, ProxyHandler, HTTPRedirectHandler, Request
    from urllib.parse import urljoin
    from app.capabilities.project_verification import local_origin
    local_origin(url)
    entry = unquote(urlsplit(url).path).lstrip("/")
    entry = entry + "index.html" if not entry or entry.endswith("/") else entry
    if entry not in files or not entry.lower().endswith((".html", ".htm")):
        raise ProjectEvidenceError("Browser evidence is not bound to a declared entry point.")
    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            raise ProjectEvidenceError("Static preview verification does not follow redirects.")
    opener = build_opener(ProxyHandler({}), NoRedirect())
    origin = urlsplit(url)
    base = f"{origin.scheme}://{origin.netloc}/"
    from urllib.parse import quote
    for name in files:
        context.cancellation.raise_if_cancelled()
        with opener.open(Request(urljoin(base, quote(name)), headers={"Cache-Control":"no-cache"}), timeout=1.0) as response:
            body = response.read(262145)
        if len(body) > 262144 or sha256(body).hexdigest() != expected[name]:
            raise ProjectEvidenceError("The browser server did not serve the verified project files.")
    context.cancellation.raise_if_cancelled()
