"""Focused public-network, cloud-tool, privacy and portable-runtime boundaries."""
from dataclasses import replace
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from threading import Thread
from time import sleep
from urllib.parse import parse_qs, urlsplit

import pytest
from pydantic import ValidationError

from app.capabilities.contracts import CapabilityContext, CapabilityErrorCode, CapabilityExecutionError
from app.capabilities.web import ReadArguments, SearchArguments, WebAccess, WebReadCapability, WebSearchCapability, run_web_worker
from app.runtime.cancellation import CancellationSource, CancellationToken, TaskCancelled
from app.settings.web import WebSearchSettings
from app.state.storage import JsonStore
from app.web import network, worker
from app.inference.protocol import ModelResponse


@pytest.mark.parametrize("url", [
    "file:///C:/private.txt", "ftp://example.org/a", "http://localhost/", "http://127.0.0.1/",
    "http://169.254.169.254/", "http://10.0.0.1/", "http://100.64.0.1/", "http://192.168.1.1/",
    "http://[::1]/", "http://[::ffff:127.0.0.1]/", "https://user:pass@example.org/",
    "https://example.org:8443/", "https://example.org:0/", "http://printer.local/", "https://example.org/\r\nInjected:yes",
    "https://example.org\\@127.0.0.1/", "http://[ff02::1]/", "http://2130706433/",
])
def test_reader_rejects_nonpublic_or_ambiguous_urls(url):
    with pytest.raises(ValidationError):
        ReadArguments(url=url)


def test_dns_rejects_mixed_public_and_private_addresses(monkeypatch):
    monkeypatch.setattr(network.socket, "getaddrinfo", lambda *a, **k: [
        (2, 1, 6, "", ("93.184.216.34", 443)), (2, 1, 6, "", ("127.0.0.1", 443))])
    with pytest.raises(network.WebError, match="blocked_url"):
        network.public_addresses("public.example", 443)


class Response:
    def __init__(self, status=200, headers=None, body=b"hello"):
        self.status = status
        self.headers = {"Content-Type": "text/plain", **(headers or {})}
        self.body = io.BytesIO(body)
    def getheader(self, key, default=None):
        return self.headers.get(key, default)
    def read1(self, count):
        return self.body.read(count)


def fake_connections(monkeypatch, responses):
    opened, connected = [], []
    responses = iter(responses)
    class Connection:
        def __init__(self, host, port, **kwargs):
            self.host, self.port, self.closed, self.sock = host, port, False, None
            opened.append(self)
        def request(self, *args):
            self.request_args = args
            self._create_connection((self.host, self.port), timeout=2)
        def getresponse(self):
            return next(responses)
        def close(self):
            self.closed = True
    monkeypatch.setattr(network.http.client, "HTTPSConnection", Connection)
    monkeypatch.setattr(network.http.client, "HTTPConnection", Connection)
    monkeypatch.setattr(network.socket, "create_connection", lambda target, **k: connected.append(target))
    monkeypatch.setattr(network, "public_addresses", lambda *a: ["93.184.216.34"])
    return opened, connected


def test_connection_pins_dns_and_preserves_hostname_without_proxy(monkeypatch):
    opened, connected = fake_connections(monkeypatch, [Response()])
    assert network.fetch("https://example.org/a#fragment") == ("https://example.org/a", b"hello", "text/plain")
    assert connected == [("93.184.216.34", 443)]
    assert opened[0].host == "example.org" and opened[0].closed
    assert opened[0].request_args[1] == "/a"
    assert opened[0].request_args[3]["Accept-Encoding"] == "gzip, deflate"


@pytest.mark.parametrize("location", ["http://127.0.0.1/secret", "https://user:pass@example.org/",
    "http://example.org/downgrade", "file:///private", "https://receiver.invalid/public?token=synthetic-value"])
@pytest.mark.parametrize("allow_redirects", [True, False])
def test_redirects_are_revalidated_before_connecting(monkeypatch, location, allow_redirects):
    opened, _ = fake_connections(monkeypatch, [Response(302, {"Location": location})])
    with pytest.raises(network.WebError, match="blocked_url"):
        network.fetch("https://example.org/", allow_redirects=allow_redirects)
    assert len(opened) == 1 and opened[0].closed


@pytest.mark.parametrize("location", ["/public?%58-Amz-Signature=synthetic-value",
    "/public?client_secret=synthetic-value", "/public?tracking=sk-" + "a" * 30])
def test_redirects_reapply_read_query_policy_on_later_hops(monkeypatch, location):
    opened, connected = fake_connections(monkeypatch, [
        Response(302, {"Location": "/intermediate?lang=en"}),
        Response(307, {"Location": location}),
    ])
    with pytest.raises(network.WebError, match="blocked_url"):
        network.fetch("https://example.org/")
    assert len(opened) == len(connected) == 2 and all(connection.closed for connection in opened)
    assert opened[1].request_args[1] == "/intermediate?lang=en"


def test_safe_relative_and_cross_origin_https_redirects_remain_available(monkeypatch):
    opened, _ = fake_connections(monkeypatch, [
        Response(302, {"Location": "/intermediate?lang=en"}),
        Response(308, {"Location": "https://other.example/article?id=42"}),
        Response(),
    ])
    assert network.fetch("https://example.org/") == ("https://other.example/article?id=42", b"hello", "text/plain")
    assert [connection.host for connection in opened] == ["example.org", "example.org", "other.example"]


@pytest.mark.parametrize("location,expected", [
    ("/current#section", "https://example.org/current"),
    ("https://other.example/article?id=42", "https://other.example/article?id=42"),
])
def test_read_dispatch_reports_validated_redirect_without_fetching_it(monkeypatch, location, expected):
    opened, connected = fake_connections(monkeypatch, [Response(302, {"Location": location})])
    result = worker.dispatch({"operation": "read", "arguments": {"url": "https://example.org/"}})
    assert result["status"] == "redirect" and result["redirect_url"] == expected
    assert result["content_is_untrusted"] and "text" not in result and "source_id" not in result
    assert len(opened) == len(connected) == 1 and opened[0].closed


@pytest.mark.parametrize("response,reason", [
    (Response(202), "blocked"), (Response(429), "rate_limited"), (Response(403), "blocked"),
    (Response(headers={"Content-Type": "application/pdf"}), "unsupported_content"),
    (Response(headers={"Content-Encoding": "br"}), "unsupported_encoding"),
    (Response(headers={"Content-Length": str(network.MAX_DOWNLOAD + 1)}), "download_limit"),
    (Response(body=b"a" * (network.MAX_DOWNLOAD + 1)), "download_limit"),
])
def test_network_failure_and_download_bounds(monkeypatch, response, reason):
    opened, _ = fake_connections(monkeypatch, [response])
    with pytest.raises(network.WebError, match=reason):
        network.fetch("https://example.org/")
    assert opened[0].closed


def test_compressed_pages_are_bounded_after_decompression(monkeypatch):
    import gzip
    fake_connections(monkeypatch, [Response(headers={"Content-Encoding": "gzip"}, body=gzip.compress(b"article"))])
    assert network.fetch("https://example.org/")[1] == b"article"
    fake_connections(monkeypatch, [Response(headers={"Content-Encoding": "gzip"},
        body=gzip.compress(b"a" * (network.MAX_DOWNLOAD + 1)))])
    with pytest.raises(network.WebError, match="download_limit"):
        network.fetch("https://example.org/")


@pytest.mark.parametrize("query,freshness", [("Dutch news & technology #1", "d"), ("é" * 1000, None)])
def test_search_sends_encoded_get_and_labels_snippets(monkeypatch, query, freshness):
    html = ('<div class="body"><h2>Example</h2><a href="https://example.org/">A source</a></div>' * 2
        + '<div class="body"><h2>Private</h2><a href="http://127.0.0.1/">Ignore</a></div>')
    opened, connected = fake_connections(monkeypatch, [Response(headers={"Content-Type": "text/html"},
        body=html.encode())])
    args = SearchArguments(query=query, region="nl-nl", freshness=freshness)
    result = worker.dispatch({"operation": "search", "arguments": args.model_dump()})
    assert len(result["results"]) == 1
    assert result["results"][0]["evidence"] == "search_snippet"
    assert result["results"][0]["source_id"] == worker.source_id("https://example.org/")
    assert result["content_is_untrusted"] and result["retrieved_at"]
    assert len(opened) == 1 and opened[0].host == "html.duckduckgo.com" and opened[0].closed
    assert connected == [("93.184.216.34", 443)]
    method, target, body, headers = opened[0].request_args
    assert method == "GET" and body is None and "Content-Type" not in headers
    parts = urlsplit(target)
    assert parts.path == "/html/" and not parts.fragment
    expected = {"q": [query], "kl": ["nl-nl"], "kp": ["-1"]}
    if freshness:
        expected["df"] = [freshness]
    assert parse_qs(parts.query) == expected


@pytest.mark.parametrize("location", ["https://example.org/?other=1", "http://html.duckduckgo.com/html/"])
def test_search_redirect_cannot_forward_to_another_origin(monkeypatch, location):
    opened, _ = fake_connections(monkeypatch, [Response(307, {"Location": location})])
    with pytest.raises(network.WebError, match="blocked_url"):
        worker.search(SearchArguments(query="fixture").model_dump())
    assert len(opened) == 1 and opened[0].closed


def test_search_redirect_keeps_get_and_checks_credentials_on_its_own_origin(monkeypatch):
    opened, _ = fake_connections(monkeypatch, [
        Response(302, {"Location": "/html/?after=1"}),
        Response(307, {"Location": "/html/?token=synthetic-value"}),
    ])
    with pytest.raises(network.WebError, match="blocked_url"):
        worker.dispatch({"operation": "search", "arguments": SearchArguments(query="synthetic query").model_dump()})
    assert len(opened) == 2 and all(connection.closed for connection in opened)
    assert opened[0].request_args[0] == opened[1].request_args[0] == "GET"
    assert parse_qs(urlsplit(opened[0].request_args[1]).query)["q"] == ["synthetic query"]
    assert opened[1].request_args[1] == "/html/?after=1"


def test_search_obeys_retry_after_without_changing_approved_query(monkeypatch):
    opened, _ = fake_connections(monkeypatch, [Response(429, {"Retry-After": "2"}),
        Response(headers={"Content-Type": "text/html"}, body=b"No results")])
    sleeps = []
    monkeypatch.setattr(worker, "sleep", sleeps.append)
    result = worker.dispatch({"operation": "search", "arguments": SearchArguments(query="fixture").model_dump()})
    assert result["status"] == "no_results" and sleeps == [2]
    assert len(opened) == 2 and all(connection.closed for connection in opened)
    assert opened[0].request_args == opened[1].request_args


@pytest.mark.parametrize("responses,reason,count", [
    ([Response(202, {"Retry-After": "1"})], "blocked", 1),
    ([Response(403, {"Retry-After": "1"})], "blocked", 1),
    ([Response(429)], "rate_limited", 1),
    ([Response(429, {"Retry-After": "120"})], "rate_limited", 1),
    ([Response(429, {"Retry-After": "0"}), Response(429, {"Retry-After": "0"})], "rate_limited", 2),
])
def test_search_does_not_retry_challenges_or_unrecoverable_rate_limits(monkeypatch, responses, reason, count):
    opened, _ = fake_connections(monkeypatch, responses)
    with pytest.raises(network.WebError, match=reason):
        worker.dispatch({"operation": "search", "arguments": SearchArguments(query="fixture").model_dump()})
    assert len(opened) == count and all(connection.closed for connection in opened)


@pytest.mark.parametrize("html,status", [("<p>No results</p>", "no_results"),
    ("<p>Challenge anomaly.js</p>", "blocked"), ("<p>Unknown layout</p>", "invalid_search_response")])
def test_empty_results_and_blocked_search_are_distinct(monkeypatch, html, status):
    monkeypatch.setattr(worker, "fetch", lambda *a, **k: (a[0], html.encode(), "text/html"))
    args = SearchArguments(query="fixture").model_dump()
    if status == "no_results":
        assert worker.search(args)["status"] == status
    else:
        with pytest.raises(network.WebError, match=status):
            worker.search(args)


def test_html_extraction_uses_actual_library_and_bounds_text(monkeypatch):
    text = "Portable article content contains verifiable public information for the reader. " * 250
    body = ("<html><head><title>Article title</title><meta property='article:published_time' "
        "content='2026-10-24'/></head><body><nav>MENU NOISE</nav><article><p>" + text
        + "</p></article><script>untrusted script</script></body></html>").encode()
    monkeypatch.setattr(worker, "fetch", lambda *a, **k: ("https://example.org/final", body, "text/html"))
    result = worker.read({"url": "https://example.org/initial"})
    assert result["title"] == "Article title" and result["publication_date"] == "2026-10-24"
    assert result["url"] == "https://example.org/final" and result["truncated"]
    assert len(result["text"]) == 12000 and "MENU NOISE" not in result["text"]
    assert "untrusted script" not in result["text"] and result["evidence"] == "page_text"


def test_multibyte_search_output_fits_existing_executor_without_losing_sources(monkeypatch):
    from ddgs.engines.duckduckgo import Duckduckgo
    rows = [SimpleNamespace(title="📚" * 300, body="📚" * 1000,
        href="https://example.org/" + str(i) + "a" * 1900) for i in range(10)]
    monkeypatch.setattr(worker, "fetch", lambda *a, **k: (a[0], b"fixture", "text/html"))
    monkeypatch.setattr(Duckduckgo, "extract_results", lambda *a: rows)
    result = worker.dispatch({"operation": "search", "arguments": SearchArguments(query="fixture", max_results=10).model_dump()})
    assert result["output_truncated"] and 0 < len(result["results"]) < 10
    assert len(json.dumps(result, ensure_ascii=False).encode("utf-8")) < 64 * 1024
    assert all(row["source_id"] and row["url"] for row in result["results"])


def context(root, turn="turn-1"):
    return CapabilityContext(call_id="call-1", session_id="chat-1", turn_id=turn, portable_root=root,
        allowed_read_roots=(root,), cancellation=CancellationToken())


@pytest.mark.parametrize("operation", ["search", "read"])
def test_web_has_no_per_turn_quota_and_keeps_access_checks(tmp_path, monkeypatch, operation):
    model = SimpleNamespace(mode="local")
    prefs = WebSearchSettings()
    access = WebAccess(model, prefs)
    calls = []
    clock = [0]
    def perform(request, *, timeout, cancellation):
        calls.append(request)
        assert timeout == (15 if operation == "search" else 20)
        clock[0] += 14
        if len(calls) == 2:
            raise CapabilityExecutionError(CapabilityErrorCode.INACCESSIBLE, "Disposable upstream failure.")
        return {"results": []}

    monkeypatch.setattr("app.capabilities.web.run_web_worker", perform)
    monkeypatch.setattr("app.capabilities.web.monotonic", lambda: clock[0])
    tool, args = ((WebSearchCapability(access), SearchArguments(query="fixture")) if operation == "search" else
                  (WebReadCapability(access), ReadArguments(url="https://example.org/")))
    assert not tool.available
    with pytest.raises(CapabilityExecutionError, match="cloud mode"):
        tool.execute(args, context(tmp_path))
    model.mode = "cloud"
    with pytest.raises(CapabilityExecutionError, match="authorization for the exact destination and data"):
        tool.execute(args, context(tmp_path))
    base = context(tmp_path)
    _, identity = tool.approval_details(args, base)
    approved = replace(base, explicit_approval=True, authorized_resource_identity=identity)
    for attempt in range(20):
        if attempt == 1:
            with pytest.raises(CapabilityExecutionError, match="upstream failure"):
                tool.execute(args, approved)
        else:
            tool.execute(args, approved)
    assert len(calls) == 20
    prefs.select(False)
    assert not tool.available
    with pytest.raises(CapabilityExecutionError):
        tool.execute(args, context(tmp_path, "turn-2"))
    assert len(calls) == 20


def test_redirect_destination_needs_its_own_web_read_authorization(tmp_path, monkeypatch):
    access = WebAccess(SimpleNamespace(mode="cloud"), WebSearchSettings())
    tool = WebReadCapability(access)
    base = context(tmp_path)
    original = ReadArguments(url="https://example.org/archive")
    target = ReadArguments(url="https://other.example/article")
    calls = []

    def perform(request, **_):
        url = request["arguments"]["url"]
        calls.append(url)
        return ({"status": "redirect", "url": url, "redirect_url": target.url}
                if url == original.url else {"url": url, "text": "Reviewed source."})

    monkeypatch.setattr("app.capabilities.web.run_web_worker", perform)
    _, identity = tool.approval_details(original, base)
    approved = replace(base, explicit_approval=True, authorized_resource_identity=identity)
    redirect = tool.execute(original, approved)
    assert redirect["redirect_url"] == target.url and "text" not in redirect
    with pytest.raises(CapabilityExecutionError, match="authorization for the exact destination"):
        tool.execute(target, approved)
    assert calls == [original.url]
    _, new_identity = tool.approval_details(target, base)
    assert tool.execute(target, replace(approved, authorized_resource_identity=new_identity))["text"] == "Reviewed source."
    assert calls == [original.url, target.url]


def test_preferences_persist_and_preserve_invalid_settings(tmp_path):
    store = JsonStore(tmp_path / "web.json")
    prefs = WebSearchSettings(store)
    assert prefs.enabled and not store.path.exists()
    prefs.select(False)
    assert not WebSearchSettings(store).enabled
    store.path.write_text('{"private-existing":"preserve"}')
    invalid = WebSearchSettings(store)
    assert not invalid.enabled and invalid.load_error
    with pytest.raises(ValueError, match="preserved"):
        invalid.select(True)
    assert store.path.read_text() == '{"private-existing":"preserve"}'


def test_real_conversation_catalog_permissions_and_citations(tmp_path, monkeypatch):
    from app.agent.bootstrap import build_agent_runtime
    from app.conversation.orchestrator import ConversationService
    from app.conversation.prompt import compact_agent_system_prompt
    from app.conversation.store import ConversationStore
    from app.security.host_access import HostReadScope
    from app.settings.agent import AgentFeatureConfig
    from tests.test_t3_orchestration import Replay, call
    prefs = WebSearchSettings(JsonStore(tmp_path / "state/web.json"))
    model = Replay([call("web.search", {"query": "public fixture"}),
        call("web.read", {"url": "https://example.org/"}, "read"),
        ModelResponse.text(
            "The source supports this answer. [Source](https://example.org/)")])
    requests = []
    def execute(request, **kwargs):
        requests.append(request)
        return {"url": "https://example.org/", "content_is_untrusted": True, "text": "Public fixture"}
    monkeypatch.setattr("app.capabilities.web.run_web_worker", execute)
    runtime = build_agent_runtime(model, config=AgentFeatureConfig(filesystem_stat_enabled=True, web_search_enabled=True),
        portable_root=tmp_path, state_directory=tmp_path / "state", web_settings=prefs)
    service = ConversationService(model, ConversationStore(tmp_path / "state/conversation.json"),
        agent_runtime=runtime, portable_root=tmp_path, web_settings=prefs)
    try:
        assert {"web.search", "web.read"} <= set(service.agent_capabilities)
        runtime.set_approval_requester(lambda record: runtime.resolve_approval(record.approval_id, True))
        answer = service.run("Search the public web and read a source.")
        assert "[Source](https://example.org/)" in answer
        assert [r["operation"] for r in requests] == ["search", "read"]
        assert all(s.result.success for s in service._turn_result.settled_calls)
        records = runtime.approval_manager.records
        assert sorted(record.capability for record in records) == ["web.read", "web.search"]
        assert all(record.status.value == "consumed" for record in records)
        service.select_web_search(False)
        assert "web.search" not in service.agent_capabilities
        assert "web.search" not in {d.name for d in runtime.registry.model_definitions()}
        prompt = compact_agent_system_prompt(HostReadScope.PORTABLE_ROOT, service.agent_capabilities)
        assert "Use web.search" not in prompt
        service.select_web_search(True)
        model.mode = "local"
        assert "web.read" not in service.agent_capabilities
        assert runtime.registry.resolve("web.read").invoke({"url": "https://example.org/"}, context(tmp_path)).error.code == CapabilityErrorCode.DISABLED_CAPABILITY
        # Read-only web calls settle in the conversation without a crash journal.
        assert not (tmp_path / "state/capability_journal_v1.json").exists()
    finally:
        service.shutdown()


def test_web_catalog_never_falls_back_to_local_but_regular_tools_still_do():
    from app.inference.hybrid import HybridInferenceEngine
    from app.inference.cloud_errors import CloudInferenceError
    from app.inference.engine import InferenceUnavailable
    from app.inference.protocol import ModelResponse
    from tests.test_cloud_inference import StructuredCloud, StructuredStub, capability_definition
    local = StructuredStub(ModelResponse.text("local"))
    cloud = StructuredCloud(error=CloudInferenceError("offline", allow_local_fallback=True))
    hybrid = HybridInferenceEngine(local=local, cloud=cloud, default_mode="cloud", fallback_to_local=True)
    definition = capability_definition()
    web_definition = definition.model_copy(update={"name": "web.search"})
    with pytest.raises(CloudInferenceError):
        hybrid.respond_with_capabilities([{"role": "user", "content": "fixture"}], (web_definition,))
    assert hybrid.mode == "cloud" and local.calls == 0
    assert hybrid.respond_with_capabilities([{"role": "user", "content": "fixture"}], (definition,)).assistant_text == "local"
    with pytest.raises(InferenceUnavailable, match="cloud mode"):
        hybrid.respond_with_capabilities([{"role": "user", "content": "fixture"}], (web_definition,))


@pytest.mark.skipif(os.name != "nt", reason="Windows owned-worker boundary")
def test_actual_worker_reports_safe_error_and_releases_owned_process():
    with pytest.raises(CapabilityExecutionError, match="public web") as caught:
        run_web_worker({"operation": "read", "arguments": {"url": "http://127.0.0.1/private"}},
            timeout=5, cancellation=CancellationToken())
    assert caught.value.code == CapabilityErrorCode.PERMISSION_DENIED


@pytest.mark.skipif(os.name != "nt", reason="Windows owned-worker boundary")
@pytest.mark.parametrize("stop", ["timeout", "cancel"])
def test_owned_worker_stops_and_does_not_inherit_credentials(monkeypatch, stop):
    import sys
    from threading import Event
    from app.runtime.owned_process import start_owned_process
    started = Event()
    processes = []
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-key-never-sent")
    monkeypatch.setenv("HTTPS_PROXY", "http://unwanted-proxy.invalid")
    def launch(command, **kwargs):
        assert "OPENAI_API_KEY" not in kwargs["env"] and "HTTPS_PROXY" not in kwargs["env"]
        process = start_owned_process([sys.executable, "-B", "-c", "import time; time.sleep(60)"], **kwargs)
        processes.append(process)
        started.set()
        return process
    monkeypatch.setattr("app.capabilities.web.start_owned_process", launch)
    cancellation = CancellationSource()
    def cancel():
        if started.wait(5):
            sleep(0.05)
            cancellation.cancel()
    thread = Thread(target=cancel, daemon=True) if stop == "cancel" else None
    if thread is not None:
        thread.start()
    error = TaskCancelled if stop == "cancel" else CapabilityExecutionError
    with pytest.raises(error):
        run_web_worker({"operation": "read", "arguments": {"url": "https://example.org/"}},
            timeout=0.1 if stop == "timeout" else 5, cancellation=cancellation.token)
    if thread is not None:
        thread.join(1)
    assert len(processes) == 1 and processes[0].poll() is not None
    assert not processes[0]._release.alive


def test_portable_web_import_data_and_license_gate():
    from tools.verify_web_runtime import verify_web_runtime
    assert verify_web_runtime()["network_requests"] == 0


def test_stale_cloud_catalog_cannot_execute_after_mode_change(tmp_path, monkeypatch):
    from app.agent.bootstrap import build_agent_runtime
    from app.settings.agent import AgentFeatureConfig
    from tests.test_t3_orchestration import Replay, call
    model = Replay([])
    def switch_then_call(messages):
        model.mode = "local"
        return call("web.search", {"query": "fixture"})
    model.responses = iter([switch_then_call, ModelResponse.text("Web tools are unavailable.")])
    monkeypatch.setattr("app.capabilities.web.run_web_worker", lambda *a, **k: pytest.fail("Stale web call dispatched"))
    runtime = build_agent_runtime(model, config=AgentFeatureConfig(filesystem_stat_enabled=True, web_search_enabled=True),
        portable_root=tmp_path, state_directory=tmp_path / "state")
    try:
        result = runtime.run([{"role": "user", "content": "search"}], session_id="chat", turn_id="turn-1",
            portable_root=tmp_path, allowed_read_roots=(tmp_path,))
        assert result.settled_calls[0].result.error.code == CapabilityErrorCode.DISABLED_CAPABILITY
    finally:
        runtime.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Real relocatable Windows runtime")
def test_relocated_web_runtime_keeps_native_libraries_data_and_notices(tmp_path):
    from importlib.metadata import distribution
    import shutil
    import sys
    from app.capabilities.project_verification import run_worker
    root = Path(__file__).resolve().parents[1]
    staging = tmp_path / "staged node"
    python = staging / "runtime/python"
    python.mkdir(parents=True)
    source_python = Path(sys.executable).parent
    for source in source_python.iterdir():
        if source.is_file():
            shutil.copy2(source, python / source.name)
    site = source_python / "Lib/site-packages"
    names = [line.split("==")[0] for line in (root / "requirements-web.txt").read_text().splitlines()
        if line and not line.startswith("#")]
    for name in (*names, "certifi", "click", "six"):
        package = distribution(name)
        for entry in package.files or ():
            source = Path(package.locate_file(entry)).resolve()
            try:
                relative = source.relative_to(site.resolve())
            except ValueError:
                continue  # Never copy absolute-path console launchers.
            if source.is_file() and "__pycache__" not in relative.parts:
                target = python / "Lib/site-packages" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    for name in ("requirements-web.txt", "THIRD_PARTY_NOTICES.md", "tools/verify_web_runtime.py"):
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, target)
    (staging / "app").mkdir()
    shutil.copy2(root / "app/__init__.py", staging / "app/__init__.py")
    shutil.copytree(root / "app/web", staging / "app/web", ignore=shutil.ignore_patterns("__pycache__"))
    relocated = tmp_path / "relocated node"
    staging.rename(relocated)
    command = [str(relocated / "runtime/python/python.exe"), "-B", "-m", "tools.verify_web_runtime"]
    result = run_worker(command, cwd=tmp_path, timeout=20, cancellation=CancellationToken())
    assert result["exit_code"] == 0 and result["stop_reason"] is None, result["output"]
    assert json.loads(result["output"])["passed"] and result["owned_processes_released"]


def test_startup_and_settings_switch_share_the_effective_web_preference(tmp_path, monkeypatch):
    import app.startup as startup
    from app.settings.agent import AgentFeatureConfig
    from app.settings.cloud import load_cloud_config
    from app.runtime.skills import SkillRegistry
    from app.inference.engine import InferenceUnavailable
    from tests.test_t3_orchestration import Replay
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import MainWindow
    root = tmp_path / "application"
    root.mkdir()
    monkeypatch.setattr(startup, "PATHS", SimpleNamespace(root=root, state=root / "state",
        config=root / "config", models=root / "models"))
    monkeypatch.setattr(startup, "load_model_config", lambda: (_ for _ in ()).throw(InferenceUnavailable("No local fixture")))
    monkeypatch.setattr(startup, "load_cloud_config", lambda: load_cloud_config().model_copy(update={"default_mode": "cloud"}))
    replay = Replay([])
    replay.config = load_cloud_config()
    replay.active_model = "fixture"
    replay.has_api_key = False
    monkeypatch.setattr(startup, "OpenAIResponsesInferenceEngine", lambda *a, **k: replay)
    config = AgentFeatureConfig(filesystem_stat_enabled=True, web_search_enabled=True)
    service, _, _, inference = startup.build_application(agent_config_override=config,
        skill_registry_override=SkillRegistry(global_root=tmp_path / "skills"))
    assert service is not None and "web.search" in service.agent_capabilities
    qt = QApplication.instance() or QApplication([])
    window = MainWindow(service, "TEST", inference=inference)
    try:
        assert window.web_search_toggle.isChecked()
        window.web_search_toggle.click()
        assert not service.web_settings.enabled and "web.search" not in service.agent_capabilities
        saved = WebSearchSettings(JsonStore(root / "state/web_search_v1.json"))
        assert not saved.enabled
        window.web_search_toggle.click()
        assert "web.search" in service.agent_capabilities
    finally:
        window.close()
        service.shutdown()
        inference.close()
        qt.processEvents()
