"""Local-only tests of the deployment tools, transport commands and vault."""
from dataclasses import replace
from ftplib import error_perm
from hashlib import sha256
from itertools import count
from pathlib import PurePosixPath
from types import SimpleNamespace
import ssl

import pytest
from pydantic import ValidationError

from app.capabilities.catalog import build_builtin_registry
from app.capabilities.contracts import CapabilityContext, CapabilityErrorCode
from app.deployment import ftps
from app.deployment.profiles import DeploymentProfile, DeploymentVault
from app.deployment.service import DeploymentService
from app.execution.executor import CapabilityExecutor
from app.runtime.cancellation import CancellationSource, CancellationToken, TaskCancelled
from app.security.default_permissions import build_default_permission_gate
from app.security.host_access import HostAccessPolicy
from app.security.permissions import ApprovalManager, ApprovalStatus, PermissionDecision, prepare_capability_call
from app.settings.agent import AgentFeatureConfig
from app.vault.profiles import ProfileManager


PASSWORD = "synthetic-password-never-printed"
USER = "synthetic-private-username"


def profile(**updates):
    return DeploymentProfile.model_validate({"name": "site", "source": "example/dist",
        "host": "ftp.example.test", "remote_root": "/web", "credential_ref": "test-site", **updates})


class FakeServer:
    def __init__(self):
        self.files = {"/web/index.html": b"old", "/web/unmanaged.html": b"unmanaged"}
        self.directories = {"/web"}
        self.mutations = []
        self.events = []
        self.fail_at = None
        self.special_entries = []

    def open(self, *, context, timeout, encoding):
        self.context = context
        assert timeout > 0 and encoding == "utf-8"
        return FakeFTP(self)


class FakeFTP:
    def __init__(self, server):
        self.server = server
        self.sock = self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def getpeercert(self, binary_form):
        assert binary_form
        return b"synthetic-leaf"

    def connect(self, host, port):
        assert host == "ftp.example.test" and port == 21
        self.server.events.append("connect")

    def auth(self):
        self.server.events.append("tls")
        if self.server.fail_at == "tls":
            raise ssl.SSLCertVerificationError(PASSWORD)

    def login(self, username, password):
        assert self.server.events[-1] == "tls"
        assert username == USER and password == PASSWORD
        self.server.events.append("login")
        if self.server.fail_at == "login":
            raise error_perm("530 " + PASSWORD)

    def prot_p(self):
        self.server.events.append("protected_data")
        if self.server.fail_at == "data":
            raise error_perm("522 " + PASSWORD)

    def set_pasv(self, enabled):
        assert enabled and self.trust_server_pasv_ipv4_address is False

    def cwd(self, path):
        assert path == "/web"

    def pwd(self):
        return "/web"

    def retrlines(self, command, callback):
        assert command.startswith("MLSD ") and self.server.events[-1] == "protected_data"
        directory = command[5:]
        assert directory in self.server.directories
        if self.server.fail_at == "list":
            raise error_perm("425 " + PASSWORD)
        for items, kind in ((self.server.directories, "dir"), (self.server.files, "file")):
            for path in sorted(items):
                value = PurePosixPath(path)
                if str(value.parent) == directory:
                    callback(f"type={kind}; {value.name}")
        if directory == "/web":
            for line in self.server.special_entries:
                callback(line)

    def retrbinary(self, command, callback, **_):
        assert command.startswith("RETR ")
        callback(self.server.files[command[5:]])

    def storbinary(self, command, stream, callback, **_):
        path = command.removeprefix("STOR ")
        assert path.startswith("/web/") and PurePosixPath(path).name.startswith("_orsi_upload_")
        content = stream.read()
        self.server.files[path] = content
        self.server.mutations.append(("store", path))
        callback(content)

    def rename(self, old, new):
        if self.server.fail_at == new:
            raise error_perm("550 " + PASSWORD)
        self.server.files[new] = self.server.files.pop(old)
        self.server.mutations.append(("rename", new))

    def delete(self, path):
        assert path.startswith("/web/")
        self.server.mutations.append(("delete", path))
        del self.server.files[path]

    def mkd(self, path):
        assert path.startswith("/web/")
        self.server.directories.add(path)
        self.server.mutations.append(("mkdir", path))


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    root = tmp_path / "node"
    source = root / "workspace/example/dist"
    source.mkdir(parents=True)
    (source / "index.html").write_bytes(b"new")
    manager = ProfileManager(root)
    session = manager.create(root / "private", mode="portable", password=b"synthetic vault password")
    store = DeploymentVault(session, root)
    store.configure(profile(), USER, PASSWORD)
    server = FakeServer()
    monkeypatch.setattr(ftps, "SecureFTP", server.open)
    service = DeploymentService(root, store)
    config = AgentFeatureConfig()
    registry = build_builtin_registry(config, application_root=root, state_directory=root / "state",
                                      deployment=service)
    gate = build_default_permission_gate(config, HostAccessPolicy.portable_root(root), (),
                                         deployment_enabled=True)
    approvals = ApprovalManager()
    executor = CapabilityExecutor()
    ids = count()

    def prepare(tool_name, **kwargs):
        context = CapabilityContext(str(next(ids)), "conversation", "turn", root, (), CancellationToken())
        tool = registry.resolve("deploy." + tool_name)
        return prepare_capability_call(tool, kwargs, context)

    def run(tool_name, *, approved=True, prepared=None, **kwargs):
        prepared = prepared or prepare(tool_name, **kwargs)
        evaluation = gate.evaluate(prepared)
        if tool_name in {"publish", "rollback"}:
            assert evaluation.decision is PermissionDecision.ASK
            request = approvals.request(evaluation)
            approvals.resolve(request.approval_id, ApprovalStatus.APPROVED if approved else ApprovalStatus.DENIED)
            auth = approvals.authorize(evaluation, approval_id=request.approval_id)
        else:
            assert evaluation.decision is PermissionDecision.ALLOW
            auth = approvals.authorize(evaluation)
        return executor.execute(prepared, auth)

    try:
        yield root, source, store, server, service, registry, prepare, run
    finally:
        manager.lock()


def preview(run, **kwargs):
    result = run("preview", profile="site", **kwargs)
    assert result.success, result.error
    return result.output


def test_profiles_validate_and_reject_credentials_or_command_fields():
    assert profile().port == 21
    for invalid in ({"source": "../escape"}, {"source": "C:/escape"}, {"source": "NUL/site"},
                    {"remote_root": "/web/../escape"}, {"remote_root": "/web\\elsewhere"},
                    {"remote_root": "/web\r\nDELE index.html"}, {"host": "ftp://test"},
                    {"protocol": "ftp"}, {"password": PASSWORD}, {"command": "execute"},
                    {"public_url": "http://site.test"}, {"public_url": "https://user:pass@site.test/"}):
        with pytest.raises(ValidationError) as error:
            profile(**invalid)
        assert PASSWORD not in str(error.value)


def test_dry_run_approval_verified_upload_and_noop(deployment):
    _, source, _, server, _, registry, prepare, run = deployment
    assert set(registry.model_visible_names) == {f"deploy.{name}" for name in ("preview", "publish", "verify", "rollback", "status")}
    from app.conversation.prompt import compact_agent_system_prompt
    from app.security.host_access import HostReadScope
    prompt = compact_agent_system_prompt(HostReadScope.PORTABLE_ROOT, registry.model_visible_names)
    assert "deploy.publish" in prompt and "Never ask for credentials in chat" in prompt
    assert USER not in prompt and PASSWORD not in prompt
    assert run("status").output == {"profiles": ["site"]}
    assert run("verify", profile="site").output["files_verified"] == 0
    (source / "same.css").write_bytes(b"same")
    (source / "assets").mkdir()
    (source / "assets/new.css").write_bytes(b"css")
    server.files["/web/same.css"] = b"same"
    plan = preview(run)
    assert plan["dry_run"] and plan["counts"] == {"create": 1, "update": 1, "delete": 0, "unchanged": 1}
    assert not server.mutations
    prepared = prepare("publish", profile="site", plan_id=plan["plan_id"])
    assert prepared.request.resource_identity == plan["plan_id"]
    assert "UPDATE  index.html" in prepared.request.approval_preview
    assert "CREATE  assets/new.css" in prepared.request.approval_preview
    assert "CREATE DIRECTORY  assets" in prepared.request.approval_preview
    assert run("publish", prepared=prepared, approved=False).error.code == CapabilityErrorCode.PERMISSION_DENIED
    assert not server.mutations
    applied = run("publish", profile="site", plan_id=plan["plan_id"])
    assert applied.success and applied.output["files_verified"] == 2 and applied.output["backup"]
    assert applied.output["plan_sha256"] == plan["plan_id"]
    assert server.files["/web/index.html"] == b"new" and server.files["/web/assets/new.css"] == b"css"
    assert server.files["/web/unmanaged.html"] == b"unmanaged"
    assert not any(kind == "delete" for kind, _ in server.mutations)
    assert run("verify", profile="site").output["files_verified"] == 3
    before = list(server.mutations)
    noop = run("publish", profile="site", plan_id=preview(run)["plan_id"])
    assert noop.output["status"] == "no_changes" and server.mutations == before
    assert run("status", profile="site").output["rollback_snapshot"]


@pytest.mark.parametrize("change", ["build", "remote", "new-file", "directory"])
def test_changed_approved_plan_needs_a_new_preview(deployment, change):
    _, source, _, server, _, _, prepare, run = deployment
    if change == "directory":
        (source / "assets").mkdir()
        (source / "assets/a.css").write_bytes(b"CSS")
    prepared = prepare("publish", profile="site", plan_id=preview(run)["plan_id"])
    if change == "build":
        (source / "index.html").write_bytes(b"changed build")
    elif change == "remote":
        server.files["/web/index.html"] = b"changed on host"
    elif change == "new-file":
        (source / "added.html").write_bytes(b"added build")
    else:
        server.directories.add("/web/assets")
    result = run("publish", prepared=prepared)
    assert not result.success and "changed" in result.error.message and not server.mutations


@pytest.mark.parametrize("operation", ["publish", "rollback"])
@pytest.mark.parametrize("review_required", [True, False], ids=["review", "automatic"])
def test_deployment_follows_tool_approval_setting(deployment, operation, review_required):
    from time import monotonic
    from app.agent.tool_host import ToolHost, _DeadlineCancellationToken
    from app.execution.audit import CapabilityCrashJournal, JournaledCapabilityExecutor
    from app.inference.engine import InferenceEngine
    from app.inference.protocol import ModelCapabilityCall

    class UnusedModel(InferenceEngine):
        def respond(self, messages):
            raise AssertionError("The tool host does not need model inference for approval.")

    root, _, _, server, _, registry, _, run = deployment
    permissions = build_default_permission_gate(AgentFeatureConfig(), HostAccessPolicy.portable_root(root), (),
                                                deployment_enabled=True)
    approvals = ApprovalManager()
    seen = []

    def reject(record):
        seen.append(record)
        approvals.resolve(record.approval_id, ApprovalStatus.DENIED)

    host = ToolHost(model=UnusedModel(), registry=registry, permission_gate=permissions, approval_manager=approvals,
                    executor=JournaledCapabilityExecutor(CapabilityExecutor(), CapabilityCrashJournal(root / "journal.json")),
                    approval_requester=reject)
    host.set_tool_approval_required(review_required)
    activity = []
    token = CancellationToken()
    compared = host._process_call(ModelCapabilityCall(provider_call_id="preview", capability="deploy.preview",
                                                       arguments={"profile": "site"}),
                                  internal_call_id="preview-test", advertised_names={"deploy.preview"},
                                  session_id="conversation", turn_id="turn", portable_root=root,
                                  allowed_read_roots=(root,), host_access_policy=None, cancellation=token,
                                  started=monotonic(), user_cancellation=token, activity_observer=activity.append,
                                  deadline_cancellation=_DeadlineCancellationToken(monotonic, None))
    assert compared.result.success
    assert "Connecting to the website host over FTPS…" in activity
    assert "Compared 1 of 1 website files…" in activity
    if operation == "rollback":
        assert run("publish", profile="site", plan_id=preview(run)["plan_id"]).success
    before = list(server.mutations)
    arguments = {"profile": "site", "plan_id": preview(run, operation=operation)["plan_id"]}
    capability = f"deploy.{operation}"
    outcome = host._process_call(ModelCapabilityCall(provider_call_id="model", capability=capability, arguments=arguments),
                                 internal_call_id="approval-test", advertised_names={capability},
                                 session_id="conversation", turn_id="turn", portable_root=root,
                                 allowed_read_roots=(root,), host_access_policy=None, cancellation=token,
                                 started=monotonic(), user_cancellation=token,
                                 deadline_cancellation=_DeadlineCancellationToken(monotonic, None))
    record, = approvals.records
    if review_required:
        assert len(seen) == 1 and "index.html" in seen[0].approval_preview
        assert outcome.result.error.code == CapabilityErrorCode.PERMISSION_DENIED
        assert record.status == ApprovalStatus.DENIED and server.mutations == before
    else:
        assert not seen and outcome.result.success, outcome.result.error
        assert record.status == ApprovalStatus.CONSUMED and server.mutations != before
        assert server.files["/web/index.html"] == (b"new" if operation == "publish" else b"old")


def test_exclusions_and_reparse_or_hardlink_escape(deployment):
    root, source, _, server, _, _, _, run = deployment
    for directory in (".git", "node_modules", "runtime", "state", ".venv", "__pycache__"):
        (source / directory).mkdir()
        (source / directory / "sensitive.txt").write_text(PASSWORD)
    for name in (".env.production", "credentials.json", "private.pem", "id_rsa", "bundle.js.map", "hidden.php.txt"):
        (source / name).write_text(PASSWORD)
    assert preview(run)["changes_sample"] == {"index.html": "update"}
    outside = root / "outside.txt"
    outside.write_bytes(b"private")
    link = source / "linked.txt"
    link.hardlink_to(outside)
    result = run("preview", profile="site")
    assert not result.success and "hard-linked" in result.error.message and not server.mutations
    link.unlink()
    outside_dir = root / "external"
    outside_dir.mkdir()
    (outside_dir / "secret.txt").write_bytes(b"private")
    if source.drive:
        from _winapi import CreateJunction
        CreateJunction(str(outside_dir), str(source / "junction"))
    else:
        (source / "junction").symlink_to(outside_dir, target_is_directory=True)
    result = run("preview", profile="site")
    assert not result.success and "symlink or junction" in result.error.message and not server.mutations


def test_remote_alias_and_symlink_are_refused(deployment):
    _, _, _, server, _, _, _, run = deployment
    server.special_entries.append("type=OS.unix=slink; index.html")
    result = run("preview", profile="site")
    assert not result.success and "ambiguous" in result.error.message and not server.mutations


@pytest.mark.parametrize(("stage", "message"), [
    ("tls", "certificate validation failed"), ("login", "login failed"), ("data", "refused protected passive")])
def test_private_login_and_tls_fail_closed(deployment, stage, message, caplog):
    _, _, _, server, _, _, _, run = deployment
    server.fail_at = stage
    result = run("verify", profile="site")
    assert not result.success and message in result.error.message
    assert server.context.check_hostname and server.context.verify_mode == ssl.CERT_REQUIRED
    assert server.context.minimum_version >= ssl.TLSVersion.TLSv1_2
    if stage == "tls":
        assert "login" not in server.events
    assert PASSWORD not in result.model_dump_json() and PASSWORD not in caplog.text
    assert USER not in result.model_dump_json() and not server.mutations


def test_certificate_pin_rejected_before_credentials(deployment):
    _, _, store, server, _, _, _, run = deployment
    store.configure(profile(certificate_sha256="0" * 64), USER, PASSWORD)
    result = run("verify", profile="site")
    assert not result.success and "SHA-256 pin" in result.error.message
    assert server.events == ["connect", "tls"]
    store.configure(profile(certificate_sha256=sha256(b"synthetic-leaf").hexdigest()), USER, PASSWORD)
    assert run("verify", profile="site").success


def test_backup_failure_blocks_writes(deployment, monkeypatch):
    _, _, store, server, _, _, _, run = deployment
    plan = preview(run)
    save = store.save

    def fail_snapshot(profile, state, backup=None):
        if backup is not None:
            raise OSError(PASSWORD)
        save(profile, state)

    monkeypatch.setattr(store, "save", fail_snapshot)
    result = run("publish", profile="site", plan_id=plan["plan_id"])
    assert not result.success and "backup" in result.error.message and PASSWORD not in result.error.message
    assert not server.mutations
    assert not run("status", profile="site").output["rollback_snapshot"]


def test_publish_recovers_lost_rename_reply_without_reuploading(deployment, monkeypatch):
    _, _, _, server, _, _, _, run = deployment
    rename = FakeFTP.rename

    def lost_reply(self, old, new):
        rename(self, old, new)
        raise TimeoutError("synthetic lost acknowledgement")

    monkeypatch.setattr(FakeFTP, "rename", lost_reply)
    result = run("publish", profile="site", plan_id=preview(run)["plan_id"])

    assert result.success and result.output["status"] == "verified"
    assert result.output["ftps_recovered"] and result.output["files_verified"] == 1
    assert [kind for kind, _ in server.mutations] == ["store", "rename"]
    assert server.events.count("connect") == 3


def test_passive_listing_failure_keeps_operation_and_safe_reply_code(deployment):
    _, _, _, server, _, _, _, run = deployment
    server.fail_at = "list"
    result = run("preview", profile="site")
    assert not result.success
    assert "list directory / (server reply 425)" in result.error.message
    assert PASSWORD not in result.error.message and not server.mutations


def test_cancelled_publish_preserves_last_verified_count_and_backup(deployment, monkeypatch):
    _, source, _, _, service, _, prepare, run = deployment
    (source / "z.html").write_bytes(b"additional file")
    plan_id = preview(run)["plan_id"]
    prepared = prepare("publish", profile="site", plan_id=plan_id)
    cancellation = CancellationSource()

    # Make the first verified file emit a progress update without waiting.
    monkeypatch.setattr("app.deployment.service.monotonic", count().__next__)

    def activity(message):
        if message == "Verified changes to 1 of 2 website files…":
            cancellation.cancel()

    context = replace(prepared.context, cancellation=cancellation.token, activity_observer=activity,
                      authorized_resource=prepared.request.resource,
                      authorized_resource_identity=prepared.request.resource_identity)
    with pytest.raises(TaskCancelled):
        service.apply("site", plan_id, "publish", context)
    receipt = run("status", profile="site").output["recent"][0]
    assert receipt["status"] == "interrupted" and receipt["backup"] and receipt["files_verified"] == 1


def test_ftps_cancellation_interrupts_a_blocked_socket():
    import socket
    from threading import Timer
    from time import monotonic

    cancellation = CancellationSource()
    local, peer = socket.socketpair()
    with local, peer:
        local.settimeout(2)
        with local.makefile("rb") as stream:
            timer = Timer(0.05, cancellation.cancel)
            with ftps._interrupt_on_cancel(SimpleNamespace(sock=local), cancellation.token):
                timer.start()
                started = monotonic()
                try:
                    try:
                        assert stream.read(1) == b""
                    except OSError as exc:
                        assert not isinstance(exc, TimeoutError)
                    assert cancellation.token.is_cancelled and monotonic() - started < 1
                finally:
                    timer.join()


def test_publish_only_downloads_changed_files_after_preview(deployment, monkeypatch):
    _, source, _, server, _, _, _, run = deployment
    for i in range(140):
        (source / f"stable{i}.css").write_bytes(b"unchanged")
        server.files[f"/web/stable{i}.css"] = b"unchanged"
    original = FakeFTP.retrbinary
    reads = []

    def read(self, command, callback, **kwargs):
        reads.append(command)
        return original(self, command, callback, **kwargs)

    monkeypatch.setattr(FakeFTP, "retrbinary", read)
    plan = preview(run)
    assert len(reads) == 141
    reads.clear()
    result = run("publish", profile="site", plan_id=plan["plan_id"])

    assert result.success and result.output["files_verified"] == 1
    assert result.output["files_compared_in_preview"] == 141
    assert len(reads) == 4
    assert reads.count("RETR /web/index.html") == 3


def test_partial_deployment_then_restore_verified_backup(deployment):
    _, source, _, server, _, _, _, run = deployment
    (source / "z.html").write_bytes(b"more")
    server.fail_at = "/web/z.html"
    result = run("publish", profile="site", plan_id=preview(run)["plan_id"])
    assert not result.success and "1 changes were verified" in result.error.message
    assert "rename staged upload to z.html (server reply 550)" in result.error.message
    assert PASSWORD not in result.error.message
    status = run("status", profile="site").output
    assert status["rollback_snapshot"] and status["recent"][0]["status"] == "partial_or_unverified"
    assert server.files["/web/index.html"] == b"new" and "/web/z.html" not in server.files
    verification = run("verify", profile="site").output
    assert verification["manifest_status"] == "partial_or_changed"
    assert verification["files_checked"] == 2 and verification["files_verified"] == 1
    assert verification["paths_matching_previous"] == 1 and verification["unexpected_paths"] == 0
    server.fail_at = None
    rollback = preview(run, operation="rollback")
    assert rollback["changes_sample"] == {"index.html": "update"}
    assert run("rollback", profile="site", plan_id=rollback["plan_id"]).success
    assert server.files["/web/index.html"] == b"old"


def test_delete_is_opt_in_only_for_managed_paths_and_rollback_is_bound(deployment):
    _, source, store, server, _, _, _, run = deployment
    (source / "extra.html").write_bytes(b"extra")
    assert not run("preview", profile="site", delete=True).success
    assert run("publish", profile="site", plan_id=preview(run)["plan_id"]).success
    assert not run("preview", profile="site", operation="rollback").success
    store.configure(profile(allow_delete=True), USER, PASSWORD)
    assert preview(run, operation="rollback", delete=True)["changes_sample"]["extra.html"] == "delete"
    (source / "extra.html").unlink()
    assert preview(run)["counts"]["delete"] == 0
    plan = preview(run, delete=True)
    assert plan["changes_sample"] == {"extra.html": "delete"}
    assert run("publish", profile="site", plan_id=plan["plan_id"]).success
    assert "/web/extra.html" not in server.files and "/web/unmanaged.html" in server.files
    assert run("rollback", profile="site", plan_id=preview(run, operation="rollback")["plan_id"]).success
    assert server.files["/web/extra.html"] == b"extra"


def test_noop_rollback_restores_managed_map_and_reads_legacy_state(deployment):
    _, source, store, server, service, _, _, run = deployment
    assert run("publish", profile="site", plan_id=preview(run)["plan_id"]).success
    (source / "index.html").write_bytes(b"newer")
    assert run("publish", profile="site", plan_id=preview(run)["plan_id"]).success
    state = store.state(profile())
    state["recent"][0]["status"] = "interrupted"
    store.save(profile(), state)
    server.files["/web/index.html"] = b"new"
    plan = preview(run, operation="rollback")
    assert not plan["changes_sample"]
    result = run("rollback", profile="site", plan_id=plan["plan_id"])
    assert result.success and result.output["status"] == "no_changes"
    assert run("verify", profile="site").output["files_verified"] == 1
    state = store.state(profile())
    assert state["managed"] == {"index.html": sha256(b"new").hexdigest()}
    del state["attempt"]["restored"]
    store.save(profile(), {**state, "managed": "previous_managed"})
    assert service.state(profile())["managed"] == state["managed"]
    assert run("verify", profile="site").output["files_verified"] == 1


def test_changing_account_invalidates_plan_and_backup(deployment):
    _, _, store, server, _, _, _, run = deployment
    assert run("publish", profile="site", plan_id=preview(run)["plan_id"]).success
    plan = preview(run)
    store.configure(profile(), "other-private-account", PASSWORD)
    assert not run("status", profile="site").output["rollback_snapshot"]
    from app.capabilities.contracts import CapabilityExecutionError
    with pytest.raises(CapabilityExecutionError, match="Run deploy.preview"):
        run("publish", profile="site", plan_id=plan["plan_id"])
    assert len(server.mutations) == 2


def test_publish_requires_configured_https_verification(deployment):
    _, _, store, server, service, _, _, run = deployment
    store.configure(profile(public_url="https://example.test/"), USER, PASSWORD)
    checks = []

    def failed_check(url, cancellation, *, login, expected):
        checks.append(url)
        assert server.files["/web/index.html"] == b"new"
        assert expected == (3, sha256(b"new").hexdigest())
        raise ftps.DeploymentError("Synthetic HTTPS verification failure.")

    service.public_check = failed_check
    result = run("publish", profile="site", plan_id=preview(run)["plan_id"])
    assert not result.success and "FTPS finished" in result.error.message and checks == ["https://example.test/"]
    receipt = run("status", profile="site").output["recent"][0]
    assert receipt["status"] == "verified" and receipt["files_verified"] == 1 and receipt["backup"]
    assert receipt["https"] == "failed"
    assert run("status", profile="site").output["managed_files"] == 1


@pytest.mark.parametrize(("status", "challenge", "expected"), [
    (200, None, "verified"), (401, 'Basic realm="Dev"', "verified_authenticated"),
    (401, 'Digest realm="Dev"', None), (302, None, None),
])
def test_website_login_used_only_for_basic_challenge(monkeypatch, status, challenge, expected):
    from contextlib import nullcontext
    from email.message import Message
    from io import BytesIO
    from urllib.error import HTTPError

    url = "https://example.test/"
    requests, lookups = [], []

    def open_request(request, *, timeout):
        assert request.full_url == url
        requests.append(request.get_header("Authorization"))
        if len(requests) > 1 or status == 200:
            return nullcontext(SimpleNamespace(status=200))
        headers = Message()
        if challenge:
            headers["WWW-Authenticate"] = challenge
        headers["Location"] = "https://other.example.test/"
        raise HTTPError(url, status, "synthetic", headers, BytesIO())

    def opener(*handlers):
        assert any(isinstance(handler, ftps._NoRedirect) for handler in handlers)
        return SimpleNamespace(open=open_request)

    def login():
        lookups.append(True)
        return ("dev", "secret")

    monkeypatch.setattr(ftps, "build_opener", opener)
    if expected:
        assert ftps.verify_https(url, CancellationToken(), login=login) == {
            "https": expected, "served_build": "no_matching_local_path"}
    else:
        with pytest.raises(ftps.DeploymentError):
            ftps.verify_https(url, CancellationToken(), login=login)
    assert requests[0] is None
    assert requests[1:] == (["Basic ZGV2OnNlY3JldA=="] if expected == "verified_authenticated" else [])
    assert len(lookups) == len(requests) - 1


@pytest.mark.parametrize(("body", "verdict"), [
    (b"new", "page_matches"), (b"old", "page_differs"),
    (b"new extra", "page_differs"), (b"ne", "page_differs"),
])
def test_https_reachability_and_expected_page_bytes_are_separate(monkeypatch, body, verdict):
    from io import BytesIO

    class Response(BytesIO):
        status = 200

    def open_request(request, *, timeout):
        assert request.get_header("Accept-encoding") == "identity"
        return Response(body)

    monkeypatch.setattr(ftps, "build_opener", lambda *_: SimpleNamespace(open=open_request))
    result = ftps.verify_https("https://example.test/", CancellationToken(),
                               expected=(3, sha256(b"new").hexdigest()))
    assert result == {"https": "verified", "served_build": verdict}


def test_website_login_is_separate_and_bound_to_saved_url(deployment):
    _, _, store, _, _, _, _, _ = deployment
    configured = profile(public_url="https://example.test/")
    store.configure(configured, None, None, website_login=("dev", "secret"))
    assert store.login(configured) == (USER, PASSWORD)
    assert store.website_login(store.profile("site")) == ("dev", "secret")
    assert store.website_login(profile(public_url="https://example.test/other")) is None
    assert store.website_login(profile(public_url="https://other.example.test/")) is None
    store.configure(configured, None, None, website_login=())
    assert store.website_login(configured) is None


def test_missing_profile_backup_disabled_and_portable_resolution(deployment):
    root, source, store, _, service, _, prepare, run = deployment
    assert not run("verify", profile="missing").success
    assert not run("preview", profile="site", operation="rollback").success
    assert service.source(profile()) == source
    moved = DeploymentService(root.with_name("moved"), store)
    assert moved.source(profile()) == root.with_name("moved") / "workspace/example/dist"
    assert moved.configuration(profile()) == service.configuration(profile())
    store.configure(profile(backup="off"), USER, PASSWORD)
    plan = preview(run)
    prepared = prepare("publish", profile="site", plan_id=plan["plan_id"])
    arguments = prepared.capability.validate_arguments({"profile": "site", "plan_id": plan["plan_id"]})
    from app.capabilities.contracts import CapabilityExecutionError
    with pytest.raises(CapabilityExecutionError, match="explicit approval"):
        prepared.capability.execute(arguments, replace(prepared.context, authorized_resource=str(source)))
    assert run("publish", prepared=prepared).success
    assert not run("status", profile="site").output["rollback_snapshot"]
    assert all(PASSWORD.encode() not in file.read_bytes() and USER.encode() not in file.read_bytes()
               for file in (root / "private").rglob("*") if file.is_file() and file.name != ".lease")


def test_missing_tls_fails_without_connecting(deployment, monkeypatch):
    _, _, _, server, _, _, _, run = deployment
    monkeypatch.setattr(ftps, "ssl", None)
    result = run("verify", profile="site")
    assert not result.success and "bundled Python TLS support is missing" in result.error.message
    assert not server.events


def test_data_channel_reuses_tls_session_and_rejects_different_certificate(monkeypatch):
    class Socket:
        def __init__(self, certificate):
            self.certificate = certificate
            self.session = object()
            self.closed = False

        def getpeercert(self, binary_form):
            assert binary_form
            return self.certificate

        def close(self):
            self.closed = True

        def do_handshake(self):
            pass

    control = Socket(b"control certificate")
    wrapped = Socket(b"different certificate")
    raw = Socket(None)

    def wrap(connection, *, server_hostname, session, do_handshake_on_connect):
        assert connection is raw and server_hostname == "ftp.example.test" and session is control.session
        assert not do_handshake_on_connect
        return wrapped

    tls = ftps.SecureFTP(context=SimpleNamespace(wrap_socket=wrap))
    tls.host, tls.sock, tls._prot_p = "ftp.example.test", control, True
    monkeypatch.setattr(ftps.ssl, "SSLSocket", Socket)
    monkeypatch.setattr(ftps.FTP, "ntransfercmd", lambda *_: (raw, 10))
    with pytest.raises(ftps.DeploymentError, match="certificates differ"):
        tls.ntransfercmd("RETR /web/index.html")
    assert wrapped.closed
    wrapped.certificate = control.certificate
    assert tls.ntransfercmd("RETR /web/index.html") == (wrapped, 10)
    tls._prot_p = False
    with pytest.raises(ftps.DeploymentError, match="not negotiated"):
        tls.ntransfercmd("RETR /web/index.html")


def test_tls_context_does_not_enable_key_logging(tmp_path, monkeypatch):
    keylog = tmp_path / "unsafe-keylog.txt"
    monkeypatch.setenv("SSLKEYLOGFILE", str(keylog))
    assert ftps.tls_context().keylog_filename is None
    assert not keylog.exists()


def test_encrypted_vault_must_be_outside_workspace(tmp_path):
    root = tmp_path / "node"
    (root / "workspace").mkdir(parents=True)
    manager = ProfileManager(root)
    session = manager.create(root / "workspace/private", password=b"test vault passphrase")
    try:
        with pytest.raises(ValueError, match="outside the workspace"):
            DeploymentVault(session, root)
    finally:
        manager.lock()


def test_desktop_setup_enables_tools_without_restart(tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLabel, QLineEdit, QPushButton, QWidget
    from app.ui import website_deployment

    app = QApplication.instance() or QApplication([])
    root = tmp_path / "node"
    root.mkdir()
    desktop = tmp_path / "Desktop"
    source = desktop / "orsi_website"
    source.mkdir(parents=True)
    (source / "index.html").write_text("Public page")
    (source / "font_wdth,wght.ttf").write_bytes(b"font")
    (source / "project.zip.zip").write_bytes(b"private archive")
    manager = ProfileManager(root)
    session = manager.create(root / "private", password=b"synthetic vault password")
    store = DeploymentVault(session, root)
    deployment = DeploymentService(root, store, desktop=desktop)
    registry = build_builtin_registry(AgentFeatureConfig(), application_root=root,
                                      state_directory=root / "state", deployment=deployment)
    assert registry.model_visible_names == ("deploy.status",)
    from app.conversation.prompt import compact_agent_system_prompt
    from app.security.host_access import HostReadScope
    prompt = compact_agent_system_prompt(HostReadScope.PORTABLE_ROOT, registry.model_visible_names)
    assert "check deploy.status before inspecting project files" in prompt
    assert "use the sole saved profile" in prompt
    status = deployment.status(None)
    assert status["profiles"] == [] and status["setup_required"]
    assert "Set up website publishing" in status["setup"]

    def fill_and_save(dialog):
        dialog.findChild(QPushButton, "chooseWebsiteFolder").click()
        fields = {field.accessibleName(): field for field in dialog.findChildren(QLineEdit)}
        fields["FTP hostname"].setText("ftp.example.test")
        fields["Website HTTPS URL (optional)"].setText("https://example.test/")
        fields["Remote folder"].setText("../web")
        for title, value in (("FTP username", USER), ("FTP password", PASSWORD)):
            assert fields[title].echoMode() == (QLineEdit.EchoMode.Password if title.endswith("password") else QLineEdit.EchoMode.Normal)
            fields[title].setText(value)
        for title, value in (("Website username (optional)", "dev"), ("Website password (optional)", "secret")):
            assert fields[title].echoMode() == (QLineEdit.EchoMode.Password if "password" in title else QLineEdit.EchoMode.Normal)
            fields[title].setText(value)
        save = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save)
        save.click()
        assert any("Enter the remote folder" in label.text() for label in dialog.findChildren(QLabel))
        assert store.names() == ()
        fields["Remote folder"].setText("web")
        save.click()
        return dialog.result()

    parent = QWidget()
    monkeypatch.setattr(website_deployment.QFileDialog, "getExistingDirectory", lambda *_: str(source))
    monkeypatch.setattr(QDialog, "exec", fill_and_save)
    server = FakeServer()
    monkeypatch.setattr(ftps, "SecureFTP", server.open)
    try:
        assert website_deployment.configure_website(parent, deployment, busy=lambda: False)
        assert "deploy.publish" in registry.model_visible_names
        assert not server.events
        configured = store.profile("orsi_website")
        assert configured.source_scope == "desktop" and deployment.source(configured) == source
        assert configured.remote_root == "/web"
        context = CapabilityContext("local", "session", "turn", root, (), CancellationToken())
        result = deployment.preview("orsi_website", "publish", False, context)
        assert result["changes_sample"] == {"font_wdth,wght.ttf": "create", "index.html": "update"}
        assert not server.mutations
        manager.lock()
        reopened = DeploymentVault(manager.unlock(b"synthetic vault password"), root)
        assert reopened.profile("orsi_website").remote_root == "/web"
        assert reopened.login(configured) == (USER, PASSWORD)
        assert reopened.website_login(configured) == ("dev", "secret")

        def edit_saved(dialog):
            fields = {field.accessibleName(): field for field in dialog.findChildren(QLineEdit)}
            assert website_deployment.DEPLOYMENT_DIALOG_GRADIENT in dialog.styleSheet()
            for title, expected in (("FTP username", USER), ("Website username (optional)", "dev")):
                field = fields[title]
                assert field.isReadOnly() and field.text() == expected and field.actions()[0].isVisible()
            for title in ("FTP password", "Website password (optional)"):
                field = fields[title]
                assert field.isReadOnly() and not field.text() and field.placeholderText() == "••••••••"
                assert field.echoMode() == QLineEdit.EchoMode.Password and field.actions()[0].isVisible()
            field = fields["Website password (optional)"]
            action = field.actions()[0]
            pencil = action.icon().cacheKey()
            action.trigger()
            assert not field.isReadOnly() and not field.text() and not action.isVisible()
            field.setText("changed synthetic password")
            assert action.isVisible() and action.icon().cacheKey() != pencil
            QTest.keyClick(field, Qt.Key.Key_Return)
            assert dialog.result() == QDialog.DialogCode.Rejected
            assert field.isReadOnly() and action.isVisible() and action.icon().cacheKey() == pencil
            assert reopened.website_login(configured) == ("dev", "secret")

            field = fields["Website username (optional)"]
            action = field.actions()[0]
            action.trigger()
            field.setText("changed synthetic user")
            assert action.isVisible()
            action.trigger()
            assert field.isReadOnly() and dialog.result() == QDialog.DialogCode.Rejected
            dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save).click()
            return dialog.result()

        monkeypatch.setattr(QDialog, "exec", edit_saved)
        assert website_deployment.configure_website(
            parent, DeploymentService(root, reopened, desktop=desktop), busy=lambda: False)
        assert reopened.login(configured) == (USER, PASSWORD)
        assert reopened.website_login(configured) == ("changed synthetic user", "changed synthetic password")
    finally:
        parent.close()
        app.processEvents()
        manager.lock()


def test_portable_node_move_reopens_deployment_and_snapshot(deployment, tmp_path):
    from time import sleep

    root, _, store, server, _, _, _, run = deployment
    assert run("publish", profile="site", plan_id=preview(run)["plan_id"]).success
    moved = tmp_path / "moved-node"
    assert root.resolve().is_relative_to(tmp_path.resolve()) and moved.resolve().is_relative_to(tmp_path.resolve())
    store.session.lock()
    for retry in range(10):
        try:
            root.rename(moved)
            break
        except PermissionError:
            if retry == 9:
                raise
            sleep(0.05)
    manager = ProfileManager(moved)
    session = manager.unlock(b"synthetic vault password")
    try:
        reopened = DeploymentService(moved, DeploymentVault(session, moved))
        context = CapabilityContext("moved", "new-session", "turn", moved, (), CancellationToken())
        assert reopened.status("site")["rollback_snapshot"]
        assert reopened.verify("site", context)["files_verified"] == 1
        assert reopened.preview("site", "rollback", False, context)["counts"]["update"] == 1
        assert server.files["/web/index.html"] == b"new"
    finally:
        manager.lock()
