"""Offline acceptance coverage for the long-turn recovery boundaries."""
import pytest

from app.agent.bootstrap import build_agent_runtime
from app.agent.contracts import AgentRunStatus
from app.agent.feedback import call_fingerprint
from app.capabilities.contracts import CapabilityErrorCode, CapabilityExecutionError
from app.inference.cloud_errors import CloudErrorCode, CloudInferenceError
from app.inference.completion import CompletionMetadata
from app.inference.protocol import ModelResponse, model_capability_calls_message, model_capability_result_message
from app.orchestration.deliverables import requested_deliverables
from app.orchestration.store import RunStore
from app.security.host_access import HostAccessPolicy
from app.settings.agent import AgentFeatureConfig
from app.settings.compaction import CompactionConfig
from tests.test_auto_compaction import Script, call


class InterruptedProcess(BaseException):
    pass


@pytest.fixture
def recovery_app(tmp_path):
    application, project = tmp_path / "runtime", tmp_path / "project"
    application.mkdir()
    project.mkdir()
    source = project / "source.txt"
    source.write_text("disposable input", encoding="utf-8")
    policy = HostAccessPolicy.full_local(application_root=application, user_home=tmp_path, acknowledged=True)
    args = dict(session_id="recovery", turn_id="turn", portable_root=application,
                allowed_read_roots=(project,), host_access_policy=policy)
    runtimes = []

    def make(responses):
        model = Script(responses)
        model.context_length = 20000
        flags = AgentFeatureConfig(filesystem_stat_enabled=True, filesystem_find_enabled=True,
            filesystem_read_text_enabled=True, filesystem_write_text_enabled=True, full_local_read_enabled=True,
            auto_compaction=CompactionConfig(enabled=True,
                soft_threshold=0.75, target_fraction=0.50, recent_tokens=700, summary_tokens=768))
        runtime = build_agent_runtime(model, config=flags, portable_root=application,
            state_directory=application / "state", host_access_policy=policy)
        runtime.set_tool_approval_required(False)
        runtime.set_approval_requester(lambda record: runtime.resolve_approval(record.approval_id, True))
        runtimes.append(runtime)
        return runtime, model

    yield make, args, source
    for runtime in runtimes:
        runtime.shutdown()


def lookup(source):
    return call("filesystem.find", {"path": str(source.parent), "name": source.name}, "find")


def read(path, identity="read"):
    return call("filesystem.read_text", {"path": str(path)}, identity)


def write(path, identity="write"):
    return call("filesystem.write_text", {"path": str(path), "text": "Disposable report."}, identity)


def context_rejection(_):
    raise CloudInferenceError("Synthetic context rejection.", code=CloudErrorCode.CONTEXT_OVERFLOW)


def disconnect(proposal):
    return proposal.model_copy(update={"completion": CompletionMetadata(
        finish_reason="error", interrupted=True, failure_reason="stream_connection",
        observed_function_call=True, request_phase="reply")})


def stop_after_tool(monkeypatch, capability):
    settle = RunStore.settle_tool

    def persist_then_stop(store, node_id, result, **options):
        settle(store, node_id, result, **options)
        if result.capability == capability and result.success:
            raise InterruptedProcess()

    monkeypatch.setattr(RunStore, "settle_tool", persist_then_stop)


@pytest.mark.parametrize("style", ["absolute", "alias", "legacy_alias", "unmatched_digest"])
def test_restart_reconciles_verified_path_receipts(recovery_app, monkeypatch, style):
    make, args, source = recovery_app

    def choose_path(messages):
        output = next(message["result"]["output"] for message in reversed(messages) if message["role"] == "capability")
        reference = output["matches"][0]["path"]
        assert reference.startswith("local-path:")
        return read(source if style == "absolute" else reference)

    runtime, _ = make([lookup(source), choose_path])
    messages = [{"role": "user", "content": "Find and read the project input."}]
    with monkeypatch.context() as patch:
        if style in {"legacy_alias", "unmatched_digest"}:
            start = RunStore.start_tools

            def start_old_format(store, calls, **options):
                digest = call_fingerprint(read(source).capability_calls[0]) if style == "legacy_alias" else "0" * 64
                return start(store, tuple((identity[0], digest) if identity[0] == "filesystem.read_text"
                                          else identity for identity in calls), **options)

            patch.setattr(RunStore, "start_tools", start_old_format)
        stop_after_tool(patch, "filesystem.read_text")
        with pytest.raises(InterruptedProcess):
            runtime.run(messages, **args)

    def finish(restored_messages):
        results = [message["result"] for message in restored_messages if message["role"] == "capability"]
        assert [result["capability"] for result in results] == ["filesystem.find", "filesystem.read_text"]
        assert results[-1]["output"]["text"] == "disposable input"
        return ModelResponse.text("The file was read.")

    restarted, model = make([finish])
    outcome = restarted.run(messages, **args)
    if style == "unmatched_digest":
        assert outcome.status == AgentRunStatus.INCOMPLETE and not model.requests
    else:
        assert outcome.status == AgentRunStatus.COMPLETED, outcome.message
        assert len(model.requests) == 1 and len(outcome.settled_calls) == 2


@pytest.mark.parametrize("use_alias", [False, True])
def test_reconciled_write_distinguishes_a_new_proposal_from_automatic_replay(recovery_app, monkeypatch, use_alias):
    from app.capabilities.contracts import CapabilityResult

    make, args, source = recovery_app
    report = source.parent / "report.txt"
    messages = [{"role": "user", "content": f"Create the report at {report}."}]
    if use_alias:
        # A folder discovered in an earlier turn, with no current-run receipt
        # capable of reconstructing its alias before the new write settles.
        historical = call("filesystem.find", {"path": str(source.parent.parent), "name": source.parent.name},
            "historical-find").capability_calls[0]
        folder = CapabilityResult(call_id="historical-receipt", capability=historical.capability,
            success=True, output={"matches": [{"path": str(source.parent)}]}, duration_ms=0)
        messages[:0] = [model_capability_calls_message((historical,), provider_message_id="earlier"),
            model_capability_result_message(historical, folder.model_dump(mode="json"), provider_message_id="earlier")]

        def write_with_alias(transcript):
            output = next(message["result"]["output"] for message in transcript if message["role"] == "capability")
            reference = output["matches"][0]["path"]
            assert reference.startswith("local-path:")
            return write(f"{reference}/{report.name}")
        proposal = write_with_alias
    else:
        proposal = write(report)
    runtime, _ = make([proposal])
    with monkeypatch.context() as patch:
        stop_after_tool(patch, "filesystem.write_text")
        with pytest.raises(InterruptedProcess):
            runtime.run(messages, **args)

    receipt = runtime._read_run_store(args["session_id"], args["turn_id"]).record.nodes[0]
    if use_alias:
        assert receipt.execution_digest == call_fingerprint(write(report).capability_calls[0])
        assert receipt.call_digest != receipt.execution_digest
    else:
        assert receipt.execution_digest is None
    restarted, model = make([write(report, "repeat"), ModelResponse.text("The report is saved.")])
    outcome = restarted.run(messages, **args)
    assert outcome.status == AgentRunStatus.COMPLETED, outcome.message
    assert len(outcome.settled_calls) == len(model.requests) == 2
    assert outcome.settled_calls[0].result.call_id == receipt.node_id
    assert outcome.settled_calls[1].call.provider_call_id == "repeat"
    assert outcome.settled_calls[1].result.call_id != receipt.node_id
    assert report.read_text(encoding="utf-8") == "Disposable report."


@pytest.mark.parametrize("transient", ["stream", "context"])
@pytest.mark.parametrize("persists", [False, True])
def test_provider_recovery_runs_once_for_an_unfinished_reply(recovery_app, transient, persists):
    make, args, source = recovery_app
    forbidden = source.parent / "partial.txt"
    error = disconnect(write(forbidden)) if transient == "stream" else context_rejection
    runtime, model = make([lookup(source), error, error if persists else ModelResponse.text("The input was found.")])
    messages = [{"role": "user", "content": "Find the local source file."},
        {"role": "assistant", "content": "Old background that can be compacted. " * 300}]
    outcome = runtime.run(messages, **args)
    if not persists:
        assert outcome.status == AgentRunStatus.COMPLETED, outcome.message
    elif transient == "stream":
        assert outcome.status == AgentRunStatus.INCOMPLETE
    else:
        assert outcome.status == AgentRunStatus.CONTEXT_LIMIT
    assert len(model.requests) == 3 and len(outcome.settled_calls) == 1
    assert len(model.summaries) == int(transient == "context")
    assert not forbidden.exists()


@pytest.mark.parametrize(("user_text", "paths"), [
    ("Read source.txt and create a report at C:/Work/Delivery/report.txt.", ("C:/Work/Delivery/report.txt",)),
    ("Copy source.txt to output/report.txt. Then inspect template.docx.", ("output/report.txt",)),
    ("Required deliverables:\n- Final report \x60delivery/report.md\x60\n- Finance \x60model.xlsx\x60\n\nSources:\n- original.csv",
     ("delivery/report.md", "model.xlsx")),
    ("Do not create example.txt. Read source.pdf.", ()),
    ("Write the summary using source.docx.", ()),
    ("Create a note at 'C:/My Work/final report.txt'.", ("C:/My Work/final report.txt",)),
    ("Use an existing source file named report.txt.", ()),
])
def test_explicit_delivery_scope(user_text, paths):
    assert requested_deliverables(user_text) == paths


def test_bare_final_cannot_complete_when_expected_files_lack_evidence(recovery_app):
    make, args, source = recovery_app
    report = source.parent / "report.txt"
    runtime, model = make([lookup(source), ModelResponse.text("Done.")])
    outcome = runtime.run([{"role": "user", "content": f"Find the source and create a report at {report}."}], **args)
    assert outcome.status == AgentRunStatus.INCOMPLETE and outcome.assistant_text is None
    assert len(model.requests) == 2 and len(outcome.settled_calls) == 1
    assert outcome.completion.unverified_claims == ("required_output_files",)
    assert outcome.partial_text.startswith("Done.\n\n")
    assert "report.txt" in outcome.partial_text and not report.exists()
    from app.inference.request_report import request_evidence
    stored, _ = runtime.retained_turn(args["session_id"], args["turn_id"])
    assert stored == outcome
    assert request_evidence(stored.completion)["unverified_claims"] == ["required_output_files"]
