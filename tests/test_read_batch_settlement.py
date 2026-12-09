"""Ordered read evidence and node receipts committed as recoverable batches."""
from errno import EBUSY

import pytest

from app.agent.contracts import AgentRunResult, AgentRunStatus, SettledCall
from app.agent.feedback import failure_result
from app.capabilities.contracts import CapabilityErrorCode, CapabilityFailure, CapabilityResult
from app.conversation.store import ConversationStore, TurnHistoryError
from app.conversation.orchestrator import ConversationService
from app.inference.protocol import ModelCapabilityCall, ModelResponse
from app.orchestration.store import IndexedRunReceipt, RunStore, RunStateUnavailable, command_identity, reclaim_finished_run_slots
from app.state.storage import JsonStore
from app.vault import files as vault_files
from app.vault.engine import Vault
from app.vault.session import ProfileSession
from app.vault.types import CatalogRecordLimit, QuotaExceeded, RecordWrite, State
from app.runtime.cancellation import CancellationSource
from tests.test_t3_orchestration import harness, call, run_arguments


@pytest.fixture
def ledger(tmp_path):
    opened = []
    def make(*, encrypted=True, name='case'):
        root = tmp_path / name; root.mkdir()
        vault = Vault.create(root / 'profile', b'synthetic-read-batch') if encrypted else None
        session = ProfileSession(vault) if vault else None
        state = session.storage_path('state') if session else root / 'state'
        conversation = ConversationStore(state / 'conversation.json')
        turn = conversation.begin_turn('Read these synthetic sources.')
        conversation.start_goal(turn)
        run = RunStore(JsonStore(state / 'run.json'))
        identity = command_identity(conversation.session_id, turn)
        run.begin(identity)
        opened.append((run, session))
        return conversation, run, turn, vault, identity
    yield make
    for run, session in reversed(opened):
        run.close()
        if session: session.lock()


def reads(run, count=4):
    nodes = run.start_tools(tuple(('filesystem.read_text', str(i) * 64) for i in range(count)))
    return tuple(SettledCall(provider_message_id='scope-1',
        call=ModelCapabilityCall(provider_call_id=f'call-{i}', capability='filesystem.read_text',
                                 arguments={'path': f'synthetic-{i}.txt'}),
        result=CapabilityResult(call_id=node, capability='filesystem.read_text', success=True,
            output={'text': f'Synthetic source {i}', 'content_is_untrusted': True}, duration_ms=0))
        for i, node in enumerate(nodes))


@pytest.mark.parametrize('encrypted', [False, True])
def test_batch_matches_single_settlement_and_survives_interrupted_reopen(ledger, encrypted):
    conversation, run, turn, vault, identity = ledger(encrypted=encrypted)
    items = reads(run)
    conversation.record_settled_batch(turn, items)
    run.settle_tools(tuple((item.result.call_id, item.result) for item in items))
    assert conversation.turns()[0].settled_calls == list(items)
    assert all(node.state == 'completed' for node in run.record.nodes)
    restored = ConversationStore(conversation.path)
    assert restored.turns()[0].settled_calls == list(items)
    assert restored.turns()[0].outcome.status == AgentRunStatus.INTERNAL_FAILURE
    reopened_run = RunStore(run.store)
    assert not reopened_run.begin(identity)
    assert reopened_run.record.nodes == run.record.nodes
    reference, reference_run, reference_turn, _, _ = ledger(encrypted=encrypted, name='single')
    for item in items: reference.record_settled(reference_turn, item)
    assert reference.turns()[0].goal == conversation.turns()[0].goal


def test_encrypted_batch_uses_one_commit_for_each_store_stage(ledger, monkeypatch):
    conversation, run, turn, vault, _ = ledger()
    writes = []
    original = vault.write_batch
    def record(batch, **options):
        batch = tuple(batch)
        result = original(batch, **options)
        writes.append(len(batch))
        return result
    monkeypatch.setattr(vault, 'write_batch', record)
    items = reads(run)
    conversation.record_settled_batch(turn, items)
    run.settle_tools(tuple((item.result.call_id, item.result) for item in items))
    assert writes == [5, 5, 4]  # Summary/nodes, head/events, settled nodes.
    assert len(conversation.turns()[0].settled_calls) == 4


@pytest.mark.parametrize("encrypted", [False, True], ids=["plain", "encrypted"])
@pytest.mark.parametrize("after_publication", [False, True], ids=["retry", "read-back"])
def test_single_receipt_fault_recovers_without_duplicate_publication(ledger, monkeypatch, encrypted, after_publication):
    _, run, _, vault, identity = ledger(encrypted=encrypted)
    old_revision = vault._catalog["revision"] if vault else None
    attempts = []
    encrypted_batches = []

    def save(original, value):
        attempts.append(value)
        if len(attempts) == 1:
            if after_publication:
                original()
            raise OSError(EBUSY, "PRIVATE synthetic interruption")
        original()

    with monkeypatch.context() as patch:
        if vault:
            atomic_write = vault_files.atomic_write
            write_batch = vault._write_batch

            def collect_batch(writes, **options):
                encrypted_batches.append(writes)
                return write_batch(writes, **options)

            def write_catalog(path, data):
                if path.name == "state.bin":
                    save(lambda: atomic_write(path, data), path.name)
                else:
                    atomic_write(path, data)

            patch.setattr(vault_files, "atomic_write", write_catalog)
            patch.setattr(vault, "_write_batch", collect_batch)
        else:
            patch.setattr(run.store, "save", lambda value: save(lambda: JsonStore.save(run.store, value), value))
        run.requested()

    assert len(attempts) == (1 if after_publication else 2)
    writes = encrypted_batches if vault else attempts
    assert len(writes) == len(attempts)
    assert len(writes) == 1 or writes[0] == writes[1]
    assert run.record.model_requests == 1
    if vault:
        assert vault.state == State.UNLOCKED and vault._catalog["revision"] == old_revision + 1
    reopened = RunStore(run.store)
    assert not reopened.begin(identity)
    assert reopened.record == run.record


@pytest.mark.parametrize("encrypted", [False, True], ids=["plain", "encrypted"])
def test_receipt_retry_exhaustion_keeps_last_committed_boundary(ledger, monkeypatch, encrypted):
    _, run, _, vault, identity = ledger(encrypted=encrypted)
    previous = run.record
    attempts = []

    def cannot_write():
        attempts.append(True)
        raise OSError(EBUSY, "PRIVATE synthetic interruption")

    with monkeypatch.context() as patch:
        if vault:
            atomic_write = vault_files.atomic_write

            def write_catalog(path, data):
                if path.name == "state.bin":
                    cannot_write()
                atomic_write(path, data)

            patch.setattr(vault_files, "atomic_write", write_catalog)
        else:
            patch.setattr(run.store, "save", lambda _: cannot_write())
        with pytest.raises(RunStateUnavailable, match="while recording a model request") as failure:
            run.requested()

    assert "PRIVATE" not in str(failure.value)
    assert len(attempts) == 2 and run.record == previous
    if vault:
        assert vault.state == State.UNAVAILABLE
        vault.unlock(b"synthetic-read-batch")
    reopened = RunStore(run.store)
    assert not reopened.begin(identity)
    assert reopened.record == previous


def test_receipt_retry_preserves_conflicting_plain_state(ledger, monkeypatch):
    _, run, _, _, _ = ledger(encrypted=False)
    foreign = run.record.model_copy(update={"model_requests": 3}).model_dump(mode="json")
    calls = []

    def conflict(value):
        calls.append(value)
        JsonStore.save(run.store, foreign)
        raise OSError(EBUSY, "Conflicting state.")

    monkeypatch.setattr(run.store, "save", conflict)
    with pytest.raises(RunStateUnavailable, match="saved state needs verification"):
        run.requested()

    assert len(calls) == 1 and run.store.load() == foreign
    assert run.record.model_requests == 0


def test_encrypted_receipt_retry_never_overwrites_a_different_catalog(ledger, monkeypatch):
    _, run, _, vault, _ = ledger()
    state = vault.root / "state.bin"
    prior_catalog = state.read_bytes()
    vault.put("another-owned-record", b"independent data")
    attempts = []
    original = vault_files.atomic_write

    def unexpected_catalog(path, data):
        if path == state:
            attempts.append(True)
            original(path, prior_catalog)
            raise OSError(EBUSY, "Unexpected catalog publication.")
        original(path, data)

    monkeypatch.setattr(vault_files, "atomic_write", unexpected_catalog)
    with pytest.raises(RunStateUnavailable, match="saved state needs verification"):
        run.requested()

    assert len(attempts) == 1 and state.read_bytes() == prior_catalog
    assert run.record.model_requests == 0 and vault.state == State.RECOVERY_REQUIRED


@pytest.mark.parametrize("encrypted", [False, True], ids=["plain", "encrypted"])
def test_tool_settlement_retry_does_not_repeat_the_completed_write(harness, monkeypatch, encrypted):
    make, app, project, state, policy = harness
    path = project / "answer.txt"
    _, runtime, model = make([call("filesystem.write_text", {"path": str(path), "text": "written"}),
                             ModelResponse.text("Done.")])
    vault = Vault.create(app / "test-profile", b"synthetic-receipts") if encrypted else None
    session = ProfileSession(vault) if vault else None
    store_path = session.path("receipts/run.json") if session else state / "receipt-retry.json"
    receipt = RunStore(JsonStore(store_path))
    runtime._run_store_factory = lambda _: receipt
    faults = []
    approvals = []
    original_settle = receipt.settle_tool

    def approve(record):
        approvals.append(record)
        runtime.resolve_approval(record.approval_id, True)

    def once_busy(original):
        if not faults:
            assert path.read_text() == "written"
            faults.append(True)
            raise OSError(EBUSY, "Busy after the approved tool already returned.")
        original()

    def settle_with_storage_fault(*args, **kwargs):
        with monkeypatch.context() as patch:
            if vault:
                original_write = vault_files.atomic_write

                def write_catalog(destination, data):
                    if destination.name == "state.bin":
                        once_busy(lambda: original_write(destination, data))
                    else:
                        original_write(destination, data)

                patch.setattr(vault_files, "atomic_write", write_catalog)
            else:
                patch.setattr(receipt.store, "save", lambda value: once_busy(lambda: JsonStore.save(receipt.store, value)))
            return original_settle(*args, **kwargs)

    monkeypatch.setattr(receipt, "settle_tool", settle_with_storage_fault)
    runtime.set_approval_requester(approve)
    try:
        result = runtime.run([{"role": "user", "content": "Write the synthetic file."}],
                             **run_arguments(app, project, policy))
        assert result.status == AgentRunStatus.COMPLETED
        assert len(faults) == len(approvals) == len(result.settled_calls) == 1
        assert len(model.requests) == 2 and path.read_text() == "written"
        restored = RunStore(receipt.store)
        assert not restored.begin(receipt.record.command_id)
        assert restored.record.result == result
        assert [node.state for node in restored.record.nodes] == ["completed"]
    finally:
        if session:
            session.lock()


@pytest.mark.parametrize('encrypted', [False, True])
def test_evidence_failure_publishes_no_partial_batch(ledger, monkeypatch, encrypted):
    conversation, run, turn, vault, _ = ledger(encrypted=encrypted)
    items = reads(run)
    before = conversation.path.read_bytes()
    def unavailable(*args, **kwargs): raise OSError('Synthetic storage failure')
    with monkeypatch.context() as patch:
        patch.setattr(vault, 'write_batch', unavailable) if vault else patch.setattr(conversation, '_persist_document', unavailable)
        with pytest.raises((OSError, TurnHistoryError)):
            conversation.record_settled_batch(turn, items)
    assert not conversation.turns()[0].settled_calls
    assert conversation.path.read_bytes() == before
    assert all(node.state == 'running' for node in run.record.nodes)


def interrupt_history_publication(patch, conversation, vault, *, after_publication):
    attempts = []

    def publish(original):
        attempts.append(True)
        if len(attempts) == 1:
            if after_publication:
                original()
            raise OSError(EBUSY, "PRIVATE synthetic history interruption")
        original()

    if vault is not None:
        atomic_write = vault_files.atomic_write

        def write_catalog(path, data):
            if path.name == "state.bin":
                publish(lambda: atomic_write(path, data))
            else:
                atomic_write(path, data)

        patch.setattr(vault_files, "atomic_write", write_catalog)
    else:
        patch.setattr(conversation._store, "save",
            lambda value: publish(lambda: JsonStore.save(conversation._store, value)))
    return attempts


@pytest.mark.parametrize("encrypted", [False, True], ids=["plain", "encrypted"])
@pytest.mark.parametrize("after_publication", [False, True], ids=["retry", "read-back"])
@pytest.mark.parametrize("stage", ["model_reply", "tool_result", "tool_batch"])
def test_conversation_evidence_save_recovers_without_duplicate_entries(
        ledger, monkeypatch, encrypted, after_publication, stage):
    from tests.test_openai_replay import evidence, message

    conversation, run, turn, vault, _ = ledger(encrypted=encrypted)
    items = reads(run, count=2) if stage != "model_reply" else ()
    replay = evidence([message("Synthetic completed reply.")])
    revision = vault._catalog["revision"] if vault else None
    with monkeypatch.context() as patch:
        attempts = interrupt_history_publication(patch, conversation, vault, after_publication=after_publication)
        if stage == "model_reply":
            conversation.record_response(turn, "synthetic-scope", replay)
        elif stage == "tool_result":
            conversation.record_settled(turn, items[0])
        else:
            conversation.record_settled_batch(turn, items)

    assert len(attempts) == (1 if after_publication else 2)
    if vault:
        assert vault.state == State.UNLOCKED and vault._catalog["revision"] == revision + 1
    restored = ConversationStore(conversation.path, preserve_pending=True).turns()[0]
    if stage == "model_reply":
        assert [response.replay for response in restored.provider_responses] == [replay]
    else:
        assert restored.settled_calls == list(items[:1] if stage == "tool_result" else items)


@pytest.mark.parametrize("after_publication", [False, True], ids=["retry", "read-back"])
def test_encrypted_history_checkpoint_recovers_with_pending_evidence_deletion(ledger, monkeypatch, after_publication):
    conversation, run, turn, vault, _ = ledger()
    items = reads(run, count=2)
    conversation.record_settled(turn, items[0])
    evidence_key = conversation._evidence_path.key
    assert vault.record_exists(evidence_key)
    with monkeypatch.context() as patch:
        patch.setattr("app.conversation.store._MAX_EVIDENCE_RECORDS", 1)
        attempts = interrupt_history_publication(patch, conversation, vault, after_publication=after_publication)
        conversation.record_settled(turn, items[1])

    assert len(attempts) == (1 if after_publication else 2)
    assert not vault.record_exists(evidence_key)
    assert conversation._evidence_head is None
    assert ConversationStore(conversation.path, preserve_pending=True).turns()[0].settled_calls == list(items)


@pytest.mark.parametrize("stage", ["model_reply", "tool_result"])
def test_completed_turn_ignores_unavailable_midturn_history_writes(harness, monkeypatch, stage):
    from tests.test_openai_replay import evidence, message

    make, _, project, _, _ = harness
    path = project / "answer.txt"
    provider_reply = ModelResponse.text("Done.").model_copy(
        update={"openai_response": evidence([message("Done.")])})
    service, runtime, model = make([call("filesystem.write_text", {"path": str(path), "text": "written"}),
                                    provider_reply])
    failures = []

    def unavailable(*args):
        failures.append(True)
        raise OSError("PRIVATE history failure")

    target = "record_response" if stage == "model_reply" else "record_settled"
    monkeypatch.setattr(service.store, target, unavailable)
    assert service.run("Write the disposable project file.") == "Done."
    assert not failures and len(model.requests) == 2
    assert service._turn_result.status == AgentRunStatus.COMPLETED
    assert len(service._turn_result.settled_calls) == 1
    assert path.read_text() == "written"


@pytest.mark.parametrize("after_publication", [False, True], ids=["retry", "read-back"])
def test_completed_turn_history_recovers_from_transient_final_save_failure(harness, monkeypatch, after_publication):
    from tests.test_openai_replay import evidence, message

    make, _, project, _, _ = harness
    path = project / "answer.txt"
    provider_reply = ModelResponse.text("Done.").model_copy(
        update={"openai_response": evidence([message("Done.")])})
    service, runtime, model = make([call("filesystem.write_text", {"path": str(path), "text": "written"}),
                                    provider_reply])
    attempts = []
    approvals = []
    original = service.store.finish_turn

    def record_with_fault(*args, **kwargs):
        assert path.read_text() == "written"
        with monkeypatch.context() as patch:
            writes = interrupt_history_publication(patch, service.store, None, after_publication=after_publication)
            answer = original(*args, **kwargs)
            attempts.extend(writes)
            return answer

    def approve(record):
        approvals.append(record)
        runtime.resolve_approval(record.approval_id, True)

    monkeypatch.setattr(service.store, "finish_turn", record_with_fault)
    runtime.set_approval_requester(approve)
    assert service.run("Write the disposable project file.") == "Done."
    assert len(attempts) == (1 if after_publication else 2)
    assert len(model.requests) == 2 and len(approvals) == 1
    assert not service._history_persistence_failed
    turn = ConversationStore(service.store.path).turns()[0]
    assert len(turn.settled_calls) == len(turn.provider_responses) == 1
    assert turn.outcome.status == AgentRunStatus.COMPLETED


def test_completed_run_recovers_missing_final_history_without_replaying_tools(harness, monkeypatch):
    make, app, project, _, policy = harness
    path = project / "answer.txt"
    service, runtime, model = make([call("filesystem.write_text", {"path": str(path), "text": "written"}),
                                    ModelResponse.text("Done.")])
    saves = []

    def fail_finish(*args, **kwargs):
        saves.append(True)
        raise OSError("Synthetic failure before final history publication.")

    monkeypatch.setattr(service.store, "finish_turn", fail_finish)
    with pytest.raises(TurnHistoryError, match="conversation history could not be saved"):
        service.run("Write the disposable project file.")
    assert len(saves) == 1 and service._turn_result.status == AgentRunStatus.COMPLETED

    restored = ConversationStore(service.store.path, preserve_pending=True)
    assert restored.pending_turn() is not None
    reopened = ConversationService(model, restored, agent_runtime=runtime,
        portable_root=app, allowed_read_roots=(project,), host_access_policy=policy)
    try:
        reopened.settle_unrecoverable_task()
        turn = restored.turns()[0]
        assert turn.outcome.status == AgentRunStatus.COMPLETED
        assert turn.outcome.assistant_text == "Done." and len(turn.settled_calls) == 1
        assert len(model.requests) == 2 and path.read_text() == "written"
    finally:
        reopened.shutdown()


@pytest.mark.parametrize("encrypted", [False, True], ids=["plain", "encrypted"])
def test_active_recall_can_read_staged_receipts_without_publishing_history(ledger, encrypted):
    from tests.test_openai_replay import evidence, message

    store, run, turn, vault, _ = ledger(encrypted=encrypted)
    first, second = reads(run, count=2)
    committed = store.path.read_bytes()
    reply = evidence([message("Done.")])
    revision = vault._catalog["revision"] if vault else None

    store.stage_settled(turn, (first, second))
    store.stage_response(turn, "reply", reply)

    assert store.path.read_bytes() == committed
    if vault:
        assert vault._catalog["revision"] == revision
    assert [entry["result"]["call_id"] for entry in store.recall_turn(turn)["settled_calls"]] == [
        first.result.call_id, second.result.call_id]
    assert not store.turns()[0].settled_calls

    store.finish_turn(turn, AgentRunResult(status=AgentRunStatus.COMPLETED,
        assistant_text="Done.", steps=1, capability_calls=2, protocol_failures=0), "Done.")
    if vault:
        assert vault._catalog["revision"] == revision + 1
    restored = ConversationStore(store.path).turns()[0]
    assert restored.settled_calls == [first, second]
    assert [item.replay for item in restored.provider_responses] == [reply]


def test_completed_answer_survives_oversized_optional_provider_replay(ledger, monkeypatch):
    from tests.test_openai_replay import evidence, message, reasoning

    store, _, turn, _, _ = ledger(encrypted=False)
    opaque = {**reasoning(), "encrypted_content": "x" * 15_000}
    store.stage_response(turn, "reply", evidence([opaque, message("Done.")]))
    monkeypatch.setattr("app.conversation.store._MAX_CONVERSATION_BYTES", 12_000)

    store.finish_turn(turn, AgentRunResult(status=AgentRunStatus.COMPLETED,
        assistant_text="Done.", steps=1, capability_calls=0, protocol_failures=0), "Done.")

    restored = ConversationStore(store.path).turns()[0]
    assert restored.outcome.assistant_text == "Done."
    assert not restored.provider_responses


@pytest.mark.parametrize('duplicate', ['result', 'provider'])
def test_duplicate_identity_rejects_entire_batch_before_writing(ledger, monkeypatch, duplicate):
    conversation, run, turn, vault, _ = ledger()
    items = list(reads(run))
    if duplicate == 'result':
        items[1] = items[1].model_copy(update={'result': items[0].result})
    else:
        items[1] = items[1].model_copy(update={'call': items[0].call})
    writes = []
    monkeypatch.setattr(vault, 'write_batch', lambda *args, **kwargs: writes.append(True))
    with pytest.raises(TurnHistoryError, match='unique identities'):
        conversation.record_settled_batch(turn, items)
    assert not writes and not conversation.turns()[0].settled_calls


def test_batch_evidence_limit_uses_one_canonical_checkpoint(ledger, monkeypatch):
    conversation, run, turn, vault, _ = ledger()
    items = reads(run)
    monkeypatch.setattr('app.conversation.store._MAX_EVIDENCE_RECORDS', 1)
    conversation.record_settled_batch(turn, items)
    assert conversation._evidence_head is None
    restored = ConversationStore(conversation.path)
    assert restored.turns()[0].settled_calls == list(items)


def test_existing_evidence_chain_extends_without_losing_prior_result(ledger):
    conversation, run, turn, vault, _ = ledger()
    items = reads(run)
    conversation.record_settled(turn, items[0])
    conversation.record_settled_batch(turn, items[1:])
    assert conversation._evidence_head.count == 4
    restored = ConversationStore(conversation.path)
    assert restored.turns()[0].settled_calls == list(items)


def test_changed_checkpoint_rejects_batch_without_adopting_evidence(ledger):
    conversation, run, turn, vault, _ = ledger()
    items = reads(run)
    vault.put(conversation.path.key, conversation.path.read_bytes())
    with pytest.raises(TurnHistoryError, match='checkpoint changed'):
        conversation.record_settled_batch(turn, items)
    assert not conversation.turns()[0].settled_calls


def test_run_batch_failure_keeps_previous_node_states(ledger, monkeypatch):
    conversation, run, turn, vault, _ = ledger()
    items = reads(run)
    original = run.record
    monkeypatch.setattr(vault, 'write_batch', lambda *args, **kwargs: (_ for _ in ()).throw(OSError()))
    with pytest.raises(RunStateUnavailable):
        run.settle_tools(tuple((item.result.call_id, item.result) for item in items))
    assert run.record == original


def test_finished_encrypted_run_packs_receipts_without_losing_outcome(ledger):
    _, run, _, vault, identity = ledger()
    items = reads(run, count=3)
    paths = tuple(run._node_path(index).key for index in range(len(items)))
    run.settle_tools(tuple((item.result.call_id, item.result) for item in items), evidence=items)
    result = AgentRunResult(status=AgentRunStatus.COMPLETED, assistant_text="Done.", steps=1,
        capability_calls=len(items), protocol_failures=0, settled_calls=items)

    run.finish(result)

    assert not any(vault.record_exists(path) for path in paths)
    reopened = RunStore(run.store)
    assert not reopened.begin(identity)
    assert reopened.record == run.record
    assert reopened.record.result == result and reopened.retained_settlements() == run.retained_settlements()
    assert all(node.settled for node in reopened.record.nodes)


def test_finished_run_can_fall_back_to_indexed_receipt_if_packing_exceeds_quota(ledger, monkeypatch):
    _, run, _, vault, identity = ledger()
    (item,) = reads(run, count=1)
    run.settle_tool(item.result.call_id, item.result, evidence=item)
    outcome = AgentRunResult(status=AgentRunStatus.COMPLETED, assistant_text="Done.",
        steps=1, capability_calls=1, protocol_failures=0, settled_calls=(item,))
    write_batch = vault.write_batch

    def write_with_tight_quota(writes, **options):
        if any(b'"schema_version":"orsi.t3-run.v1"' in write.source for write in writes):
            raise QuotaExceeded("Packing needs more staging capacity.")
        return write_batch(writes, **options)

    monkeypatch.setattr(vault, "write_batch", write_with_tight_quota)
    run.finish(outcome)

    reopened = RunStore(run.store)
    assert not reopened.begin(identity)
    assert reopened.record == run.record
    assert run.store.load()["schema_version"] == "orsi.t3-run.v2"
    assert vault.record_exists(run._node_path(0).key)


def make_legacy_terminal(root, vault, turn, *, terminal=True, stopped=False):
    identity = command_identity("synthetic-session", turn)
    run = RunStore(JsonStore(root / (identity + ".json")))
    run.begin(identity)
    items = reads(run, count=3)
    if not terminal:
        return identity, run.record
    run.settle_tools(tuple((item.result.call_id, item.result) for item in items), evidence=items)
    outcome = AgentRunResult(status=AgentRunStatus.INCOMPLETE if stopped else AgentRunStatus.COMPLETED,
        steps=1, assistant_text=None if stopped else "Done.", message="Synthetic interruption." if stopped else None,
        capability_calls=len(items), protocol_failures=0, settled_calls=items)
    record = run.record.model_copy(update={"state": "stopped" if stopped else "completed", "result": outcome})
    summary = IndexedRunReceipt(command_id=identity, run_id=record.run_id, state=record.state,
        result=outcome, node_count=len(items))
    vault.write_batch((RecordWrite(run.store.path.key, summary.model_dump_json().encode(),
        references=(run._node_path(len(items) - 1).key,)),))
    return identity, record


@pytest.mark.parametrize("startup", [False, True], ids=["dispatch", "startup"])
@pytest.mark.parametrize("stopped", [False, True], ids=["completed", "stopped"])
def test_catalog_pressure_compacts_legacy_finished_receipts_and_retries_dispatch(ledger, monkeypatch, startup, stopped):
    _, current, _, vault, _ = ledger()
    directory = current.store.path.parent / "runs_v2"
    archived_id, archived = make_legacy_terminal(directory, vault, "old", stopped=stopped)
    running_id, running = make_legacy_terminal(directory, vault, "running", terminal=False)
    vault.put("unrelated-state", b"untouched")
    active_id = command_identity("synthetic-session", "launch")
    active = RunStore(JsonStore(directory / (active_id + ".json")))
    active.begin(active_id)
    monkeypatch.setattr("app.vault.engine._MAX_CATALOG_RECORDS", len(vault.list_paths()))

    with pytest.raises(CatalogRecordLimit):
        vault.put("new-record", b"would exceed the cap")
    if startup:
        reclaim_finished_run_slots(vault, directory)
    dispatched = active.start_tool("filesystem.read_text", "1" * 64)

    assert [node.node_id for node in active.record.nodes] == [dispatched]
    old = RunStore(JsonStore(directory / (archived_id + ".json")))
    unfinished = RunStore(JsonStore(directory / (running_id + ".json")))
    assert not old.begin(archived_id) and old.record == archived
    assert not unfinished.begin(running_id) and unfinished.record == running
    assert old.store.load()["schema_version"] == "orsi.t3-run.v1"
    assert unfinished.store.load()["schema_version"] == "orsi.t3-run.v2"
    assert vault.read("unrelated-state") == b"untouched"


def test_full_catalog_without_finished_runs_blocks_dispatch_and_explains_capacity(ledger, monkeypatch):
    _, current, _, vault, _ = ledger()
    directory = current.store.path.parent / "runs_v2"
    identity = command_identity("synthetic-session", "pending")
    active = RunStore(JsonStore(directory / (identity + ".json")))
    active.begin(identity)
    monkeypatch.setattr("app.vault.engine._MAX_CATALOG_RECORDS", len(vault.list_paths()))

    with pytest.raises(RunStateUnavailable, match="profile catalog is full"):
        active.start_tool("filesystem.read_text", "1" * 64)

    assert not active.record.nodes and vault.state == State.UNLOCKED


def test_start_batch_failure_cannot_publish_partial_nodes(ledger, monkeypatch):
    _, run, _, vault, _ = ledger()
    original = run.record
    monkeypatch.setattr(vault, 'write_batch', lambda *args, **kwargs: (_ for _ in ()).throw(OSError()))
    with pytest.raises(RunStateUnavailable):
        run.start_tools((('filesystem.read_text', 'a' * 64), ('filesystem.read_text', 'b' * 64)))
    assert run.record == original and not run.record.nodes


@pytest.mark.parametrize('invalid', ['duplicate', 'unknown'])
def test_invalid_run_node_identity_cannot_partially_settle(ledger, invalid):
    _, run, _, _, _ = ledger()
    items = reads(run)
    original = run.record
    outcomes = [(items[0].result.call_id, items[0].result)]
    outcomes.append((items[0].result.call_id if invalid == 'duplicate' else 'unknown', items[1].result))
    with pytest.raises(RunStateUnavailable): run.settle_tools(outcomes)
    assert run.record == original


def test_failed_stopped_and_uncertain_nodes_remain_distinct(ledger):
    _, run, _, _, _ = ledger()
    items = reads(run)
    failed = failure_result(items[1].result.call_id, 'filesystem.read_text',
        CapabilityFailure(code=CapabilityErrorCode.INACCESSIBLE, message='Synthetic inaccessible file'))
    uncertain = failure_result(items[3].result.call_id, 'filesystem.read_text',
        CapabilityFailure(code=CapabilityErrorCode.OUTCOME_UNKNOWN, message='Synthetic unsettled read'))
    run.settle_tools(((items[0].result.call_id, items[0].result), (items[1].result.call_id, failed),
                     (items[2].result.call_id, None), (items[3].result.call_id, uncertain)))
    assert [node.state for node in run.record.nodes] == ['completed', 'failed', 'stopped', 'uncertain']
    with pytest.raises(RunStateUnavailable):
        run.finish(AgentRunResult(status=AgentRunStatus.COMPLETED, assistant_text='Synthetic completion',
                                 steps=1, model_requests=1, capability_calls=4, protocol_failures=0))


def read_response(project):
    calls = []
    for i in range(4):
        path = project / f'read-{i}.txt'
        path.write_text(f'Synthetic source {i}')
        calls.append(ModelCapabilityCall(provider_call_id=f'call-{i}', capability='filesystem.read_text',
                                         arguments={'path': str(path)}))
    return ModelResponse.calls(tuple(calls))


def test_cancel_after_batch_evidence_keeps_all_results_and_stops_next_request(harness):
    make, app, project, _, policy = harness
    _, runtime, model = make([read_response(project), ModelResponse.text('Later response')])
    control, batches, singles = CancellationSource(), [], []
    def retain(items):
        batches.append(items)
        control.cancel()
    result = runtime.run([{'role': 'user', 'content': 'Read these four sources.'}],
        **run_arguments(app, project, policy), cancellation=control.token,
        settled_observer=singles.append, settled_batch_observer=retain)
    assert result.status == AgentRunStatus.CANCELLED and len(model.requests) == 1
    assert not singles and len(batches) == 1 and len(batches[0]) == 4
    assert len(result.settled_calls) == 4 and all(item.result.success for item in result.settled_calls)


@pytest.mark.parametrize('failure', ['evidence', 'nodes'])
def test_batch_persistence_failure_stops_without_replaying_reads(harness, failure):
    make, app, project, _, policy = harness
    _, runtime, model = make([read_response(project), ModelResponse.text('Later response')])
    store, observed = RunStore(), []
    runtime._run_store_factory = lambda _: store
    def fail(*args): raise RunStateUnavailable('Synthetic batch persistence failure')
    def retain(items):
        if failure == 'evidence': fail()
        observed.extend(items)
    if failure == 'nodes': store.settle_tools = fail
    arguments = run_arguments(app, project, policy)
    result = runtime.run([{'role': 'user', 'content': 'Read these four sources.'}],
                         **arguments, settled_batch_observer=retain)
    assert result.status == AgentRunStatus.INTERNAL_FAILURE and len(model.requests) == 1
    assert len(result.settled_calls) == 4
    assert len(observed) == (4 if failure == 'nodes' else 0)
    assert all(node.state == 'running' for node in store.record.nodes)
    again = runtime.run([{'role': 'user', 'content': 'Same request'}], **arguments,
                        settled_batch_observer=retain)
    assert again == result and len(model.requests) == 1


def test_writes_keep_individual_settlement_when_batch_observer_is_installed(harness):
    make, app, project, _, policy = harness
    path = project / 'answer.txt'
    _, runtime, model = make([call('filesystem.write_text', {'path': str(path), 'text': 'after'}),
                              ModelResponse.text('Updated the file.')])
    singles, batches = [], []
    result = runtime.run([{'role': 'user', 'content': 'Update the file.'}],
        **run_arguments(app, project, policy), settled_observer=singles.append,
        settled_batch_observer=batches.append)
    assert result.status == AgentRunStatus.COMPLETED and path.read_text() == 'after'
    assert len(singles) == 1 and not batches
