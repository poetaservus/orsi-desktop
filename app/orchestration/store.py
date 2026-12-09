"""T3-style scoped command receipts and separate root/tool lifecycle records.

Adapted to the application's selected JsonStore (plain or encrypted). See
THIRD_PARTY_NOTICES.md for the pinned T3 Code source and MIT notice.
"""
from __future__ import annotations
import json, os, re
from hashlib import sha256
from pathlib import Path
from typing import Literal
from uuid import uuid4
from pydantic import BaseModel, ConfigDict, Field, model_serializer
from app.agent.contracts import AgentRunResult, SettledCall
from app.capabilities.contracts import CapabilityErrorCode
from app.conversation.compaction import RunContinuation, digest
from app.settings.agent_limits import MAX_AGENT_CAPABILITY_CALLS
from app.state.storage import JsonStore
from app.vault.session import PersonalPath
from app.vault.types import CatalogRecordLimit, QuotaExceeded, RecordWrite, RecoveryRequired, VaultLocked

MAX_NODE_RECEIPT_BYTES = 16 * 1024 * 1024
MAX_RESTORED_NODE_BYTES = 64 * 1024 * 1024
_MAX_PACKED_RECEIPT_BYTES = 2 * MAX_RESTORED_NODE_BYTES
_RUN_ROOT_NAME = re.compile(r"([0-9a-f]{64})\.json\Z")
_TURN_RECORD_RESERVE = MAX_AGENT_CAPABILITY_CALLS + 1


def command_identity(conversation_id, turn_id):
    return sha256(json.dumps([conversation_id, turn_id], separators=(",", ":")).encode()).hexdigest()


class Node(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    node_id: str
    call_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    capability: str
    state: Literal["pending", "running", "completed", "failed", "uncertain", "stopped"] = "running"
    settled: SettledCall | None = None
    settled_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    def receipt_digest(self, evidence):
        if evidence is None:
            return None
        payload = evidence.model_dump(mode="json")
        return digest([payload, self.execution_digest] if self.execution_digest is not None else payload)

    @model_serializer(mode="wrap")
    def omit_unused_compaction_evidence(self, serialize):
        value = serialize(self)
        if self.execution_digest is None:
            value.pop("execution_digest", None)
        if self.settled is None:
            value.pop("settled", None)
        if self.settled_digest is None:
            value.pop("settled_digest", None)
        return value


class RunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    command_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    state: Literal["running", "completed", "stopped"] = "running"
    model_requests: int = Field(default=0, ge=0)
    reply_unaccounted: bool = False
    result: AgentRunResult | None = None
    continuation: RunContinuation | None = None

    @model_serializer(mode="wrap")
    def omit_disabled_compaction_state(self, serialize):
        value = serialize(self)
        if self.continuation is None:
            value.pop("continuation", None)
        if not self.reply_unaccounted:
            value.pop("reply_unaccounted", None)
        return value


class RunRecord(RunSummary):
    schema_version: Literal["orsi.t3-run.v1"] = "orsi.t3-run.v1"
    nodes: tuple[Node, ...] = ()


class IndexedRunReceipt(RunSummary):
    schema_version: Literal["orsi.t3-run.v2"] = "orsi.t3-run.v2"
    node_count: int = Field(ge=0, le=10_000)


class RunStateUnavailable(RuntimeError):
    pass


class UnresolvedToolWork(RunStateUnavailable):
    pass


def _packed_terminal(record):
    # Keep the existing inline format and omit only duplicated evidence.
    settlements = {item.result.call_id: item for item in record.result.settled_calls}
    nodes = tuple(node.model_copy(update={"settled": None})
                  if node.settled is not None and node.settled == settlements.get(node.node_id)
                  and node.settled_digest == node.receipt_digest(node.settled)
                  else node for node in record.nodes)
    return record.model_copy(update={"nodes": nodes}).model_dump_json().encode("utf-8")


def _restore_inline_terminal(record):
    if record.result is None:
        return record
    settlements = {item.result.call_id: item for item in record.result.settled_calls}
    nodes = []
    for node in record.nodes:
        item = settlements.get(node.node_id)
        if (node.settled is None and node.settled_digest is not None and item is not None
                and node.receipt_digest(item) == node.settled_digest):
            node = node.model_copy(update={"settled": item})
        nodes.append(node)
    return record.model_copy(update={"nodes": tuple(nodes)})


def reclaim_finished_run_slots(vault, directory):
    """Pack legacy terminal receipts under the current profile's storage lease."""
    initial_slots = vault.available_personal_record_slots()
    if initial_slots >= _TURN_RECORD_RESERVE or directory.name != "runs_v2":
        return False
    slots = initial_slots
    for key, references in vault.personal_roots_with_references(directory.key):
        name = key.removeprefix(directory.key + "/")
        match = _RUN_ROOT_NAME.fullmatch(name)
        if match is None:
            continue
        path = directory / name
        receipt = RunStore(JsonStore(path))
        try:
            raw = path.read_bytes(limit=_MAX_PACKED_RECEIPT_BYTES)
            summary = IndexedRunReceipt.model_validate_json(raw)
            if (summary.command_id != match[1] or summary.node_count == 0
                    or summary.state == "running" or summary.result is None):
                continue
            if (summary.state == "completed") != (summary.result.status.value == "completed"):
                continue
            if references != (receipt._node_path(summary.node_count - 1).key,):
                continue
            if any(vault.record_references(receipt._node_path(index).key)
                   != ((receipt._node_path(index - 1).key,) if index else ())
                   for index in range(summary.node_count)):
                continue
            record = receipt._read_indexed(summary)
            packed = _packed_terminal(record)
            if len(packed) > _MAX_PACKED_RECEIPT_BYTES:
                continue
            vault.write_batch((RecordWrite(key, packed),), recover_receipt=True)
        except (FileNotFoundError, ValueError, RunStateUnavailable, QuotaExceeded):
            # Unreadable, foreign, and space-constrained receipts are left intact.
            continue
        slots = vault.available_personal_record_slots()
        if slots >= _TURN_RECORD_RESERVE:
            break
    return slots > initial_slots


class RunStore:
    def __init__(self, store=None, *, lock_path=None):
        self.store, self.lock_path = store, lock_path
        self.record = None
        self._lease = None
        self._private_path = store.path if isinstance(store, JsonStore) and isinstance(store.path, PersonalPath) else None
        self._indexed = self._private_path is not None

    def acquire(self):
        if self.lock_path is None:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.lock_path.open("a+b")
        try:
            handle.seek(0, 2)
            if handle.tell() == 0:
                handle.write(b"0"); handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._lease = handle
        except Exception:
            handle.close()
            raise RunStateUnavailable("This request is already running in another instance.") from None

    def close(self):
        if self._lease is not None:
            self._lease.close()
            self._lease = None

    def _node_path(self, position):
        return self._private_path / "nodes" / str(position)

    def _save(self, record, *, stage, node_position=None, node_positions=(), save_summary=True):
        if self.record is not None and self.record.state != "running":
            raise RunStateUnavailable("A terminal run cannot record more work.")
        if self.store is not None:
            try:
                if self._indexed and record.result is not None and record.state != "running":
                    packed = _packed_terminal(record)
                    if len(packed) <= _MAX_PACKED_RECEIPT_BYTES:
                        with self._private_path.session.operation() as vault:
                            try:
                                vault.write_batch((RecordWrite(self._private_path.key, packed),), recover_receipt=True)
                            except QuotaExceeded:
                                pass  # The smaller indexed head may fit the staging quota.
                            else:
                                self.record = record
                                return
                if self._indexed:
                    writes = []
                    if save_summary:
                        summary = IndexedRunReceipt(command_id=record.command_id, run_id=record.run_id,
                            state=record.state, model_requests=record.model_requests,
                            result=record.result, node_count=len(record.nodes), continuation=record.continuation,
                            reply_unaccounted=record.reply_unaccounted)
                        tail = (self._node_path(len(record.nodes) - 1).key,) if record.nodes else ()
                        writes.append(RecordWrite(self._private_path.key, summary.model_dump_json().encode(), references=tail))
                    positions = (node_position,) if node_position is not None else node_positions
                    for position in positions:
                        node = record.nodes[position]
                        previous = (self._node_path(position - 1).key,) if position else ()
                        writes.append(RecordWrite(self._node_path(position).key, node.model_dump_json().encode(),
                                                  retained=False, references=previous))
                elif self._private_path is not None:
                    # Legacy encrypted receipts keep their existing schema.
                    value = json.dumps(record.model_dump(mode="json"), ensure_ascii=False, allow_nan=False) + "\n"
                    writes = [RecordWrite(self._private_path.key, value.encode("utf-8"))]
                else:
                    self.store.save_recoverable(record.model_dump(mode="json"), expected=record,
                        previous=self.record, decode=RunRecord.model_validate_json)
                if self._private_path is not None:
                    with self._private_path.session.operation() as vault:
                        try:
                            vault.write_batch(writes, recover_receipt=True)
                        except CatalogRecordLimit:
                            if not reclaim_finished_run_slots(vault, self._private_path.parent):
                                raise
                            vault.write_batch(writes, recover_receipt=True)
            except Exception as error:
                detail = ""
                if isinstance(error, QuotaExceeded):
                    detail = " The encrypted profile has insufficient quota for this write."
                elif isinstance(error, CatalogRecordLimit):
                    detail = " The encrypted profile catalog is full."
                elif isinstance(error, RecoveryRequired):
                    detail = " The saved state needs verification."
                elif isinstance(error, VaultLocked):
                    detail = " The profile is no longer unlocked."
                raise RunStateUnavailable(
                    f"The task receipt could not be saved while {stage}.{detail} "
                    "Review retained results before continuing. No operation was replayed.") from None
        self.record = record

    def begin(self, command_id, *, create=True):
        raw = self.store.load(None) if self.store is not None else None
        if raw is not None:
            if self._indexed and isinstance(raw, dict) and raw.get("schema_version") == "orsi.t3-run.v2":
                summary = IndexedRunReceipt.model_validate_json(json.dumps(raw))
                if summary.command_id != command_id:
                    raise RunStateUnavailable("The saved run identity does not match this request.")
                self.record = self._read_indexed(summary)
            else:
                self.record = _restore_inline_terminal(RunRecord.model_validate_json(json.dumps(raw)))
                self._indexed = False
            if self.record.command_id != command_id:
                raise RunStateUnavailable("The saved run identity does not match this request.")
            return False
        if not create:
            return False
        self._save(RunRecord(command_id=command_id, run_id=uuid4().hex), stage="opening the task")
        return True

    def _read_indexed(self, summary):
        try:
            nodes, restored_bytes = [], 0
            for position in range(summary.node_count):
                path = self._node_path(position)
                size = path.stat().st_size
                restored_bytes += size
                if size > MAX_NODE_RECEIPT_BYTES or restored_bytes > MAX_RESTORED_NODE_BYTES:
                    raise ValueError("Saved tool evidence exceeds the recovery memory bound.")
                nodes.append(Node.model_validate_json(path.read_bytes(limit=MAX_NODE_RECEIPT_BYTES)))
        except Exception:
            raise RunStateUnavailable("The task receipt is incomplete or unreadable.") from None
        if len({node.node_id for node in nodes}) != len(nodes):
            raise RunStateUnavailable("The task receipt contains duplicate tool identities.")
        return RunRecord(command_id=summary.command_id, run_id=summary.run_id, state=summary.state,
            nodes=tuple(nodes), model_requests=summary.model_requests, result=summary.result,
            continuation=summary.continuation, reply_unaccounted=summary.reply_unaccounted)

    def requested(self):
        self._save(self.record.model_copy(update={"model_requests": self.record.model_requests + 1,
                                                "reply_unaccounted": True}),
                   stage="recording a model request")

    @staticmethod
    def _tool_node(capability, call_digest, execution_digest=None):
        return Node(node_id=uuid4().hex, capability=capability, call_digest=call_digest,
                    execution_digest=execution_digest)

    def start_tool(self, capability, call_digest, execution_digest=None):
        node = self._tool_node(capability, call_digest, execution_digest)
        self._save(self.record.model_copy(update={"nodes": (*self.record.nodes, node), "reply_unaccounted": False}),
                   stage="recording tool dispatch", node_position=len(self.record.nodes))
        return node.node_id

    def settle_tool(self, node_id, result, *, evidence=None):
        self.settle_tools(((node_id, result),), evidence=(evidence,) if evidence is not None else ())

    def start_tools(self, calls, *, message_id=None, call_ids=(), pending=False):
        """Record a full proposal before dispatch, using its scoped identities."""
        nodes = tuple(self._tool_node(*identity) for identity in calls)
        if message_id is not None:
            nodes = tuple(node.model_copy(update={
                "node_id": digest([self.record.run_id, message_id, call_id])[:32],
                "state": "pending" if pending else "running",
            }) for node, call_id in zip(nodes, call_ids, strict=True))
        if not nodes:
            return ()
        node_ids = {node.node_id for node in nodes}
        if len(node_ids) != len(nodes) or any(node.node_id in node_ids for node in self.record.nodes):
            raise RunStateUnavailable("A tool proposal reused a recorded identity.")
        first = len(self.record.nodes)
        self._save(self.record.model_copy(update={"nodes": (*self.record.nodes, *nodes), "reply_unaccounted": False}),
                   stage="recording tool dispatch", node_positions=tuple(range(first, first + len(nodes))))
        return tuple(node.node_id for node in nodes)

    @property
    def outstanding_tool_ids(self):
        return tuple(node.node_id for node in self.record.nodes if node.state in {"pending", "running"})

    def dispatch_tool(self, node_id):
        self._set_node_state(node_id, "running", expected="pending")

    def settle_tools(self, outcomes, *, evidence=(), undispatched=False):
        """Atomically resolve dispatched calls against their execution identities."""
        nodes = list(self.record.nodes)
        positions, seen = [], set()
        indexed = {node.node_id: position for position, node in enumerate(nodes)}
        receipts = {item.result.call_id: item for item in evidence}
        for node_id, result in outcomes:
            if node_id in seen or node_id not in indexed:
                raise RunStateUnavailable("Read batch receipts require distinct existing tool identities.")
            seen.add(node_id)
            position = indexed[node_id]
            if nodes[position].state != ("pending" if undispatched else "running"):
                raise RunStateUnavailable("The tool is not awaiting this resolution.")
            if result is not None and (result.call_id != node_id or result.capability != nodes[position].capability):
                raise RunStateUnavailable("The tool result did not match its dispatch identity.")
            if undispatched and (result is None or result.error is None
                                 or result.error.code != CapabilityErrorCode.NOT_DISPATCHED):
                raise RunStateUnavailable("A skipped tool requires a not-dispatched receipt.")
            state = ("stopped" if result is None else "completed" if result.success else
                     "uncertain" if result.error.code.value == "outcome_unknown" else "failed")
            item = receipts.get(node_id)
            if item is not None and item.result != result:
                raise RunStateUnavailable("The retained receipt did not match the execution result.")
            nodes[position] = nodes[position].model_copy(update={"state": state, "settled": item,
                "settled_digest": nodes[position].receipt_digest(item)})
            positions.append(position)
        if positions:
            self._save(self.record.model_copy(update={"nodes": tuple(nodes)}),
                       stage="settling tool results", node_positions=tuple(positions), save_summary=False)

    def stop_tool(self, node_id):
        self._set_node_state(node_id, "stopped")

    def _set_node_state(self, node_id, state, *, evidence=None, expected="running"):
        for position, node in enumerate(self.record.nodes):
            if node.node_id == node_id:
                if node.state != expected:
                    raise RunStateUnavailable("The tool receipt was already resolved or had not been dispatched.")
                nodes = self.record.nodes
                updated = (*nodes[:position], node.model_copy(update={"state": state, "settled": evidence,
                    "settled_digest": node.receipt_digest(evidence)}), *nodes[position + 1:])
                self._save(self.record.model_copy(update={"nodes": updated}), stage="settling a tool result",
                           node_position=position, save_summary=False)
                return
        raise RunStateUnavailable("The tool receipt has no matching dispatch identity.")

    def save_continuation(self, value, *, max_bytes):
        """Commit candidate and adoption pointer in one existing store transaction.

        Indexed vault writes publish the run head through write_batch. Plain
        JsonStore uses fsync and atomic replace. Failure leaves the previous
        active boundary and all original node receipts untouched.
        """
        if self.store is None:
            raise RunStateUnavailable("Automatic compaction requires durable run storage.")
        if self.record.state != "running" or self.record.result is not None:
            raise RunStateUnavailable("A stopped task cannot adopt a context checkpoint.")
        if value.boundary_revision != digest(value.model_dump(mode="json", exclude={"boundary_revision"})):
            raise RunStateUnavailable("The task context boundary failed validation.")
        if tuple(node.node_id for node in self.record.nodes) != value.boundary_node_ids:
            raise RunStateUnavailable("The task context candidate is stale.")
        if tuple(node.settled_digest for node in self.record.nodes) != value.boundary_node_digests:
            raise RunStateUnavailable("The task context evidence changed before adoption.")
        if any(node.state not in {"completed", "failed"} or node.settled is None for node in self.record.nodes):
            raise RunStateUnavailable("Unsettled operations prevent a task context checkpoint.")
        if len(value.model_dump_json().encode()) > max_bytes:
            raise RunStateUnavailable("The task context checkpoint reached its storage bound.")
        self._save(self.record.model_copy(update={"continuation": value, "reply_unaccounted": False}),
                   stage="saving a context checkpoint")

    def resumable_continuation(self, conversation_id, turn_id):
        value = self.record.continuation
        # A requested reply without a committed boundary may already have
        # yielded the final answer. A restart cannot safely regenerate it.
        if self.record.state != "running" or self.record.result is not None or value is None or self.record.reply_unaccounted:
            return None
        boundary = self.record.nodes[:len(value.boundary_node_ids)]
        if (value.conversation_id != conversation_id or value.turn_id != turn_id
                or tuple(node.node_id for node in boundary) != value.boundary_node_ids
                or tuple(node.settled_digest for node in boundary) != value.boundary_node_digests):
            return None
        # The saved checkpoint may trail a settled batch. Only independently
        # verified receipts can extend it. Running and uncertain nodes block resume.
        if len(self.retained_settlements(conversation_id)) != len(self.record.nodes):
            return None
        expected = digest(value.model_dump(mode="json", exclude={"boundary_revision"}))
        if expected != value.boundary_revision:
            return None
        previous = None
        for index, checkpoint in enumerate(value.checkpoints, 1):
            if (checkpoint.window_number != index or checkpoint.parent_revision != previous
                    or checkpoint.run_id != self.record.run_id or checkpoint.conversation_id != conversation_id
                    or checkpoint.turn_id != turn_id
                    or checkpoint.settled_node_ids != value.boundary_node_ids[:len(checkpoint.settled_node_ids)]
                    or checkpoint.revision != digest(checkpoint.model_dump(mode="json",
                        exclude={"revision", "version", "validation"}))):
                return None
            previous = checkpoint.revision
        return value

    def retained_settlements(self, conversation_id=None):
        from app.agent.feedback import call_fingerprint
        from app.security.tool_result_paths import ToolResultPaths

        paths = ToolResultPaths(conversation_id) if conversation_id is not None else None
        retained = []
        for node in self.record.nodes:
            item = node.settled
            if (item is None or node.state not in {"completed", "failed"}
                    or item.result.call_id != node.node_id or item.call.capability != node.capability
                    or node.settled_digest != node.receipt_digest(item)
                    or (node.state == "completed") != item.result.success):
                continue
            if call_fingerprint(item.call) != node.call_digest:
                # Older runs recorded the resolved execution digest. Resolve
                # only aliases reconstructed from earlier verified receipts.
                if paths is None or node.execution_digest is not None:
                    continue
                resolved = item.call.model_copy(update={"arguments": paths.arguments(item.call.arguments)})
                if call_fingerprint(resolved) != node.call_digest:
                    continue
            retained.append(item)
            if paths is not None:
                paths.result(item.result.model_dump(mode="json"), item.call.arguments)
        return tuple(retained)

    def finish(self, result):
        if self.record.result is not None:
            return self.record.result
        completed = result.status.value == "completed"
        if completed and (self.outstanding_tool_ids or any(n.state == "uncertain" for n in self.record.nodes)):
            raise UnresolvedToolWork("Unsettled tool work cannot complete its parent run.")
        pending = tuple(index for index, node in enumerate(self.record.nodes) if node.state == "pending")
        nodes = tuple(node.model_copy(update={"state": "stopped"}) if node.state == "pending" else node
                      for node in self.record.nodes)
        self._save(self.record.model_copy(update={"state": "completed" if completed else "stopped",
                                                "result": result, "nodes": nodes, "reply_unaccounted": False}),
                   stage="recording the final task outcome", node_positions=pending)
        return self.record.result
