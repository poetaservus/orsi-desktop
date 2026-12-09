"""Exact tool preparation, approval and journal boundary; no model or task loop."""
from __future__ import annotations
import logging, math
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic, perf_counter
from typing import Callable
from uuid import uuid4
from app.agent.contracts import AgentRunStatus
from app.agent.feedback import failure_result
from app.settings.agent import AgentRuntimeLimits
from app.settings.compaction import CompactionConfig
from app.capabilities.contracts import (CapabilityArgumentError, CapabilityContext, CapabilityErrorCode,
    CapabilityExecutionError, CapabilityFailure, CapabilityResult, PermissionClass)
from app.capabilities.filesystem_edit_text import EditSourceMismatch
from app.capabilities.registry import CapabilityLookupError, CapabilityRegistry
from app.execution.audit import JournaledCapabilityExecutor
from app.execution.executor import has_external_side_effect
from app.security.host_access import HostAccessPolicy
from app.security.permissions import (DEFAULT_APPROVAL_TTL_SECONDS, ApprovalManager, ApprovalRecord, ApprovalStatus, AuthorizationCode,
    PermissionAuthorization, PermissionDecision, PermissionEvaluation, PermissionGate, PreparedCapabilityCall,
    prepare_capability_call)
from app.inference.engine import InferenceEngine
from app.inference.protocol import ModelCapabilityCall
from app.runtime.activity import capability_activity, report_activity
from app.runtime.cancellation import CancellationToken, TaskCancelled
log=logging.getLogger(__name__)
_INTERACTIVE_APPROVAL_TTL_SECONDS = 300.0


@dataclass(frozen=True, slots=True)
class _CallOutcome:
    result: CapabilityResult | None = None
    stop_status: AgentRunStatus | None = None
    stop_message: str | None = None
    phase_timings_ms: tuple[tuple[str, int], ...] = ()
    edit_source_mismatch: bool = False

@dataclass(frozen=True, slots=True)
class _AuthorizationOutcome:
    authorization: PermissionAuthorization | None
    record_final_authorization: bool

class _DeadlineCancellationToken(CancellationToken):
    """Optional safety deadline; ordinary agent runs rely on bounded operations."""

    def __init__(self, clock: Callable[[], float], deadline: float | None):
        self._clock = clock
        self._deadline = deadline
        self._event = Event()

    @property
    def is_cancelled(self) -> bool:
        return self._deadline is not None and self._clock() >= self._deadline

    @property
    def reason(self) -> str:
        return "The agent task exceeded its overall deadline."

    def wait(self, timeout: float | None = None) -> bool:
        if timeout is not None and timeout < 0:
            raise ValueError("Cancellation wait timeouts cannot be negative.")
        if self._deadline is None:
            return self._event.wait(timeout)
        remaining = max(0.0, self._deadline - self._clock())
        if remaining <= 0:
            return True
        interval = remaining if timeout is None else min(timeout, remaining)
        self._event.wait(interval)
        return self.is_cancelled

class ToolHost:
    """Mechanical capability lifecycle shared by the replacement runtime."""

    def __init__(
        self,
        *,
        model: InferenceEngine,
        registry: CapabilityRegistry,
        permission_gate: PermissionGate,
        approval_manager: ApprovalManager,
        executor: JournaledCapabilityExecutor,
        limits: AgentRuntimeLimits | None = None,
        clock: Callable[[], float] = monotonic,
        call_id_factory: Callable[[], str] = lambda: uuid4().hex,
        fallback_call_id_factory: Callable[[], str] = lambda: f"fallback-{uuid4().hex}",
        approval_requester: Callable[[ApprovalRecord], None] | None = None,
        context_recovery_enabled: bool = False,
        conversation_context_enabled: bool = False,
        auto_compaction: CompactionConfig | None = None,
    ):
        if not isinstance(model, InferenceEngine):
            raise TypeError("AgentRuntime requires an InferenceEngine.")
        if not isinstance(registry, CapabilityRegistry):
            raise TypeError("AgentRuntime requires a CapabilityRegistry.")
        if not isinstance(permission_gate, PermissionGate):
            raise TypeError("AgentRuntime requires a PermissionGate.")
        if not isinstance(approval_manager, ApprovalManager):
            raise TypeError("AgentRuntime requires an ApprovalManager.")
        if not isinstance(executor, JournaledCapabilityExecutor):
            raise TypeError("AgentRuntime requires a JournaledCapabilityExecutor.")
        if (
            not callable(clock)
            or not callable(call_id_factory)
            or not callable(fallback_call_id_factory)
        ):
            raise TypeError("AgentRuntime clocks and ID factories must be callable.")
        if approval_requester is not None and not callable(approval_requester):
            raise TypeError("The approval requester must be callable when supplied.")
        self.model = model
        self.registry = registry
        self.permission_gate = permission_gate
        self.approval_manager = approval_manager
        self.executor = executor
        self.limits = limits or AgentRuntimeLimits()
        self._clock = clock
        self._call_id_factory = call_id_factory
        self._fallback_call_id_factory = fallback_call_id_factory
        self._approval_requester = approval_requester
        # Scoped skill runtimes share this flag through their shallow runtime copy.
        self._approval_review = Event()
        self._approval_review.set()
        if type(context_recovery_enabled) is not bool:
            raise TypeError("Context recovery requires an explicit boolean.")
        self.context_recovery_enabled = context_recovery_enabled
        if type(conversation_context_enabled) is not bool:
            raise TypeError("Conversation context requires an explicit boolean.")
        self.conversation_context_enabled = conversation_context_enabled
        self.auto_compaction = auto_compaction or CompactionConfig()

    @property
    def effective_max_steps(self) -> int | None:
        """Select the per-turn step budget from the active inference mode."""
        return self.limits.cloud_max_steps if getattr(self.model, "mode", None) == "cloud" else self.limits.max_steps

    @property
    def effective_max_model_requests(self) -> int | None:
        return self.limits.cloud_max_model_requests if getattr(self.model, "mode", None) == "cloud" else self.limits.max_model_requests

    @property
    def effective_max_capability_calls(self) -> int | None:
        return self.limits.cloud_max_capability_calls if getattr(self.model, "mode", None) == "cloud" else self.limits.max_capability_calls

    def purge_terminal_records(self) -> tuple[str, ...]:
        """Apply the journal's explicit privacy retention policy."""
        return self.executor.journal.purge()

    def set_approval_requester(self, requester: Callable[[ApprovalRecord], None]) -> None:
        if not callable(requester):
            raise TypeError("The approval requester must be callable.")
        self._approval_requester = requester

    @property
    def tool_approval_required(self) -> bool:
        return self._approval_review.is_set()

    def set_tool_approval_required(self, required: bool) -> None:
        """Select human review for future requests; leave pending reviews intact."""
        if type(required) is not bool:
            raise TypeError("Tool approval preferences require an explicit boolean.")
        if required:
            self._approval_review.set()
        else:
            self._approval_review.clear()

    def resolve_approval(self, approval_id: str, approved: bool) -> None:
        if not isinstance(approved, bool):
            raise TypeError("Approval must be an explicit boolean.")
        self.approval_manager.resolve(
            approval_id, ApprovalStatus.APPROVED if approved else ApprovalStatus.DENIED
        )

    def approval_status(self, approval_id: str) -> str:
        return self.approval_manager.get(approval_id).status.value

    def shutdown(self) -> None:
        """Resolve pending approval waits and stop capability execution."""
        self.approval_manager.shutdown()
        try:
            self.executor.executor.shutdown()
        finally:
            for name in self.registry.enabled_names:
                close = getattr(self.registry.resolve(name), "shutdown", None)
                if callable(close):
                    close()

    def _in_task_scope(self, resource: str) -> bool:
        if not getattr(self, "_scope_roots", ()):
            return True
        try:
            resolved = Path(resource).resolve()
            return any(resolved.is_relative_to(root) for root in self._scope_roots)
        except (OSError, ValueError):
            return False

    def _process_call(
        self,
        call: ModelCapabilityCall,
        *,
        internal_call_id: str,
        advertised_names: set[str],
        session_id: str,
        turn_id: str,
        portable_root: Path,
        allowed_read_roots: tuple[Path, ...],
        host_access_policy: HostAccessPolicy | None,
        cancellation: CancellationToken,
        started: float,
        user_cancellation: CancellationToken,
        deadline_cancellation: _DeadlineCancellationToken,
        activity_observer: Callable[[str], None] | None = None,
        tool_paths=None,
    ) -> _CallOutcome:
        phase_timings = {}
        preparation_started = perf_counter()
        if call.capability not in advertised_names:
            return _CallOutcome(
                result=failure_result(
                    internal_call_id,
                    call.capability,
                    CapabilityFailure(
                        code=CapabilityErrorCode.UNKNOWN_CAPABILITY,
                        message="The requested capability was not advertised.",
                    ),
                )
            )
        try:
            capability = self.registry.resolve(call.capability)
        except CapabilityLookupError as exc:
            return _CallOutcome(
                result=failure_result(internal_call_id, call.capability, exc.failure)
            )
        except Exception:
            log.exception("Capability lookup failed unexpectedly.")
            return _CallOutcome(
                stop_status=AgentRunStatus.INTERNAL_FAILURE,
                stop_message="The capability registry failed unexpectedly.",
            )

        if not capability.available:
            return _CallOutcome(result=failure_result(internal_call_id, call.capability,
                CapabilityFailure(code=CapabilityErrorCode.DISABLED_CAPABILITY,
                    message="The capability is unavailable in the current mode or settings.")))

        # Gate changes before preparation: a stale patch may fail preparation,
        # but it must still point to human review instead of starting retries.
        blocked = self.executor.blocked_reason(capability.permission)
        if blocked is not None:
            # The new call never started. Uncertainty belongs to the old one.
            return _CallOutcome(result=failure_result(internal_call_id, call.capability,
                CapabilityFailure(code=CapabilityErrorCode.PERMISSION_DENIED, message=blocked)),
                stop_status=AgentRunStatus.INTERNAL_FAILURE, stop_message=blocked)

        def check_cloud_source(value):
            if self.model.contains_cloud_credential(value, source=True):
                raise CapabilityExecutionError(CapabilityErrorCode.PERMISSION_DENIED,
                    "This source appears to contain credentials. Choose a redacted copy or switch to Local.")

        context = CapabilityContext(
            call_id=internal_call_id,
            session_id=session_id,
            turn_id=turn_id,
            portable_root=portable_root,
            allowed_read_roots=allowed_read_roots,
            cancellation=cancellation,
            host_access_policy=host_access_policy,
            activity_observer=activity_observer,
            project_tool_result=tool_paths.result if tool_paths is not None else None,
            check_cloud_source=check_cloud_source if tool_paths is not None else None,
        )
        try:
            arguments = tool_paths.arguments(call.arguments) if tool_paths is not None else call.arguments
            prepared = prepare_capability_call(capability, arguments, context)
        except CapabilityArgumentError as exc:
            return _CallOutcome(
                result=failure_result(internal_call_id, call.capability, exc.failure)
            )
        except TaskCancelled:
            return _CallOutcome(
                stop_status=AgentRunStatus.CANCELLED,
                stop_message="The agent task was cancelled.",
            )
        except CapabilityExecutionError as exc:
            return _CallOutcome(
                result=failure_result(
                    internal_call_id,
                    call.capability,
                    CapabilityFailure(code=exc.code, message=str(exc)),
                ),
                edit_source_mismatch=isinstance(exc, EditSourceMismatch),
            )
        except Exception:
            log.exception("Capability call preparation failed unexpectedly.")
            return _CallOutcome(
                stop_status=AgentRunStatus.INTERNAL_FAILURE,
                stop_message="The capability call could not be prepared safely.",
            )

        phase_timings["preparation"] = round((perf_counter() - preparation_started) * 1000)
        if prepared.request.resource and not self._in_task_scope(prepared.request.resource):
            return _CallOutcome(result=failure_result(internal_call_id, call.capability,
                CapabilityFailure(code=CapabilityErrorCode.PERMISSION_DENIED,
                    message="The operation is outside this task's allowed directory.")))

        read_only = prepared.request.permission == PermissionClass.READ
        try:
            report_activity(activity_observer, "Checking permissions…")
            if not read_only:
                journal_started = perf_counter()
                self.executor.journal.record_prepared(prepared)
                phase_timings["journal_prepared"] = round((perf_counter() - journal_started) * 1000)
            permission_started = perf_counter()
            evaluation = self.permission_gate.evaluate(prepared)
            authorization_outcome = self._authorize(
                evaluation,
                prepared=prepared,
                cancellation=cancellation,
                started=started,
                user_cancellation=user_cancellation,
                deadline_cancellation=deadline_cancellation,
                activity_observer=activity_observer,
            )
            phase_timings["permission"] = round((perf_counter() - permission_started) * 1000)
            authorization = authorization_outcome.authorization
            if authorization is None:
                return _CallOutcome(
                    stop_status=AgentRunStatus.APPROVAL_REQUIRED,
                    stop_message="The capability call is waiting for explicit approval.",
                )
            if authorization_outcome.record_final_authorization and not read_only:
                journal_started = perf_counter()
                self.executor.journal.record_authorization(prepared, authorization)
                phase_timings["journal_authorized"] = round((perf_counter() - journal_started) * 1000)
        except Exception:
            log.exception("Capability lifecycle persistence failed unexpectedly.")
            return _CallOutcome(
                stop_status=AgentRunStatus.INTERNAL_FAILURE,
                stop_message="The capability lifecycle could not be persisted safely.",
            )

        if not authorization.allowed:
            if (
                deadline_cancellation.is_cancelled
                and not user_cancellation.is_cancelled
            ):
                return _CallOutcome(
                    stop_status=AgentRunStatus.TIMED_OUT,
                    stop_message="The agent task exceeded its overall deadline.",
                )
            if authorization.code in {
                AuthorizationCode.CANCELLED,
                AuthorizationCode.SHUTDOWN,
            }:
                return _CallOutcome(
                    stop_status=AgentRunStatus.CANCELLED,
                    stop_message="The agent task was cancelled before capability execution.",
                )
            if authorization.code == AuthorizationCode.APPROVAL_EXPIRED:
                return _CallOutcome(
                    stop_status=AgentRunStatus.TIMED_OUT,
                    stop_message="The capability approval expired before execution. "
                    "Ask to continue the remaining work to request a fresh approval.",
                )
            rejected = failure_result(internal_call_id, call.capability, CapabilityFailure(
                code=CapabilityErrorCode.PERMISSION_DENIED,
                message="The capability call was denied by permission policy."))
            if authorization.code == AuthorizationCode.DENIED:
                rejected = rejected.model_copy(update={"metadata": {**rejected.metadata, "authorization_denied": True}})
            return _CallOutcome(result=rejected)

        try:
            report_activity(activity_observer, capability_activity(
                call.capability, prepared.validated_arguments().model_dump(mode="json")))
            execution_started = perf_counter()
            result = (self.executor.execute_read(prepared, authorization) if read_only
                      else self.executor.execute(prepared, authorization))
            phase = "read_execution" if read_only else "journaled_execution"
            phase_timings[phase] = round((perf_counter() - execution_started) * 1000)
        except Exception:
            log.exception("Capability result persistence failed unexpectedly.")
            message = "The capability result could not be persisted safely. Review its outcome before retrying."
            if not (has_external_side_effect(capability.permission) and self.executor.restart_required):
                return _CallOutcome(stop_status=AgentRunStatus.INTERNAL_FAILURE, stop_message=message)
            result = failure_result(internal_call_id, call.capability, CapabilityFailure(
                code=CapabilityErrorCode.OUTCOME_UNKNOWN, message=message))
        if result.error is not None and result.error.code == CapabilityErrorCode.OUTCOME_UNKNOWN:
            return _CallOutcome(result=result, stop_status=AgentRunStatus.ACTION_OUTCOME_UNKNOWN,
                                stop_message=result.error.message)
        if (
            result.error is not None
            and result.error.code == CapabilityErrorCode.CANCELLED
        ):
            if (
                deadline_cancellation.is_cancelled
                and not user_cancellation.is_cancelled
            ):
                return _CallOutcome(
                    result=result,
                    stop_status=AgentRunStatus.TIMED_OUT,
                    stop_message="The agent task exceeded its overall deadline.",
                )
            return _CallOutcome(
                result=result,
                stop_status=AgentRunStatus.CANCELLED,
                stop_message="The agent task was cancelled during capability execution.",
            )
        return _CallOutcome(result=result, phase_timings_ms=tuple(phase_timings.items()))

    def _authorize(
        self,
        evaluation: PermissionEvaluation,
        *,
        prepared: PreparedCapabilityCall,
        cancellation: CancellationToken,
        started: float,
        user_cancellation: CancellationToken,
        deadline_cancellation: _DeadlineCancellationToken,
        activity_observer: Callable[[str], None] | None = None,
    ) -> _AuthorizationOutcome:
        if evaluation.decision != PermissionDecision.ASK:
            return _AuthorizationOutcome(
                authorization=self.approval_manager.authorize(
                    evaluation,
                    cancellation=cancellation,
                ),
                record_final_authorization=True,
            )

        review_required = self.tool_approval_required
        interactive_review = review_required and self._approval_requester is not None
        ttl_seconds = _INTERACTIVE_APPROVAL_TTL_SECONDS if interactive_review else DEFAULT_APPROVAL_TTL_SECONDS
        if review_required:
            report_activity(activity_observer, "Waiting for your approval…")
        record = self.approval_manager.request(
            evaluation,
            ttl_seconds=ttl_seconds,
            cancellation=cancellation,
        )
        if not review_required:
            # OFF changes the review surface, not the policy or exact-call binding.
            self.approval_manager.resolve(record.approval_id, ApprovalStatus.APPROVED)
            return _AuthorizationOutcome(
                authorization=self.approval_manager.authorize(
                    evaluation, approval_id=record.approval_id, cancellation=cancellation),
                record_final_authorization=True,
            )
        initial = self.approval_manager.authorize(
            evaluation,
            approval_id=record.approval_id,
            cancellation=cancellation,
        )
        if prepared.request.permission != PermissionClass.READ:
            self.executor.journal.record_authorization(
                prepared,
                initial,
            )
        if initial.code != AuthorizationCode.APPROVAL_REQUIRED:
            return _AuthorizationOutcome(
                authorization=initial,
                record_final_authorization=False,
            )
        if self._approval_requester is None:
            return _AuthorizationOutcome(
                authorization=None,
                record_final_authorization=False,
            )
        try:
            self._approval_requester(record)
        except Exception:
            log.exception("The approval UI failed while presenting a request.")
            self.approval_manager.resolve(
                record.approval_id,
                status=ApprovalStatus.CANCELLED,
            )

        while True:
            stop = self._stop_status(started, user_cancellation, deadline_cancellation)
            authorization = self.approval_manager.authorize(
                evaluation,
                approval_id=record.approval_id,
                cancellation=cancellation,
            )
            if authorization.code != AuthorizationCode.APPROVAL_REQUIRED:
                return _AuthorizationOutcome(
                    authorization=authorization,
                    record_final_authorization=True,
                )
            if stop is not None:
                return _AuthorizationOutcome(
                    authorization=self.approval_manager.authorize(
                        evaluation,
                        approval_id=record.approval_id,
                        cancellation=cancellation,
                    ),
                    record_final_authorization=True,
                )
            cancellation.wait(self.limits.poll_interval_seconds)

    def _stop_status(
        self,
        started: float,
        user_cancellation: CancellationToken,
        deadline_cancellation: _DeadlineCancellationToken,
    ) -> tuple[AgentRunStatus, str] | None:
        if user_cancellation.is_cancelled:
            return AgentRunStatus.CANCELLED, "The agent task was cancelled."
        if deadline_cancellation.is_cancelled or self._remaining(started) <= 0:
            return AgentRunStatus.TIMED_OUT, "The agent task exceeded its overall deadline."
        return None

    def _remaining(self, started: float) -> float:
        timeout = self.limits.overall_timeout_seconds
        if timeout is None:
            return math.inf
        return max(0.0, timeout - (self._timestamp() - started))

    def _deadline(self, started: float) -> float | None:
        timeout = self.limits.overall_timeout_seconds
        return None if timeout is None else started + timeout

    def _timestamp(self) -> float:
        value = self._clock()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("AgentRuntime clocks must return finite numbers.")
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError("AgentRuntime clocks must return finite non-negative numbers.")
        return value
