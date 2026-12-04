"""One cancellable model decision; no retries, tools or completion review."""
from concurrent.futures import Future, TimeoutError
from math import isfinite
from threading import Lock, Thread
from time import monotonic

from app.inference.cloud_errors import CloudInferenceError
from app.inference.protocol import ModelResponse, model_capability_definitions
from app.runtime.cancellation import CancellationSource, LinkedCancellationToken


class ModelDecisionFailure(RuntimeError):
    def __init__(self, reason, *, provider_code=None):
        if reason not in {"busy", "unreleased", "unsupported", "cancelled", "deadline", "observer_failed", "provider", "invalid_response"}:
            raise ValueError("Unknown model-decision stop category.")
        self.reason, self.provider_code = reason, provider_code
        super().__init__("Model decision stopped: " + reason)


class BoundedModelDecision:
    """Host supplies an exclusively owned provider instance with cancel support."""
    def __init__(self, provider):
        self.provider = provider
        self._gate, self._poisoned = Lock(), False

    @property
    def poisoned(self):
        return self._poisoned

    def decide(self, messages, definitions, *, timeout_seconds, cancellation, on_wait=None):
        if type(timeout_seconds) not in {int, float} or not isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("A finite positive model-decision timeout is required.")
        definitions = model_capability_definitions(definitions, require_nonempty=True)
        if not all(callable(getattr(self.provider, name, None)) for name in (
                "respond_with_capabilities", "set_request_cancellation", "cancel_current_request")):
            raise ModelDecisionFailure("unsupported")
        if not self._gate.acquire(blocking=False):
            raise ModelDecisionFailure("busy")
        control, worker = CancellationSource(), None
        try:
            if self._poisoned:
                raise ModelDecisionFailure("unreleased")
            if cancellation.is_cancelled:
                raise ModelDecisionFailure("cancelled")
            deadline = monotonic() + timeout_seconds
            self.provider.set_request_cancellation(LinkedCancellationToken(cancellation, control.token))
            future = Future()
            def request():
                try:
                    future.set_result(self.provider.respond_with_capabilities(messages, definitions))
                except Exception as error:
                    future.set_exception(error)
            worker = Thread(target=request, name="orsi-task-model-decision", daemon=True)
            worker.start()
            heartbeat = monotonic() + 1.0
            while True:
                if cancellation.is_cancelled:
                    raise ModelDecisionFailure("cancelled")
                left = deadline - monotonic()
                if left <= 0:
                    raise ModelDecisionFailure("deadline")
                try:
                    response = future.result(timeout=min(0.05, left))
                except TimeoutError:
                    if future.done():
                        if cancellation.is_cancelled:
                            raise ModelDecisionFailure("cancelled") from None
                        raise ModelDecisionFailure("provider") from None
                    if on_wait is not None and monotonic() >= heartbeat:
                        try:
                            on_wait()
                        except Exception:
                            raise ModelDecisionFailure("observer_failed") from None
                        heartbeat = monotonic() + 1.0
                    continue
                except CloudInferenceError as error:
                    if cancellation.is_cancelled:
                        raise ModelDecisionFailure("cancelled") from None
                    raise ModelDecisionFailure("provider", provider_code=error.code.value if error.code is not None else None) from None
                except Exception:
                    if cancellation.is_cancelled:
                        raise ModelDecisionFailure("cancelled") from None
                    raise ModelDecisionFailure("provider") from None
                if cancellation.is_cancelled:
                    raise ModelDecisionFailure("cancelled")
                if monotonic() >= deadline:
                    raise ModelDecisionFailure("deadline")
                if not isinstance(response, ModelResponse):
                    raise ModelDecisionFailure("invalid_response")
                return response
        except ModelDecisionFailure:
            raise
        except Exception:
            raise ModelDecisionFailure("provider") from None
        finally:
            try:
                if worker is not None and worker.is_alive():
                    control.cancel()
                    cleanup_failed = False
                    try:
                        self.provider.cancel_current_request()
                    except Exception:
                        cleanup_failed = True
                    finally:
                        worker.join(timeout=2.0)
                    self._poisoned = worker.is_alive() or cleanup_failed
                if not self._poisoned:
                    try:
                        self.provider.set_request_cancellation(None)
                    except Exception:
                        self._poisoned = True
            finally:
                self._gate.release()
