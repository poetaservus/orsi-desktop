"""Cancellable provider turn owned by the root run; no retries or review loop."""
from concurrent.futures import Future, TimeoutError
from contextvars import copy_context
from math import isfinite
from threading import Event, Lock, Thread
from time import monotonic

from app.inference.cloud_errors import CloudInferenceError
from app.inference.tool_generation import recovering_tool_generation
from app.inference.protocol import ModelResponse, model_capability_definitions
from app.inference.completion import CompletionMetadata, CompletionText, IncompleteResponseError
from app.inference.summary_request import task_summary_request
from app.runtime.cancellation import CancellationSource, LinkedCancellationToken


class ProviderTurnFailure(RuntimeError):
    def __init__(self, reason, *, provider_code=None, completion=None, partial_text=None):
        if reason not in {"busy", "unreleased", "unsupported", "cancelled", "deadline", "observer_failed", "provider", "invalid_response"}:
            raise ValueError("Unknown model-decision stop category.")
        self.reason, self.provider_code = reason, provider_code
        self.completion = completion if isinstance(completion, CompletionMetadata) else None
        self.partial_text = partial_text if self.completion is not None and self.completion.incomplete else None
        super().__init__("Model decision stopped: " + reason)


class ProviderTurn:
    """Host supplies an exclusively owned provider instance with cancel support."""
    def __init__(self, provider):
        self.provider = provider
        self._gate, self._poisoned = Lock(), False

    @property
    def poisoned(self):
        return self._poisoned

    def decide(self, messages, definitions, *, timeout_seconds, cancellation, on_wait=None, recovery_level=0):
        return self._request(messages, definitions, timeout_seconds=timeout_seconds,
            cancellation=cancellation, on_wait=on_wait, recovery_level=recovery_level)

    def fallback(self, messages, *, timeout_seconds, cancellation):
        """Read a strict text decision from the same owned provider."""
        return self._request(messages, None, timeout_seconds=timeout_seconds,
                             cancellation=cancellation, text_fallback=True)

    def summarize(self, messages, *, timeout_seconds, cancellation, on_wait=None, max_tokens=4096):
        """Tool-free internal text request using the same exclusive worker owner."""
        if type(max_tokens) is not int or not 32 <= max_tokens <= 32768:
            raise ValueError("Summary output allowance must be a bounded token count.")
        return self._request(messages, None, timeout_seconds=timeout_seconds,
            cancellation=cancellation, on_wait=on_wait, summary=True, summary_tokens=max_tokens)

    def _request(self, messages, definitions, *, timeout_seconds, cancellation, on_wait=None,
                 recovery_level=0, summary=False, summary_tokens=4096, text_fallback=False):
        if timeout_seconds is not None and (type(timeout_seconds) not in {int, float} or not isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError("An explicit timeout must be finite and positive.")
        if not (summary or text_fallback):
            definitions = model_capability_definitions(definitions, require_nonempty=True)
        if not all(callable(getattr(self.provider, name, None)) for name in (
                "respond" if summary or text_fallback else "respond_with_capabilities", "set_request_cancellation", "cancel_current_request")):
            raise ProviderTurnFailure("unsupported")
        if not self._gate.acquire(blocking=False):
            raise ProviderTurnFailure("busy")
        control, worker = CancellationSource(), None
        failure = future = None
        try:
            if self._poisoned:
                raise ProviderTurnFailure("unreleased")
            if cancellation.is_cancelled:
                raise ProviderTurnFailure("cancelled")
            deadline = monotonic() + timeout_seconds if timeout_seconds is not None else None
            self.provider.set_request_cancellation(LinkedCancellationToken(cancellation, control.token))
            future = Future()
            def request():
                try:
                    with recovering_tool_generation(recovery_level,
                            keep_argument_rejections=not (summary or text_fallback)):
                        if summary:
                            with task_summary_request(summary_tokens):
                                value = self.provider.respond(messages)
                            if not isinstance(value, str):
                                raise ValueError("Summary provider must return text.")
                            value = CompletionText(value)
                            metadata = value.completion.model_copy(update={"request_phase": "context_compaction"})
                            response = ModelResponse.text(str(value) or " ").model_copy(update={"completion": metadata})
                        elif text_fallback:
                            respond = self.provider.respond
                            cloud_only = getattr(self.provider, "respond_cloud_only", None)
                            if getattr(self.provider, "mode", None) == "cloud" and callable(cloud_only):
                                respond = cloud_only
                            value = respond(messages)
                            if not isinstance(value, str):
                                raise ValueError("A text fallback decision must be text.")
                            value = CompletionText(value)
                            response = ModelResponse.text(str(value) or " ").model_copy(
                                update={"completion": value.completion, "partial_text": value.partial_text or None})
                        else:
                            response = self.provider.respond_with_capabilities(messages, definitions)
                        future.set_result(response)
                except Exception as error:
                    future.set_exception(error)
            request_context = copy_context()
            worker = Thread(target=request_context.run, args=(request,),
                            name="orsi-task-model-decision", daemon=True)
            worker.start()
            heartbeat = monotonic() + 1.0
            while True:
                if cancellation.is_cancelled:
                    raise ProviderTurnFailure("cancelled")
                left = deadline - monotonic() if deadline is not None else 0.05
                if left <= 0:
                    raise ProviderTurnFailure("deadline")
                try:
                    response = future.result(timeout=min(0.05, left))
                except TimeoutError:
                    if future.done():
                        if cancellation.is_cancelled:
                            raise ProviderTurnFailure("cancelled") from None
                        raise ProviderTurnFailure("provider") from None
                    if on_wait is not None and monotonic() >= heartbeat:
                        try:
                            on_wait()
                        except Exception:
                            raise ProviderTurnFailure("observer_failed") from None
                        heartbeat = monotonic() + 1.0
                    continue
                except CloudInferenceError as error:
                    if cancellation.is_cancelled:
                        raise ProviderTurnFailure("cancelled") from None
                    raise ProviderTurnFailure("provider", provider_code=error.code.value if error.code is not None else None,
                                              completion=getattr(error, "completion", None)) from None
                except IncompleteResponseError as error:
                    reason = "cancelled" if cancellation.is_cancelled else "provider"
                    raise ProviderTurnFailure(reason, completion=error.completion, partial_text=error.partial_text) from None
                except Exception:
                    if cancellation.is_cancelled:
                        raise ProviderTurnFailure("cancelled") from None
                    raise ProviderTurnFailure("provider") from None
                if cancellation.is_cancelled:
                    raise ProviderTurnFailure("cancelled")
                if deadline is not None and monotonic() >= deadline:
                    raise ProviderTurnFailure("deadline")
                if not isinstance(response, ModelResponse):
                    raise ProviderTurnFailure("invalid_response")
                return response
        except ProviderTurnFailure as error:
            failure = error
            raise
        except Exception:
            raise ProviderTurnFailure("provider") from None
        finally:
            try:
                if worker is not None and worker.is_alive():
                    control.cancel()
                    cleanup_failed = False
                    if summary:
                        # A stuck provider cancellation hook must not make the
                        # summary timeout unbounded. Quarantine the owner until
                        # both workers release; never continue on that provider.
                        failed = Event()
                        def cancel_summary():
                            try:
                                self.provider.cancel_current_request()
                            except Exception:
                                failed.set()
                        cleanup_deadline = monotonic() + 2.0
                        cancel_worker = Thread(target=cancel_summary, name="orsi-task-summary-cancel", daemon=True)
                        cancel_worker.start()
                        cancel_worker.join(timeout=max(0.0, cleanup_deadline - monotonic()))
                        worker.join(timeout=max(0.0, cleanup_deadline - monotonic()))
                        cleanup_failed = cancel_worker.is_alive() or failed.is_set()
                    else:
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
                if (failure is not None and failure.reason in {"cancelled", "deadline"}
                        and failure.completion is None and not self._poisoned and future is not None and future.done()):
                    self._retain_interruption(failure, future)
            finally:
                self._gate.release()

    @staticmethod
    def _retain_interruption(failure, future):
        # A completed decision racing with Stop has no authority to run or publish.
        try:
            response = future.result()
        except IncompleteResponseError as error:
            completion, partial_text = error.completion, error.partial_text
        except Exception:
            return
        else:
            if not isinstance(response, ModelResponse):
                return
            completion, partial_text = response.completion, response.partial_text
        if completion.incomplete:
            failure.completion = completion
            failure.partial_text = partial_text
