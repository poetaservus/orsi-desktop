"""Own one async SDK loop, connection pool and cancellable request at a time."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from functools import lru_cache
from queue import Empty, Queue
from threading import Event, Lock, Thread, current_thread
from uuid import uuid4

from app.security.network_transport import tls_context


_OPENAI_HOST = "api.openai.com"
_OPENAI_ENDPOINTS = {"/v1/responses", "/v1/responses/input_tokens", "/v1/audio/transcriptions"}
_WIRE_HEADERS = {"accept", "accept-encoding", "content-type", "content-length", "transfer-encoding"}


def private_http_client(sdk, *, event_hooks=None):
    from app.security.confidentiality import restricted_local
    if restricted_local():
        raise PermissionError("External inference is disabled for this Restricted Local launch.")
    return sdk.DefaultAsyncHttpxClient(trust_env=False, follow_redirects=False,
                                      verify=tls_context(), event_hooks=event_hooks)


def private_sdk_client(sdk, *, api_key, base_url, timeout, max_retries, http_client):
    client = sdk.AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout,
        max_retries=max_retries, http_client=http_client, admin_api_key="",
        organization="", project="", webhook_secret="")
    # The SDK assembles OPENAI_CUSTOM_HEADERS at construction. Drop them before
    # building requests. The wire hook independently enforces the boundary.
    client._custom_headers = {}
    return client


def openai_wire_guard(api_key):
    async def guard(request):
        url = request.url
        if (url.scheme != "https" or url.host != _OPENAI_HOST or url.port not in (None, 443)
                or url.userinfo or url.query or url.path not in _OPENAI_ENDPOINTS or request.method != "POST"):
            raise ValueError("The OpenAI request does not match an approved endpoint.")
        safe = {name: value for name, value in request.headers.items() if name in _WIRE_HEADERS}
        request.headers.clear()
        request.headers.update({**safe, "Host": _OPENAI_HOST, "Authorization": "Bearer " + api_key,
                                "User-Agent": "ORSI"})
    return guard


@dataclass
class _Request:
    cancelled: Event = field(default_factory=Event)
    finished: Event = field(default_factory=Event)
    task: asyncio.Task | None = None


class OpenAIRequestRunner:
    def __init__(self):
        self._lock = Lock()
        self._gate = Lock()
        self._ready = Event()
        self._loop = None
        self._thread = None
        self._active = None
        self._closed = False
        self._revision = 0
        self.client = None
        self.image_client = None
        self.http_client = None

    def _serve(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    async def _invoke(self, request, operation):
        request.task = asyncio.current_task()
        try:
            if request.cancelled.is_set():
                request.task.cancel()
            return await operation()
        finally:
            request.finished.set()

    def run(self, operation):
        with self._lock:
            revision = self._revision
        with self._gate:
            with self._lock:
                if self._closed:
                    raise RuntimeError("The OpenAI request runner is closed.")
                if self._thread is None:
                    self._thread = Thread(target=self._serve, name="orsi-openai-transport", daemon=True)
                    self._thread.start()
                self._ready.wait()
                request = _Request()
                if revision != self._revision:
                    request.cancelled.set()
                self._active = request
                future = asyncio.run_coroutine_threadsafe(self._invoke(request, operation), self._loop)
            try:
                return future.result()
            finally:
                with self._lock:
                    if self._active is request:
                        self._active = None

    def cancel(self):
        with self._lock:
            self._revision += 1
            request = self._active
            if request is None:
                return
            if not request.cancelled.is_set():
                request.cancelled.set()
                def cancel_task():
                    if request.task is not None and not request.task.done():
                        request.task.cancel()
                self._loop.call_soon_threadsafe(cancel_task)
        if current_thread() is not self._thread:
            request.finished.wait(2)

    def close(self, close_client):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.cancel()
        thread, loop = self._thread, self._loop
        if thread is None:
            return
        # The async SDK closes the request before its task settles. Run client
        # closure on the same loop to release keep-alive sockets too.
        asyncio.run_coroutine_threadsafe(close_client(), loop).result(timeout=5)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        if thread.is_alive():
            raise RuntimeError("The OpenAI transport could not finish shutting down.")


@dataclass
class _WebSocketRequest:
    body: dict
    turn_id: str | None
    request_signature: str
    previous_response_id: str | None
    incremental_input: list[dict] | None
    state: object
    after_event: object | None = None
    finished: Event = field(default_factory=Event)
    payload: dict | None = None
    error: BaseException | None = None
    started: bool = False


class ResponsesWebSocketError(RuntimeError):
    def __init__(self, *, started: bool):
        self.started = started
        super().__init__("The Responses WebSocket request failed.")


class OpenAIResponsesWebSocketRunner:
    """One persistent Responses socket; a broken socket is never silently replayed."""

    def __init__(self, *, api_key: str, base_url: str, timeout: float):
        self._api_key, self._base_url, self._timeout = api_key, base_url, timeout
        self._queue: Queue = Queue()
        self._ready = Event()
        self._lock = Lock()
        self._thread = None
        self._connection = None
        self._startup_error = None
        self._closed = False
        self._unavailable = False
        self._turn_id = None
        self._signature = None
        self._response_id = None
        self._stream_id = None

    @property
    def available(self) -> bool:
        return self._sdk_available()

    @staticmethod
    @lru_cache(maxsize=1)
    def _sdk_available() -> bool:
        # Use the HTTP transport until the SDK's optional WebSocket path has
        # equivalent verified endpoint, ambient header and proxy controls.
        return False

    def request(self, body: dict, *, turn_id: str | None, request_signature: str,
                previous_response_id: str | None, incremental_input: list[dict] | None,
                state, after_event=None, timeout: float) -> dict:
        with self._lock:
            if self._closed or self._unavailable:
                raise ResponsesWebSocketError(started=False)
            if self._thread is None:
                self._thread = Thread(target=self._serve, name="orsi-openai-websocket", daemon=True)
                self._thread.start()
        if not self._ready.wait(timeout=min(timeout, 10)):
            self._disable()
            raise ResponsesWebSocketError(started=False)
        if self._startup_error is not None:
            raise ResponsesWebSocketError(started=False) from self._startup_error
        job = _WebSocketRequest(dict(body), turn_id, request_signature,
                                previous_response_id, incremental_input, state, after_event)
        with self._lock:
            if self._closed or self._unavailable:
                raise ResponsesWebSocketError(started=False)
            self._queue.put(job)
        if not job.finished.wait(timeout):
            self.cancel()
            raise ResponsesWebSocketError(started=job.started)
        if job.error is not None:
            raise ResponsesWebSocketError(
                started=job.started and bool(getattr(job.state, "started", False))
            ) from job.error
        if job.payload is None:
            raise RuntimeError("Responses WebSocket ended without a response.")
        return job.payload

    def _serve(self):
        client = None
        try:
            if not self.available:
                raise RuntimeError("The private Responses WebSocket transport is unavailable.")
            from openai import OpenAI
            client = OpenAI(api_key=self._api_key, base_url=self._base_url,
                            timeout=self._timeout, max_retries=0)
            with client.responses.connect() as connection:
                self._connection = connection
                self._ready.set()
                while True:
                    job = self._queue.get()
                    if job is None:
                        break
                    try:
                        same_chain = (job.turn_id is not None and job.turn_id == self._turn_id
                            and job.request_signature == self._signature
                            and self._response_id is not None
                            and self._response_id == job.previous_response_id
                            and job.incremental_input is not None)
                        body = dict(job.body)
                        body.pop("stream", None)
                        if same_chain:
                            body["input"] = job.incremental_input
                            body["previous_response_id"] = self._response_id
                            body["stream_id"] = self._stream_id
                        else:
                            body.pop("previous_response_id", None)
                            body["stream_id"] = uuid4().hex
                            self._response_id = None
                            self._stream_id = body["stream_id"]
                        job.started = True
                        connection.response.create(**body)
                        for event in connection:
                            terminal = job.state.accept(event)
                            if job.after_event is not None:
                                job.after_event()
                            if terminal is not None:
                                job.payload = terminal
                                break
                        if job.payload is None:
                            raise RuntimeError("Responses WebSocket closed before a terminal event.")
                        if job.payload.get("status") == "completed":
                            self._turn_id = job.turn_id
                            self._signature = job.request_signature
                            self._response_id = job.payload.get("id")
                        else:
                            self._turn_id = self._signature = self._response_id = self._stream_id = None
                    except BaseException as error:
                        job.error = error
                        self._disable()
                    finally:
                        job.finished.set()
                    if self._unavailable:
                        break
        except BaseException as error:
            self._startup_error = error
            self._unavailable = True
            self._ready.set()
        finally:
            self._connection = None
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            while True:
                try:
                    job = self._queue.get_nowait()
                except Empty:
                    break
                if job is not None:
                    job.error = RuntimeError("Responses WebSocket is unavailable.")
                    job.finished.set()

    def _disable(self):
        with self._lock:
            self._unavailable = True
            connection = self._connection
        close = getattr(connection, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def cancel(self):
        self._disable()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
            if thread is not None and not self._unavailable:
                self._queue.put(None)
        if thread is not None and current_thread() is not thread:
            thread.join(min(self._timeout, 5))
