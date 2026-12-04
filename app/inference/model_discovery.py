"""Bounded OpenAI inventory with an optional profile-local picker cache."""
from __future__ import annotations

import asyncio
from concurrent.futures import CancelledError
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import json
from threading import Event, RLock, Thread, current_thread
from time import monotonic
from uuid import uuid4

import httpx

from app.security.network_transport import tls_context

from app.inference.cloud_errors import CloudErrorCode, CloudInferenceError
from app.inference.openai_transport import OpenAIRequestRunner
from app.vault.types import VaultError

TIMEOUT = 15
MAX_BYTES = 8 * 1024 * 1024
MAX_CACHE_BYTES = 2 * MAX_BYTES
MAX_MODELS = 20_000
FRESH_SECONDS = 3600


@dataclass(frozen=True)
class ApiModel:
    id: str
    owned_by: str
    created: int
    shutdown_date: str | None = None


@dataclass(frozen=True)
class ModelSnapshot:
    revision: str = field(default_factory=lambda: uuid4().hex)
    models: tuple[ApiModel, ...] = ()
    fetched_at: str | None = None
    loading: bool = False
    error: str | None = None
    stale: bool = False
    cached: bool = False

    @property
    def complete(self):
        return self.fetched_at is not None


def _text(value, limit):
    if not isinstance(value, str) or not value or len(value) > limit or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError
    return value


def parse_models(payload):
    """Do not infer capabilities or discard unfamiliar IDs from a valid listing."""
    if (not isinstance(payload, dict) or payload.get("object") != "list"
            or not isinstance(payload.get("data"), list) or len(payload["data"]) > MAX_MODELS
            or payload.get("has_more") or payload.get("next_page") or payload.get("next")):
        raise ValueError
    models = {}
    for item in payload["data"]:
        if not isinstance(item, dict) or item.get("object") != "model":
            raise ValueError
        model_id = _text(item.get("id"), 512)
        owner = _text(item.get("owned_by"), 256)
        created = item.get("created")
        shutdown = item.get("shutdown_date")
        if type(created) is not int or not 0 <= created < 2**63:
            raise ValueError
        if shutdown is not None:
            from datetime import date
            if not isinstance(shutdown, str) or date.fromisoformat(shutdown).isoformat() != shutdown:
                raise ValueError
        record = ApiModel(model_id, owner, created, shutdown)
        if model_id in models and models[model_id] != record:
            raise ValueError
        models[model_id] = record
    return tuple(models[key] for key in sorted(models))


async def fetch_openai_models(base_url, api_key):
    from app.security.confidentiality import restricted_local
    if restricted_local():
        raise PermissionError("Cloud model discovery is disabled for this Restricted Local launch.")
    async with asyncio.timeout(TIMEOUT):
        async with httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=False, trust_env=False, verify=tls_context()) as client:
            async with client.stream("GET", base_url + "/models",
                                     headers={"Authorization": "Bearer " + api_key}) as response:
                if response.status_code != 200:
                    code = {401: CloudErrorCode.AUTHENTICATION, 403: CloudErrorCode.PERMISSION,
                            429: CloudErrorCode.RATE_LIMIT}.get(response.status_code, CloudErrorCode.PROVIDER_UNAVAILABLE)
                    raise CloudInferenceError("Model listing is unavailable.", code=code)
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(data) + len(chunk) > MAX_BYTES:
                        raise ValueError
                    data.extend(chunk)
                return parse_models(json.loads(data))


class ModelDiscovery:
    def __init__(self, base_url, api_key="", *, session=None, cache_store=None):
        self.base_url, self.session = base_url, session
        self._cache_store = cache_store
        self._lock, self._lifecycle = RLock(), RLock()
        self._key, self._generation, self._closed = api_key, 0, False
        self._snapshot, self._fetched, self._attempted = ModelSnapshot(), 0.0, 0.0
        self._saved = self._load_saved()
        self._runner, self._worker = None, None
        self._done = Event()
        self._done.set()
        if session is not None:
            session.register(stop=self.close)

    def _require_active(self):
        if self.session is not None:
            self.session.require_active()

    def _load_saved(self):
        if self._cache_store is not None:
            try:
                if self._cache_store.path.stat().st_size > MAX_CACHE_BYTES:
                    return ModelSnapshot()
                data = self._cache_store.load()
                if type(data["schema_version"]) is int and data["schema_version"] == 1 and data["base_url"] == self.base_url:
                    fetched_at = data["fetched_at"]
                    if datetime.fromisoformat(fetched_at).tzinfo is not None:
                        return ModelSnapshot(models=parse_models(data), fetched_at=fetched_at)
            except (OSError, KeyError, TypeError, ValueError, VaultError, RecursionError):
                pass
        return ModelSnapshot()

    def remember(self):
        """Save from the UI after refresh, outside the credential worker's shutdown path."""
        if self._cache_store is None:
            return True
        try:
            with (self.session.operation() if self.session is not None else nullcontext()), self._lock:
                value = self._snapshot
                if self._closed or not value.complete or value.loading or value.error or value.revision == self._saved.revision:
                    return True
                payload = {"schema_version": 1, "base_url": self.base_url, "fetched_at": value.fetched_at,
                           "object": "list", "data": [{"object": "model", **asdict(model)} for model in value.models]}
                if len(json.dumps(payload, indent=2)) + 1 > MAX_CACHE_BYTES:
                    return False
                self._cache_store.save(payload)
                self._saved = value
                return True
        except (OSError, ValueError, VaultError):
            return False

    def snapshot(self, *, include_saved=False):
        self._require_active()
        with self._lock:
            value = self._snapshot
            if include_saved and not value.complete and self._saved.complete:
                return replace(value, models=self._saved.models, fetched_at=self._saved.fetched_at, stale=True, cached=True)
            return replace(value, stale=bool(value.complete and (value.error or monotonic() - self._fetched >= FRESH_SECONDS)))

    def refresh(self, *, force=False):
        self._require_active()
        with self._lifecycle, self._lock:
            if self._closed:
                raise RuntimeError("Model discovery is closed.")
            if self._snapshot.loading or (not force and self._snapshot.complete and monotonic() - self._fetched < FRESH_SECONDS):
                return self._done
            if not force and self._snapshot.error and monotonic() - self._attempted < FRESH_SECONDS:
                return self._done
            self._attempted = monotonic()
            if not self._key:
                self._snapshot = ModelSnapshot(error="authentication")
                return self._done
            if self._runner is None:
                self._runner = OpenAIRequestRunner()
            old = self._snapshot
            self._snapshot = ModelSnapshot(old.revision, old.models, old.fetched_at, True)
            done = self._done = Event()
            self._worker = Thread(target=self._fetch, args=(self._runner, self._generation, self._key, done),
                                  name="orsi-model-discovery", daemon=True)
            self._worker.start()
            return done

    def _fetch(self, runner, generation, key, done):
        error, models = None, None
        try:
            models = runner.run(lambda: fetch_openai_models(self.base_url, key))
        except CloudInferenceError as exc:
            error = exc.code.value if exc.code is not None else "provider_unavailable"
        except (TimeoutError, httpx.TimeoutException):
            error = "timeout"
        except (CancelledError, asyncio.CancelledError):
            error = "cancelled"
        except (ValueError, UnicodeError):
            error = "malformed_response"
        except Exception:
            # No raw exception, request URL, headers or account inventory in logs.
            error = "provider_unavailable"
        finally:
            key = ""
            with self._lock:
                if generation == self._generation and not self._closed:
                    old = self._snapshot
                    if models is not None:
                        self._fetched = monotonic()
                        self._snapshot = ModelSnapshot(models=models,
                            fetched_at=datetime.now(timezone.utc).isoformat())
                    else:
                        self._snapshot = ModelSnapshot(models=old.models, fetched_at=old.fetched_at, error=error)
                done.set()

    def set_api_key(self, key):
        if key:
            self._require_active()
        with self._lifecycle:
            if self._closed and not key:
                return  # Credential revocation can follow the session's stop callback.
            self._reset(key, closed=False)

    def close(self):
        with self._lifecycle:
            self._reset("", closed=True)

    def _reset(self, key, *, closed):
        with self._lock:
            if self._closed and not closed:
                raise RuntimeError("Model discovery is closed.")
            self._generation += 1
            self._closed, self._key = closed, key
            self._snapshot, self._fetched, self._attempted = ModelSnapshot(), 0.0, 0.0
            if closed:
                self._saved = ModelSnapshot()
            runner, self._runner = self._runner, None
            worker, self._worker = self._worker, None
        if runner is not None:
            async def nothing():
                pass  # fetch owns/closes its HTTP client, including cancellation.
            runner.close(nothing)
        if worker is not None and worker is not current_thread():
            worker.join(5)
            if worker.is_alive():
                raise RuntimeError("Model discovery could not finish shutting down.")
