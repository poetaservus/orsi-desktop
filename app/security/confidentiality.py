"""Application boundaries for data admitted to a processing recipient."""
from hashlib import sha256
from contextvars import ContextVar
from contextlib import contextmanager
import json
import os
from pathlib import Path

_recipient = ContextVar("processing_recipient", default=None)


def restricted_local():
    """A process launch restriction that takes precedence over profile choices."""
    setting = os.environ.get("ORSI_RESTRICTED_LOCAL", "").strip().casefold()
    return setting not in {"", "0", "false"}


def inference_scope(inference):
    """Persist a non-secret recipient identity. Models at one recipient share it."""
    if getattr(inference, "mode", None) != "cloud":
        return "local"
    backend = getattr(inference, "cloud", None) or inference
    processing = getattr(backend, "processing_recipient", None)
    if callable(processing):
        bound = _recipient.get()
        return bound[1][0] if bound is not None and bound[0] is backend else processing()[0]
    config = getattr(backend, "config", None)
    endpoint = getattr(config, "base_url", None)
    if endpoint:
        identity = (endpoint.rstrip("/"), getattr(config, "provider_name", ""))
    else:
        # Explicitly constructed adapters without endpoint metadata have their own scope.
        identity = (type(backend).__module__, type(backend).__qualname__)
    return "cloud:" + sha256(json.dumps(identity).encode()).hexdigest()


def credential_scope(config, activation):
    headers = getattr(config, "extra_headers", {})
    account = sorted((name.lower(), value) for name, value in headers.items()
                     if name.lower() in {"openai-organization", "openai-project"})
    identity = (config.base_url.rstrip("/"), config.provider_name, account, activation)
    return "cloud:" + sha256(json.dumps(identity).encode()).hexdigest()


def capture_recipient(inference):
    if getattr(inference, "mode", None) != "cloud":
        return None
    backend = getattr(inference, "cloud", None) or inference
    processing = getattr(backend, "processing_recipient", None)
    return (backend, processing()) if callable(processing) else None


@contextmanager
def bind_recipient(snapshot):
    previous = _recipient.get()
    if previous is not None:
        yield
        return
    token = _recipient.set(snapshot)
    try:
        yield
    finally:
        _recipient.reset(token)


def require_recipient(backend):
    snapshot = backend.processing_recipient()
    bound = _recipient.get()
    if bound is not None and (bound[0] is not backend or bound[1] != snapshot):
        raise recipient_changed()
    return snapshot


def validate_bound_recipient(inference):
    bound = _recipient.get()
    if bound is not None and bound != capture_recipient(inference):
        raise recipient_changed()


def bound_recipient_is_current():
    bound = _recipient.get()
    return bound is None or bound == capture_recipient(bound[0])


def recipient_changed():
    from app.inference.cloud_errors import CloudErrorCode, CloudInferenceError

    return CloudInferenceError(
        "The processing recipient changed. Start a new chat and submit the sources you authorize for this connection.",
        code=CloudErrorCode.AUTHENTICATION,
    )


def scope_accepts(saved, requested, *, has_history):
    """Older records have unknown provenance. They may be continued locally."""
    return not has_history or saved == requested or (saved is None and requested == "local")


def inside_workspace(path, workspace):
    if workspace is None:
        return True
    try:
        root = Path(workspace)
        return root.resolve(strict=True) == root and Path(path).resolve().is_relative_to(root)
    except (OSError, RuntimeError, ValueError):
        return False
