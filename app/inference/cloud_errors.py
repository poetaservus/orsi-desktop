"""Shared provider-independent cloud failure contract."""
from enum import StrEnum

from app.inference.engine import InferenceUnavailable


class CloudErrorCode(StrEnum):
    AUTHENTICATION = "authentication"
    PERMISSION = "permission"
    CREDENTIALS_IN_INPUT = "credentials_in_input"
    QUOTA = "quota"
    RATE_LIMIT = "rate_limit"
    CONNECTION = "connection"
    TIMEOUT = "timeout"
    CONTEXT_OVERFLOW = "context_overflow"
    BAD_REQUEST = "bad_request"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    MALFORMED_RESPONSE = "malformed_response"
    TOOLS_NOT_READY = "tools_not_ready"
    CLOSED = "closed"


CLOUD_ACCESS_DENIED = (
    "The cloud provider denied access to this request or model. Check the API project's model access and key permissions."
)
CLOUD_INPUT_BLOCKED = (
    "O.R.S.I. blocked this cloud request before sending it because the input appears to contain credentials. "
    "Remove or redact them, start a new chat with only the material you want to send, or switch to Local."
)


class CloudInferenceError(InferenceUnavailable):
    def __init__(
        self,
        message: str,
        *,
        allow_local_fallback: bool = False,
        retryable: bool = False,
        code: CloudErrorCode | None = None,
    ):
        super().__init__(message)
        self.allow_local_fallback = allow_local_fallback
        self.retryable = retryable
        self.code = code
