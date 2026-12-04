"""Request-local internal summary bounds; never mutate selected model profiles."""
from contextlib import contextmanager
from contextvars import ContextVar

_LIMIT = ContextVar("orsi_task_summary_tokens", default=None)


def summary_token_limit():
    return _LIMIT.get()


@contextmanager
def task_summary_request(limit):
    token = _LIMIT.set(limit)
    try:
        yield
    finally:
        _LIMIT.reset(token)


def bounded_text_output(configured):
    limit = summary_token_limit()
    return min(configured, limit) if limit is not None else configured
