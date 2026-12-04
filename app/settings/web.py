"""Profile-scoped web preference; loading never rewrites an existing setting."""
from contextlib import nullcontext


class WebSearchSettings:
    def __init__(self, store=None):
        self._store = store
        self._session = getattr(getattr(store, "path", None), "session", None)
        self.enabled = True
        self.load_error = False
        try:
            data = store.load(None) if store is not None else None
            if data is not None:
                if (not isinstance(data, dict) or set(data) != {"version", "enabled"}
                        or type(data["version"]) is not int or data["version"] != 1
                        or type(data["enabled"]) is not bool):
                    raise ValueError
                self.enabled = data["enabled"]
        except (OSError, ValueError, TypeError):
            self.enabled, self.load_error = False, True
        if self._session is not None:
            self._session.register(clear=self.close)

    def select(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("Web search must be explicitly on or off.")
        if self.load_error:
            raise ValueError("The unreadable web search preference has been preserved.")
        with self._session.operation() if self._session is not None else nullcontext():
            if self._store is not None:
                self._store.save({"version": 1, "enabled": enabled})
            self.enabled = enabled

    def close(self):
        self.enabled = False
        self._store = None
