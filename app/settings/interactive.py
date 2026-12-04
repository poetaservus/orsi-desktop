"""Opt-in profile preference; no state is created merely by loading it."""
from contextlib import nullcontext


class InteractiveSettings:
    def __init__(self, store=None):
        self._store = store
        self._session = getattr(getattr(store, "path", None), "session", None)
        self.irui_enabled = False
        self.load_error = False
        try:
            value = store.load(None) if store is not None else None
            if value is not None:
                if (not isinstance(value, dict) or set(value) != {"version", "irui_enabled"}
                        or type(value["version"]) is not int or value["version"] != 1
                        or type(value["irui_enabled"]) is not bool):
                    raise ValueError("Invalid interactive response preference.")
                self.irui_enabled = value["irui_enabled"]
        except (OSError, ValueError, TypeError):
            self.load_error = True
        if self._session is not None:
            self._session.register(clear=self.close)

    def select(self, enabled):
        if type(enabled) is not bool or self.load_error:
            raise ValueError("The existing interactive response preference was preserved.")
        with self._session.operation() if self._session is not None else nullcontext():
            if self._store is not None:
                self._store.save({"version": 1, "irui_enabled": enabled})
            self.irui_enabled = enabled

    def close(self):
        self.irui_enabled = False
        self._store = None
