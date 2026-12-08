class WorkspaceSwitchSettings:
    def __init__(self, store=None):
        self._store = store
        self.keep_chat_on_workspace_change = False
        self.load_error = False
        self._closed = False
        if self._store is None:
            return
        missing = object()
        try:
            saved = self._store.load(missing)
        except (OSError, ValueError):
            self.load_error = True
            return

        if saved is missing:
            return

        required_keys = {"version", "keep_chat_on_workspace_change"}
        if not isinstance(saved, dict) or set(saved) != required_keys:
            self.load_error = True
            return

        version = saved["version"]
        enabled = saved["keep_chat_on_workspace_change"]

        if type(version) is not int or version != 1 or type(enabled) is not bool: 
            self.load_error = True
            return

        self.keep_chat_on_workspace_change = enabled 

    def select (self, enabled):
        if self._closed:
            raise RuntimeError("The workspace switch preference is closed.")

        if type(enabled)is not bool or self.load_error:
            raise ValueError("The existing workspace Switch preference was preserved.")

        if self._store is not None:
            self._store.save({
                "version": 1,
                "keep_chat_on_workspace_change": enabled,
            })

        self.keep_chat_on_workspace_change = enabled

    def close(self):
        self._closed = True
        self.keep_chat_on_workspace_change = False
        self._store = None 