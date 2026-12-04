"""Profile-scoped interface motion preferences; defaults never write state."""
from contextlib import nullcontext

from app.state.storage import JsonStore


SPEEDS = (0.5, 1.0, 1.5, 2.0, 4.0)


def _valid_speed(value):
    return type(value) in (int, float) and value in SPEEDS


class MotionSettings:
    def __init__(self, store=None):
        self.store = store
        self.session = getattr(getattr(store, "path", None), "session", None)
        self.reduced_motion = False
        self.speed = 1.0
        self.load_error = False
        self.closed = False
        self._unregister = None
        with self._operation():
            try:
                missing = object()
                data = store.load(missing) if store is not None else missing
                if data is not missing:
                    if (not isinstance(data, dict)
                            or set(data) != {"schema_version", "reduced_motion", "speed"}
                            or type(data.get("schema_version")) is not int
                            or data["schema_version"] != 1
                            or type(data.get("reduced_motion")) is not bool
                            or not _valid_speed(data.get("speed"))):
                        raise ValueError("Invalid motion preference")
                    self.reduced_motion = data["reduced_motion"]
                    self.speed = float(data["speed"])
            except (OSError, ValueError, TypeError):
                self.load_error = True
        if self.session is not None:
            self._unregister = self.session.register(clear=self.close)

    @classmethod
    def for_preferences(cls, preferences):
        store = JsonStore(preferences.path.parent / "motion_v1.json") if preferences is not None else None
        return cls(store)

    def _operation(self):
        return self.session.operation() if self.session is not None else nullcontext()

    def select(self, *, reduced_motion=None, speed=None):
        with self._operation():
            if self.closed or self.load_error:
                raise ValueError("The motion preference is unavailable")
            selected_motion = self.reduced_motion if reduced_motion is None else reduced_motion
            selected_speed = self.speed if speed is None else speed
            if type(selected_motion) is not bool or not _valid_speed(selected_speed):
                raise ValueError("Unsupported motion preference")
            selected_speed = float(selected_speed)
            if self.store is not None:
                self.store.save({"schema_version": 1, "reduced_motion": selected_motion,
                                 "speed": selected_speed})
            self.reduced_motion, self.speed = selected_motion, selected_speed

    def close(self):
        self.closed, self.store = True, None
        self.reduced_motion, self.speed = False, 1.0
        if self._unregister is not None:
            self._unregister()
            self._unregister = None
