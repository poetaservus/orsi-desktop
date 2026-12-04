"""Public login colors and bundled-theme identity; never cache profile assets."""
from copy import deepcopy
from uuid import UUID

from app.state.storage import JsonStore
from app.settings.font import FONT_IDS
from app.settings.motion import MotionSettings, SPEEDS
from app.ui.motion_runtime import MotionPolicy
from app.ui.themes import BUILTIN_IDS, validate_manifest, validate_package


class LoginAppearance:
    def __init__(self, path):
        self.store = JsonStore(path)

    def _load(self):
        if self.store.path.exists() and self.store.path.stat().st_size > 64 * 1024:
            raise ValueError("Invalid login appearance.")
        value = self.store.load()
        if value is None:
            return None
        if (not isinstance(value, dict) or set(value) - {"version", "profile_id", "theme_id", "overrides", "font_id", "motion"}
                or type(value.get("version")) is not int or value["version"] != 1
                or value.get("theme_id") not in BUILTIN_IDS or value.get("font_id", "theme") not in FONT_IDS):
            raise ValueError("Invalid login appearance.")
        if not isinstance(value.get("profile_id"), str):
            raise ValueError("Invalid login appearance.")
        UUID(value["profile_id"])
        if "motion" in value:
            motion = value["motion"]
            if (not isinstance(motion, dict) or set(motion) != {"reduced_motion", "speed"}
                    or type(motion["reduced_motion"]) is not bool
                    or type(motion["speed"]) not in (int, float) or motion["speed"] not in SPEEDS):
                raise ValueError("Invalid login appearance.")
        overrides = value.get("overrides", {})
        if not isinstance(overrides, dict) or set(overrides) - {"palette", "font", "background"}:
            raise ValueError("Invalid login appearance.")
        validate_manifest({"version": 1, "id": "login-appearance", "name": "Login appearance", **overrides})
        if (set(overrides.get("font", {})) - {"family"}
                or any(key in overrides.get("background", {}) for key in ("file", "atmosphere", "texture", "shadow"))):
            raise ValueError("Invalid login appearance.")
        return value

    def remember(self, theme, profile_id, *, font_id="theme", motion=None):
        try:
            saved = self._load()  # Preserve an unreadable cache just like other preferences.
            value = {"version": 1, "profile_id": profile_id, "theme_id": theme.identity}
            if font_id not in FONT_IDS:
                return
            if font_id != "theme":
                value["font_id"] = font_id
            if motion is not None:
                if (type(motion.reduced_motion) is not bool or type(motion.speed) not in (int, float)
                        or motion.speed not in SPEEDS):
                    return
                if motion != MotionPolicy():
                    value["motion"] = {"reduced_motion": motion.reduced_motion, "speed": motion.speed}
            elif saved is not None and saved["profile_id"] == profile_id and "motion" in saved:
                value["motion"] = saved["motion"]
            if theme.identity not in BUILTIN_IDS:
                value["theme_id"] = "conformist" if theme.family == "DM Sans" else "original"
                overrides = {"palette": deepcopy(theme.palette), "font": {"family": theme.family}}
                background = theme.package["manifest"].get("background", {})
                if background.get("type") in {"solid", "gradient"}:
                    overrides["background"] = ({"type": "solid", "color": background["color"]}
                        if background.get("finish") else deepcopy(background))
                value["overrides"] = overrides
            self.store.save(value)
        except (OSError, ValueError, TypeError, KeyError):
            pass  # Appearance persistence must never prevent locking or unlocking.

    def apply(self, controller, profile_id):
        try:
            value = self._load()
            if value is None or value["profile_id"] != profile_id:
                return
            identity = value["theme_id"]
            if value.get("overrides"):
                package = deepcopy(controller.repository.packages[identity])
                overrides = deepcopy(value["overrides"])
                family = overrides.get("font", {}).get("family")
                if family == package["manifest"].get("font", {}).get("family"):
                    overrides.pop("font", None)  # Keep a bundled font loaded from public assets.
                package["manifest"].update(overrides, id="login-appearance", name="Login appearance")
                controller.repository.packages["login-appearance"] = validate_package(package)
                identity = "login-appearance"
            controller.select(identity, persist=False)
            controller.select_font(value.get("font_id", "theme"), persist=False)
            controller.window.motion_controller.use_policy(self.motion_for(profile_id))
        except (OSError, ValueError, TypeError, KeyError):
            pass

    def motion_for(self, profile_id):
        try:
            value = self._load()
            if value is not None and value["profile_id"] == profile_id:
                return MotionPolicy(**value.get("motion", {}))
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return MotionPolicy()


def startup_motion_policy(manager, state_root, session=None):
    """Read only public timing preferences before opening any private profile."""
    profile_id = (session._vault._header["profile_id"] if session is not None else
                  manager.locator.profile_id if manager.locator is not None else None)
    if profile_id is not None:
        cache = LoginAppearance(manager.bootstrap.path.parent / "login_appearance_v1.json")
        return cache.motion_for(profile_id)
    if manager.bootstrap_error:
        return MotionPolicy()
    legacy = MotionSettings(JsonStore(state_root / "motion_v1.json"))
    return MotionPolicy(legacy.reduced_motion, legacy.speed)
