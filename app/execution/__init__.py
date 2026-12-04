"""Journaled capability execution and platform-specific operations."""

from importlib import import_module

_EXPORT_MODULES = {
    "CapabilityCrashJournal": ".audit",
    "CapabilityExecutor": ".executor",
    "JournaledCapabilityExecutor": ".audit",
}
__all__ = list(_EXPORT_MODULES)


def __getattr__(name):
    # Filesystem consumers such as the standalone project CLI need only the
    # Windows primitives, which use the standard library.
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value
