"""FastAPI bridge and OpenCut + Mediabunny browser timeline package."""

from typing import Any

__all__ = [
    "FrontendResolution",
    "JobSummary",
    "MediabunnyExportConfig",
    "TimelinePayload",
    "create_app",
    "resolve_opencut_frontend",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FrontendResolution": ("web.bridge", "FrontendResolution"),
    "JobSummary": ("web.bridge", "JobSummary"),
    "MediabunnyExportConfig": ("web.bridge", "MediabunnyExportConfig"),
    "TimelinePayload": ("web.bridge", "TimelinePayload"),
    "create_app": ("web.bridge", "create_app"),
    "resolve_opencut_frontend": ("web.bridge", "resolve_opencut_frontend"),
}


def __getattr__(name: str) -> Any:
    """Resolve web bridge exports lazily to avoid eager cross-module imports."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)
