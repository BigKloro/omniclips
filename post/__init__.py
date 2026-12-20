"""Stage 5 AI enhancement (Real-ESRGAN, Practical-RIFE) and NLE project exporters."""

from typing import Any

__all__ = [
    "EnhanceResult",
    "PostSubprocessError",
    "ProjectExporter",
    "PublishChecker",
    "SCOREBOARD_COLUMNS",
    "ScoreboardManager",
    "VideoEnhancer",
    "build_kdenlive_xml",
    "build_shotcut_xml",
    "build_timeline_subtitles",
    "load_campaign_rules",
    "seconds_to_frames",
    "seconds_to_mlt_timecode",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EnhanceResult": ("post.enhancer", "EnhanceResult"),
    "PostSubprocessError": ("post.enhancer", "PostSubprocessError"),
    "VideoEnhancer": ("post.enhancer", "VideoEnhancer"),
    "ProjectExporter": ("post.project_exporters", "ProjectExporter"),
    "PublishChecker": ("post.publish_checker", "PublishChecker"),
    "SCOREBOARD_COLUMNS": ("post.scoreboard", "SCOREBOARD_COLUMNS"),
    "ScoreboardManager": ("post.scoreboard", "ScoreboardManager"),
    "build_kdenlive_xml": ("post.project_exporters", "build_kdenlive_xml"),
    "build_shotcut_xml": ("post.project_exporters", "build_shotcut_xml"),
    "build_timeline_subtitles": ("post.project_exporters", "build_timeline_subtitles"),
    "load_campaign_rules": ("post.publish_checker", "load_campaign_rules"),
    "seconds_to_frames": ("post.project_exporters", "seconds_to_frames"),
    "seconds_to_mlt_timecode": ("post.project_exporters", "seconds_to_mlt_timecode"),
}


def __getattr__(name: str) -> Any:
    """Resolve Stage 5 exports lazily to avoid eager cross-module imports."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)
