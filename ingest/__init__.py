"""Stage 1 ingestion package for OmniClips Studio (`yt-dlp` & OBS WebSocket v5)."""

from typing import Any

__all__ = [
    "DiscoveryRadar",
    "DuplicateDownloadError",
    "FetchResult",
    "OBSListener",
    "OBSQueuedJob",
    "YtdlpError",
    "YtdlpFetcher",
    "download_audio_only",
    "download_sections",
    "format_discovery_table",
    "format_section_spec",
    "format_section_timestamp",
    "ingest_multi_source_audio_pass1",
    "is_in_archive",
    "load_archived_video_ids",
    "merge_time_windows",
    "pick_discovery_candidate",
    "probe_media_duration_sec",
    "probe_vod_metadata",
    "record_in_archive",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DiscoveryRadar": ("ingest.discovery", "DiscoveryRadar"),
    "format_discovery_table": ("ingest.discovery", "format_discovery_table"),
    "load_archived_video_ids": ("ingest.discovery", "load_archived_video_ids"),
    "pick_discovery_candidate": ("ingest.discovery", "pick_discovery_candidate"),
    "DuplicateDownloadError": ("ingest.ytdlp_fetcher", "DuplicateDownloadError"),
    "FetchResult": ("ingest.ytdlp_fetcher", "FetchResult"),
    "YtdlpError": ("ingest.ytdlp_fetcher", "YtdlpError"),
    "YtdlpFetcher": ("ingest.ytdlp_fetcher", "YtdlpFetcher"),
    "download_audio_only": ("ingest.ytdlp_fetcher", "download_audio_only"),
    "download_sections": ("ingest.ytdlp_fetcher", "download_sections"),
    "format_section_spec": ("ingest.ytdlp_fetcher", "format_section_spec"),
    "format_section_timestamp": ("ingest.ytdlp_fetcher", "format_section_timestamp"),
    "ingest_multi_source_audio_pass1": ("ingest.ytdlp_fetcher", "ingest_multi_source_audio_pass1"),
    "is_in_archive": ("ingest.ytdlp_fetcher", "is_in_archive"),
    "merge_time_windows": ("ingest.ytdlp_fetcher", "merge_time_windows"),
    "probe_media_duration_sec": ("ingest.ytdlp_fetcher", "probe_media_duration_sec"),
    "probe_vod_metadata": ("ingest.ytdlp_fetcher", "probe_vod_metadata"),
    "record_in_archive": ("ingest.ytdlp_fetcher", "record_in_archive"),
    "OBSListener": ("ingest.obs_listener", "OBSListener"),
    "OBSQueuedJob": ("ingest.obs_listener", "OBSQueuedJob"),
}


def __getattr__(name: str) -> Any:
    """Resolve Stage 1 exports lazily to avoid eager cross-module imports."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)
