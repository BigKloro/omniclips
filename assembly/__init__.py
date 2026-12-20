"""Stage 4 subtitles, frame-accurate slicing, and Editly compilation assembly package."""

from typing import Any

__all__ = [
    "AssemblySubprocessError",
    "BaseCaptionTranslator",
    "CaptionChunk",
    "CaptionRenderer",
    "CompilationRenderer",
    "CompilationTimelineEntry",
    "EditlyBuildResult",
    "EditlyCompilationBuilder",
    "GeminiCaptionTranslator",
    "LocalGlossaryTranslator",
    "MediaMetadata",
    "SPEAKER_PALETTE",
    "SliceResult",
    "VideoSlicer",
    "_build_pan_x_expression",
    "append_branding_filters",
    "build_caption_translator",
    "build_censor_bleep_filter",
    "build_editly_spec",
    "build_per_segment_loudnorm_filter",
    "chunk_words_for_clip",
    "compute_chapter_badge_layout",
    "compute_counter_badge_layout",
    "compute_creator_credit_layout",
    "escape_ffmpeg_filter_path",
    "format_active_word_ass_text",
    "format_creator_credit_text",
    "normalize_transcript_words",
    "probe_outro_media",
    "resolve_branding_asset_path",
    "resolve_clip_audio_stems",
    "resolve_clip_transcript",
    "resolve_clip_video_path",
    "resolve_effective_branding",
    "rgb_to_ass_bgr",
    "translate_ass_file",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MediaMetadata": ("assembly.slicer", "MediaMetadata"),
    "SliceResult": ("assembly.slicer", "SliceResult"),
    "VideoSlicer": ("assembly.slicer", "VideoSlicer"),
    "AssemblySubprocessError": ("assembly.captions", "AssemblySubprocessError"),
    "BaseCaptionTranslator": ("assembly.translator", "BaseCaptionTranslator"),
    "CaptionChunk": ("assembly.captions", "CaptionChunk"),
    "CaptionRenderer": ("assembly.captions", "CaptionRenderer"),
    "CompilationRenderer": ("assembly.compilation_renderer", "CompilationRenderer"),
    "CompilationTimelineEntry": ("assembly.compilation_renderer", "CompilationTimelineEntry"),
    "GeminiCaptionTranslator": ("assembly.translator", "GeminiCaptionTranslator"),
    "LocalGlossaryTranslator": ("assembly.translator", "LocalGlossaryTranslator"),
    "SPEAKER_PALETTE": ("assembly.captions", "SPEAKER_PALETTE"),
    "_build_pan_x_expression": ("assembly.captions", "_build_pan_x_expression"),
    "append_branding_filters": ("assembly.branding", "append_branding_filters"),
    "build_caption_translator": ("assembly.translator", "build_caption_translator"),
    "build_censor_bleep_filter": ("assembly.compilation_renderer", "build_censor_bleep_filter"),
    "build_editly_spec": ("assembly.editly_builder", "build_editly_spec"),
    "build_per_segment_loudnorm_filter": (
        "assembly.compilation_renderer",
        "build_per_segment_loudnorm_filter",
    ),
    "chunk_words_for_clip": ("assembly.captions", "chunk_words_for_clip"),
    "compute_chapter_badge_layout": ("assembly.captions", "compute_chapter_badge_layout"),
    "compute_counter_badge_layout": ("assembly.captions", "compute_counter_badge_layout"),
    "compute_creator_credit_layout": ("assembly.captions", "compute_creator_credit_layout"),
    "escape_ffmpeg_filter_path": ("assembly.captions", "escape_ffmpeg_filter_path"),
    "format_active_word_ass_text": ("assembly.captions", "format_active_word_ass_text"),
    "format_creator_credit_text": ("assembly.captions", "format_creator_credit_text"),
    "normalize_transcript_words": ("assembly.captions", "normalize_transcript_words"),
    "probe_outro_media": ("assembly.branding", "probe_outro_media"),
    "resolve_branding_asset_path": ("assembly.branding", "resolve_branding_asset_path"),
    "resolve_clip_audio_stems": ("assembly.captions", "resolve_clip_audio_stems"),
    "resolve_clip_transcript": ("assembly.captions", "resolve_clip_transcript"),
    "resolve_clip_video_path": ("assembly.captions", "resolve_clip_video_path"),
    "resolve_effective_branding": ("assembly.branding", "resolve_effective_branding"),
    "rgb_to_ass_bgr": ("assembly.captions", "rgb_to_ass_bgr"),
    "translate_ass_file": ("assembly.translator", "translate_ass_file"),
    "EditlyBuildResult": ("assembly.editly_builder", "EditlyBuildResult"),
    "EditlyCompilationBuilder": ("assembly.editly_builder", "EditlyCompilationBuilder"),
}


def __getattr__(name: str) -> Any:
    """Resolve Stage 4 exports lazily to avoid eager cross-module imports."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)
