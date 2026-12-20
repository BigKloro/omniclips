"""Stage 3 vision tracking and viral highlight selection package."""

from typing import Any

__all__ = [
    "AudioRmsEnvelope",
    "GeminiHighlightCandidate",
    "GeminiHighlightResponse",
    "HighlightFinder",
    "HysteresisCropSmoother",
    "LlmClient",
    "LlmUnavailableError",
    "SupercutLexicon",
    "ThematicCompilationResponse",
    "ThematicSegmentCandidate",
    "VisionTracker",
    "analyze_dead_air",
    "apply_pre_post_roll",
    "apply_publish_pre_filter",
    "build_corner_zone_polygons",
    "build_one_part_story_clip",
    "compute_split_screen_layout",
    "compute_vertical_crop_box",
    "extract_audio_rms_envelope",
    "extract_heatmap_sections",
    "find_supercut_segments",
    "find_thematic_segments",
    "generate_heuristic_candidates",
    "infer_crop_mode",
    "load_supercut_lexicon",
    "parse_time_range",
    "parse_timestamp_sec",
    "score_candidate_window",
    "score_hook_window",
    "select_global_section_clips",
    "serialize_compact_transcript",
    "should_skip_clip_render",
    "smooth_crop_boxes",
    "smooth_crop_centers",
    "snap_story_edit_segments",
    "snap_to_word_boundaries",
    "strip_json_fences",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AudioRmsEnvelope": ("vision.highlight_finder", "AudioRmsEnvelope"),
    "GeminiHighlightCandidate": ("vision.highlight_finder", "GeminiHighlightCandidate"),
    "GeminiHighlightResponse": ("vision.highlight_finder", "GeminiHighlightResponse"),
    "HighlightFinder": ("vision.highlight_finder", "HighlightFinder"),
    "analyze_dead_air": ("vision.highlight_finder", "analyze_dead_air"),
    "apply_pre_post_roll": ("vision.highlight_finder", "apply_pre_post_roll"),
    "apply_publish_pre_filter": ("vision.highlight_finder", "apply_publish_pre_filter"),
    "extract_audio_rms_envelope": ("vision.highlight_finder", "extract_audio_rms_envelope"),
    "extract_heatmap_sections": ("vision.highlight_finder", "extract_heatmap_sections"),
    "generate_heuristic_candidates": ("vision.highlight_finder", "generate_heuristic_candidates"),
    "infer_crop_mode": ("vision.highlight_finder", "infer_crop_mode"),
    "score_candidate_window": ("vision.highlight_finder", "score_candidate_window"),
    "score_hook_window": ("vision.highlight_finder", "score_hook_window"),
    "select_global_section_clips": ("vision.highlight_finder", "select_global_section_clips"),
    "should_skip_clip_render": ("vision.highlight_finder", "should_skip_clip_render"),
    "snap_to_word_boundaries": ("vision.highlight_finder", "snap_to_word_boundaries"),
    "LlmClient": ("vision.llm_client", "LlmClient"),
    "LlmUnavailableError": ("vision.llm_client", "LlmUnavailableError"),
    "serialize_compact_transcript": ("vision.llm_client", "serialize_compact_transcript"),
    "strip_json_fences": ("vision.llm_client", "strip_json_fences"),
    "build_one_part_story_clip": ("vision.curation_modes", "build_one_part_story_clip"),
    "find_supercut_segments": ("vision.curation_modes", "find_supercut_segments"),
    "find_thematic_segments": ("vision.curation_modes", "find_thematic_segments"),
    "load_supercut_lexicon": ("vision.curation_modes", "load_supercut_lexicon"),
    "SupercutLexicon": ("vision.curation_modes", "SupercutLexicon"),
    "ThematicCompilationResponse": ("vision.curation_modes", "ThematicCompilationResponse"),
    "ThematicSegmentCandidate": ("vision.curation_modes", "ThematicSegmentCandidate"),
    "parse_time_range": ("vision.curation_modes", "parse_time_range"),
    "parse_timestamp_sec": ("vision.curation_modes", "parse_timestamp_sec"),
    "snap_story_edit_segments": ("vision.curation_modes", "snap_story_edit_segments"),
    "HysteresisCropSmoother": ("vision.tracker", "HysteresisCropSmoother"),
    "VisionTracker": ("vision.tracker", "VisionTracker"),
    "build_corner_zone_polygons": ("vision.tracker", "build_corner_zone_polygons"),
    "compute_split_screen_layout": ("vision.tracker", "compute_split_screen_layout"),
    "compute_vertical_crop_box": ("vision.tracker", "compute_vertical_crop_box"),
    "smooth_crop_boxes": ("vision.tracker", "smooth_crop_boxes"),
    "smooth_crop_centers": ("vision.tracker", "smooth_crop_centers"),
}


def __getattr__(name: str) -> Any:
    """Resolve Stage 3 exports lazily to avoid eager cross-module imports."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)
