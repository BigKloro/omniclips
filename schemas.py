"""Pydantic contracts for OmniClips Studio configuration and job manifests."""

from datetime import datetime, timezone
from enum import Enum
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Literal, Self
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

ASRBackend = Literal["whisper_cpp", "whisper_stable"]
RifeBackend = Literal["ncnn_vulkan", "practical_rife"]
CropMode = Literal[
    "vertical_9_16",
    "split_facecam_gameplay",
    "fullscreen",
    "facecam_punchin",
    "blurred_bg",
]
FacecamCorner = Literal["top_left", "top_right", "bottom_left", "bottom_right"]
FaceDetectorBackend = Literal["auto", "yunet", "haar_alt2", "haar_default"]
AudioStemMixMode = Literal["remixed_stems", "source_only", "vocals_only"]
CaptionAnchorMode = Literal["auto", "split_seam", "lower_third", "center"]
LoudnormMode = Literal["two_pass", "single_pass", "off"]
IngestMode = Literal["auto", "single_pass", "two_pass_heatmap", "two_pass_audio"]
PublishTier = Literal["A", "B", "skip"]
HookBoxStyle = Literal["pill", "outline"]
DiscoveryMode = Literal["vod", "live"]
TranslatorBackend = Literal["local_glossary", "gemini"]
ClipMode = Literal["highlights", "one_part_story", "supercut_keywords", "thematic_compilation"]
LlmProvider = Literal["gemini", "openai_compatible"]
LlmThinkingLevel = Literal["low", "medium", "high", "xhigh"]
StoryCondenseMode = Literal["none", "local_dead_air", "llm_narrative"]
SupercutSortOrder = Literal["chronological", "energy_desc", "build_up"]


class StageName(str, Enum):
    """Canonical 5-stage pipeline identifiers."""

    INGEST = "stage_1_ingest"
    AUDIO_ASR = "stage_2_audio_asr"
    VISION_HIGHLIGHTS = "stage_3_vision_highlights"
    SUBTITLES_ASSEMBLY = "stage_4_subtitles_assembly"
    ENHANCE_EXPORT = "stage_5_enhance_export"


class JobStatus(str, Enum):
    """Execution lifecycle state for a job manifest."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_WINDOWS_RESERVED_DEVICE_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a sibling temp file + os.replace with Windows retry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.03 * (attempt + 1))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _reject_empty_path(value: Any) -> Any:
    """Prevent empty/whitespace strings from silently coercing to Path('.')."""
    if isinstance(value, str) and not value.strip():
        raise ValueError("Path value cannot be empty or whitespace")
    return value


def _empty_to_none(value: Any) -> Any:
    """Convert empty/whitespace strings on optional fields to None."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _validate_safe_identifier(value: str, field_name: str) -> str:
    """Reject path traversal characters, colons, trailing dots, and Windows reserved names."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty")
    if cleaned in (".", "..") or any(sep in cleaned for sep in ("/", "\\", ":")) or ".." in cleaned:
        raise ValueError(f"{field_name} contains unsafe path characters: {cleaned!r}")
    if cleaned.endswith((".", " ")):
        raise ValueError(f"{field_name} cannot end with a dot or space: {cleaned!r}")
    stem = cleaned.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_DEVICE_NAMES:
        raise ValueError(f"{field_name} uses reserved Windows device name: {cleaned!r}")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", cleaned):
        raise ValueError(f"{field_name} contains invalid characters: {cleaned!r}")
    return cleaned


def normalize_paths_for_yaml(obj: Any) -> Any:
    """Recursively convert Windows backslashes in serialized relative paths to POSIX forward slashes."""
    if isinstance(obj, dict):
        return {k: normalize_paths_for_yaml(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize_paths_for_yaml(v) for v in obj]
    if isinstance(obj, Path):
        return obj.as_posix() if not obj.is_absolute() else str(obj)
    if isinstance(obj, str) and "\\" in obj and not re.match(r"^[A-Za-z]:\\", obj):
        return obj.replace("\\", "/")
    return obj


class StrictBaseModel(BaseModel):
    """Base schema enforcing strict field validation and immutability of unknown keys."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )


class PipelineFlags(StrictBaseModel):
    """Toggle flags controlling ASR backend and optional heavy ML/JS subprocesses."""

    asr_backend: ASRBackend = "whisper_cpp"
    enable_demucs: bool = False
    enable_deepfilternet: bool = False
    enable_diarization: bool = False
    enable_realesrgan: bool = False
    enable_rife: bool = False
    enable_editly_compilation: bool = False


class PathsConfig(StrictBaseModel):
    """Workspace directories and Stage 1 ingestion metadata paths."""

    data_dir: Path
    raw_dir: Path
    work_dir: Path
    exports_dir: Path
    vendor_dir: Path
    ytdlp_archive: Path
    ytdlp_cookies: Path

    @field_validator("*", mode="before")
    @classmethod
    def _no_empty_path(cls, value: Any) -> Any:
        return _reject_empty_path(value)


class VenvPaths(StrictBaseModel):
    """Isolated Python interpreter paths for dependency-conflicting ML packages."""

    demucs_python: Path
    whisper_stable_python: Path
    diarization_python: Path
    rife_python: Path

    @field_validator("*", mode="before")
    @classmethod
    def _no_empty_path(cls, value: Any) -> Any:
        return _reject_empty_path(value)


class BinaryPaths(StrictBaseModel):
    """CLI binary names (PATH) and precompiled vendor executable/model paths."""

    ffmpeg: str
    ffprobe: str
    yt_dlp: str
    deep_filter: Path
    whisper_cpp: Path
    whisper_cpp_model: Path
    whisper_cpp_vad_model: Path = Path("./bin/models/ggml-silero-v5.1.2.bin")
    realesrgan_ncnn_vulkan: Path
    rife_ncnn_vulkan: Path
    node: str
    npx: str

    @field_validator(
        "deep_filter",
        "whisper_cpp",
        "whisper_cpp_model",
        "whisper_cpp_vad_model",
        "realesrgan_ncnn_vulkan",
        "rife_ncnn_vulkan",
        mode="before",
    )
    @classmethod
    def _no_empty_path(cls, value: Any) -> Any:
        return _reject_empty_path(value)


class VendorRepos(StrictBaseModel):
    """Directory mapping for non-PyPI, precompiled CLI, and JS/Web repositories."""

    whisper_cpp: Path
    deepfilternet: Path
    ai_shorts_generator: Path
    editly: Path
    mediabunny: Path
    realesrgan_ncnn_vulkan: Path
    practical_rife: Path
    opencut: Path
    opencut_fallback: Path

    @field_validator("*", mode="before")
    @classmethod
    def _no_empty_path(cls, value: Any) -> Any:
        return _reject_empty_path(value)


class ObsWebsocketConfig(StrictBaseModel):
    """OBS Studio WebSocket listener connection settings."""

    host: str = "127.0.0.1"
    port: int = Field(default=4455, ge=1, le=65535)
    password_env: str = "OBS_WS_PASSWORD"


class GeminiConfig(StrictBaseModel):
    """Gemini Flash highlight selection settings."""

    model: str = "gemini-4-hydrogen"
    api_key_env: str = "GEMINI_API_KEY"


class PyannoteConfig(StrictBaseModel):
    """Hugging Face authentication settings for pyannote.audio."""

    hf_token_env: str = "HF_TOKEN"


class ExportFormatsConfig(StrictBaseModel):
    """Enabled Stage 5 output formats."""

    mp4: bool = True
    kdenlive: bool = True
    shotcut: bool = True
    fcpxml: bool = True
    otio: bool = True
    premiere_xml: bool = True


class IntegrationsConfig(StrictBaseModel):
    """External tool, model API, and editor integration settings."""

    obs_websocket: ObsWebsocketConfig = Field(default_factory=ObsWebsocketConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    pyannote: PyannoteConfig = Field(default_factory=PyannoteConfig)
    rife_backend: RifeBackend = "ncnn_vulkan"
    opencut_mount_path: str = "/editor"
    export_formats: ExportFormatsConfig = Field(default_factory=ExportFormatsConfig)


class WhisperCppConfig(StrictBaseModel):
    """RFC-001 settings for `whisper.cpp` (`whisper-cli`) inference and VAD."""

    binary_path: Path | None = None
    model_path: Path | None = None
    vad_model_path: Path | None = None
    threads: int | None = Field(default=6, ge=1)
    beam_size: int = Field(default=5, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    condition_on_previous_text: bool = False
    vad_filter: bool = True


class WhisperStableConfig(StrictBaseModel):
    """RFC-001 settings for `stable-ts` (`load_faster_whisper`) inference and VAD."""

    model_size: str = "large-v3-turbo"
    device: str = "auto"
    compute_type: str = "int8"
    beam_size: int = Field(default=5, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    condition_on_previous_text: bool = False
    vad_filter: bool = True


class DemucsConfig(StrictBaseModel):
    """Settings for isolated `demucs-infer` two-stem separation."""

    python_bin: Path | None = None
    model: str = "htdemucs"
    two_stems: str = "vocals"


class DeepFilterNetConfig(StrictBaseModel):
    """Settings for precompiled `deep-filter` speech denoising."""

    binary_path: Path | None = None


class DiarizationConfig(StrictBaseModel):
    """Settings for isolated `pyannote.audio` speaker diarization."""

    python_bin: Path | None = None
    pipeline: str = "pyannote/speaker-diarization-3.1"
    hf_token_env: str | None = None


class AudioConfig(StrictBaseModel):
    """Stage 2 ASR accuracy, anti-hallucination decoding, and stem/diarization settings."""

    asr_backend: ASRBackend | None = None
    language: str = "auto"
    initial_prompt: str | None = None
    initial_prompt_max_chars: int = Field(default=180, ge=1, le=500)
    vocab_overrides_path: Path = Path("./vocab_overrides.json")
    whisper_cpp: WhisperCppConfig = Field(default_factory=WhisperCppConfig)
    whisper_stable: WhisperStableConfig = Field(default_factory=WhisperStableConfig)
    enable_demucs: bool | None = None
    demucs: DemucsConfig = Field(default_factory=DemucsConfig)
    enable_deepfilternet: bool | None = None
    deepfilternet: DeepFilterNetConfig = Field(default_factory=DeepFilterNetConfig)
    enable_diarization: bool | None = None
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)


class HighlightsConfig(StrictBaseModel):
    """RFC-002 Stage 3 highlight selection, boundary snapping, and RMS scoring settings."""

    max_clips: int = Field(default=5, ge=1)
    min_duration_sec: float = Field(default=30.0, gt=0.0)
    max_duration_sec: float = Field(default=58.0, gt=0.0)
    target_duration_sec: float = Field(default=45.0, gt=0.0)
    snap_window_sec: float = Field(default=2.0, ge=0.0)
    pause_boundary_sec: float = Field(default=0.45, gt=0.0)
    pre_roll_sec: float = Field(default=0.20, ge=0.0)
    post_roll_sec: float = Field(default=0.35, ge=0.0)
    post_roll_max_tail_sec: float = Field(default=1.00, ge=0.0)
    boundary_word_clearance_sec: float = Field(default=0.08, ge=0.0)
    hook_window_sec: float = Field(default=3.0, gt=0.0)
    enable_audio_rms_scoring: bool = True
    rms_hop_sec: float = Field(default=0.10, gt=0.0)
    max_overlap_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    dead_air_min_gap_sec: float = Field(default=1.5, gt=0.0)
    dead_air_db_below_median: float = Field(default=6.0, ge=0.0)
    enable_dead_air_jump_cuts: bool = False
    jump_cut_keep_pad_sec: float = Field(default=0.20, ge=0.0)
    gemini_fallback_to_heuristic: bool = True

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.max_duration_sec < self.min_duration_sec:
            raise ValueError(
                f"max_duration_sec ({self.max_duration_sec}) must be >= min_duration_sec ({self.min_duration_sec})"
            )
        if self.post_roll_max_tail_sec < self.post_roll_sec:
            raise ValueError(
                f"post_roll_max_tail_sec ({self.post_roll_max_tail_sec}) must be >= post_roll_sec ({self.post_roll_sec})"
            )
        return self


class WebcamCalibrationConfig(StrictBaseModel):
    """Video-level corner webcam calibration and Sobel ROI validation settings."""

    enabled: bool = True
    sample_frames: int = Field(default=24, ge=4)
    corner_width_ratio: float = Field(default=0.30, gt=0.05, lt=0.6)
    corner_height_ratio: float = Field(default=0.35, gt=0.05, lt=0.6)
    min_presence: float = Field(default=0.35, ge=0.0, le=1.0)
    max_centroid_iqr_ratio: float = Field(default=0.08, gt=0.0, lt=0.5)
    border_edge_snr: float = Field(default=2.5, ge=0.0)
    facecam_ratio: float = Field(default=0.35, gt=0.1, lt=0.7)


class FramingConfig(StrictBaseModel):
    """Rule-of-Thirds facecam framing, ROI clamping, and 2D hysteresis smoothing settings."""

    target_eye_y_ratio: float = Field(default=0.36, gt=0.1, lt=0.7)
    min_crown_margin_ratio: float = Field(default=0.04, ge=0.0, lt=0.3)
    target_face_height_ratio: float = Field(default=0.45, gt=0.1, lt=0.9)
    clamp_to_webcam_roi: bool = True
    deadzone_enter_ratio: float = Field(default=0.035, ge=0.0, lt=0.5)
    deadzone_exit_ratio: float = Field(default=0.015, ge=0.0, lt=0.5)
    zoom_deadzone_ratio: float = Field(default=0.12, ge=0.0, lt=0.5)
    max_pan_px_per_sec: float = Field(default=180.0, gt=0.0)
    no_face_hold_sec: float = Field(default=2.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_hysteresis(self) -> Self:
        if self.deadzone_exit_ratio > self.deadzone_enter_ratio:
            raise ValueError(
                f"deadzone_exit_ratio ({self.deadzone_exit_ratio}) must be <= deadzone_enter_ratio ({self.deadzone_enter_ratio})"
            )
        return self


class DynamicLayoutConfig(StrictBaseModel):
    """Gameplay saliency crop, scene-cut detection, and dynamic layout switching settings."""

    enabled: bool = False
    enable_gameplay_saliency: bool = True
    gameplay_deadzone_ratio: float = Field(default=0.06, ge=0.0, lt=0.5)
    scene_cut_hist_threshold: float = Field(default=0.35, gt=0.0, le=1.0)
    min_segment_duration_sec: float = Field(default=2.5, gt=0.0)
    switch_cooldown_sec: float = Field(default=2.0, ge=0.0)
    enter_confirm_sec: float = Field(default=1.2, ge=0.0)
    min_punchin_source_height: int = Field(default=420, ge=64)
    low_res_reaction_facecam_ratio: float = Field(default=0.55, gt=0.2, lt=0.8)


class VlmKeyframesConfig(StrictBaseModel):
    """Opt-in Gemini VLM contact sheet settings (disabled by default for $0 local runs)."""

    enabled: bool = False
    frames_per_candidate: int = Field(default=4, ge=1, le=16)
    max_contact_sheets: int = Field(default=8, ge=1, le=64)
    jpeg_quality: int = Field(default=70, ge=10, le=100)


class VisionConfig(StrictBaseModel):
    """RFC-002 Stage 3 vision detector, Norfair cadence, calibration, framing, and layout config."""

    detector_backend: FaceDetectorBackend = "auto"
    yunet_model_path: Path = Path("./bin/models/face_detection_yunet_2023mar.onnx")
    sample_fps: float = Field(default=5.0, gt=0.0)
    min_face_confidence: float = Field(default=0.60, ge=0.0, le=1.0)
    track_memory_sec: float = Field(default=1.5, gt=0.0)
    track_confirm_sec: float = Field(default=0.4, ge=0.0)
    calibration: WebcamCalibrationConfig = Field(default_factory=WebcamCalibrationConfig)
    framing: FramingConfig = Field(default_factory=FramingConfig)
    layout: DynamicLayoutConfig = Field(default_factory=DynamicLayoutConfig)
    vlm_keyframes: VlmKeyframesConfig = Field(default_factory=VlmKeyframesConfig)


class SlicingConfig(StrictBaseModel):
    """Stage 4 keyframe/seek and CFR rendering settings."""

    use_intermediate_raw_slice: bool = False
    coarse_preseek_sec: float = Field(default=5.0, ge=0.0)
    enforce_cfr: bool = True
    target_fps: float | None = Field(default=None, gt=0.0)
    audio_async_sync: bool = True
    raw_slice_tail_pad_sec: float = Field(default=0.5, ge=0.0)


class HookOverlayConfig(StrictBaseModel):
    """RFC-004 opening hook title banner styling and safe-zone layout settings."""

    enabled: bool = True
    duration_sec: float = Field(default=3.0, gt=0.0)
    auto_generate_local: bool = False
    font_name: str | None = None
    font_size: float = Field(default=62.0, gt=8.0)
    box_style: HookBoxStyle = "pill"
    max_chars_per_line: int = Field(default=22, ge=6, le=60)
    max_lines: int = Field(default=2, ge=1, le=4)
    fullscreen_margin_v: int = Field(default=300, ge=0)
    seam_gap_px: int = Field(default=24, ge=0)
    fade_in_ms: int = Field(default=120, ge=0, le=5000)
    fade_out_ms: int = Field(default=180, ge=0, le=5000)


class MultilangConfig(StrictBaseModel):
    """RFC-004 opt-in multi-language caption and hook translation settings."""

    enabled: bool = False
    backend: TranslatorBackend = "local_glossary"
    target_languages: list[str] = Field(default_factory=list)
    render_translated_videos: bool = False
    glossary_path: str | None = None


class CaptionStyleConfig(StrictBaseModel):
    """Stage 4 safe-zone caption anchoring, chunking, and typography settings."""

    font_name: str = "Arial Black"
    fonts_dir: Path | None = None
    font_size: float = Field(default=76.0, gt=8.0)
    outline: float = Field(default=6.5, ge=0.0)
    shadow: float = Field(default=3.0, ge=0.0)
    uppercase: bool = False
    anchor_mode: CaptionAnchorMode = "auto"
    split_seam_offset_px: int = 0
    fullscreen_margin_v: int = Field(default=480, ge=0)
    split_margin_l: int = Field(default=90, ge=0)
    split_margin_r: int = Field(default=150, ge=0)
    fullscreen_margin_l: int = Field(default=80, ge=0)
    fullscreen_margin_r: int = Field(default=180, ge=0)
    max_words_per_chunk: int = Field(default=3, ge=1, le=10)
    max_chars_per_chunk: int = Field(default=18, ge=4, le=80)
    pause_split_sec: float = Field(default=0.45, gt=0.0)
    balance_orphans: bool = True
    min_word_display_sec: float = Field(default=0.15, ge=0.0)
    active_word_scale_y: int = Field(default=106, ge=100, le=200)
    active_word_color: str | None = None
    blurred_bg_sigma: float = Field(default=24.0, ge=4.0, le=60.0)
    hook_overlay: HookOverlayConfig = Field(default_factory=HookOverlayConfig)
    multilang: MultilangConfig = Field(default_factory=MultilangConfig)


class AudioPolishConfig(StrictBaseModel):
    """Stage 4 two-pass EBU R128 loudness, stem remixing, and fade settings."""

    loudnorm_mode: LoudnormMode = "two_pass"
    target_lufs: float = Field(default=-14.0, le=0.0)
    true_peak_dbtp: float = Field(default=-1.5, le=0.0)
    loudness_range_lu: float = Field(default=11.0, gt=0.0)
    enable_highpass: bool = True
    highpass_hz: int = Field(default=80, ge=20, le=500)
    enable_voice_compressor: bool = True
    fade_in_ms: int = Field(default=15, ge=0, le=1000)
    fade_out_ms: int = Field(default=25, ge=0, le=1000)
    jump_cut_crossfade_ms: int = Field(default=15, ge=0, le=500)
    sample_rate: int = Field(default=48000, ge=8000)
    channels: int = Field(default=2, ge=1, le=8)
    bitrate: str = "192k"
    stem_mix_mode: AudioStemMixMode = "remixed_stems"
    accompaniment_gain_db: float = Field(default=-9.0, le=12.0)


class NleExportConfig(StrictBaseModel):
    """Stage 5 NLE project exporter sync settings (Kdenlive, Shotcut, Resolve, Premiere, OTIO)."""

    use_absolute_paths: bool = True
    emit_timeline_subtitles: bool = True
    emit_timeline_srt: bool = True
    apply_tracking_geometry: bool = True
    apply_audio_filters: bool = True


class WatermarkConfig(StrictBaseModel):
    """Optional full-video PNG watermark overlay settings (cut before outro)."""

    enabled: bool = False
    image_path: Path | None = Path("./assets/branding/Watermark New Model MotionKlip.png")
    scale: float = Field(default=1.0, ge=0.1, le=2.0)
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    offset_x: int = 0
    offset_y: int = 0

    @field_validator("image_path", mode="before")
    @classmethod
    def _normalize_optional_path(cls, value: Any) -> Any:
        return _empty_to_none(value)


class OutroConfig(StrictBaseModel):
    """Optional outro video concatenation settings with resize and opacity."""

    enabled: bool = False
    video_path: Path | None = Path("./assets/branding/GTAVI_OutroVideo.mov")
    scale: float = Field(default=1.0, ge=0.1, le=2.0)
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("video_path", mode="before")
    @classmethod
    def _normalize_optional_path(cls, value: Any) -> Any:
        return _empty_to_none(value)


class BrandingConfig(StrictBaseModel):
    """Stage 4 watermark overlay and outro video concatenation defaults."""

    assets_dir: Path = Path("./assets/branding")
    watermark: WatermarkConfig = Field(default_factory=WatermarkConfig)
    outro: OutroConfig = Field(default_factory=OutroConfig)

    @field_validator("assets_dir", mode="before")
    @classmethod
    def _no_empty_path(cls, value: Any) -> Any:
        return _reject_empty_path(value)


class AssemblyConfig(StrictBaseModel):
    """RFC-002 unified Stage 4/5 slicing, caption, audio polish, and NLE export config."""

    slicing: SlicingConfig = Field(default_factory=SlicingConfig)
    captions: CaptionStyleConfig = Field(default_factory=CaptionStyleConfig)
    audio: AudioPolishConfig = Field(default_factory=AudioPolishConfig)
    nle_export: NleExportConfig = Field(default_factory=NleExportConfig)
    branding: BrandingConfig = Field(default_factory=BrandingConfig)


class IngestConfig(StrictBaseModel):
    """RFC-003 Stage 1 two-pass VOD ingestion, heatmap probing, and section download settings."""

    mode: IngestMode = "auto"
    min_vod_duration_sec: float = Field(default=600.0, ge=0.0)
    prefer_heatmap: bool = True
    heatmap_min_peaks: int = Field(default=2, ge=1)
    heatmap_peak_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    heatmap_min_peak_distance_sec: float = Field(default=45.0, ge=0.0)
    heatmap_window_pad_sec: float = Field(default=25.0, ge=0.0)
    heatmap_max_candidate_sections: int = Field(default=7, ge=1)
    audio_first_section_pad_before_sec: float = Field(default=5.0, ge=0.0)
    audio_first_section_pad_after_sec: float = Field(default=5.0, ge=0.0)
    pass1_skip_demucs: bool = True
    retranscribe_sections: bool = True
    max_video_height: int = Field(default=1080, gt=0)
    use_no_direct_merge: bool = True
    force_keyframes_at_cuts: bool = True
    merge_gap_sec: float = Field(default=5.0, ge=0.0)
    inter_section_delay_sec: float = Field(default=1.0, ge=0.0)
    fallback_to_single_pass_on_error: bool = True
    cleanup_pass1_audio: bool = False


class CampaignRulesConfig(StrictBaseModel):
    """RFC-004 pre-post campaign rule checks and attribution defaults."""

    name: str = "default"
    min_duration_sec: float = Field(default=7.0, gt=0.0)
    max_duration_sec: float = Field(default=60.0, gt=0.0)
    require_vertical_1080x1920: bool = True
    lufs_tolerance_db: float = Field(default=2.5, ge=0.0)
    max_true_peak_dbtp: float = Field(default=-1.0, le=0.0)
    require_creator_credit: bool = True
    credit_template: str = "Credit: {creator}"
    required_hashtags: list[str] = Field(default_factory=list)
    banned_phrases: list[str] = Field(
        default_factory=lambda: [
            "free download",
            "play early",
            "leaked build",
            "money glitch",
            "afk bot",
        ]
    )

    @model_validator(mode="after")
    def _validate_duration_bounds(self) -> Self:
        if self.max_duration_sec < self.min_duration_sec:
            raise ValueError(
                f"max_duration_sec ({self.max_duration_sec}) must be >= min_duration_sec ({self.min_duration_sec})"
            )
        return self


class PublishConfig(StrictBaseModel):
    """RFC-004 publish quality gate, tier thresholds, and campaign rules."""

    enabled: bool = True
    min_publish_score: float = Field(default=55.0, ge=0.0, le=100.0)
    tier_a_score: float = Field(default=75.0, ge=0.0, le=100.0)
    max_dead_air_ratio: float = Field(default=0.20, ge=0.0, le=1.0)
    skip_render_below_min_score: bool = False
    rules: CampaignRulesConfig = Field(default_factory=CampaignRulesConfig)

    @model_validator(mode="after")
    def _validate_tier_thresholds(self) -> Self:
        if self.tier_a_score < self.min_publish_score:
            raise ValueError(
                f"tier_a_score ({self.tier_a_score}) must be >= min_publish_score ({self.min_publish_score})"
            )
        return self


class DiscoveryConfig(StrictBaseModel):
    """RFC-004 keyless yt-dlp VOD and live stream discovery defaults."""

    default_hours: int = Field(default=24, ge=1, le=168)
    fetch_limit: int = Field(default=30, ge=1, le=200)
    top_results: int = Field(default=10, ge=1, le=100)
    min_vod_duration_sec: int = Field(default=120, ge=0)
    exclude_shorts: bool = True
    save_snapshots: bool = True


class ScoreboardConfig(StrictBaseModel):
    """RFC-004 local CSV/JSON performance scoreboard settings."""

    enabled: bool = True
    auto_log_on_export: bool = True
    csv_path: str = "./data/scoreboard.csv"


class CreatorTasteConfig(StrictBaseModel):
    """Closed-loop highlight scoring preference learning settings."""

    enabled: bool = True
    auto_update: bool = True
    profile_path: str = "./data/creator_taste_profile.json"
    edits_log_path: str = "./data/creator_taste_edits.jsonl"
    min_samples: int = Field(default=3, ge=1, le=100)
    prior_strength: float = Field(default=6.0, gt=0.0, le=100.0)
    max_score_adjustment: float = Field(default=12.0, ge=0.0, le=30.0)
    inject_into_llm_prompt: bool = True


class CreatorTasteWeights(StrictBaseModel):
    """Bounded scoring multipliers learned from 24h/72h views and Clip Studio edits."""

    duration: float = Field(default=1.0, ge=0.5, le=1.75)
    pacing: float = Field(default=1.0, ge=0.5, le=1.75)
    lexical_energy: float = Field(default=1.0, ge=0.5, le=1.75)
    rms_dynamics: float = Field(default=1.0, ge=0.5, le=1.75)
    hook_quality: float = Field(default=1.0, ge=0.5, le=1.75)
    speaker_banter: float = Field(default=1.0, ge=0.5, le=1.75)
    dead_air_penalty: float = Field(default=1.0, ge=0.5, le=1.75)
    heatmap: float = Field(default=1.0, ge=0.5, le=1.75)


class CreatorEditEvent(StrictBaseModel):
    """Editorial preference signal captured from Clip Studio edits or re-renders."""

    event_id: str = Field(..., min_length=1)
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    job_id: str = Field(..., min_length=1)
    clip_id: str = Field(..., min_length=1)
    action: Literal["patch_clip", "rerender_clip", "edit_subtitles"]
    old_duration_sec: float | None = Field(default=None, ge=0.0)
    new_duration_sec: float | None = Field(default=None, ge=0.0)
    delta_start_sec: float | None = None
    delta_end_sec: float | None = None
    old_crop_mode: CropMode | None = None
    new_crop_mode: CropMode | None = None
    hook_changed: bool = False
    hook_text: str | None = None
    applied_jump_cuts: bool | None = None
    snapped_to_words: bool = False

    @field_validator("recorded_at")
    @classmethod
    def _ensure_utc_recorded_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class CreatorTasteProfile(StrictBaseModel):
    """Persisted closed-loop Creator Taste profile learned from Scoreboard & Clip Studio."""

    version: int = 1
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    sample_count: int = Field(default=0, ge=0)
    scoreboard_samples: int = Field(default=0, ge=0)
    edit_samples: int = Field(default=0, ge=0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    preferred_duration_sec: float = Field(default=45.0, ge=10.0, le=120.0)
    preferred_wps: float = Field(default=2.9, ge=1.0, le=6.0)
    preferred_crop_mode: CropMode | None = None
    crop_mode_bias: dict[str, float] = Field(default_factory=dict)
    weights: CreatorTasteWeights = Field(default_factory=CreatorTasteWeights)
    boost_keywords: dict[str, float] = Field(default_factory=dict)
    penalty_keywords: dict[str, float] = Field(default_factory=dict)
    insights: list[str] = Field(default_factory=list)

    @field_validator("updated_at")
    @classmethod
    def _ensure_utc_updated_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load and validate a CreatorTasteProfile JSON file from disk."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        """Atomically persist the validated CreatorTasteProfile JSON file."""
        _atomic_write_text(path, self.model_dump_json(indent=2))


PackApplyMode = Literal["merge", "replace"]

_PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_LEXICON_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class PacksConfig(StrictBaseModel):
    """Storage directories for user-installed and built-in shareable OmniClips Packs."""

    packs_dir: Path = Path("./data/packs")
    builtin_dir: Path = Path("./packs")


class PackMetadata(StrictBaseModel):
    """Metadata describing a shareable OmniClips Pack."""

    pack_id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=80)
    version: str = Field(default="1.0.0", min_length=1, max_length=32)
    author: str = Field(default="", max_length=80)
    description: str = Field(default="", max_length=500)
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    min_omniclips_version: str = Field(default="0.4.0", min_length=1, max_length=32)

    @field_validator("pack_id")
    @classmethod
    def _validate_pack_id(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not _PACK_ID_RE.fullmatch(cleaned):
            raise ValueError(
                f"Invalid pack_id '{value}'. Use 1-64 lowercase letters, digits, hyphens, or underscores."
            )
        return cleaned

    @field_validator("tags")
    @classmethod
    def _normalize_tags(cls, value: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for raw in value:
            tok = " ".join(str(raw).strip().split())
            if not tok:
                continue
            if len(tok) > 32:
                tok = tok[:32].strip()
            key = tok.lower()
            if key not in seen:
                seen.add(key)
                out.append(tok)
            if len(out) >= 12:
                break
        return out

    @field_validator("created_at")
    @classmethod
    def _ensure_utc_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class PackLexicon(StrictBaseModel):
    """Bundled supercut keyword/regex lexicon preset inside an OmniClips Pack."""

    name: str = Field(..., min_length=1, max_length=64)
    language: str = Field(default="auto", max_length=24)
    patterns: list[str] = Field(default_factory=list)
    regex: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _validate_lexicon_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not _LEXICON_NAME_RE.fullmatch(cleaned):
            raise ValueError(
                f"Invalid lexicon name '{value}'. Use 1-64 letters, digits, hyphens, or underscores."
            )
        return cleaned


class PackCaptionBundle(StrictBaseModel):
    """Portable caption styling and `.ass` preview template (host paths stripped)."""

    style: CaptionStyleConfig = Field(default_factory=CaptionStyleConfig)
    ass_template: str | None = None

    @model_validator(mode="after")
    def _strip_host_paths(self) -> Self:
        self.style.fonts_dir = None
        self.style.multilang.glossary_path = None
        return self


class PackPublishBundle(StrictBaseModel):
    """Portable publish thresholds and campaign rules bundled in an OmniClips Pack."""

    enabled: bool | None = None
    min_publish_score: float | None = Field(default=None, ge=0.0, le=100.0)
    tier_a_score: float | None = Field(default=None, ge=0.0, le=100.0)
    max_dead_air_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    skip_render_below_min_score: bool | None = None
    rules: CampaignRulesConfig | None = None

    @model_validator(mode="after")
    def _validate_thresholds(self) -> Self:
        if (
            self.min_publish_score is not None
            and self.tier_a_score is not None
            and self.tier_a_score < self.min_publish_score
        ):
            raise ValueError(
                f"tier_a_score ({self.tier_a_score}) must be >= min_publish_score ({self.min_publish_score})"
            )
        return self


class OmniClipsPack(StrictBaseModel):
    """Versioned shareable bundle of caption styles, vocab overrides, lexicons, and publish rules."""

    schema_version: Literal["1.0"] = "1.0"
    metadata: PackMetadata
    captions: PackCaptionBundle | None = None
    vocab_overrides: dict[str, str] | None = None
    lexicons: list[PackLexicon] | None = None
    publish: PackPublishBundle | None = None

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load and validate an OmniClips Pack JSON file from disk."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        """Atomically persist the validated OmniClips Pack JSON file."""
        _atomic_write_text(path, self.model_dump_json(indent=2))


class LlmConfig(StrictBaseModel):
    """RFC-005 unified config-driven cloud/local LLM client settings."""

    provider: LlmProvider = "gemini"
    model: str = "gemini-4-hydrogen"
    fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-3.8-flash", "gemini-2.5-flash"]
    )
    api_key_env: str = "GEMINI_API_KEY"
    base_url: str | None = None
    thinking_level: LlmThinkingLevel | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=4096, ge=1)
    timeout_sec: float = Field(default=45.0, gt=0.0)
    compact_transcript: bool = True


class StoryClipConfig(StrictBaseModel):
    """RFC-005 One-Part Story Clip duration bounds and condensation settings."""

    min_duration_sec: float = Field(default=15.0, gt=0.0)
    max_duration_sec: float = Field(default=120.0, gt=0.0)
    condense_mode: StoryCondenseMode = "local_dead_air"
    target_duration_sec: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.max_duration_sec < self.min_duration_sec:
            raise ValueError(
                f"max_duration_sec ({self.max_duration_sec}) must be >= min_duration_sec ({self.min_duration_sec})"
            )
        return self


class SupercutConfig(StrictBaseModel):
    """RFC-005 keyword/catchphrase supercut compilation settings."""

    lexicon_dir: Path = Path("./lexicons")
    pre_pad_sec: float = Field(default=0.75, ge=0.0)
    post_pad_sec: float = Field(default=1.25, ge=0.0)
    min_hit_duration_sec: float = Field(default=1.5, gt=0.0)
    max_hit_duration_sec: float = Field(default=6.0, gt=0.0)
    merge_gap_sec: float = Field(default=1.8, ge=0.0)
    max_hits: int = Field(default=25, ge=1)
    max_total_duration_sec: float = Field(default=65.0, gt=0.0)
    min_rms_db_above_median: float | None = None
    sort_order: SupercutSortOrder = "chronological"
    show_counter: bool = True
    counter_format: str = "#{index}"
    censor_bleep: bool = False
    bleep_freq_hz: int = Field(default=1000, ge=100, le=8000)
    bleep_gain_db: float = Field(default=-16.0, le=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.max_hit_duration_sec < self.min_hit_duration_sec:
            raise ValueError(
                f"max_hit_duration_sec ({self.max_hit_duration_sec}) must be >= "
                f"min_hit_duration_sec ({self.min_hit_duration_sec})"
            )
        return self


class ThematicCompilationConfig(StrictBaseModel):
    """RFC-005 thematic and multi-source topic compilation settings."""

    min_segment_sec: float = Field(default=8.0, gt=0.0)
    max_segment_sec: float = Field(default=22.0, gt=0.0)
    max_segments: int = Field(default=8, ge=1)
    max_total_duration_sec: float = Field(default=95.0, gt=0.0)
    dedupe_semantic_points: bool = True
    show_chapter_badges: bool = True
    show_creator_credit: bool = True
    per_segment_loudnorm: bool = True
    crossfade_ms: int = Field(default=25, ge=0, le=1000)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.max_segment_sec < self.min_segment_sec:
            raise ValueError(
                f"max_segment_sec ({self.max_segment_sec}) must be >= min_segment_sec ({self.min_segment_sec})"
            )
        return self


class AppConfig(StrictBaseModel):
    """Root validated configuration loaded from `config.yaml`."""

    pipeline: PipelineFlags
    paths: PathsConfig
    venvs: VenvPaths
    binaries: BinaryPaths
    vendor_repos: VendorRepos
    integrations: IntegrationsConfig
    audio: AudioConfig = Field(default_factory=AudioConfig)
    highlights: HighlightsConfig = Field(default_factory=HighlightsConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    assembly: AssemblyConfig = Field(default_factory=AssemblyConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    publish: PublishConfig = Field(default_factory=PublishConfig)
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    scoreboard: ScoreboardConfig = Field(default_factory=ScoreboardConfig)
    creator_taste: CreatorTasteConfig = Field(default_factory=CreatorTasteConfig)
    packs: PacksConfig = Field(default_factory=PacksConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    story: StoryClipConfig = Field(default_factory=StoryClipConfig)
    supercut: SupercutConfig = Field(default_factory=SupercutConfig)
    thematic: ThematicCompilationConfig = Field(default_factory=ThematicCompilationConfig)

    def resolve_asr_backend(self) -> ASRBackend:
        """Return effective Stage 2 ASR backend preferring explicit `audio.asr_backend`."""
        return (
            self.audio.asr_backend
            if self.audio.asr_backend is not None
            else self.pipeline.asr_backend
        )

    def resolve_enable_demucs(self) -> bool:
        """Return effective Demucs toggle preferring explicit `audio.enable_demucs`."""
        return (
            self.audio.enable_demucs
            if self.audio.enable_demucs is not None
            else self.pipeline.enable_demucs
        )

    def resolve_enable_deepfilternet(self) -> bool:
        """Return effective DeepFilterNet toggle preferring explicit `audio.enable_deepfilternet`."""
        return (
            self.audio.enable_deepfilternet
            if self.audio.enable_deepfilternet is not None
            else self.pipeline.enable_deepfilternet
        )

    def resolve_enable_diarization(self) -> bool:
        """Return effective diarization toggle preferring explicit `audio.enable_diarization`."""
        return (
            self.audio.enable_diarization
            if self.audio.enable_diarization is not None
            else self.pipeline.enable_diarization
        )

    def resolve_demucs_python(self) -> Path:
        """Return effective `demucs-infer` Python interpreter path."""
        return (
            self.audio.demucs.python_bin
            if self.audio.demucs.python_bin is not None
            else self.venvs.demucs_python
        )

    def resolve_deep_filter_binary(self) -> Path:
        """Return effective `deep-filter` Rust binary path."""
        return (
            self.audio.deepfilternet.binary_path
            if self.audio.deepfilternet.binary_path is not None
            else self.binaries.deep_filter
        )

    def resolve_diarization_python(self) -> Path:
        """Return effective `pyannote.audio` Python interpreter path."""
        return (
            self.audio.diarization.python_bin
            if self.audio.diarization.python_bin is not None
            else self.venvs.diarization_python
        )

    def resolve_pyannote_token_env(self) -> str:
        """Return effective Hugging Face token env var name for pyannote."""
        return (
            self.audio.diarization.hf_token_env
            if self.audio.diarization.hf_token_env is not None
            else self.integrations.pyannote.hf_token_env
        )

    def resolve_whisper_cpp_binary(self) -> Path:
        """Return effective `whisper-cli` binary path."""
        return (
            self.audio.whisper_cpp.binary_path
            if self.audio.whisper_cpp.binary_path is not None
            else self.binaries.whisper_cpp
        )

    def resolve_whisper_cpp_model(self) -> Path:
        """Return effective `whisper.cpp` GGML model path."""
        return (
            self.audio.whisper_cpp.model_path
            if self.audio.whisper_cpp.model_path is not None
            else self.binaries.whisper_cpp_model
        )

    def resolve_whisper_cpp_vad_model(self) -> Path:
        """Return effective Silero VAD GGML model path for `whisper.cpp`."""
        return (
            self.audio.whisper_cpp.vad_model_path
            if self.audio.whisper_cpp.vad_model_path is not None
            else self.binaries.whisper_cpp_vad_model
        )


class EditSegment(StrictBaseModel):
    """Contiguous source-relative kept interval within a clip after dead-air jump-cuts."""

    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"EditSegment must have end_sec ({self.end_sec}) > start_sec ({self.start_sec})"
            )
        return self


class ClipAudioStats(StrictBaseModel):
    """Measured loudness and gain metrics persisted from Stage 4 audio normalization."""

    input_lufs: float | None = None
    input_true_peak_dbtp: float | None = None
    input_lra_lu: float | None = None
    applied_gain_db: float | None = None


class HeatmapPoint(StrictBaseModel):
    """Single YouTube Most Replayed heatmap interval normalized to [0.0..1.0]."""

    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., gt=0.0)
    value: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.end_time <= self.start_time:
            raise ValueError(
                f"HeatmapPoint must have end_time ({self.end_time}) > start_time ({self.start_time})"
            )
        return self


class VodMetadata(StrictBaseModel):
    """Lightweight VOD metadata returned by Pass 1 `yt-dlp --skip-download --dump-single-json`."""

    video_id: str = Field(..., min_length=1)
    extractor: str = Field(..., min_length=1)
    title: str = ""
    uploader: str | None = None
    duration_sec: float = Field(default=0.0, ge=0.0)
    is_live: bool = False
    estimated_filesize_bytes: int | None = Field(default=None, ge=0)
    heatmap: list[HeatmapPoint] = Field(default_factory=list)


class DownloadedSection(StrictBaseModel):
    """Downloaded Pass 2 VOD section interval and local media provenance."""

    section_id: str = Field(..., min_length=1)
    vod_start_sec: float = Field(..., ge=0.0)
    vod_end_sec: float = Field(..., gt=0.0)
    file_path: Path
    actual_duration_sec: float | None = Field(default=None, ge=0.0)
    peak_heatmap_value: float | None = Field(default=None, ge=0.0, le=1.0)
    filesize_bytes: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.vod_end_sec <= self.vod_start_sec:
            raise ValueError(
                f"DownloadedSection '{self.section_id}' must have vod_end_sec ({self.vod_end_sec}) > "
                f"vod_start_sec ({self.vod_start_sec})"
            )
        return self


class IngestStats(StrictBaseModel):
    """Bandwidth and section download telemetry captured by RFC-003 Two-Pass ingestion."""

    resolved_mode: IngestMode
    pass1_bytes: int = Field(default=0, ge=0)
    pass2_bytes: int = Field(default=0, ge=0)
    total_downloaded_bytes: int = Field(default=0, ge=0)
    estimated_full_vod_bytes: int | None = Field(default=None, ge=0)
    bandwidth_saved_pct: float | None = None
    sections_downloaded: int = Field(default=0, ge=0)


class PublishCheckReport(StrictBaseModel):
    """RFC-004 pre-post compliance and quality-gate report for an exported clip."""

    passed: bool
    tier: PublishTier
    score: float = Field(..., ge=0.0, le=100.0)
    dead_air_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    violations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    credit_line: str = ""
    suggested_caption: str = ""
    checked_duration_sec: float | None = Field(default=None, ge=0.0)


class DiscoveryCandidate(StrictBaseModel):
    """RFC-004 trending VOD or active livestream discovery candidate."""

    video_id: str = Field(..., min_length=1)
    title: str
    url: str = Field(..., min_length=1)
    channel: str = ""
    mode: DiscoveryMode
    duration_sec: float | None = Field(default=None, ge=0.0)
    view_count: int = Field(default=0, ge=0)
    views_per_hour: float = Field(default=0.0, ge=0.0)
    concurrent_viewers: int | None = Field(default=None, ge=0)
    age_hours: float | None = Field(default=None, ge=0.0)
    already_archived: bool = False


class ScoreboardEntry(StrictBaseModel):
    """RFC-004 performance scoreboard row mirrored to local CSV."""

    clip_uid: str = Field(..., min_length=1)
    job_id: str = Field(..., min_length=1)
    clip_id: str = Field(..., min_length=1)
    source_url: str = ""
    creator: str = ""
    hook_text: str = ""
    crop_mode: CropMode = "split_facecam_gameplay"
    duration_sec: float = Field(default=0.0, ge=0.0)
    hook_score: float | None = Field(default=None, ge=0.0, le=100.0)
    dead_air_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    publish_tier: PublishTier | None = None
    publish_ready: bool | None = None
    exported_at: str = ""
    posted_at: str | None = None
    platform: str | None = None
    post_url: str | None = None
    views_24h: int | None = Field(default=None, ge=0)
    views_72h: int | None = Field(default=None, ge=0)
    avg_watch_pct: float | None = Field(default=None, ge=0.0)
    likes: int | None = Field(default=None, ge=0)
    notes: str = ""

    @field_validator("post_url", mode="before")
    @classmethod
    def _validate_post_url(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        if not cleaned:
            return None
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ValueError("post_url must use http:// or https://")
        return cleaned


class SourceAsset(StrictBaseModel):
    """RFC-005 media asset provenance for single or multi-source compilation inputs."""

    source_id: str = Field(..., min_length=1)
    url: str | None = None
    local_path: Path | None = None
    title: str = ""
    creator_name: str | None = None
    duration_sec: float | None = Field(default=None, ge=0.0)
    audio_source_path: Path | None = None
    transcript_path: Path | None = None
    downloaded_sections: list[DownloadedSection] = Field(default_factory=list)


class CompilationSegment(StrictBaseModel):
    """RFC-005 ordered segment contract inside a supercut or thematic compilation."""

    segment_id: str = Field(..., min_length=1)
    source_id: str | None = None
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    clip_source_path: Path | None = None
    vocals_path: Path | None = None
    accompaniment_path: Path | None = None
    transcript_path: Path | None = None
    matched_keywords: list[str] = Field(default_factory=list)
    hit_count: int = Field(default=1, ge=0)
    chapter_label: str | None = None
    creator_credit: str | None = None
    relevance_score: float | None = Field(default=None, ge=0.0, le=100.0)
    rationale: str | None = None
    audio_stats: ClipAudioStats | None = None
    censor_spans: list[EditSegment] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"CompilationSegment '{self.segment_id}' must have end_sec ({self.end_sec}) > "
                f"start_sec ({self.start_sec})"
            )
        return self


class CompilationSpec(StrictBaseModel):
    """RFC-005 compilation reel specification persisted on `JobManifest`."""

    compilation_id: str = Field(..., min_length=1)

    @field_validator("compilation_id")
    @classmethod
    def _validate_compilation_id(cls, value: str) -> str:
        return _validate_safe_identifier(value, "compilation_id")
    mode: ClipMode
    title: str = Field(..., min_length=1)
    hook_text: str | None = None
    topic_prompt: str | None = None
    keywords: list[str] = Field(default_factory=list)
    segments: list[CompilationSegment] = Field(default_factory=list)
    output_path: Path | None = None
    subtitle_path: Path | None = None
    total_duration_sec: float = Field(default=0.0, ge=0.0)
    audio_stats: ClipAudioStats | None = None
    watermark: WatermarkConfig | None = None
    outro: OutroConfig | None = None


class ClipSpec(StrictBaseModel):
    """Contract for an individual vertical clip candidate and its generated artifacts."""

    clip_id: str = Field(..., min_length=1)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    title: str = Field(..., min_length=1)
    virality_score: float | None = Field(default=None, ge=0.0, le=100.0)
    rationale: str | None = None
    speakers: list[str] = Field(default_factory=list)
    crop_mode: CropMode = "split_facecam_gameplay"
    subtitles_path: Path | None = None
    rendered_path: Path | None = None
    enhanced_path: Path | None = None
    pre_roll_sec: float | None = Field(default=None, ge=0.0)
    post_roll_sec: float | None = Field(default=None, ge=0.0)
    hook_score: float | None = Field(default=None, ge=0.0, le=100.0)
    dead_air_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    edit_segments: list[EditSegment] = Field(default_factory=list)
    audio_stats: ClipAudioStats | None = None
    clip_source_path: Path | None = None
    clip_vocals_path: Path | None = None
    clip_accompaniment_path: Path | None = None
    section_offset_sec: float = Field(default=0.0, ge=0.0)
    vod_start_sec: float | None = Field(default=None, ge=0.0)
    vod_end_sec: float | None = Field(default=None, gt=0.0)
    heatmap_score: float | None = Field(default=None, ge=0.0, le=1.0)
    hook_text: str | None = None
    publish_tier: PublishTier | None = None
    publish_ready: bool | None = None
    publish_check: PublishCheckReport | None = None
    multilang_subtitles: dict[str, str] = Field(default_factory=dict)
    clip_mode: ClipMode = "highlights"
    source_id: str | None = None
    chapter_label: str | None = None
    creator_credit: str | None = None
    matched_keywords: list[str] = Field(default_factory=list)
    censor_spans: list[EditSegment] = Field(default_factory=list)
    watermark: WatermarkConfig | None = None
    outro: OutroConfig | None = None
    scoring_features: dict[str, float] = Field(default_factory=dict)
    taste_adjustment: float | None = None

    @model_validator(mode="before")
    @classmethod
    def _strip_computed_fields(cls, data: Any) -> Any:
        if isinstance(data, dict) and "effective_duration_sec" in data:
            cleaned = dict(data)
            cleaned.pop("effective_duration_sec", None)
            return cleaned
        return data

    @field_validator("clip_id")
    @classmethod
    def _validate_clip_id(cls, value: str) -> str:
        return _validate_safe_identifier(value, "clip_id")

    @property
    def duration_sec(self) -> float:
        """Return clip duration in seconds rounded to millisecond precision."""
        return round(self.end_sec - self.start_sec, 3)

    @computed_field
    @property
    def effective_duration_sec(self) -> float:
        """Return summed kept `edit_segments` duration, or `duration_sec` if unedited."""
        if self.edit_segments:
            return round(sum(seg.end_sec - seg.start_sec for seg in self.edit_segments), 3)
        return self.duration_sec

    @model_validator(mode="after")
    def _validate_time_bounds(self) -> Self:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"Clip '{self.clip_id}' must have end_sec ({self.end_sec}) > start_sec ({self.start_sec})"
            )
        if (
            self.vod_start_sec is not None
            and self.vod_end_sec is not None
            and self.vod_end_sec <= self.vod_start_sec
        ):
            raise ValueError(
                f"Clip '{self.clip_id}' must have vod_end_sec ({self.vod_end_sec}) > "
                f"vod_start_sec ({self.vod_start_sec})"
            )
        prev_end: float | None = None
        for idx, seg in enumerate(self.edit_segments):
            if seg.start_sec < self.start_sec - 1e-6 or seg.end_sec > self.end_sec + 1e-6:
                raise ValueError(
                    f"Clip '{self.clip_id}' edit_segments[{idx}] [{seg.start_sec}, {seg.end_sec}] "
                    f"must lie within [{self.start_sec}, {self.end_sec}]"
                )
            if prev_end is not None and seg.start_sec < prev_end - 1e-6:
                raise ValueError(
                    f"Clip '{self.clip_id}' edit_segments[{idx}] start_sec ({seg.start_sec}) "
                    f"must be ordered and non-overlapping after previous end ({prev_end})"
                )
            prev_end = seg.end_sec
        return self


class JobManifest(StrictBaseModel):
    """Strict pipeline state contract exchanged across all 5 OmniClips Studio stages."""

    job_id: str = Field(..., min_length=1)
    source_path: Path
    vocals_path: Path | None = None
    accompaniment_path: Path | None = None
    transcript_path: Path | None = None
    clips: list[ClipSpec] = Field(default_factory=list)
    tracking_data_path: Path | None = None
    exports: dict[str, Path | list[Path]] = Field(default_factory=dict)

    ingest_mode: IngestMode | None = None
    source_url: str | None = None
    audio_source_path: Path | None = None
    vod_duration_sec: float | None = Field(default=None, ge=0.0)
    heatmap_used: bool = False
    downloaded_sections: list[DownloadedSection] = Field(default_factory=list)
    ingest_stats: IngestStats | None = None
    creator_name: str | None = None
    publish_report_path: str | None = None
    discovery_candidate: DiscoveryCandidate | None = None
    clip_mode: ClipMode = "highlights"
    extra_sources: list[SourceAsset] = Field(default_factory=list)
    compilation: CompilationSpec | None = None

    status: JobStatus = JobStatus.PENDING
    completed_stages: list[StageName] = Field(default_factory=list)
    skipped_modules: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("created_at")
    @classmethod
    def _ensure_utc_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _validate_unique_clip_ids(self) -> Self:
        seen: set[str] = set()
        for clip in self.clips:
            if clip.clip_id in seen:
                raise ValueError(f"Duplicate clip_id '{clip.clip_id}' in JobManifest '{self.job_id}'")
            seen.add(clip.clip_id)
        return self

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load and validate a JobManifest JSON file from disk."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        """Atomically persist the validated JobManifest JSON file to disk."""
        _atomic_write_text(path, self.model_dump_json(indent=2))


class WordTimestamp(StrictBaseModel):
    """Canonical word-level timing and optional speaker label shared across ASR backends."""

    word: str = Field(..., min_length=1)
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    probability: float | None = Field(default=None, ge=0.0, le=1.0)
    speaker: str | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.end < self.start:
            raise ValueError(
                f"Word '{self.word}' must have end ({self.end}) >= start ({self.start})"
            )
        return self


class TranscriptSegment(StrictBaseModel):
    """Canonical phrase/sentence segment containing word-level timestamps."""

    segment_id: int = Field(..., ge=0)
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    text: str
    speaker: str | None = None
    words: list[WordTimestamp] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.end < self.start:
            raise ValueError(
                f"Segment {self.segment_id} must have end ({self.end}) >= start ({self.start})"
            )
        return self


class TranscriptDocument(StrictBaseModel):
    """Unified word-level transcript contract emitted by Stage 2 ASR and diarization."""

    backend: ASRBackend
    audio_path: Path
    language: str | None = None
    diarized: bool = False
    speakers: list[str] = Field(default_factory=list)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    words: list[WordTimestamp] = Field(default_factory=list)

    @classmethod
    def from_segments(
        cls,
        *,
        backend: ASRBackend,
        audio_path: Path,
        segments: list[TranscriptSegment],
        language: str | None = None,
        diarized: bool = False,
    ) -> Self:
        """Build a `TranscriptDocument` by flattening segment words and deriving speakers."""
        flat_words = [word for segment in segments for word in segment.words]
        speakers = sorted(
            {
                *{word.speaker for word in flat_words if word.speaker},
                *{segment.speaker for segment in segments if segment.speaker},
            }
        )
        return cls(
            backend=backend,
            audio_path=audio_path,
            language=language,
            diarized=diarized,
            speakers=speakers,
            segments=segments,
            words=flat_words,
        )

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load and validate a `TranscriptDocument` JSON file from disk."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        """Atomically persist the validated `TranscriptDocument` JSON file to disk."""
        _atomic_write_text(path, self.model_dump_json(indent=2))


class CropBox(StrictBaseModel):
    """Axis-aligned pixel crop rectangle `(x, y, width, height)` in source frame coordinates."""

    x: int = Field(..., ge=0)
    y: int = Field(..., ge=0)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)


class SplitScreenLayout(StrictBaseModel):
    """Top/bottom split-screen crop geometry when a corner webcam is detected."""

    facecam_crop: CropBox
    gameplay_crop: CropBox
    facecam_corner: FacecamCorner
    facecam_ratio: float = Field(default=0.35, gt=0.1, lt=0.7)
    gameplay_ratio: float = Field(default=0.65, gt=0.3, lt=0.9)

    @model_validator(mode="after")
    def _validate_ratios(self) -> Self:
        if abs((self.facecam_ratio + self.gameplay_ratio) - 1.0) > 1e-3:
            raise ValueError(
                f"facecam_ratio ({self.facecam_ratio}) + gameplay_ratio ({self.gameplay_ratio}) must sum to 1.0"
            )
        return self


class TrackedBox(StrictBaseModel):
    """Norfair-smoothed bounding box classified into `facecam` or `gameplay` zone."""

    track_id: int | None = None
    x1: float = Field(..., ge=0.0)
    y1: float = Field(..., ge=0.0)
    x2: float = Field(..., ge=0.0)
    y2: float = Field(..., ge=0.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    zone: Literal["facecam", "gameplay"] = "gameplay"
    corner: FacecamCorner | None = None
    eye_y: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _validate_xyxy(self) -> Self:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                f"TrackedBox must satisfy x2 >= x1 and y2 >= y1, got ({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )
        return self


class WebcamCalibration(StrictBaseModel):
    """Video-level corner webcam ROI and median face anchor calibration payload."""

    has_corner_webcam: bool = False
    corner: FacecamCorner | None = None
    webcam_box: CropBox | None = None
    anchor_face_box: TrackedBox | None = None
    presence_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    centroid_iqr_ratio: float | None = Field(default=None, ge=0.0)
    border_edge_snr: float | None = Field(default=None, ge=0.0)
    fallback_roi_used: bool = False
    median_face_height: float | None = Field(default=None, gt=0.0)
    sampled_frames: int = Field(default=0, ge=0)


class LayoutSegment(StrictBaseModel):
    """Source-relative layout interval carrying framing geometry across a clip."""

    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    crop_mode: CropMode
    facecam_ratio: float | None = Field(default=None, gt=0.1, lt=0.9)
    split_layout: SplitScreenLayout | None = None
    primary_crop: CropBox | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"LayoutSegment must have end_sec ({self.end_sec}) > start_sec ({self.start_sec})"
            )
        return self


class FrameTracking(StrictBaseModel):
    """Per-frame vertical crop coordinates and tracked detections for a clip."""

    frame_index: int = Field(..., ge=0)
    timestamp_sec: float = Field(..., ge=0.0)
    crop_mode: CropMode
    primary_crop: CropBox
    split_layout: SplitScreenLayout | None = None
    detections: list[TrackedBox] = Field(default_factory=list)
    scene_cut: bool = False
    facecam_visible: bool | None = None
    gameplay_motion: float | None = Field(default=None, ge=0.0)
    facecam_motion: float | None = Field(default=None, ge=0.0)


class ClipTracking(StrictBaseModel):
    """Smoothed per-frame camera trajectory across a single clip interval."""

    clip_id: str = Field(..., min_length=1)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    crop_mode: CropMode
    has_corner_webcam: bool = False
    facecam_corner: FacecamCorner | None = None
    calibrated_webcam_box: CropBox | None = None
    layout_segments: list[LayoutSegment] = Field(default_factory=list)
    frames: list[FrameTracking] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_time_bounds(self) -> Self:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"ClipTracking '{self.clip_id}' must have end_sec ({self.end_sec}) > start_sec ({self.start_sec})"
            )
        return self


class TrackingDocument(StrictBaseModel):
    """Stage 3 vision tracking payload saved to `tracking_data_path` (`tracking.json`)."""

    source_path: Path
    frame_width: int = Field(..., gt=0)
    frame_height: int = Field(..., gt=0)
    fps: float = Field(..., gt=0.0)
    output_width: int = Field(default=1080, gt=0)
    output_height: int = Field(default=1920, gt=0)
    sample_stride: int = Field(default=1, ge=1)
    webcam_calibration: WebcamCalibration | None = None
    clips: list[ClipTracking] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load and validate a `TrackingDocument` JSON file from disk."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        """Atomically persist the validated `TrackingDocument` JSON file to disk."""
        _atomic_write_text(path, self.model_dump_json(indent=2))
