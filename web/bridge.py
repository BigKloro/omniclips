"""FastAPI local bridge serving JobManifest, media, OpenCut timeline UI, and Mediabunny export."""

import argparse
import hashlib
import hmac
import html
import importlib.util
import ipaddress
import json
import logging
import math
import os
import re
import shutil
import socket
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Sequence
from urllib.parse import quote, unquote, urlparse

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ConfigDict, Field, ValidationError, field_validator, model_validator

from schemas import (
    ASRBackend,
    AppConfig,
    CaptionAnchorMode,
    ClipMode,
    CropMode,
    DiscoveryMode,
    EditSegment,
    HighlightsConfig,
    IngestMode,
    JobManifest,
    JobStatus,
    OutroConfig,
    ScoreboardEntry,
    StageName,
    StoryClipConfig,
    StoryCondenseMode,
    StrictBaseModel,
    SupercutSortOrder,
    TrackingDocument,
    TranscriptDocument,
    TranslatorBackend,
    VodMetadata,
    WatermarkConfig,
    WordTimestamp,
    _atomic_write_text,
    _validate_safe_identifier,
    normalize_paths_for_yaml,
)
from web.task_runtime import (
    TaskCancelledError,
    inject_thread_exception,
    list_descendant_processes,
    set_current_task_id,
    terminate_process_tree,
    terminate_task_processes,
)

logger = logging.getLogger("omniclips.web.bridge")

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MEDIA_TYPE_MAP = {
    ".ass": "text/plain; charset=utf-8",
    ".fcpxml": "application/xml",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".json": "application/json",
    ".kdenlive": "application/xml",
    ".mkv": "video/x-matroska",
    ".mlt": "application/xml",
    ".mov": "video/quicktime",
    ".mp4": "video/mp4",
    ".otio": "application/json",
    ".png": "image/png",
    ".srt": "text/plain; charset=utf-8",
    ".wav": "audio/wav",
    ".webm": "video/webm",
    ".webp": "image/webp",
    ".xml": "application/xml",
}
_DEFAULT_SYSTEM_FONTS = [
    "Arial Black",
    "Impact",
    "Montserrat",
    "Bebas Neue",
    "Inter",
    "Trebuchet MS",
    "Verdana",
    "Roboto",
]
_STAGE_LOG_RE = re.compile(r"\[Stage\s+([1-5])\]")
_STAGE_INDEX_MAP: dict[str, StageName] = {
    "1": StageName.INGEST,
    "2": StageName.AUDIO_ASR,
    "3": StageName.VISION_HIGHLIGHTS,
    "4": StageName.SUBTITLES_ASSEMBLY,
    "5": StageName.ENHANCE_EXPORT,
}


class FrontendResolution(StrictBaseModel):
    """Resolved OpenCut / `opencut-classic` frontend directory and active mode."""

    variant: Literal["opencut", "opencut-classic", "builtin-bootstrap"]
    root_dir: Path | None = None
    static_dir: Path | None = None
    mount_path: str
    fallback_used: bool = False


class JobSummary(StrictBaseModel):
    """Lightweight job listing item returned by `GET /api/jobs`."""

    job_id: str
    status: JobStatus
    clip_count: int = Field(..., ge=0)
    created_at: datetime
    clip_mode: ClipMode = "highlights"
    has_compilation: bool = False
    ingest_mode: IngestMode | None = None
    has_transcript: bool = False
    has_tracking: bool = False
    creator_name: str | None = None
    source_url: str | None = None
    bandwidth_saved_pct: float | None = None
    publish_ready_count: int = Field(default=0, ge=0)
    completed_stages: list[StageName] = Field(default_factory=list)


class MediabunnyExportConfig(StrictBaseModel):
    """Browser-side Mediabunny WebCodecs muxer/exporter parameters."""

    library: Literal["mediabunny"] = "mediabunny"
    format: Literal["mp4"] = "mp4"
    target: Literal["BufferTarget"] = "BufferTarget"
    fast_start: Literal["in-memory"] = "in-memory"
    width: int = Field(default=1080, gt=0)
    height: int = Field(default=1920, gt=0)
    fps: int = Field(default=30, gt=0)
    video_codec: str = "avc"
    audio_codec: str = "aac"
    upload_endpoint: str
    vendor_present: bool = False


class TimelinePayload(StrictBaseModel):
    """Complete timeline state hydrated into OpenCut and Mediabunny."""

    manifest: JobManifest
    transcript: TranscriptDocument | None = None
    tracking: TrackingDocument | None = None
    media_urls: dict[str, str] = Field(default_factory=dict)
    opencut: FrontendResolution
    mediabunny_export: MediabunnyExportConfig


class ScoreboardUpdatePayload(StrictBaseModel):
    """Validated payload for updating scoreboard posting metadata and metrics."""

    posted_at: str | None = None
    platform: str | None = None
    post_url: str | None = None
    views_24h: int | None = Field(default=None, ge=0)
    views_72h: int | None = Field(default=None, ge=0)
    avg_watch_pct: float | None = Field(default=None, ge=0.0)
    likes: int | None = Field(default=None, ge=0)
    notes: str | None = None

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
            raise ValueError("post_url must be a valid http:// or https:// URL.")
        return cleaned


class CaptionStyleOverridePayload(StrictBaseModel):
    """Per-job or per-clip caption typography, color, and safe-zone overrides."""

    font_name: str | None = None
    fonts_dir: str | None = None
    font_size: float | None = Field(default=None, gt=8.0)
    outline: float | None = Field(default=None, ge=0.0)
    shadow: float | None = Field(default=None, ge=0.0)
    uppercase: bool | None = None
    active_word_color: str | None = None
    active_word_scale_y: int | None = Field(default=None, ge=100, le=200)
    anchor_mode: CaptionAnchorMode | None = None


class WatermarkOverridePayload(StrictBaseModel):
    """Optional watermark overlay enable, asset, resize, opacity, and offset overrides."""

    enabled: bool | None = None
    image_path: str | None = None
    scale: float | None = Field(default=None, ge=0.1, le=2.0)
    opacity: float | None = Field(default=None, ge=0.0, le=1.0)
    offset_x: int | None = None
    offset_y: int | None = None


class OutroOverridePayload(StrictBaseModel):
    """Optional outro video concatenation enable, asset, resize, and opacity overrides."""

    enabled: bool | None = None
    video_path: str | None = None
    scale: float | None = Field(default=None, ge=0.1, le=2.0)
    opacity: float | None = Field(default=None, ge=0.0, le=1.0)


class LexiconSavePayload(StrictBaseModel):
    """Payload for saving or updating a keyword/regex lexicon JSON preset."""

    language: str = "auto"
    patterns: list[str] = Field(default_factory=list)
    regex: list[str] = Field(default_factory=list)


class PackExportPayload(StrictBaseModel):
    """Payload for bundling workspace settings into a shareable OmniClips Pack."""

    pack_id: str | None = None
    name: str = Field(..., min_length=1, max_length=80)
    version: str = Field(default="1.0.0", min_length=1, max_length=32)
    author: str = Field(default="", max_length=80)
    description: str = Field(default="", max_length=500)
    tags: list[str] = Field(default_factory=list)
    include_captions: bool = True
    include_vocab: bool = True
    include_lexicons: bool = True
    include_publish: bool = True
    lexicon_names: list[str] | None = None


class PackApplyPayload(StrictBaseModel):
    """Payload for applying an OmniClips Pack to the active workspace."""

    mode: Literal["merge", "replace"] = "merge"
    components: list[str] | None = None
    persist_config: bool = True


class JobRunRequestPayload(StrictBaseModel):
    """Validated payload for launching a 5-stage pipeline job from the web UI."""

    source_url: str | None = None
    local_source: str | None = None
    job_id: str | None = None
    clip_mode: ClipMode = "highlights"
    max_clips: int | None = Field(default=None, ge=1, le=50)
    min_duration_sec: float | None = Field(default=None, gt=0.0)
    max_duration_sec: float | None = Field(default=None, gt=0.0)
    crop_mode: CropMode | None = None
    hook_text: str | None = None
    auto_generate_hook: bool | None = None
    creator_name: str | None = None
    only_publish_ready: bool = False
    caption_style: CaptionStyleOverridePayload | None = None
    watermark: WatermarkOverridePayload | None = None
    outro: OutroOverridePayload | None = None

    range_spec: str | None = None
    condense_mode: StoryCondenseMode | None = None
    keywords: list[str] | str | None = None
    lexicon: str | None = None
    censor_bleep: bool | None = None
    supercut_sort: SupercutSortOrder | None = None
    show_counter: bool | None = None
    topic_prompt: str | None = None
    extra_urls: list[str] | None = None
    discover_topic: str | None = None
    discover_top: int | None = Field(default=None, ge=1, le=20)
    show_chapter_badges: bool | None = None
    show_creator_credit: bool | None = None
    llm_model: str | None = None

    ingest_mode: IngestMode | None = None
    live_from_start: bool = False
    force: bool = False
    asr_backend: ASRBackend | None = None
    enable_demucs: bool | None = None
    enable_deepfilternet: bool | None = None
    enable_diarization: bool | None = None
    enable_realesrgan: bool | None = None
    enable_rife: bool | None = None
    enable_editly_compilation: bool | None = None
    dry_run: bool = False

    @model_validator(mode="after")
    def _validate_duration_bounds(self) -> "JobRunRequestPayload":
        if (
            self.min_duration_sec is not None
            and self.max_duration_sec is not None
            and self.max_duration_sec < self.min_duration_sec
        ):
            raise ValueError(
                f"max_duration_sec ({self.max_duration_sec}) must be >= min_duration_sec ({self.min_duration_sec})"
            )
        return self


class ProbeVodPayload(StrictBaseModel):
    """URL payload for Pass 1 VOD metadata & YouTube Most Replayed heatmap probing."""

    url: str = Field(..., min_length=1)


class ClipUpdatePayload(StrictBaseModel):
    """Interactive Clip Studio update payload for bounds, hook, crop mode, and jump-cuts."""

    title: str | None = None
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, gt=0.0)
    crop_mode: CropMode | None = None
    hook_text: str | None = None
    edit_segments: list[EditSegment] | None = None
    auto_generate_hook: bool = False
    snap_to_words: bool = False
    apply_dead_air_jump_cuts: bool | None = None
    watermark: WatermarkOverridePayload | None = None
    outro: OutroOverridePayload | None = None


class ClipRerenderPayload(StrictBaseModel):
    """Single-clip re-render request accepting caption style, hook, title, crop, and trim overrides."""

    caption_style: CaptionStyleOverridePayload | None = None
    crop_mode: CropMode | None = None
    title: str | None = None
    hook_text: str | None = None
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, gt=0.0)
    use_raw_ass: bool = False
    watermark: WatermarkOverridePayload | None = None
    outro: OutroOverridePayload | None = None


class CompilationRerenderPayload(StrictBaseModel):
    """Compilation re-render request accepting watermark, outro, hook, and crop overrides."""

    watermark: WatermarkOverridePayload | None = None
    outro: OutroOverridePayload | None = None
    hook_text: str | None = None
    crop_mode: CropMode | None = None


class SubtitlesTextPayload(StrictBaseModel):
    """Raw `.ass` subtitle text update payload."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, str_strip_whitespace=False)

    content: str


class TranslateSubtitlesPayload(StrictBaseModel):
    """Multi-language `.ass` translation payload."""

    target_languages: list[str] = Field(..., min_length=1)
    backend: TranslatorBackend | None = None


class DiscoveryRequestPayload(StrictBaseModel):
    """Keyless `yt-dlp` trending VOD / active livestream discovery request."""

    query: str = Field(..., min_length=1)
    mode: DiscoveryMode = "vod"
    hours: int | None = Field(default=None, ge=1, le=168)
    top: int | None = Field(default=None, ge=1, le=100)
    fetch_limit: int | None = Field(default=None, ge=1, le=200)
    save_snapshot: bool | None = None


class ObsStartPayload(StrictBaseModel):
    """Optional override parameters for starting the OBS WebSocket v5 listener."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, str_strip_whitespace=False)

    host: str | None = None
    port: int | None = Field(default=None, ge=1, le=65535)
    password: str | None = None
    dry_run: bool = False


class ObsEnqueuePayload(StrictBaseModel):
    """Manual local video enqueue payload for testing or triggering the OBS worker."""

    video_path: str = Field(..., min_length=1)
    trigger_event: Literal["ReplayBufferSaved", "RecordStateChanged"] = "ReplayBufferSaved"


class TaskSnapshot(StrictBaseModel):
    """Serializable background task state returned by `/api/tasks` endpoints."""

    task_id: str
    job_id: str
    kind: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    current_stage: str | None = None
    completed_stages: list[str] = Field(default_factory=list)
    logs: list[str] = Field(default_factory=list)
    started_at: datetime
    finished_at: datetime | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    thread_id: int | None = None


class ChildProcessSnapshot(StrictBaseModel):
    """Descendant OS process spawned beneath the OmniClips server."""

    pid: int
    parent_pid: int
    name: str = ""


class KillAllRequestPayload(StrictBaseModel):
    """Optional options for `POST /api/tasks/kill-all`."""

    include_obs: bool = True


class _TaskRecord:
    def __init__(self, task_id: str, job_id: str, kind: str) -> None:
        self.task_id = task_id
        self.job_id = job_id
        self.kind = kind
        self.status: Literal["queued", "running", "completed", "failed", "cancelled"] = "queued"
        self.current_stage: str | None = None
        self.completed_stages: list[str] = []
        self.logs: deque[str] = deque(maxlen=400)
        self.started_at: datetime = datetime.now(timezone.utc)
        self.finished_at: datetime | None = None
        self.error: str | None = None
        self.result: dict[str, Any] | None = None
        self.thread_id: int | None = None
        self.thread: threading.Thread | None = None
        self.cancel_event = threading.Event()

    def to_snapshot(self) -> TaskSnapshot:
        return TaskSnapshot(
            task_id=self.task_id,
            job_id=self.job_id,
            kind=self.kind,
            status=self.status,
            current_stage=self.current_stage,
            completed_stages=list(self.completed_stages),
            logs=list(self.logs),
            started_at=self.started_at,
            finished_at=self.finished_at,
            error=self.error,
            result=self.result,
            thread_id=self.thread_id,
        )


class _TaskStore:
    """Thread-safe in-memory store for background pipeline, stage, and render tasks."""

    def __init__(self, max_tasks: int = 50) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, _TaskRecord] = {}
        self._order: deque[str] = deque()
        self._max_tasks = max(1, int(max_tasks))

    def create(self, job_id: str, kind: str) -> TaskSnapshot:
        task_id = f"task_{uuid.uuid4().hex[:10]}"
        record = _TaskRecord(task_id=task_id, job_id=job_id, kind=kind)
        with self._lock:
            if len(self._order) >= self._max_tasks:
                for candidate_id in list(self._order):
                    rec = self._tasks.get(candidate_id)
                    if rec is None or rec.status not in ("queued", "running"):
                        self._order.remove(candidate_id)
                        self._tasks.pop(candidate_id, None)
                        break
            self._order.append(task_id)
            self._tasks[task_id] = record
            return record.to_snapshot()

    def bind_thread(
        self,
        task_id: str,
        thread: threading.Thread | None = None,
        thread_id: int | None = None,
    ) -> None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return
            if thread is not None:
                rec.thread = thread
            if thread_id is not None:
                rec.thread_id = int(thread_id)
            elif thread is not None and thread.ident is not None:
                rec.thread_id = int(thread.ident)

    def is_cancelled(self, task_id: str) -> bool:
        with self._lock:
            rec = self._tasks.get(task_id)
            return rec is not None and (rec.status == "cancelled" or rec.cancel_event.is_set())

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for rec in self._tasks.values() if rec.status in ("queued", "running"))

    def set_running(self, task_id: str, stage: str | None = None) -> None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None or rec.status == "cancelled" or rec.cancel_event.is_set():
                return
            rec.status = "running"
            if stage is not None:
                rec.current_stage = stage

    def append_log(self, task_id: str, line: str) -> None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return
            rec.logs.append(line)
            match = _STAGE_LOG_RE.search(line)
            if match:
                stage_enum = _STAGE_INDEX_MAP.get(match.group(1))
                if stage_enum is not None:
                    stage_val = stage_enum.value
                    if rec.current_stage and rec.current_stage != stage_val:
                        if rec.current_stage not in rec.completed_stages:
                            rec.completed_stages.append(rec.current_stage)
                    rec.current_stage = stage_val

    def sync_stages(self, task_id: str, stages: Sequence[StageName | str]) -> None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return
            for stage in stages:
                val = stage.value if isinstance(stage, StageName) else str(stage)
                if val not in rec.completed_stages:
                    rec.completed_stages.append(val)

    def complete(self, task_id: str, result: dict[str, Any] | None = None) -> None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None or rec.status == "cancelled" or rec.cancel_event.is_set():
                return
            rec.status = "completed"
            rec.finished_at = datetime.now(timezone.utc)
            if rec.current_stage and rec.current_stage not in rec.completed_stages:
                rec.completed_stages.append(rec.current_stage)
            rec.current_stage = None
            rec.result = result

    def fail(self, task_id: str, error: str) -> None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None or rec.status == "cancelled" or rec.cancel_event.is_set():
                return
            rec.status = "failed"
            rec.finished_at = datetime.now(timezone.utc)
            rec.error = error

    def cancel(
        self,
        task_id: str,
        reason: str = "Stopped by user",
    ) -> tuple[TaskSnapshot | None, int | None, bool]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return None, None, False
            if rec.status in ("completed", "failed", "cancelled"):
                return rec.to_snapshot(), rec.thread_id, False
            rec.status = "cancelled"
            rec.finished_at = datetime.now(timezone.utc)
            rec.error = reason
            rec.cancel_event.set()
            rec.logs.append(f"[CANCELLED] {reason}")
            return rec.to_snapshot(), rec.thread_id, True

    def cancel_all(
        self,
        reason: str = "Killed all running instances",
    ) -> list[tuple[TaskSnapshot, int | None]]:
        cancelled: list[tuple[TaskSnapshot, int | None]] = []
        now = datetime.now(timezone.utc)
        with self._lock:
            for tid in reversed(self._order):
                rec = self._tasks.get(tid)
                if rec is None or rec.status not in ("queued", "running"):
                    continue
                rec.status = "cancelled"
                rec.finished_at = now
                rec.error = reason
                rec.cancel_event.set()
                rec.logs.append(f"[CANCELLED] {reason}")
                cancelled.append((rec.to_snapshot(), rec.thread_id))
        return cancelled

    def get(self, task_id: str) -> TaskSnapshot | None:
        with self._lock:
            rec = self._tasks.get(task_id)
            return rec.to_snapshot() if rec is not None else None

    def list_all(self) -> list[TaskSnapshot]:
        with self._lock:
            return [
                self._tasks[tid].to_snapshot()
                for tid in reversed(self._order)
                if tid in self._tasks
            ]


class _ThreadLogHandler(logging.Handler):
    """Captures logs emitted on a single worker thread into `_TaskStore`."""

    def __init__(self, store: _TaskStore, task_id: str, thread_id: int) -> None:
        super().__init__(level=logging.INFO)
        self.store = store
        self.task_id = task_id
        self.thread_id = thread_id
        self.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self.thread_id:
            return
        try:
            self.store.append_log(self.task_id, self.format(record))
        except Exception:
            pass


def _normalize_mount_path(raw: str) -> str:
    stripped = raw.strip("/")
    return f"/{stripped}" if stripped else "/"


def _find_static_build_dir(repo_dir: Path) -> Path | None:
    if not repo_dir.is_dir():
        return None
    for candidate in (repo_dir / "out", repo_dir / "dist", repo_dir / "build", repo_dir):
        if (candidate / "index.html").is_file():
            return candidate
    return None


def resolve_opencut_frontend(config: AppConfig) -> FrontendResolution:
    """Resolve OpenCut static UI build, falling back cleanly to `opencut-classic` or bootstrap."""
    mount_path = _normalize_mount_path(config.integrations.opencut_mount_path)

    primary_dir = config.vendor_repos.opencut
    primary_static = _find_static_build_dir(primary_dir)
    if primary_static is not None:
        return FrontendResolution(
            variant="opencut",
            root_dir=primary_dir,
            static_dir=primary_static,
            mount_path=mount_path,
            fallback_used=False,
        )

    fallback_dir = config.vendor_repos.opencut_fallback
    fallback_static = _find_static_build_dir(fallback_dir)
    if fallback_static is not None:
        return FrontendResolution(
            variant="opencut-classic",
            root_dir=fallback_dir,
            static_dir=fallback_static,
            mount_path=mount_path,
            fallback_used=True,
        )

    return FrontendResolution(
        variant="builtin-bootstrap",
        root_dir=None,
        static_dir=None,
        mount_path=mount_path,
        fallback_used=True,
    )


def _validate_job_id(job_id: str) -> str:
    try:
        return _validate_safe_identifier(job_id, "job_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid job_id '{job_id}': {exc}") from exc


def _archived_video_ids(archive_path: Path | None) -> set[str]:
    if archive_path is None or not archive_path.is_file():
        return set()
    ids: set[str] = set()
    try:
        for raw_line in archive_path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = raw_line.strip().split()
            if len(parts) >= 2 and parts[1].strip():
                ids.add(parts[1].strip())
    except OSError:
        return set()
    return ids


def _derive_job_id_from_local_file(source_path: Path, config: AppConfig) -> str:
    """Derive a safe `job_id` for a local video, linking yt-dlp downloads to their video ID."""
    stem = source_path.stem.strip()
    if "_" in stem:
        prefix = stem.split("_", 1)[0].strip()
        if (
            prefix
            and prefix not in {".", ".."}
            and ".." not in prefix
            and _SAFE_NAME_RE.match(prefix)
            and (
                prefix in _archived_video_ids(config.paths.ytdlp_archive)
                or (config.paths.work_dir / prefix).is_dir()
            )
        ):
            return prefix

    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_-")[:64]
    candidate = cleaned or "local_job"
    return _validate_job_id(candidate)


def _load_manifest_for_job(config: AppConfig, job_id: str) -> tuple[JobManifest, Path]:
    safe_id = _validate_job_id(job_id)
    manifest_file = config.paths.work_dir / safe_id / "manifest.json"
    if not manifest_file.is_file():
        raise HTTPException(status_code=404, detail=f"Manifest not found for job '{safe_id}'.")
    try:
        return JobManifest.load(manifest_file), manifest_file
    except (OSError, ValueError, ValidationError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Corrupted or invalid manifest for job '{safe_id}': {exc}",
        ) from exc


def _allowed_workspace_roots(config: AppConfig) -> list[Path]:
    """Return resolved workspace/data roots allowed for media serving."""
    return [
        config.paths.data_dir.resolve(),
        config.paths.raw_dir.resolve(),
        config.paths.work_dir.resolve(),
        config.paths.exports_dir.resolve(),
    ]


def _assert_path_confined(target: Path, allowed_roots: Sequence[Path]) -> Path:
    """Resolve ``target`` and require it to stay strictly inside one of ``allowed_roots``."""
    resolved = target.resolve()
    for root in allowed_roots:
        resolved_root = root.resolve()
        try:
            resolved.relative_to(resolved_root)
            return resolved
        except ValueError:
            continue
    raise HTTPException(
        status_code=403,
        detail="Access denied: path outside configured workspace directories.",
    )


_ALLOWED_MP4_BRANDS = frozenset(
    {
        b"isom",
        b"iso2",
        b"iso3",
        b"iso4",
        b"iso5",
        b"iso6",
        b"mp41",
        b"mp42",
        b"avc1",
        b"hev1",
        b"hvc1",
        b"M4V ",
        b"M4A ",
        b"qt  ",
        b"dash",
        b"msnv",
        b"mp71",
        b"f4v ",
        b"3gp4",
        b"3gp5",
    }
)
_DANGEROUS_DOUBLE_EXTS = frozenset(
    {
        "php",
        "phtml",
        "phar",
        "html",
        "htm",
        "js",
        "mjs",
        "cjs",
        "jsx",
        "svg",
        "exe",
        "dll",
        "bat",
        "cmd",
        "ps1",
        "sh",
        "py",
        "rb",
        "pl",
        "jsp",
        "asp",
        "aspx",
        "cgi",
        "htaccess",
    }
)
_REDOS_NESTED_QUANTIFIER_RE = re.compile(r"\([^)]*[+*][^)]*\)\s*[+*{]")
_REDOS_REPEATED_QUANTIFIER_RE = re.compile(r"([+*?])\1+")
_REDOS_LARGE_BRACE_RE = re.compile(r"\{\s*(\d+)(?:\s*,\s*(\d*))?\s*\}")
_TUNNEL_HOST_SUFFIXES = (".trycloudflare.com", ".ngrok-free.app", ".ngrok.io", ".ts.net")
_MEDIA_SIG_TTL_SEC = 900


def _sign_media_url(path: str, secret: str | None, *, ttl_sec: int = _MEDIA_SIG_TTL_SEC) -> str:
    """Append a short-lived HMAC-SHA256 signature query string to a media URL path."""
    if not secret:
        return path
    canonical_path = unquote(path)
    exp = int(time.time()) + ttl_sec
    sig = hmac.new(
        secret.encode("utf-8"),
        f"{canonical_path}|{exp}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    sep = "&" if "?" in path else "?"
    return f"{path}{sep}exp={exp}&sig={sig}"


def _verify_media_signature(path: str, exp_raw: str, sig_raw: str, secret: str) -> bool:
    """Verify a short-lived HMAC-SHA256 signature for a GET media path."""
    if not exp_raw or not sig_raw or not secret:
        return False
    try:
        exp = int(exp_raw)
    except ValueError:
        return False
    if exp < int(time.time()):
        return False
    canonical_path = unquote(path)
    expected = hmac.new(
        secret.encode("utf-8"),
        f"{canonical_path}|{exp}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(sig_raw, expected)


def _is_non_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _is_loopback_host(hostname: str | None) -> bool:
    """Return True if ``hostname`` refers to a local loopback interface."""
    if not hostname:
        return False
    cleaned = hostname.strip().lower().strip("[]")
    if cleaned in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _validate_http_url(
    raw_url: str,
    *,
    field_name: str = "url",
    block_private_hosts: bool = True,
) -> str:
    """Validate an external HTTP(S) URL, rejecting file/custom schemes, credentials, and private hosts."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail=f"{field_name} cannot be empty.")
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must use http:// or https:// (got '{scheme or 'none'}').",
        )
    if parsed.username is not None or parsed.password is not None:
        raise HTTPException(status_code=400, detail=f"{field_name} must not contain embedded credentials.")
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise HTTPException(status_code=400, detail=f"{field_name} must include a valid hostname.")
    if block_private_hosts:
        if _is_loopback_host(hostname) or hostname.endswith((".local", ".internal")):
            raise HTTPException(
                status_code=403,
                detail=f"Access denied: {field_name} targets a local or private host '{hostname}'.",
            )
        try:
            ip_obj = ipaddress.ip_address(hostname.strip("[]"))
        except ValueError:
            ip_obj = None
        if ip_obj is not None and _is_non_public_ip(ip_obj):
            raise HTTPException(
                status_code=403,
                detail=f"Access denied: {field_name} targets a non-public IP address '{hostname}'.",
            )
        if ip_obj is None:
            try:
                addr_infos = socket.getaddrinfo(hostname, None)
            except socket.gaierror:
                addr_infos = []
            for info in addr_infos:
                sockaddr = info[4]
                if not sockaddr:
                    continue
                try:
                    resolved_ip = ipaddress.ip_address(str(sockaddr[0]).split("%", 1)[0])
                except ValueError:
                    continue
                if _is_non_public_ip(resolved_ip):
                    raise HTTPException(
                        status_code=403,
                        detail=f"Access denied: {field_name} resolves to a non-public IP address.",
                    )
    return cleaned


def _validate_mp4_upload_bytes(header: bytes) -> bool:
    """Verify MP4/ISO-BMFF ``ftyp`` box magic bytes and known major brand."""
    if len(header) < 12:
        return False
    box_size = int.from_bytes(header[0:4], "big")
    if box_size != 0 and box_size < 16:
        return False
    if header[4:8] != b"ftyp":
        return False
    major_brand = header[8:12]
    if major_brand in _ALLOWED_MP4_BRANDS:
        return True
    return bool(re.fullmatch(rb"[A-Za-z0-9 _-]{4}", major_brand)) and major_brand in _ALLOWED_MP4_BRANDS


def _has_dangerous_double_extension(filename: str) -> bool:
    """Reject filenames containing executable/script extensions like ``selfie.jpg.php``."""
    parts = [p.strip().lower() for p in Path(filename).name.split(".") if p.strip()]
    if len(parts) <= 1:
        return False
    return any(part in _DANGEROUS_DOUBLE_EXTS for part in parts)


def _has_redos_pattern(pattern: str) -> bool:
    """Heuristically reject catastrophic backtracking (ReDoS) regex patterns."""
    if len(pattern) > 200:
        return True
    if _REDOS_NESTED_QUANTIFIER_RE.search(pattern) or _REDOS_REPEATED_QUANTIFIER_RE.search(pattern):
        return True
    for match in _REDOS_LARGE_BRACE_RE.finditer(pattern):
        lo = int(match.group(1))
        hi = int(match.group(2)) if match.group(2) else lo
        if lo > 50 or hi > 50:
            return True
    return False


def _confine_manifest_paths(payload: JobManifest, config: AppConfig) -> None:
    """Confine every filesystem path inside ``JobManifest`` to configured workspace/branding roots."""
    allowed_roots = _allowed_workspace_roots(config)
    branding_roots = allowed_roots + [config.assembly.branding.assets_dir.resolve()]

    _assert_path_confined(payload.source_path, allowed_roots)
    for opt_path in (
        payload.vocals_path,
        payload.accompaniment_path,
        payload.transcript_path,
        payload.tracking_data_path,
        payload.audio_source_path,
    ):
        if opt_path is not None:
            _assert_path_confined(opt_path, allowed_roots)
    if payload.publish_report_path and payload.publish_report_path.strip():
        _assert_path_confined(Path(payload.publish_report_path.strip()), allowed_roots)

    for exp_val in payload.exports.values():
        if isinstance(exp_val, list):
            for p in exp_val:
                _assert_path_confined(p, allowed_roots)
        elif exp_val is not None:
            _assert_path_confined(exp_val, allowed_roots)

    for sec in payload.downloaded_sections:
        _assert_path_confined(sec.file_path, allowed_roots)

    for src in payload.extra_sources:
        for p in (src.local_path, src.audio_source_path, src.transcript_path):
            if p is not None:
                _assert_path_confined(p, allowed_roots)
        for sec in src.downloaded_sections:
            _assert_path_confined(sec.file_path, allowed_roots)

    for clip in payload.clips:
        for p in (
            clip.subtitles_path,
            clip.rendered_path,
            clip.enhanced_path,
            clip.clip_source_path,
            clip.clip_vocals_path,
            clip.clip_accompaniment_path,
        ):
            if p is not None:
                _assert_path_confined(p, allowed_roots)
        for ml_path in clip.multilang_subtitles.values():
            if ml_path and ml_path.strip():
                _assert_path_confined(Path(ml_path.strip()), allowed_roots)
        if clip.watermark is not None and clip.watermark.image_path is not None:
            _assert_path_confined(clip.watermark.image_path, branding_roots)
        if clip.outro is not None and clip.outro.video_path is not None:
            _assert_path_confined(clip.outro.video_path, branding_roots)

    if payload.compilation is not None:
        for p in (payload.compilation.output_path, payload.compilation.subtitle_path):
            if p is not None:
                _assert_path_confined(p, allowed_roots)
        for seg in payload.compilation.segments:
            for p in (seg.clip_source_path, seg.vocals_path, seg.accompaniment_path, seg.transcript_path):
                if p is not None:
                    _assert_path_confined(p, allowed_roots)
        if payload.compilation.watermark is not None and payload.compilation.watermark.image_path is not None:
            _assert_path_confined(payload.compilation.watermark.image_path, branding_roots)
        if payload.compilation.outro is not None and payload.compilation.outro.video_path is not None:
            _assert_path_confined(payload.compilation.outro.video_path, branding_roots)


class _SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def _prune(self, bucket: deque[float], cutoff: float) -> None:
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def is_limited(self, key: str, limit: int, window_sec: float) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            bucket = self._buckets.get(key)
            if not bucket:
                return False, 0
            self._prune(bucket, cutoff)
            if len(bucket) >= limit:
                retry_after = max(1, int(math.ceil(bucket[0] + window_sec - now)))
                return True, retry_after
            return False, 0

    def record(self, key: str, window_sec: float) -> None:
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            self._prune(bucket, cutoff)
            bucket.append(now)

    def check_and_record(self, key: str, limit: int, window_sec: float) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            self._prune(bucket, cutoff)
            if len(bucket) >= limit:
                retry_after = max(1, int(math.ceil(bucket[0] + window_sec - now)))
                return False, retry_after
            bucket.append(now)
            return True, 0


def _resolve_job_section_file(config: AppConfig, job_id: str, rel_path: str) -> tuple[Path, str]:
    """Safely resolve a file inside ``work_dir/<job_id>/sections/`` preventing traversal."""
    safe_id = _validate_job_id(job_id)
    cleaned = rel_path.replace("\\", "/")
    if (
        not cleaned
        or "\x00" in cleaned
        or cleaned.startswith("/")
        or ":" in cleaned
        or Path(cleaned).is_absolute()
    ):
        raise HTTPException(status_code=400, detail=f"Invalid section path '{rel_path}'.")

    parts = [part for part in cleaned.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise HTTPException(status_code=400, detail=f"Invalid section path '{rel_path}'.")

    sections_root = (config.paths.work_dir / safe_id / "sections").resolve()
    _assert_path_confined(sections_root, _allowed_workspace_roots(config))
    candidate = _assert_path_confined(sections_root.joinpath(*parts), [sections_root])
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Section file '{rel_path}' not found.")

    media_type = _MEDIA_TYPE_MAP.get(candidate.suffix.lower(), "application/octet-stream")
    return candidate, media_type


def _resolve_manifest_media(
    manifest: JobManifest,
    asset_key: str,
    *,
    config: AppConfig | None = None,
) -> tuple[Path, str]:
    """Resolve only manifest-registered assets confined to configured workspace directories."""
    if "\x00" in asset_key or ".." in asset_key.replace("\\", "/").split("/"):
        raise HTTPException(status_code=400, detail=f"Invalid media asset key '{asset_key}'.")

    if asset_key.startswith("sections/"):
        if config is None:
            raise HTTPException(status_code=404, detail=f"Unknown media asset key '{asset_key}'.")
        return _resolve_job_section_file(
            config,
            manifest.job_id,
            asset_key.removeprefix("sections/"),
        )

    target: Path | None = None
    if asset_key == "source":
        target = manifest.source_path
    elif asset_key == "vocals":
        target = manifest.vocals_path
    elif asset_key == "accompaniment":
        target = manifest.accompaniment_path
    elif asset_key == "compilation":
        comp = manifest.exports.get("compilation")
        cand_comp: Path | None = None
        if isinstance(comp, Path):
            cand_comp = comp
        elif isinstance(comp, str) and comp.strip():
            cand_comp = Path(comp.strip())
        if cand_comp is not None and cand_comp.is_file():
            target = cand_comp
        elif manifest.compilation is not None and manifest.compilation.output_path is not None:
            target = manifest.compilation.output_path
    elif asset_key.startswith("web_mp4:"):
        idx_raw = asset_key.removeprefix("web_mp4:")
        web_items = manifest.exports.get("web_mp4")
        if isinstance(web_items, Path):
            web_list = [web_items]
        elif isinstance(web_items, list):
            web_list = [Path(item) for item in web_items]
        else:
            web_list = []
        if idx_raw.isdigit():
            idx = int(idx_raw)
            if 0 <= idx < len(web_list):
                target = web_list[idx]
    elif asset_key == "compilation_subtitles":
        if manifest.compilation is not None and manifest.compilation.subtitle_path is not None:
            target = manifest.compilation.subtitle_path
    elif asset_key == "kdenlive":
        exp = manifest.exports.get("kdenlive")
        if isinstance(exp, Path):
            target = exp
        elif config is not None:
            target = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}.kdenlive"
    elif asset_key == "shotcut":
        exp = manifest.exports.get("shotcut")
        if isinstance(exp, Path):
            target = exp
        elif config is not None:
            target = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}.mlt"
    elif asset_key == "fcpxml":
        exp = manifest.exports.get("fcpxml")
        if isinstance(exp, Path):
            target = exp
        elif config is not None:
            target = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}.fcpxml"
    elif asset_key == "otio":
        exp = manifest.exports.get("otio")
        if isinstance(exp, Path):
            target = exp
        elif config is not None:
            target = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}.otio"
    elif asset_key == "premiere_xml":
        exp = manifest.exports.get("premiere_xml")
        if isinstance(exp, Path):
            target = exp
        elif config is not None:
            target = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}_premiere.xml"
    elif asset_key == "timeline_ass":
        if config is not None:
            target = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}_timeline.ass"
    elif asset_key == "timeline_srt":
        if config is not None:
            target = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}_timeline.srt"
    elif asset_key.startswith("clip:"):
        clip_id = asset_key.removeprefix("clip:")
        clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
        target = clip.rendered_path if clip else None
    elif asset_key.startswith("clip_source:"):
        clip_id = asset_key.removeprefix("clip_source:")
        clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
        target = (clip.clip_source_path or manifest.source_path) if clip else None
    elif asset_key.startswith("clip_vocals:"):
        clip_id = asset_key.removeprefix("clip_vocals:")
        clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
        target = (clip.clip_vocals_path or manifest.vocals_path) if clip else None
    elif asset_key.startswith("clip_accompaniment:"):
        clip_id = asset_key.removeprefix("clip_accompaniment:")
        clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
        target = (clip.clip_accompaniment_path or manifest.accompaniment_path) if clip else None
    elif asset_key.startswith("section:"):
        section_id = asset_key.removeprefix("section:")
        sec = next((s for s in manifest.downloaded_sections if s.section_id == section_id), None)
        target = sec.file_path if sec else None
    elif asset_key.startswith("enhanced:"):
        clip_id = asset_key.removeprefix("enhanced:")
        clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
        target = clip.enhanced_path if clip else None
    elif asset_key.startswith("subtitles:"):
        clip_id = asset_key.removeprefix("subtitles:")
        clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
        target = clip.subtitles_path if clip else None
    elif asset_key.startswith("multilang_subtitles:"):
        rest = asset_key.removeprefix("multilang_subtitles:")
        if ":" in rest:
            clip_id, lang = rest.rsplit(":", 1)
            clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
            if clip is not None and lang in clip.multilang_subtitles:
                target = Path(clip.multilang_subtitles[lang])
    else:
        raise HTTPException(status_code=404, detail=f"Unknown media asset key '{asset_key}'.")

    if target is None:
        raise HTTPException(status_code=404, detail=f"Media asset '{asset_key}' not available on disk.")

    if config is not None:
        target = _assert_path_confined(target, _allowed_workspace_roots(config))

    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Media asset '{asset_key}' not available on disk.")

    media_type = _MEDIA_TYPE_MAP.get(target.suffix.lower(), "application/octet-stream")
    return target, media_type


def _build_media_urls(
    manifest: JobManifest,
    *,
    config: AppConfig | None = None,
    media_secret: str | None = None,
) -> dict[str, str]:
    base = f"/api/jobs/{quote(manifest.job_id, safe='')}/media"
    urls: dict[str, str] = {}
    if manifest.source_path.is_file():
        urls["source"] = f"{base}/source"
    if manifest.vocals_path is not None and manifest.vocals_path.is_file():
        urls["vocals"] = f"{base}/vocals"
    if manifest.accompaniment_path is not None and manifest.accompaniment_path.is_file():
        urls["accompaniment"] = f"{base}/accompaniment"
    comp = manifest.exports.get("compilation")
    comp_path: Path | None = None
    if isinstance(comp, Path) and comp.is_file():
        comp_path = comp
    elif isinstance(comp, str) and comp.strip() and Path(comp.strip()).is_file():
        comp_path = Path(comp.strip())
    elif manifest.compilation is not None and manifest.compilation.output_path is not None:
        comp_path = manifest.compilation.output_path
    if comp_path is not None and comp_path.is_file():
        urls["compilation"] = f"{base}/compilation"

    web_items = manifest.exports.get("web_mp4")
    if isinstance(web_items, Path):
        web_list = [web_items]
    elif isinstance(web_items, list):
        web_list = [Path(item) for item in web_items]
    else:
        web_list = []
    for idx, w_path in enumerate(web_list):
        if w_path.is_file():
            urls[f"web_mp4:{idx}"] = f"{base}/{quote(f'web_mp4:{idx}', safe='')}"

    if (
        manifest.compilation is not None
        and manifest.compilation.subtitle_path is not None
        and manifest.compilation.subtitle_path.is_file()
    ):
        urls["compilation_subtitles"] = f"{base}/compilation_subtitles"

    kdenlive_path = manifest.exports.get("kdenlive")
    if not isinstance(kdenlive_path, Path) and config is not None:
        kdenlive_path = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}.kdenlive"
    if isinstance(kdenlive_path, Path) and kdenlive_path.is_file():
        urls["kdenlive"] = f"{base}/kdenlive"

    shotcut_path = manifest.exports.get("shotcut")
    if not isinstance(shotcut_path, Path) and config is not None:
        shotcut_path = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}.mlt"
    if isinstance(shotcut_path, Path) and shotcut_path.is_file():
        urls["shotcut"] = f"{base}/shotcut"

    fcpxml_path = manifest.exports.get("fcpxml")
    if not isinstance(fcpxml_path, Path) and config is not None:
        fcpxml_path = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}.fcpxml"
    if isinstance(fcpxml_path, Path) and fcpxml_path.is_file():
        urls["fcpxml"] = f"{base}/fcpxml"

    otio_path = manifest.exports.get("otio")
    if not isinstance(otio_path, Path) and config is not None:
        otio_path = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}.otio"
    if isinstance(otio_path, Path) and otio_path.is_file():
        urls["otio"] = f"{base}/otio"

    premiere_path = manifest.exports.get("premiere_xml")
    if not isinstance(premiere_path, Path) and config is not None:
        premiere_path = (
            config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}_premiere.xml"
        )
    if isinstance(premiere_path, Path) and premiere_path.is_file():
        urls["premiere_xml"] = f"{base}/premiere_xml"

    if config is not None:
        tl_ass = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}_timeline.ass"
        if tl_ass.is_file():
            urls["timeline_ass"] = f"{base}/timeline_ass"
        tl_srt = config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}_timeline.srt"
        if tl_srt.is_file():
            urls["timeline_srt"] = f"{base}/timeline_srt"

    for sec in manifest.downloaded_sections:
        if sec.file_path.is_file():
            urls[f"section:{sec.section_id}"] = f"{base}/{quote(f'section:{sec.section_id}', safe='')}"

    for clip in manifest.clips:
        clip_src = clip.clip_source_path or manifest.source_path
        if clip_src.is_file():
            urls[f"clip_source:{clip.clip_id}"] = f"{base}/{quote(f'clip_source:{clip.clip_id}', safe='')}"
        clip_voc = clip.clip_vocals_path or manifest.vocals_path
        if clip_voc is not None and clip_voc.is_file():
            urls[f"clip_vocals:{clip.clip_id}"] = f"{base}/{quote(f'clip_vocals:{clip.clip_id}', safe='')}"
        clip_acc = clip.clip_accompaniment_path or manifest.accompaniment_path
        if clip_acc is not None and clip_acc.is_file():
            urls[f"clip_accompaniment:{clip.clip_id}"] = (
                f"{base}/{quote(f'clip_accompaniment:{clip.clip_id}', safe='')}"
            )
        if clip.rendered_path is not None and clip.rendered_path.is_file():
            urls[f"clip:{clip.clip_id}"] = f"{base}/{quote(f'clip:{clip.clip_id}', safe='')}"
        if clip.enhanced_path is not None and clip.enhanced_path.is_file():
            urls[f"enhanced:{clip.clip_id}"] = f"{base}/{quote(f'enhanced:{clip.clip_id}', safe='')}"
        if clip.subtitles_path is not None and clip.subtitles_path.is_file():
            urls[f"subtitles:{clip.clip_id}"] = f"{base}/{quote(f'subtitles:{clip.clip_id}', safe='')}"
        for lang, lang_path_str in clip.multilang_subtitles.items():
            if lang_path_str and Path(lang_path_str).is_file():
                key = f"multilang_subtitles:{clip.clip_id}:{lang}"
                urls[key] = f"{base}/{quote(key, safe='')}"
    if media_secret:
        return {k: _sign_media_url(v, media_secret) for k, v in urls.items()}
    return urls


def _apply_caption_style_overrides(
    config: AppConfig,
    overrides: CaptionStyleOverridePayload | None,
) -> None:
    """Apply visual caption typography, color, and safe-zone overrides onto `config`."""
    if overrides is None:
        return
    cap_cfg = config.assembly.captions
    if overrides.font_name is not None and overrides.font_name.strip():
        cap_cfg.font_name = overrides.font_name.strip()
    if overrides.fonts_dir is not None:
        cleaned_dir = overrides.fonts_dir.strip()
        if cleaned_dir:
            allowed_font_roots = _allowed_workspace_roots(config) + [
                Path("./bin/fonts").resolve(),
                Path("./data/fonts").resolve(),
                config.assembly.branding.assets_dir.resolve(),
            ]
            cap_cfg.fonts_dir = _assert_path_confined(Path(cleaned_dir), allowed_font_roots)
        else:
            cap_cfg.fonts_dir = None
    if overrides.font_size is not None:
        cap_cfg.font_size = float(overrides.font_size)
    if overrides.outline is not None:
        cap_cfg.outline = float(overrides.outline)
    if overrides.shadow is not None:
        cap_cfg.shadow = float(overrides.shadow)
    if overrides.uppercase is not None:
        cap_cfg.uppercase = bool(overrides.uppercase)
    if overrides.active_word_color is not None:
        cleaned_color = overrides.active_word_color.strip()
        cap_cfg.active_word_color = cleaned_color if cleaned_color else None
    if overrides.active_word_scale_y is not None:
        cap_cfg.active_word_scale_y = int(overrides.active_word_scale_y)
    if overrides.anchor_mode is not None:
        cap_cfg.anchor_mode = overrides.anchor_mode


def _resolve_override_asset_path(
    raw_val: str,
    assets_dir: Path,
    *,
    allowed_roots: Sequence[Path] | None = None,
) -> Path:
    cleaned = raw_val.strip()
    cand = Path(cleaned)
    if not cand.is_absolute() and "/" not in cleaned and "\\" not in cleaned:
        in_assets = assets_dir / cleaned
        if in_assets.exists() or assets_dir.exists():
            cand = in_assets
    roots = list(allowed_roots) if allowed_roots is not None else [assets_dir.resolve()]
    if assets_dir.resolve() not in roots:
        roots.append(assets_dir.resolve())
    return _assert_path_confined(cand, roots)


def _merge_watermark_config(
    base: WatermarkConfig,
    override: WatermarkOverridePayload | None,
    *,
    assets_dir: Path,
    allowed_roots: Sequence[Path] | None = None,
) -> WatermarkConfig:
    if override is None:
        return base.model_copy()
    updates: dict[str, Any] = {}
    if override.enabled is not None:
        updates["enabled"] = bool(override.enabled)
    if override.image_path is not None:
        if override.image_path.strip():
            updates["image_path"] = _resolve_override_asset_path(
                override.image_path,
                assets_dir,
                allowed_roots=allowed_roots,
            )
        else:
            updates["image_path"] = None
    if override.scale is not None:
        updates["scale"] = float(override.scale)
    if override.opacity is not None:
        updates["opacity"] = float(override.opacity)
    if override.offset_x is not None:
        updates["offset_x"] = int(override.offset_x)
    if override.offset_y is not None:
        updates["offset_y"] = int(override.offset_y)
    return base.model_copy(update=updates)


def _merge_outro_config(
    base: OutroConfig,
    override: OutroOverridePayload | None,
    *,
    assets_dir: Path,
    allowed_roots: Sequence[Path] | None = None,
) -> OutroConfig:
    if override is None:
        return base.model_copy()
    updates: dict[str, Any] = {}
    if override.enabled is not None:
        updates["enabled"] = bool(override.enabled)
    if override.video_path is not None:
        if override.video_path.strip():
            updates["video_path"] = _resolve_override_asset_path(
                override.video_path,
                assets_dir,
                allowed_roots=allowed_roots,
            )
        else:
            updates["video_path"] = None
    if override.scale is not None:
        updates["scale"] = float(override.scale)
    if override.opacity is not None:
        updates["opacity"] = float(override.opacity)
    return base.model_copy(update=updates)


def _apply_branding_overrides(
    config: AppConfig,
    watermark: WatermarkOverridePayload | None,
    outro: OutroOverridePayload | None,
) -> None:
    """Apply optional watermark & outro overrides onto `config.assembly.branding`."""
    brand = config.assembly.branding
    roots = _allowed_workspace_roots(config) + [brand.assets_dir.resolve()]
    if watermark is not None:
        brand.watermark = _merge_watermark_config(
            brand.watermark,
            watermark,
            assets_dir=brand.assets_dir,
            allowed_roots=roots,
        )
    if outro is not None:
        brand.outro = _merge_outro_config(
            brand.outro,
            outro,
            assets_dir=brand.assets_dir,
            allowed_roots=roots,
        )


def _validate_lexicon_name(raw_name: str) -> str:
    """Validate and normalize a preset lexicon name into a safe filename stem."""
    cleaned = (raw_name or "").strip()
    if cleaned.lower().endswith(".json"):
        cleaned = cleaned[:-5]
    try:
        stem = _validate_safe_identifier(cleaned, "lexicon_name")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", stem):
            raise ValueError("invalid characters")
        return stem
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid lexicon name '{raw_name}'.") from exc


def _load_lexicon_entry(lex_path: Path) -> dict[str, Any] | None:
    """Load and summarize a JSON supercut lexicon preset safely."""
    try:
        raw = json.loads(lex_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or lex_path.stem).strip() or lex_path.stem
    language = str(raw.get("language") or "auto").strip() or "auto"
    patterns = [str(p).strip() for p in (raw.get("patterns") or []) if str(p).strip()]
    regex = [str(r).strip() for r in (raw.get("regex") or []) if str(r).strip()]
    return {
        "name": name,
        "filename": lex_path.name,
        "path": str(lex_path),
        "language": language,
        "patterns": patterns,
        "regex": regex,
        "pattern_count": len(patterns),
        "regex_count": len(regex),
    }


def _deep_merge_dict(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in patch.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dict(merged[key], val)
        else:
            merged[key] = val
    return merged


def _extract_font_family_name(font_file: Path) -> str:
    """Read font family name via fontTools if available, falling back to cleaned filename stem."""
    try:
        from fontTools.ttLib import TTFont

        with TTFont(str(font_file), fontNumber=0) as tt:
            name_table = tt.get("name")
            if name_table is not None:
                for name_id in (16, 1):
                    for record in name_table.names:
                        if record.nameID == name_id:
                            decoded = record.toUnicode().strip()
                            if decoded:
                                return decoded
    except Exception:
        pass
    return re.sub(r"[_-]+", " ", font_file.stem).strip() or font_file.stem


def _scan_fonts_directory(fonts_dir: Path | None) -> list[dict[str, str]]:
    if fonts_dir is None or not fonts_dir.is_dir():
        return []
    found: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for ext in ("*.ttf", "*.otf", "*.ttc", "*.TTF", "*.OTF"):
        for font_path in sorted(fonts_dir.glob(ext)):
            if not font_path.is_file():
                continue
            family = _extract_font_family_name(font_path)
            if family.lower() in seen_names:
                continue
            seen_names.add(family.lower())
            found.append(
                {
                    "family": family,
                    "filename": font_path.name,
                    "path": str(font_path),
                }
            )
    return found


def _clip_local_words(
    clip: Any,
    transcript_doc: TranscriptDocument | None,
) -> list[WordTimestamp]:
    """Return transcript words overlapping `clip`, handling Two-Pass section offsets."""
    if transcript_doc is None:
        return []
    all_words = transcript_doc.words or [
        w for seg in transcript_doc.segments for w in seg.words
    ]
    if not all_words:
        return []

    local = [
        w
        for w in all_words
        if w.end > clip.start_sec + 1e-6 and w.start < clip.end_sec - 1e-6
    ]
    if local:
        return local

    if clip.section_offset_sec > 0.0:
        off = float(clip.section_offset_sec)
        vod_s = off + clip.start_sec
        vod_e = off + clip.end_sec
        rebased: list[WordTimestamp] = []
        for w in all_words:
            if w.end <= vod_s + 1e-6 or w.start >= vod_e - 1e-6:
                continue
            ws = round(max(0.0, w.start - off), 3)
            we = round(max(ws, w.end - off), 3)
            rebased.append(w.model_copy(update={"start": ws, "end": we}))
        return rebased
    return []


def _clamp_edit_segments(
    segments: Sequence[EditSegment],
    start_sec: float,
    end_sec: float,
) -> list[EditSegment]:
    """Clamp or drop `edit_segments` so all remaining intervals lie strictly inside `[start_sec, end_sec]`."""
    clamped: list[EditSegment] = []
    for seg in segments:
        s = round(max(float(start_sec), float(seg.start_sec)), 3)
        e = round(min(float(end_sec), float(seg.end_sec)), 3)
        if e > s:
            clamped.append(EditSegment(start_sec=s, end_sec=e))
    return clamped


def _load_transcript_for_job(
    manifest: JobManifest,
    *,
    config: AppConfig | None = None,
) -> TranscriptDocument | None:
    if manifest.transcript_path is None:
        return None
    target = (
        _assert_path_confined(manifest.transcript_path, _allowed_workspace_roots(config))
        if config is not None
        else manifest.transcript_path
    )
    if target.is_file():
        try:
            return TranscriptDocument.load(target)
        except (OSError, ValueError, ValidationError) as exc:
            logger.warning("Failed to load transcript '%s': %s", target, exc)
    return None


def _load_tracking_for_job(
    manifest: JobManifest,
    *,
    config: AppConfig | None = None,
) -> TrackingDocument | None:
    if manifest.tracking_data_path is None:
        return None
    target = (
        _assert_path_confined(manifest.tracking_data_path, _allowed_workspace_roots(config))
        if config is not None
        else manifest.tracking_data_path
    )
    if target.is_file():
        try:
            return TrackingDocument.load(target)
        except (OSError, ValueError, ValidationError) as exc:
            logger.warning("Failed to load tracking '%s': %s", target, exc)
    return None


def _module_installed(module_name: str) -> bool:
    parts = module_name.split(".")
    for idx in range(1, len(parts) + 1):
        if importlib.util.find_spec(".".join(parts[:idx])) is None:
            return False
    return True


def _check_executable(executable: Path | str) -> bool:
    from audio.stem_cleaner import resolve_executable_path

    return resolve_executable_path(executable) is not None


def _render_bootstrap_html(opencut: FrontendResolution) -> str:
    variant_escaped = html.escape(opencut.variant)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>OmniClips Studio · OpenCut + Mediabunny Bridge</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; margin: 2rem; }}
    .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 1.25rem; max-width: 820px; }}
    code {{ background: #21262d; padding: 0.15rem 0.4rem; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>OmniClips Studio Web Timeline Bridge</h1>
    <p>Active frontend mode: <code>{variant_escaped}</code></p>
    <p>No static build was found under <code>./vendor/OpenCut</code> or <code>./vendor/opencut-classic</code>.
       Hydrate timelines from <code>GET /api/jobs/&lt;job_id&gt;/timeline</code> and export in-browser using
       <strong>Mediabunny</strong> (<code>Output</code>, <code>Mp4OutputFormat</code>, <code>BufferTarget</code>)
       to <code>POST /api/jobs/&lt;job_id&gt;/exports/client</code>.</p>
    <ul id="jobs"></ul>
  </div>
  <script type="module">
    const res = await fetch('/api/jobs');
    const jobs = await res.json();
    const list = document.getElementById('jobs');
    for (const j of jobs) {{
      const li = document.createElement('li');
      li.textContent = `${{j.job_id}} (${{j.status}}, ${{j.clip_count}} clips)`;
      list.appendChild(li);
    }}
  </script>
</body>
</html>
"""


def create_app(
    config: AppConfig | None = None,
    *,
    config_path: Path = Path("config.yaml"),
    api_token: str | None = None,
) -> FastAPI:
    """Create the FastAPI web bridge application serving OpenCut, React Studio, and Mediabunny clients."""
    if config is None:
        from orchestrator import load_config

        resolved_config = load_config(config_path)
    else:
        resolved_config = config

    omniclips_root_logger = logging.getLogger("omniclips")
    if omniclips_root_logger.level == logging.NOTSET or omniclips_root_logger.level > logging.INFO:
        omniclips_root_logger.setLevel(logging.INFO)

    opencut = resolve_opencut_frontend(resolved_config)
    mediabunny_dir = resolved_config.vendor_repos.mediabunny
    mediabunny_present = mediabunny_dir.is_dir() and any(mediabunny_dir.iterdir())
    task_store = _TaskStore()
    config_lock = threading.RLock()
    job_locks_guard = threading.Lock()
    job_locks: dict[str, threading.RLock] = {}

    def _job_lock(job_id: str) -> threading.RLock:
        key = job_id.lower() if os.name == "nt" else job_id
        with job_locks_guard:
            lock = job_locks.get(key)
            if lock is None:
                lock = threading.RLock()
                job_locks[key] = lock
            return lock

    obs_state: dict[str, Any] = {
        "listener": None,
        "running": False,
        "host": resolved_config.integrations.obs_websocket.host,
        "port": resolved_config.integrations.obs_websocket.port,
        "last_error": None,
        "recent_events": [],
    }
    obs_lock = threading.Lock()

    extra_origins = [
        o.strip()
        for o in os.environ.get("OMNICLIPS_CORS_ORIGINS", "").split(",")
        if o.strip()
    ]
    resolved_api_token = (
        api_token.strip()
        if api_token is not None and api_token.strip()
        else os.environ.get("OMNICLIPS_API_TOKEN", "").strip() or None
    )
    auth_fail_limiter = _SlidingWindowRateLimiter()
    heavy_api_limiter = _SlidingWindowRateLimiter()
    try:
        heavy_rate_limit = int(os.environ.get("OMNICLIPS_RATE_LIMIT_PER_MIN", "120"))
    except ValueError:
        heavy_rate_limit = 120

    trusted_proxies = {
        h.strip().lower()
        for h in os.environ.get("OMNICLIPS_TRUSTED_PROXIES", "").split(",")
        if h.strip()
    }

    def _extract_client_ip(request: Request) -> str:
        peer_host = request.client.host if request.client and request.client.host else ""
        peer_lower = peer_host.strip().lower()
        if _is_loopback_host(peer_lower) or peer_lower == "testclient" or peer_lower in trusted_proxies:
            cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
            if cf_ip:
                return cf_ip
            xff = (request.headers.get("x-forwarded-for") or "").strip()
            if xff:
                return xff.split(",", 1)[0].strip() or peer_host or "unknown"
        return peer_host or "unknown"

    def _is_remote_tunnel_request(request: Request) -> bool:
        if (request.headers.get("cf-connecting-ip") or "").strip():
            return True
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        if xff:
            first_hop = xff.split(",", 1)[0].strip()
            if first_hop and not _is_loopback_host(first_hop):
                return True
        for hdr in ("x-forwarded-host", "host"):
            raw_host = (request.headers.get(hdr) or "").strip().lower().split(":", 1)[0]
            if raw_host.endswith(_TUNNEL_HOST_SUFFIXES):
                return True
        return False

    def _is_non_loopback_origin(request: Request) -> bool:
        origin = (request.headers.get("origin") or "").strip()
        if not origin:
            return False
        parsed = urlparse(origin)
        host = (parsed.hostname or "").strip().lower()
        if not host or host == "testserver":
            return False
        return not _is_loopback_host(host)

    def _is_media_get_path(request: Request, path: str) -> bool:
        return request.method == "GET" and (
            "/media/" in path
            or "/sections/" in path
            or path.startswith("/api/branding/file/")
            or (path.startswith("/api/packs/") and path.endswith("/download"))
        )

    def _extract_presented_token(request: Request) -> str:
        auth_hdr = (request.headers.get("authorization") or "").strip()
        if auth_hdr.lower().startswith("bearer "):
            return auth_hdr[7:].strip()
        hdr_token = (request.headers.get("x-omniclips-token") or "").strip()
        if hdr_token:
            return hdr_token
        return ""

    def _is_heavy_post_path(path: str) -> bool:
        if path in {"/api/jobs/run", "/api/ingest/probe", "/api/discovery"}:
            return True
        return path.endswith(
            ("/rerender", "/translate", "/enhance", "/exports/client", "/exports/compilation")
        )

    app = FastAPI(title="OmniClips Studio Web Bridge", version="0.4.0")

    @app.middleware("http")
    async def _security_middleware(request: Request, call_next: Any) -> Any:
        path = request.url.path
        if request.method != "OPTIONS" and path.startswith("/api/") and path != "/api/health":
            client_ip = _extract_client_ip(request)
            if resolved_api_token is not None:
                limited, retry_after = auth_fail_limiter.is_limited(client_ip, 10, 60.0)
                if limited:
                    return JSONResponse(
                        status_code=429,
                        content={"detail": "Too many failed authentication attempts. Retry later."},
                        headers={"Retry-After": str(retry_after)},
                    )
                presented = _extract_presented_token(request)
                sig_valid = (
                    _is_media_get_path(request, path)
                    and _verify_media_signature(
                        path,
                        (request.query_params.get("exp") or "").strip(),
                        (request.query_params.get("sig") or "").strip(),
                        resolved_api_token,
                    )
                )
                if not sig_valid and (not presented or not hmac.compare_digest(presented, resolved_api_token)):
                    auth_fail_limiter.record(client_ip, 60.0)
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Valid OmniClips API token required."},
                    )
            else:
                if _is_remote_tunnel_request(request):
                    return JSONResponse(
                        status_code=401,
                        content={
                            "detail": "Remote tunnel access requires OMNICLIPS_API_TOKEN to be set on the backend."
                        },
                    )
                if _is_non_loopback_origin(request):
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Cross-origin API requests require OMNICLIPS_API_TOKEN."},
                    )

            if request.method == "POST" and heavy_rate_limit > 0 and _is_heavy_post_path(path):
                allowed, retry_after = heavy_api_limiter.check_and_record(
                    client_ip, heavy_rate_limit, 60.0
                )
                if not allowed:
                    return JSONResponse(
                        status_code=429,
                        content={"detail": "Rate limit exceeded for pipeline/media endpoints."},
                        headers={"Retry-After": str(retry_after)},
                    )

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com data:; img-src 'self' data: blob: https:; "
            "media-src 'self' blob: https: http://127.0.0.1:* http://localhost:*; "
            "connect-src 'self' https: http://127.0.0.1:* http://localhost:*; "
            "object-src 'none'; base-uri 'self'; frame-ancestors 'self'",
        )
        return response

    cors_origin_regex = (
        r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"
        if extra_origins
        else (
            (
                r"^https?://("
                r"localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+"
                r"|.*\.vercel\.app|.*\.trycloudflare\.com|.*\.ngrok-free\.app|.*\.ngrok\.io|.*\.ts\.net"
                r")(:\d+)?$"
            )
            if resolved_api_token is not None
            else r"^https?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)(:\d+)?$"
        )
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=extra_origins,
        allow_origin_regex=cors_origin_regex,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "opencut": opencut.model_dump(mode="json"),
            "mediabunny_vendor_present": mediabunny_present,
        }

    @app.get("/api/system/status")
    def system_status() -> dict[str, Any]:
        raw_dir = resolved_config.paths.raw_dir
        raw_files: list[dict[str, Any]] = []
        if raw_dir.is_dir():
            for entry in sorted(raw_dir.iterdir()):
                if entry.is_file() and entry.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov", ".wav", ".mp3"}:
                    raw_files.append(
                        {
                            "name": entry.name,
                            "path": str(entry),
                            "size_bytes": entry.stat().st_size,
                            "suggested_job_id": _derive_job_id_from_local_file(entry, resolved_config),
                        }
                    )

        binaries = {
            "ffmpeg": _check_executable(resolved_config.binaries.ffmpeg),
            "ffprobe": _check_executable(resolved_config.binaries.ffprobe),
            "yt_dlp": _check_executable(resolved_config.binaries.yt_dlp),
            "whisper_cpp": _check_executable(resolved_config.resolve_whisper_cpp_binary()),
            "deep_filter": _check_executable(resolved_config.resolve_deep_filter_binary()),
            "realesrgan": _check_executable(resolved_config.binaries.realesrgan_ncnn_vulkan),
            "rife_ncnn": _check_executable(resolved_config.binaries.rife_ncnn_vulkan),
            "node": _check_executable(resolved_config.binaries.node),
            "npx": _check_executable(resolved_config.binaries.npx),
        }
        venvs = {
            "demucs": _check_executable(resolved_config.resolve_demucs_python()),
            "whisper_stable": _check_executable(resolved_config.venvs.whisper_stable_python),
            "diarization": _check_executable(resolved_config.resolve_diarization_python()),
            "rife": _check_executable(resolved_config.venvs.rife_python),
        }
        models = {
            "whisper_cpp_model": resolved_config.resolve_whisper_cpp_model().is_file(),
            "whisper_cpp_vad": resolved_config.resolve_whisper_cpp_vad_model().is_file(),
            "yunet_onnx": resolved_config.vision.yunet_model_path.is_file(),
        }
        packages = {
            pkg: _module_installed(pkg)
            for pkg in ("av", "pysubs2", "cv2", "supervision", "norfair", "google.genai", "obsws_python")
        }
        with obs_lock:
            obs_running = bool(obs_state["running"])

        return {
            "binaries": binaries,
            "venvs": venvs,
            "models": models,
            "packages": packages,
            "raw_files": raw_files,
            "obs_running": obs_running,
            "active_tasks": [t.model_dump(mode="json") for t in task_store.list_all()[:10]],
        }

    @app.get("/api/fonts")
    def list_fonts(fonts_dir: str | None = Query(default=None)) -> dict[str, Any]:
        candidate_dir: Path | None = None
        if fonts_dir is not None and fonts_dir.strip():
            allowed_font_roots = _allowed_workspace_roots(resolved_config) + [
                Path("./bin/fonts").resolve(),
                Path("./data/fonts").resolve(),
                resolved_config.assembly.branding.assets_dir.resolve(),
            ]
            if resolved_config.assembly.captions.fonts_dir is not None:
                allowed_font_roots.append(resolved_config.assembly.captions.fonts_dir.resolve())
            candidate_dir = _assert_path_confined(Path(fonts_dir.strip()), allowed_font_roots)
        elif resolved_config.assembly.captions.fonts_dir is not None:
            candidate_dir = resolved_config.assembly.captions.fonts_dir
        else:
            for fallback_dir in (Path("./bin/fonts"), Path("./data/fonts")):
                if fallback_dir.is_dir():
                    candidate_dir = fallback_dir
                    break

        custom_fonts = _scan_fonts_directory(candidate_dir)
        custom_names = {item["family"] for item in custom_fonts}
        all_fonts = [item["family"] for item in custom_fonts] + [
            f for f in _DEFAULT_SYSTEM_FONTS if f not in custom_names
        ]
        active_font = resolved_config.assembly.captions.font_name
        if active_font and active_font not in all_fonts:
            all_fonts.insert(0, active_font)

        return {
            "fonts_dir": str(candidate_dir) if candidate_dir is not None else None,
            "custom_fonts": custom_fonts,
            "system_fonts": _DEFAULT_SYSTEM_FONTS,
            "all_fonts": all_fonts,
            "active_font": active_font,
        }

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        with config_lock:
            return resolved_config.model_dump(mode="json")

    @app.patch("/api/config")
    def patch_config(
        payload: dict[str, Any],
        persist: bool = Query(default=False),
    ) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="Config patch payload must be an object.")
        protected_sections = {"paths", "binaries", "venvs", "vendor_repos"}
        blocked = [k for k in payload if k in protected_sections]
        if blocked:
            raise HTTPException(
                status_code=403,
                detail=(
                    f"Modifying host-privilege config sections ({', '.join(sorted(blocked))}) "
                    "is blocked over the web API; edit config.yaml locally instead."
                ),
            )

        blocked_nested_paths: tuple[tuple[str, ...], ...] = (
            ("audio", "vocab_overrides_path"),
            ("audio", "whisper_cpp", "binary_path"),
            ("audio", "whisper_cpp", "model_path"),
            ("audio", "whisper_cpp", "vad_model_path"),
            ("audio", "demucs", "python_bin"),
            ("audio", "deepfilternet", "binary_path"),
            ("audio", "diarization", "python_bin"),
            ("audio", "diarization", "hf_token_env"),
            ("vision", "yunet_model_path"),
            ("scoreboard", "csv_path"),
            ("creator_taste", "profile_path"),
            ("creator_taste", "edits_log_path"),
            ("packs", "packs_dir"),
            ("packs", "builtin_dir"),
            ("supercut", "lexicon_dir"),
            ("assembly", "branding", "assets_dir"),
            ("assembly", "captions", "multilang", "glossary_path"),
            ("integrations", "gemini", "api_key_env"),
            ("integrations", "pyannote", "hf_token_env"),
            ("integrations", "obs_websocket", "password_env"),
            ("integrations", "obs_websocket", "host"),
            ("integrations", "opencut_mount_path"),
            ("llm", "api_key_env"),
        )
        for key_path in blocked_nested_paths:
            cursor: Any = payload
            matched = True
            for part in key_path:
                if isinstance(cursor, dict) and part in cursor:
                    cursor = cursor[part]
                else:
                    matched = False
                    break
            if matched:
                dotted = ".".join(key_path)
                raise HTTPException(
                    status_code=403,
                    detail=f"Modifying {dotted} is blocked over the web API; edit config.yaml locally instead.",
                )

        with config_lock:
            llm_patch = payload.get("llm")
            if isinstance(llm_patch, dict) and "base_url" in llm_patch:
                raw_base_url = llm_patch.get("base_url")
                if raw_base_url is not None and str(raw_base_url).strip():
                    cleaned_base = str(raw_base_url).strip()
                    current_base = (resolved_config.llm.base_url or "").strip()
                    if cleaned_base != current_base:
                        parsed_base = urlparse(cleaned_base)
                        if parsed_base.scheme.lower() not in {"http", "https"} or not _is_loopback_host(
                            parsed_base.hostname
                        ):
                            raise HTTPException(
                                status_code=403,
                                detail=(
                                    "Setting external llm.base_url over the web API is blocked to prevent "
                                    "API key exfiltration; edit config.yaml locally instead."
                                ),
                            )

            assembly_patch = payload.get("assembly")
            if isinstance(assembly_patch, dict):
                captions_patch = assembly_patch.get("captions")
                if isinstance(captions_patch, dict) and captions_patch.get("fonts_dir"):
                    allowed_font_roots = _allowed_workspace_roots(resolved_config) + [
                        Path("./bin/fonts").resolve(),
                        Path("./data/fonts").resolve(),
                        resolved_config.assembly.branding.assets_dir.resolve(),
                    ]
                    _assert_path_confined(Path(str(captions_patch["fonts_dir"]).strip()), allowed_font_roots)

                branding_patch = assembly_patch.get("branding")
                if isinstance(branding_patch, dict):
                    branding_roots = _allowed_workspace_roots(resolved_config) + [
                        resolved_config.assembly.branding.assets_dir.resolve()
                    ]
                    wm_patch = branding_patch.get("watermark")
                    if isinstance(wm_patch, dict) and wm_patch.get("image_path"):
                        _resolve_override_asset_path(
                            str(wm_patch["image_path"]),
                            resolved_config.assembly.branding.assets_dir,
                            allowed_roots=branding_roots,
                        )
                    outro_patch = branding_patch.get("outro")
                    if isinstance(outro_patch, dict) and outro_patch.get("video_path"):
                        _resolve_override_asset_path(
                            str(outro_patch["video_path"]),
                            resolved_config.assembly.branding.assets_dir,
                            allowed_roots=branding_roots,
                        )

            current_dict = resolved_config.model_dump(mode="python")
            merged = _deep_merge_dict(current_dict, payload)
            try:
                validated = AppConfig.model_validate(merged)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            if persist:
                if not config_path.is_file():
                    raise HTTPException(
                        status_code=404,
                        detail=f"Cannot persist config: '{config_path}' not found.",
                    )
                yaml_payload = yaml.safe_dump(
                    normalize_paths_for_yaml(validated.model_dump(mode="json")),
                    sort_keys=False,
                )
                try:
                    _atomic_write_text(config_path, yaml_payload)
                except OSError as exc:
                    raise HTTPException(status_code=500, detail=f"Failed to persist config: {exc}") from exc

            for field_name in AppConfig.model_fields:
                setattr(resolved_config, field_name, getattr(validated, field_name))
            return validated.model_dump(mode="json")

    @app.get("/api/vocab")
    def get_vocab() -> dict[str, str]:
        vocab_path = resolved_config.audio.vocab_overrides_path
        if not vocab_path.is_file():
            return {}
        try:
            raw = json.loads(vocab_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid vocab_overrides JSON: {exc}") from exc
        if not isinstance(raw, dict):
            return {}
        return {str(k): str(v) for k, v in raw.items()}

    @app.put("/api/vocab")
    def put_vocab(payload: dict[str, str]) -> dict[str, str]:
        vocab_path = resolved_config.audio.vocab_overrides_path
        cleaned = {
            str(k).strip(): str(v).strip()
            for k, v in payload.items()
            if str(k).strip() and str(v).strip()
        }
        _atomic_write_text(vocab_path, json.dumps(cleaned, indent=2, ensure_ascii=False))
        return cleaned

    @app.get("/api/lexicons")
    def list_lexicons() -> dict[str, Any]:
        lex_dir = resolved_config.supercut.lexicon_dir
        entries: list[dict[str, Any]] = []
        if lex_dir.is_dir():
            for cand in sorted(lex_dir.glob("*.json")):
                if not cand.is_file():
                    continue
                entry = _load_lexicon_entry(cand)
                if entry is not None:
                    entries.append(entry)
        return {
            "lexicon_dir": str(lex_dir),
            "lexicons": entries,
        }

    @app.post("/api/lexicons/{name}")
    def save_lexicon(name: str, payload: LexiconSavePayload) -> dict[str, Any]:
        safe_name = _validate_lexicon_name(name)
        if len(payload.patterns) > 200 or len(payload.regex) > 100:
            raise HTTPException(
                status_code=422,
                detail="Lexicon exceeds maximum allowed patterns (200) or regex rules (100).",
            )
        dedup_patterns: list[str] = []
        seen_pat: set[str] = set()
        for raw_pat in payload.patterns:
            tok = " ".join(str(raw_pat).strip().split())
            if tok and tok.lower() not in seen_pat:
                seen_pat.add(tok.lower())
                dedup_patterns.append(tok)

        dedup_regex: list[str] = []
        seen_rx: set[str] = set()
        for raw_rx in payload.regex:
            rx = str(raw_rx).strip()
            if not rx or rx in seen_rx:
                continue
            if _has_redos_pattern(rx):
                raise HTTPException(
                    status_code=422,
                    detail=f"Unsafe or overly complex regex pattern rejected: '{rx[:64]}'",
                )
            try:
                re.compile(rx, flags=re.IGNORECASE | re.UNICODE)
            except re.error as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid regex pattern '{rx}': {exc}",
                ) from exc
            seen_rx.add(rx)
            dedup_regex.append(rx)

        if not dedup_patterns and not dedup_regex:
            raise HTTPException(
                status_code=422,
                detail="Provide at least one non-empty keyword pattern or regex.",
            )

        lex_dir = resolved_config.supercut.lexicon_dir.resolve()
        lex_dir.mkdir(parents=True, exist_ok=True)
        target = _assert_path_confined(lex_dir / f"{safe_name}.json", [lex_dir])
        doc = {
            "name": safe_name,
            "language": (payload.language or "auto").strip() or "auto",
            "patterns": dedup_patterns,
            "regex": dedup_regex,
        }
        target.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        entry = _load_lexicon_entry(target)
        assert entry is not None
        return {**entry, "saved": True}

    @app.get("/api/branding/assets")
    def list_branding_assets() -> dict[str, Any]:
        from assembly.branding import (
            IMAGE_BRANDING_EXTENSIONS,
            VIDEO_BRANDING_EXTENSIONS,
        )

        brand_cfg = resolved_config.assembly.branding
        assets_dir = brand_cfg.assets_dir
        watermarks: list[dict[str, Any]] = []
        outros: list[dict[str, Any]] = []
        if assets_dir.is_dir():
            for entry in sorted(assets_dir.iterdir()):
                if not entry.is_file():
                    continue
                suffix = entry.suffix.lower()
                item = {
                    "name": entry.name,
                    "path": str(entry),
                    "url": _sign_media_url(
                        f"/api/branding/file/{quote(entry.name, safe='')}",
                        resolved_api_token,
                    ),
                    "size_bytes": entry.stat().st_size,
                }
                if suffix in IMAGE_BRANDING_EXTENSIONS:
                    watermarks.append(item)
                elif suffix in VIDEO_BRANDING_EXTENSIONS:
                    outros.append(item)
        return {
            "assets_dir": str(assets_dir),
            "watermarks": watermarks,
            "outros": outros,
            "default_watermark": brand_cfg.watermark.model_dump(mode="json"),
            "default_outro": brand_cfg.outro.model_dump(mode="json"),
        }

    @app.get("/api/branding/file/{filename:path}")
    def get_branding_file(filename: str) -> FileResponse:
        cleaned = filename.replace("\\", "/")
        if (
            not cleaned
            or "\x00" in cleaned
            or cleaned.startswith("/")
            or ":" in cleaned
            or Path(cleaned).is_absolute()
        ):
            raise HTTPException(status_code=400, detail=f"Invalid branding filename '{filename}'.")
        parts = [part for part in cleaned.split("/") if part not in ("", ".")]
        if not parts or any(part == ".." for part in parts):
            raise HTTPException(status_code=400, detail=f"Invalid branding filename '{filename}'.")

        assets_root = resolved_config.assembly.branding.assets_dir.resolve()
        candidate = _assert_path_confined(assets_root.joinpath(*parts), [assets_root])
        if candidate.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".webm", ".mkv"}:
            raise HTTPException(status_code=403, detail=f"Unsupported branding asset extension '{candidate.suffix}'.")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail=f"Branding asset '{filename}' not found.")
        media_type = _MEDIA_TYPE_MAP.get(candidate.suffix.lower(), "application/octet-stream")
        return FileResponse(path=candidate, media_type=media_type, filename=candidate.name)

    @app.post("/api/ingest/probe")
    def probe_vod(payload: ProbeVodPayload) -> dict[str, Any]:
        from ingest.ytdlp_fetcher import YtdlpError, YtdlpFetcher
        from orchestrator import derive_job_id_from_url
        from vision.highlight_finder import extract_heatmap_sections

        safe_url = _validate_http_url(payload.url, field_name="url", block_private_hosts=True)
        fetcher = YtdlpFetcher(resolved_config)
        try:
            meta = fetcher.probe_vod_metadata(safe_url)
        except (YtdlpError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        windows = extract_heatmap_sections(meta.heatmap, meta.duration_sec, resolved_config.ingest)
        in_archive = fetcher.is_in_archive(meta.extractor, meta.video_id)
        existing_local = fetcher.find_local_file_for_video_id(meta.video_id)
        return {
            "metadata": meta.model_dump(mode="json"),
            "heatmap_windows": [
                {"start_sec": w[0], "end_sec": w[1], "peak_score": w[2]}
                for w in windows
            ],
            "in_archive": in_archive,
            "local_file": existing_local.name if existing_local is not None else None,
            "suggested_job_id": derive_job_id_from_url(safe_url),
        }

    @app.get("/api/jobs", response_model=list[JobSummary])
    def list_jobs() -> list[JobSummary]:
        work_dir = resolved_config.paths.work_dir
        if not work_dir.is_dir():
            return []
        summaries: list[JobSummary] = []
        for entry in sorted(work_dir.iterdir()):
            manifest_file = entry / "manifest.json"
            if not entry.is_dir() or not manifest_file.is_file():
                continue
            try:
                manifest = JobManifest.load(manifest_file)
            except (OSError, ValueError, ValidationError) as exc:
                logger.warning("Skipping unreadable/invalid manifest '%s': %s", manifest_file, exc)
                continue
            saved_pct = (
                manifest.ingest_stats.bandwidth_saved_pct
                if manifest.ingest_stats is not None
                else None
            )
            ready_count = sum(1 for c in manifest.clips if c.publish_ready)
            summaries.append(
                JobSummary(
                    job_id=manifest.job_id,
                    status=manifest.status,
                    clip_count=len(manifest.clips),
                    created_at=manifest.created_at,
                    clip_mode=manifest.clip_mode,
                    has_compilation=bool(
                        manifest.compilation is not None or manifest.exports.get("compilation")
                    ),
                    ingest_mode=manifest.ingest_mode,
                    has_transcript=bool(
                        manifest.transcript_path and manifest.transcript_path.is_file()
                    ),
                    has_tracking=bool(
                        manifest.tracking_data_path and manifest.tracking_data_path.is_file()
                    ),
                    creator_name=manifest.creator_name,
                    source_url=manifest.source_url,
                    bandwidth_saved_pct=saved_pct,
                    publish_ready_count=ready_count,
                    completed_stages=list(manifest.completed_stages),
                )
            )
        summaries.sort(key=lambda j: j.created_at, reverse=True)
        return summaries

    def _busy_job_ids() -> set[str]:
        ids = {t.job_id for t in task_store.list_all() if t.status in ("queued", "running")}
        return {jid.lower() for jid in ids} if os.name == "nt" else ids

    def _is_job_busy(job_id: str) -> bool:
        key = job_id.lower() if os.name == "nt" else job_id
        return key in _busy_job_ids()

    def _delete_job_dirs(job_id: str) -> None:
        for root in (resolved_config.paths.work_dir, resolved_config.paths.exports_dir):
            target = root / job_id
            if target.is_dir():
                for attempt in range(5):
                    try:
                        shutil.rmtree(target)
                        break
                    except PermissionError as exc:
                        if attempt == 4:
                            raise HTTPException(
                                status_code=409,
                                detail=f"Job '{job_id}' files are currently in use; close any preview/player and retry.",
                            ) from exc
                        time.sleep(0.08 * (attempt + 1))

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, Any]:
        safe_id = _validate_job_id(job_id)
        work_target = resolved_config.paths.work_dir / safe_id
        if not work_target.is_dir():
            raise HTTPException(status_code=404, detail=f"Job '{safe_id}' not found.")
        if _is_job_busy(safe_id):
            raise HTTPException(status_code=409, detail=f"Job '{safe_id}' has a running task; stop it first.")
        _delete_job_dirs(safe_id)
        return {"deleted": [safe_id]}

    @app.delete("/api/jobs")
    def delete_all_jobs() -> dict[str, Any]:
        work_dir = resolved_config.paths.work_dir
        busy = _busy_job_ids()
        deleted: list[str] = []
        skipped: list[str] = []
        failed: list[dict[str, str]] = []
        if work_dir.is_dir():
            for entry in sorted(work_dir.iterdir()):
                if not (entry / "manifest.json").is_file():
                    continue
                busy_key = entry.name.lower() if os.name == "nt" else entry.name
                if busy_key in busy:
                    skipped.append(entry.name)
                    continue
                try:
                    _delete_job_dirs(entry.name)
                    deleted.append(entry.name)
                except HTTPException as exc:
                    failed.append({"job_id": entry.name, "error": str(exc.detail)})
        result: dict[str, Any] = {"deleted": deleted, "skipped_running": skipped}
        if failed:
            result["failed"] = failed
        return result

    @app.post("/api/jobs/run")
    def run_pipeline_job(payload: JobRunRequestPayload) -> dict[str, Any]:
        from orchestrator import OmniClipsOrchestrator, derive_job_id_from_url

        with config_lock:
            job_cfg = resolved_config.model_copy(deep=True)
        effective_clip_mode: ClipMode = payload.clip_mode
        cleaned_extra_urls = [u.strip() for u in (payload.extra_urls or []) if u and u.strip()]
        allowed_roots = _allowed_workspace_roots(job_cfg)
        for idx, raw_extra in enumerate(cleaned_extra_urls):
            if re.match(r"^https?://", raw_extra, re.IGNORECASE):
                cleaned_extra_urls[idx] = _validate_http_url(
                    raw_extra, field_name="extra_urls", block_private_hosts=True
                )
            else:
                cand_extra = Path(raw_extra)
                if not cand_extra.is_absolute() and (job_cfg.paths.raw_dir / cand_extra).exists():
                    cand_extra = job_cfg.paths.raw_dir / cand_extra
                confined_extra = _assert_path_confined(cand_extra, allowed_roots)
                if not payload.dry_run and not confined_extra.is_file():
                    raise HTTPException(
                        status_code=404,
                        detail=f"Extra source file not found: '{raw_extra}'.",
                    )
                cleaned_extra_urls[idx] = str(confined_extra)
        discover_topic = (
            payload.discover_topic.strip()
            if payload.discover_topic and payload.discover_topic.strip()
            else None
        )
        if effective_clip_mode == "highlights" and (cleaned_extra_urls or discover_topic):
            effective_clip_mode = "thematic_compilation"

        range_spec = (
            payload.range_spec.strip()
            if payload.range_spec and payload.range_spec.strip()
            else None
        )
        if range_spec is not None:
            from vision.curation_modes import parse_time_range

            try:
                parse_time_range(range_spec)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        if payload.max_clips is not None:
            job_cfg.highlights.max_clips = payload.max_clips
        if effective_clip_mode == "one_part_story":
            story_data = job_cfg.story.model_dump()
            if payload.min_duration_sec is not None:
                story_data["min_duration_sec"] = payload.min_duration_sec
            if payload.max_duration_sec is not None:
                story_data["max_duration_sec"] = payload.max_duration_sec
            try:
                job_cfg.story = StoryClipConfig.model_validate(story_data)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        else:
            hl_data = job_cfg.highlights.model_dump()
            if payload.min_duration_sec is not None:
                hl_data["min_duration_sec"] = payload.min_duration_sec
            if payload.max_duration_sec is not None:
                hl_data["max_duration_sec"] = payload.max_duration_sec
            try:
                job_cfg.highlights = HighlightsConfig.model_validate(hl_data)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        _apply_caption_style_overrides(job_cfg, payload.caption_style)
        _apply_branding_overrides(job_cfg, payload.watermark, payload.outro)
        if payload.auto_generate_hook is not None:
            job_cfg.assembly.captions.hook_overlay.auto_generate_local = payload.auto_generate_hook
        if payload.only_publish_ready:
            job_cfg.publish.skip_render_below_min_score = True
        if payload.ingest_mode is not None:
            job_cfg.ingest.mode = payload.ingest_mode
        if payload.llm_model is not None and payload.llm_model.strip():
            job_cfg.llm.model = payload.llm_model.strip()
        if payload.condense_mode is not None:
            job_cfg.story.condense_mode = payload.condense_mode
        if payload.censor_bleep is not None:
            job_cfg.supercut.censor_bleep = bool(payload.censor_bleep)
        if payload.supercut_sort is not None:
            job_cfg.supercut.sort_order = payload.supercut_sort
        if payload.show_counter is not None:
            job_cfg.supercut.show_counter = bool(payload.show_counter)
        if payload.show_chapter_badges is not None:
            job_cfg.thematic.show_chapter_badges = bool(payload.show_chapter_badges)
        if payload.show_creator_credit is not None:
            job_cfg.thematic.show_creator_credit = bool(payload.show_creator_credit)

        if payload.asr_backend is not None:
            job_cfg.pipeline.asr_backend = payload.asr_backend
            if job_cfg.audio.asr_backend is not None:
                job_cfg.audio.asr_backend = payload.asr_backend
        if payload.enable_demucs is not None:
            job_cfg.pipeline.enable_demucs = payload.enable_demucs
            if job_cfg.audio.enable_demucs is not None:
                job_cfg.audio.enable_demucs = payload.enable_demucs
        if payload.enable_deepfilternet is not None:
            job_cfg.pipeline.enable_deepfilternet = payload.enable_deepfilternet
            if job_cfg.audio.enable_deepfilternet is not None:
                job_cfg.audio.enable_deepfilternet = payload.enable_deepfilternet
        if payload.enable_diarization is not None:
            job_cfg.pipeline.enable_diarization = payload.enable_diarization
            if job_cfg.audio.enable_diarization is not None:
                job_cfg.audio.enable_diarization = payload.enable_diarization
        if payload.enable_realesrgan is not None:
            job_cfg.pipeline.enable_realesrgan = payload.enable_realesrgan
        if payload.enable_rife is not None:
            job_cfg.pipeline.enable_rife = payload.enable_rife
        if payload.enable_editly_compilation is not None:
            job_cfg.pipeline.enable_editly_compilation = payload.enable_editly_compilation

        normalized_keywords: list[str] | None = None
        if isinstance(payload.keywords, str):
            parsed_kw = [k.strip() for k in payload.keywords.split(",") if k.strip()]
            normalized_keywords = parsed_kw or None
        elif isinstance(payload.keywords, list):
            parsed_kw = [str(k).strip() for k in payload.keywords if str(k).strip()]
            normalized_keywords = parsed_kw or None

        single_url_clean = (
            _validate_http_url(payload.source_url, field_name="source_url", block_private_hosts=True)
            if payload.source_url and payload.source_url.strip()
            else None
        )
        combined_urls: list[str] = []
        if cleaned_extra_urls:
            seen_urls: set[str] = set()
            for candidate_url in ([single_url_clean] if single_url_clean else []) + cleaned_extra_urls:
                if candidate_url and candidate_url not in seen_urls:
                    seen_urls.add(candidate_url)
                    combined_urls.append(candidate_url)
        source_urls: list[str] | None = combined_urls if combined_urls else None
        single_source_url: str | None = None if source_urls else single_url_clean

        if single_url_clean:
            job_id = _validate_job_id(payload.job_id or derive_job_id_from_url(single_url_clean))
            manifest = JobManifest(
                job_id=job_id,
                source_path=job_cfg.paths.raw_dir / f"{job_id}.mp4",
                source_url=single_url_clean,
                creator_name=payload.creator_name,
            )
        elif cleaned_extra_urls:
            first_id = derive_job_id_from_url(cleaned_extra_urls[0])
            job_id = _validate_job_id(payload.job_id or f"thematic_{first_id}")
            manifest = JobManifest(
                job_id=job_id,
                source_path=job_cfg.paths.raw_dir / f"{job_id}.mp4",
                source_url=cleaned_extra_urls[0],
                creator_name=payload.creator_name,
            )
        elif discover_topic:
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", discover_topic.lower()).strip("_")[:24] or "topic"
            digest = hashlib.sha1(discover_topic.encode("utf-8")).hexdigest()[:6]
            job_id = _validate_job_id(payload.job_id or f"thematic_{slug}_{digest}")
            manifest = JobManifest(
                job_id=job_id,
                source_path=job_cfg.paths.raw_dir / f"{job_id}.mp4",
                creator_name=payload.creator_name,
            )
        elif payload.local_source:
            raw_candidate = Path(payload.local_source)
            if not raw_candidate.is_absolute():
                in_raw = job_cfg.paths.raw_dir / raw_candidate
                if in_raw.exists() or not raw_candidate.exists():
                    candidate = in_raw
                else:
                    candidate = raw_candidate
            else:
                candidate = raw_candidate
            confined_source = _assert_path_confined(candidate, _allowed_workspace_roots(job_cfg))
            if not payload.dry_run and not confined_source.is_file():
                raise HTTPException(
                    status_code=404,
                    detail=f"Local source file not found: '{payload.local_source}'.",
                )
            job_id = (
                _validate_job_id(payload.job_id)
                if payload.job_id
                else _derive_job_id_from_local_file(confined_source, job_cfg)
            )
            manifest = JobManifest(
                job_id=job_id,
                source_path=confined_source,
                creator_name=payload.creator_name,
            )
        elif payload.job_id:
            manifest, _ = _load_manifest_for_job(job_cfg, payload.job_id)
            if payload.creator_name:
                manifest.creator_name = payload.creator_name
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide source_url, extra_urls, discover_topic, local_source, or an existing job_id.",
            )

        manifest.clip_mode = effective_clip_mode
        effective_topic_prompt = (
            payload.topic_prompt.strip()
            if payload.topic_prompt and payload.topic_prompt.strip()
            else None
        ) or discover_topic
        effective_lexicon = (
            _validate_lexicon_name(payload.lexicon)
            if payload.lexicon and payload.lexicon.strip()
            else None
        )
        effective_llm_model = (
            payload.llm_model.strip() if payload.llm_model and payload.llm_model.strip() else None
        )
        discover_top = payload.discover_top or 4

        if _is_job_busy(manifest.job_id):
            raise HTTPException(
                status_code=409,
                detail=f"Job '{manifest.job_id}' already has an active running task.",
            )

        task = task_store.create(manifest.job_id, "pipeline_run")

        def _worker() -> None:
            tid = threading.get_ident()
            set_current_task_id(task.task_id)
            task_store.bind_thread(task.task_id, threading.current_thread(), tid)
            if task_store.is_cancelled(task.task_id):
                return
            handler = _ThreadLogHandler(task_store, task.task_id, tid)
            omniclips_logger = logging.getLogger("omniclips")
            omniclips_logger.addHandler(handler)
            task_store.set_running(task.task_id, StageName.INGEST.value)
            try:
                result = OmniClipsOrchestrator(job_cfg).run(
                    manifest,
                    source_url=single_source_url,
                    source_urls=source_urls,
                    discover_topic=discover_topic,
                    discover_top=discover_top,
                    live_from_start=payload.live_from_start,
                    ignore_archive=payload.force,
                    dry_run=payload.dry_run,
                    hook_text=payload.hook_text,
                    crop_mode=payload.crop_mode,
                    creator_name=payload.creator_name,
                    clip_mode=effective_clip_mode,
                    range_spec=range_spec,
                    topic_prompt=effective_topic_prompt,
                    condense_mode=payload.condense_mode,
                    llm_model=effective_llm_model,
                    keywords=normalized_keywords,
                    lexicon=effective_lexicon,
                    censor_bleep=payload.censor_bleep,
                    supercut_sort=payload.supercut_sort,
                    show_counter=payload.show_counter,
                )
                if task_store.is_cancelled(task.task_id):
                    return
                task_store.sync_stages(task.task_id, result.completed_stages)
                reported_min_dur = (
                    job_cfg.story.min_duration_sec
                    if effective_clip_mode == "one_part_story"
                    else job_cfg.highlights.min_duration_sec
                )
                reported_max_dur = (
                    job_cfg.story.max_duration_sec
                    if effective_clip_mode == "one_part_story"
                    else job_cfg.highlights.max_duration_sec
                )
                task_store.complete(
                    task.task_id,
                    result={
                        "job_id": result.job_id,
                        "status": result.status.value,
                        "clip_count": len(result.clips),
                        "manifest": result.model_dump(mode="json"),
                        "applied_overrides": {
                            "clip_mode": effective_clip_mode,
                            "max_clips": job_cfg.highlights.max_clips,
                            "min_duration_sec": reported_min_dur,
                            "max_duration_sec": reported_max_dur,
                            "caption_style": job_cfg.assembly.captions.model_dump(mode="json"),
                            "llm_model": job_cfg.llm.model,
                            "range_spec": range_spec,
                            "condense_mode": job_cfg.story.condense_mode,
                            "keywords": normalized_keywords,
                            "lexicon": effective_lexicon,
                            "censor_bleep": job_cfg.supercut.censor_bleep,
                            "supercut_sort": job_cfg.supercut.sort_order,
                            "show_counter": job_cfg.supercut.show_counter,
                            "topic_prompt": effective_topic_prompt,
                            "extra_urls": cleaned_extra_urls,
                            "discover_topic": discover_topic,
                            "discover_top": discover_top,
                            "show_chapter_badges": job_cfg.thematic.show_chapter_badges,
                            "show_creator_credit": job_cfg.thematic.show_creator_credit,
                            "watermark": job_cfg.assembly.branding.watermark.model_dump(mode="json"),
                            "outro": job_cfg.assembly.branding.outro.model_dump(mode="json"),
                        },
                    },
                )
            except TaskCancelledError:
                logger.info("Task %s cancelled.", task.task_id)
                task_store.cancel(task.task_id)
            except Exception as exc:
                if task_store.is_cancelled(task.task_id):
                    logger.info("Task %s interrupted during cancellation: %s", task.task_id, exc)
                else:
                    logger.exception("Pipeline task %s failed: %s", task.task_id, exc)
                    task_store.fail(task.task_id, str(exc))
            finally:
                omniclips_logger.removeHandler(handler)
                set_current_task_id(None)

        worker_thread = threading.Thread(target=_worker, name=f"omniclips-run-{task.task_id}", daemon=True)
        task_store.bind_thread(task.task_id, worker_thread)
        worker_thread.start()
        return {
            "task_id": task.task_id,
            "job_id": manifest.job_id,
            "status": task.status,
            "clip_mode": effective_clip_mode,
        }

    @app.post("/api/jobs/{job_id}/stages/{stage_name}")
    def run_single_stage(
        job_id: str,
        stage_name: StageName,
        dry_run: bool = Query(default=False),
    ) -> dict[str, Any]:
        from orchestrator import OmniClipsOrchestrator

        manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
        if _is_job_busy(manifest.job_id):
            raise HTTPException(
                status_code=409,
                detail=f"Job '{manifest.job_id}' already has an active running task.",
            )
        with config_lock:
            job_cfg = resolved_config.model_copy(deep=True)
        task = task_store.create(manifest.job_id, f"stage:{stage_name.value}")

        def _worker() -> None:
            tid = threading.get_ident()
            set_current_task_id(task.task_id)
            task_store.bind_thread(task.task_id, threading.current_thread(), tid)
            if task_store.is_cancelled(task.task_id):
                set_current_task_id(None)
                return
            handler = _ThreadLogHandler(task_store, task.task_id, tid)
            omniclips_logger = logging.getLogger("omniclips")
            omniclips_logger.addHandler(handler)
            task_store.set_running(task.task_id, stage_name.value)
            try:
                orch = OmniClipsOrchestrator(job_cfg)
                if stage_name == StageName.INGEST:
                    orch.stage_1_ingest(manifest, source_url=manifest.source_url, dry_run=dry_run)
                elif stage_name == StageName.AUDIO_ASR:
                    orch.stage_2_audio_asr(manifest, dry_run=dry_run)
                elif stage_name == StageName.VISION_HIGHLIGHTS:
                    orch.stage_3_vision_highlights(manifest, dry_run=dry_run)
                elif stage_name == StageName.SUBTITLES_ASSEMBLY:
                    orch.stage_4_subtitles_assembly(manifest, dry_run=dry_run)
                elif stage_name == StageName.ENHANCE_EXPORT:
                    orch.stage_5_enhance_export(manifest, dry_run=dry_run)
                if task_store.is_cancelled(task.task_id):
                    return
                if not dry_run:
                    manifest.status = JobStatus.COMPLETED
                    with _job_lock(manifest.job_id):
                        manifest.save(manifest_file)
                task_store.sync_stages(task.task_id, manifest.completed_stages)
                task_store.complete(
                    task.task_id,
                    result={
                        "job_id": manifest.job_id,
                        "stage": stage_name.value,
                        "clip_count": len(manifest.clips),
                    },
                )
            except TaskCancelledError:
                logger.info("Stage task %s cancelled.", task.task_id)
                task_store.cancel(task.task_id)
                if not dry_run:
                    manifest.status = JobStatus.CANCELLED
                    with _job_lock(manifest.job_id):
                        manifest.save(manifest_file)
            except Exception as exc:
                if task_store.is_cancelled(task.task_id):
                    logger.info("Stage task %s interrupted during cancellation: %s", task.task_id, exc)
                else:
                    logger.exception("Stage task %s failed: %s", task.task_id, exc)
                    task_store.fail(task.task_id, str(exc))
                    if not dry_run:
                        manifest.status = JobStatus.FAILED
                        with _job_lock(manifest.job_id):
                            manifest.save(manifest_file)
            finally:
                omniclips_logger.removeHandler(handler)
                set_current_task_id(None)

        worker_thread = threading.Thread(target=_worker, name=f"omniclips-stage-{task.task_id}", daemon=True)
        task_store.bind_thread(task.task_id, worker_thread)
        worker_thread.start()
        return {"task_id": task.task_id, "job_id": manifest.job_id, "stage": stage_name.value, "status": task.status}

    @app.get("/api/tasks", response_model=list[TaskSnapshot])
    def list_tasks() -> list[TaskSnapshot]:
        return task_store.list_all()

    @app.get("/api/tasks/overview")
    def tasks_overview() -> dict[str, Any]:
        tasks = task_store.list_all()
        active_task_count = sum(1 for item in tasks if item.status in ("queued", "running"))
        child_processes = [ChildProcessSnapshot(**row) for row in list_descendant_processes()]
        with obs_lock:
            obs_snapshot = {
                "running": bool(obs_state["running"]),
                "host": obs_state["host"],
                "port": obs_state["port"],
                "last_error": obs_state["last_error"],
            }
        obs_active = 1 if obs_snapshot["running"] else 0
        return {
            "server_pid": os.getpid(),
            "tasks": tasks,
            "active_task_count": active_task_count,
            "child_processes": child_processes,
            "obs_listener": obs_snapshot,
            "running_instances_count": active_task_count + len(child_processes) + obs_active,
        }

    @app.post("/api/tasks/kill-all")
    def kill_all_instances(payload: KillAllRequestPayload | None = None) -> dict[str, Any]:
        include_obs = True if payload is None else bool(payload.include_obs)
        cancelled = task_store.cancel_all("Killed all running instances")

        stopped_obs = False
        if include_obs:
            with obs_lock:
                listener = obs_state["listener"]
                was_active = bool(obs_state["running"] or listener is not None)
                obs_state["listener"] = None
                obs_state["running"] = False
            if listener is not None:
                try:
                    listener.stop(drain=False)
                except Exception:
                    pass
            stopped_obs = was_active

        killed_tasks: list[TaskSnapshot] = []
        killed_processes: list[int] = []
        for snap, tid in cancelled:
            if tid is not None:
                inject_thread_exception(tid)
            killed_processes.extend(terminate_task_processes(snap.task_id))
            killed_tasks.append(snap)

        if include_obs:
            descendants = list_descendant_processes()
            descendant_pids = [int(proc["pid"]) for proc in descendants]
            if descendant_pids:
                killed_processes.extend(terminate_process_tree(descendant_pids))
        else:
            with obs_lock:
                obs_running = bool(obs_state["running"])
            if not obs_running:
                descendants = list_descendant_processes()
                descendant_pids = [int(proc["pid"]) for proc in descendants]
                if descendant_pids:
                    killed_processes.extend(terminate_process_tree(descendant_pids))

        killed_processes = list(dict.fromkeys(killed_processes))
        return {
            "killed_tasks": killed_tasks,
            "killed_processes": killed_processes,
            "stopped_obs": stopped_obs,
            "total_killed": len(killed_tasks) + len(killed_processes) + (1 if stopped_obs else 0),
            "remaining_active_tasks": task_store.active_count(),
        }

    @app.post("/api/tasks/processes/{pid}/kill")
    def kill_child_process(pid: int) -> dict[str, Any]:
        if pid in (0, 1, os.getpid(), os.getppid()):
            raise HTTPException(
                status_code=403,
                detail=f"Refusing to terminate protected process PID {pid}.",
            )
        descendants = list_descendant_processes()
        desc_pids = {int(proc["pid"]) for proc in descendants}
        if pid not in desc_pids:
            raise HTTPException(
                status_code=404,
                detail=f"Process PID {pid} is not an active child process of OmniClips.",
            )
        target_tree = [pid] + [int(d["pid"]) for d in list_descendant_processes(root_pid=pid)]
        killed = terminate_process_tree(target_tree)
        return {"pid": pid, "killed": pid in killed, "killed_processes": killed}

    @app.get("/api/tasks/{task_id}", response_model=TaskSnapshot)
    def get_task(task_id: str) -> TaskSnapshot:
        snap = task_store.get(task_id)
        if snap is None:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
        return snap

    @app.post("/api/tasks/{task_id}/kill")
    def kill_task(task_id: str) -> dict[str, Any]:
        snap, tid, newly_cancelled = task_store.cancel(task_id, "Stopped by user")
        if snap is None:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")

        killed_processes: list[int] = []
        if newly_cancelled:
            if tid is not None:
                inject_thread_exception(tid)
            killed_processes = terminate_task_processes(task_id)
            if not killed_processes and task_store.active_count() == 0:
                with obs_lock:
                    obs_running = bool(obs_state["running"])
                if not obs_running:
                    desc_pids = [int(proc["pid"]) for proc in list_descendant_processes()]
                    if desc_pids:
                        killed_processes = terminate_process_tree(desc_pids)

        return {
            "task": snap,
            "killed": newly_cancelled,
            "killed_processes": killed_processes,
        }

    @app.get("/api/jobs/{job_id}/manifest", response_model=JobManifest)
    def get_manifest(job_id: str) -> JobManifest:
        manifest, _ = _load_manifest_for_job(resolved_config, job_id)
        return manifest

    @app.put("/api/jobs/{job_id}/manifest", response_model=JobManifest)
    def put_manifest(job_id: str, payload: JobManifest) -> JobManifest:
        safe_id = _validate_job_id(job_id)
        if payload.job_id != safe_id:
            raise HTTPException(
                status_code=400,
                detail=f"Payload job_id '{payload.job_id}' does not match path '{safe_id}'.",
            )
        if _is_job_busy(safe_id):
            raise HTTPException(
                status_code=409,
                detail=f"Job '{safe_id}' has a running task; cannot overwrite manifest.",
            )
        _confine_manifest_paths(payload, resolved_config)

        manifest_file = resolved_config.paths.work_dir / safe_id / "manifest.json"
        with _job_lock(safe_id):
            payload.save(manifest_file)
        return payload

    @app.get("/api/jobs/{job_id}/vod-metadata")
    def get_vod_metadata(job_id: str) -> dict[str, Any]:
        safe_id = _validate_job_id(job_id)
        meta_path = resolved_config.paths.work_dir / safe_id / "vod_metadata.json"
        if not meta_path.is_file():
            return {"job_id": safe_id, "metadata": None}
        try:
            meta = VodMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid vod_metadata.json: {exc}") from exc
        return {"job_id": safe_id, "metadata": meta.model_dump(mode="json")}

    @app.get("/api/jobs/{job_id}/timeline", response_model=TimelinePayload)
    def get_timeline(job_id: str) -> TimelinePayload:
        manifest, _ = _load_manifest_for_job(resolved_config, job_id)
        transcript = _load_transcript_for_job(manifest, config=resolved_config)
        tracking = _load_tracking_for_job(manifest, config=resolved_config)
        export_cfg = MediabunnyExportConfig(
            width=tracking.output_width if tracking else 1080,
            height=tracking.output_height if tracking else 1920,
            fps=max(1, int(round(tracking.fps))) if tracking else 30,
            upload_endpoint=f"/api/jobs/{quote(manifest.job_id, safe='')}/exports/client",
            vendor_present=mediabunny_present,
        )
        return TimelinePayload(
            manifest=manifest,
            transcript=transcript,
            tracking=tracking,
            media_urls=_build_media_urls(manifest, config=resolved_config, media_secret=resolved_api_token),
            opencut=opencut,
            mediabunny_export=export_cfg,
        )

    @app.get("/api/jobs/{job_id}/clips/{clip_id}/safe-zone")
    def get_clip_safe_zone(
        job_id: str,
        clip_id: str,
        crop_mode: CropMode | None = Query(default=None),
        font_size: float | None = Query(default=None, gt=8.0),
        anchor_mode: CaptionAnchorMode | None = Query(default=None),
        hook_text: str | None = Query(default=None),
    ) -> dict[str, Any]:
        from assembly.captions import CaptionRenderer, wrap_hook_title_lines

        manifest, _ = _load_manifest_for_job(resolved_config, job_id)
        clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
        if clip is None:
            raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found in job '{job_id}'.")

        temp_cfg = resolved_config.model_copy(deep=True)
        if font_size is not None:
            temp_cfg.assembly.captions.font_size = font_size
        if anchor_mode is not None:
            temp_cfg.assembly.captions.anchor_mode = anchor_mode

        renderer = CaptionRenderer(temp_cfg)
        dummy_pysubs = SimpleNamespace(
            Alignment=SimpleNamespace(TOP_CENTER=8, MIDDLE_CENTER=5, BOTTOM_CENTER=2)
        )
        effective_crop = crop_mode or clip.crop_mode
        tracking = _load_tracking_for_job(manifest)
        clip_tracking = next((c for c in tracking.clips if c.clip_id == clip_id), None) if tracking else None
        facecam_ratio = temp_cfg.vision.calibration.facecam_ratio
        if clip_tracking and clip_tracking.layout_segments and clip_tracking.layout_segments[0].facecam_ratio:
            facecam_ratio = float(clip_tracking.layout_segments[0].facecam_ratio)

        cap_align, cap_mv, cap_ml, cap_mr = renderer._compute_safe_zone_layout(
            dummy_pysubs,
            crop_mode=effective_crop,
            facecam_ratio=facecam_ratio,
        )
        resolved_anchor = temp_cfg.assembly.captions.anchor_mode
        if resolved_anchor == "auto":
            resolved_anchor = "split_seam" if effective_crop == "split_facecam_gameplay" else "lower_third"

        active_hook = hook_text if hook_text is not None else (clip.hook_text or "")
        hook_cfg = temp_cfg.assembly.captions.hook_overlay
        wrapped_hook = wrap_hook_title_lines(
            active_hook,
            max_chars_per_line=hook_cfg.max_chars_per_line,
            max_lines=hook_cfg.max_lines,
        )
        num_lines = max(1, len(wrapped_hook))
        hook_align, hook_mv, hook_ml, hook_mr = renderer._compute_hook_title_layout(
            dummy_pysubs,
            crop_mode=effective_crop,
            facecam_ratio=facecam_ratio,
            num_lines=num_lines,
        )
        hook_box_h = renderer._estimate_hook_box_height(
            num_lines,
            hook_cfg.font_size,
            hook_cfg.box_style,
        )

        return {
            "canvas_width": 1080,
            "canvas_height": 1920,
            "crop_mode": effective_crop,
            "anchor_mode": resolved_anchor,
            "facecam_ratio": facecam_ratio,
            "split_seam_y": int(round(1920.0 * facecam_ratio)),
            "caption_box": {
                "alignment": int(cap_align),
                "margin_v": int(cap_mv),
                "margin_l": int(cap_ml),
                "margin_r": int(cap_mr),
                "font_size": renderer.font_size,
            },
            "hook_box": {
                "enabled": bool(hook_cfg.enabled and active_hook.strip()),
                "text": active_hook,
                "alignment": int(hook_align),
                "margin_v": int(hook_mv),
                "margin_l": int(hook_ml),
                "margin_r": int(hook_mr),
                "box_height": int(hook_box_h),
            },
        }

    @app.patch("/api/jobs/{job_id}/clips/{clip_id}")
    def update_clip(
        job_id: str,
        clip_id: str,
        payload: ClipUpdatePayload,
    ) -> dict[str, Any]:
        from assembly.captions import extract_local_hook_phrase, resolve_clip_transcript
        from vision.highlight_finder import compute_dead_air_edit_segments, snap_to_word_boundaries

        manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
        with _job_lock(manifest.job_id):
            manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
            clip_idx = next((idx for idx, c in enumerate(manifest.clips) if c.clip_id == clip_id), None)
            if clip_idx is None:
                raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found in job '{job_id}'.")

            clip = manifest.clips[clip_idx]
            old_dur = clip.duration_sec
            old_start = clip.start_sec
            old_end = clip.end_sec
            old_crop = clip.crop_mode
            old_hook = clip.hook_text
            new_start = round(float(payload.start_sec), 3) if payload.start_sec is not None else clip.start_sec
            new_end = round(float(payload.end_sec), 3) if payload.end_sec is not None else clip.end_sec
            if new_end <= new_start:
                raise HTTPException(
                    status_code=422,
                    detail=f"end_sec ({new_end}) must be greater than start_sec ({new_start}).",
                )

            updates: dict[str, Any] = {}
            if payload.title is not None:
                updates["title"] = payload.title
            if payload.start_sec is not None:
                updates["start_sec"] = new_start
            if payload.end_sec is not None:
                updates["end_sec"] = new_end
            if payload.crop_mode is not None:
                updates["crop_mode"] = payload.crop_mode
            if payload.hook_text is not None:
                cleaned_hook = payload.hook_text.strip()
                updates["hook_text"] = cleaned_hook if cleaned_hook else None
            if payload.edit_segments is not None:
                updates["edit_segments"] = _clamp_edit_segments(payload.edit_segments, new_start, new_end)
            elif (payload.start_sec is not None or payload.end_sec is not None) and clip.edit_segments:
                updates["edit_segments"] = _clamp_edit_segments(clip.edit_segments, new_start, new_end)

            allowed_roots = _allowed_workspace_roots(resolved_config) + [
                resolved_config.assembly.branding.assets_dir.resolve()
            ]
            if payload.watermark is not None:
                base_wm = clip.watermark or resolved_config.assembly.branding.watermark
                updates["watermark"] = _merge_watermark_config(
                    base_wm,
                    payload.watermark,
                    assets_dir=resolved_config.assembly.branding.assets_dir,
                    allowed_roots=allowed_roots,
                )
            if payload.outro is not None:
                base_outro = clip.outro or resolved_config.assembly.branding.outro
                updates["outro"] = _merge_outro_config(
                    base_outro,
                    payload.outro,
                    assets_dir=resolved_config.assembly.branding.assets_dir,
                    allowed_roots=allowed_roots,
                )

            cand_clip = clip.model_copy(update=updates)
            job_work = resolved_config.paths.work_dir / manifest.job_id
            global_transcript = _load_transcript_for_job(manifest, config=resolved_config) or TranscriptDocument(
                backend=resolved_config.resolve_asr_backend(),
                audio_path=manifest.source_path,
            )
            clip_transcript = resolve_clip_transcript(cand_clip, global_transcript, work_dir=job_work)
            local_words = _clip_local_words(cand_clip, clip_transcript)

            if payload.snap_to_words:
                h_cfg = resolved_config.highlights
                expanded_clip = cand_clip.model_copy(
                    update={
                        "start_sec": max(0.0, cand_clip.start_sec - h_cfg.snap_window_sec),
                        "end_sec": cand_clip.end_sec + h_cfg.snap_window_sec,
                    }
                )
                snap_words = _clip_local_words(expanded_clip, clip_transcript) or local_words
                if snap_words:
                    snapped = snap_to_word_boundaries(
                        snap_words,
                        cand_clip.start_sec,
                        cand_clip.end_sec,
                        min_duration_sec=min(h_cfg.min_duration_sec, cand_clip.duration_sec),
                        max_duration_sec=max(h_cfg.max_duration_sec, cand_clip.duration_sec + 2.0 * h_cfg.snap_window_sec),
                        snap_window_sec=h_cfg.snap_window_sec,
                        pause_boundary_sec=h_cfg.pause_boundary_sec,
                    )
                    if snapped is not None:
                        snapped_edits = (
                            _clamp_edit_segments(cand_clip.edit_segments, snapped[0], snapped[1])
                            if cand_clip.edit_segments
                            else []
                        )
                        cand_clip = cand_clip.model_copy(
                            update={"start_sec": snapped[0], "end_sec": snapped[1], "edit_segments": snapped_edits}
                        )
                        local_words = snapped[2]

            if payload.apply_dead_air_jump_cuts is True and local_words:
                h_cfg = resolved_config.highlights
                edit_segs = compute_dead_air_edit_segments(
                    local_words,
                    cand_clip.start_sec,
                    cand_clip.end_sec,
                    dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                    dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                    jump_cut_keep_pad_sec=h_cfg.jump_cut_keep_pad_sec,
                )
                cand_clip = cand_clip.model_copy(update={"edit_segments": edit_segs})
            elif payload.apply_dead_air_jump_cuts is False:
                cand_clip = cand_clip.model_copy(update={"edit_segments": []})

            if payload.auto_generate_hook:
                rel_words = [
                    w.model_copy(
                        update={
                            "start": max(0.0, round(w.start - cand_clip.start_sec, 3)),
                            "end": max(0.0, round(w.end - cand_clip.start_sec, 3)),
                        }
                    )
                    for w in local_words
                ]
                extracted = extract_local_hook_phrase(rel_words, cand_clip.title)
                if extracted:
                    cand_clip = cand_clip.model_copy(update={"hook_text": extracted})

            try:
                manifest.clips[clip_idx] = type(clip).model_validate(cand_clip.model_dump())
                manifest = JobManifest.model_validate(manifest.model_dump())
            except Exception as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            manifest.save(manifest_file)
            saved_clip = manifest.clips[clip_idx]
            dur_changed = abs(saved_clip.duration_sec - old_dur) >= 0.25
            crop_changed = saved_clip.crop_mode != old_crop
            hook_changed = (saved_clip.hook_text or "") != (old_hook or "")
            if (
                dur_changed
                or crop_changed
                or hook_changed
                or payload.apply_dead_air_jump_cuts is not None
                or payload.snap_to_words
            ):
                try:
                    from vision.creator_taste import CreatorTasteEngine, create_edit_event

                    CreatorTasteEngine(resolved_config).record_edit_event(
                        create_edit_event(
                            job_id=manifest.job_id,
                            clip_id=saved_clip.clip_id,
                            action="patch_clip",
                            old_duration_sec=old_dur,
                            new_duration_sec=saved_clip.duration_sec,
                            delta_start_sec=saved_clip.start_sec - old_start,
                            delta_end_sec=saved_clip.end_sec - old_end,
                            old_crop_mode=old_crop,
                            new_crop_mode=saved_clip.crop_mode,
                            hook_changed=hook_changed,
                            hook_text=saved_clip.hook_text,
                            applied_jump_cuts=payload.apply_dead_air_jump_cuts,
                            snapped_to_words=bool(payload.snap_to_words),
                        )
                    )
                except Exception as exc:
                    logger.debug("Creator Taste edit event skipped on patch_clip: %s", exc)
            return saved_clip.model_dump(mode="json")

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/rerender")
    def rerender_clip(
        job_id: str,
        clip_id: str,
        payload: ClipRerenderPayload,
    ) -> dict[str, Any]:
        from assembly.captions import (
            AssemblySubprocessError,
            CaptionRenderer,
            resolve_clip_audio_stems,
            resolve_clip_transcript,
            resolve_clip_video_path,
        )
        from post.publish_checker import PublishChecker
        from post.scoreboard import ScoreboardManager

        manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
        with _job_lock(manifest.job_id):
            manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
            clip_idx = next((idx for idx, c in enumerate(manifest.clips) if c.clip_id == clip_id), None)
            if clip_idx is None:
                raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found in job '{job_id}'.")

            with config_lock:
                job_cfg = resolved_config.model_copy(deep=True)
            _apply_caption_style_overrides(job_cfg, payload.caption_style)
            clip = manifest.clips[clip_idx]
            old_dur = clip.duration_sec
            old_start = clip.start_sec
            old_end = clip.end_sec
            old_crop = clip.crop_mode
            old_hook = clip.hook_text

            allowed_roots = _allowed_workspace_roots(job_cfg) + [
                job_cfg.assembly.branding.assets_dir.resolve()
            ]
            merged_wm = (
                _merge_watermark_config(
                    clip.watermark or job_cfg.assembly.branding.watermark,
                    payload.watermark,
                    assets_dir=job_cfg.assembly.branding.assets_dir,
                    allowed_roots=allowed_roots,
                )
                if (payload.watermark is not None or clip.watermark is not None)
                else None
            )
            merged_outro = (
                _merge_outro_config(
                    clip.outro or job_cfg.assembly.branding.outro,
                    payload.outro,
                    assets_dir=job_cfg.assembly.branding.assets_dir,
                    allowed_roots=allowed_roots,
                )
                if (payload.outro is not None or clip.outro is not None)
                else None
            )
            if merged_wm is not None:
                job_cfg.assembly.branding.watermark = merged_wm
            if merged_outro is not None:
                job_cfg.assembly.branding.outro = merged_outro

            new_start = round(float(payload.start_sec), 3) if payload.start_sec is not None else clip.start_sec
            new_end = round(float(payload.end_sec), 3) if payload.end_sec is not None else clip.end_sec
            if new_end <= new_start:
                raise HTTPException(
                    status_code=422,
                    detail=f"end_sec ({new_end}) must be greater than start_sec ({new_start}).",
                )

            updates: dict[str, Any] = {}
            if payload.title is not None and payload.title.strip():
                updates["title"] = payload.title.strip()
            if payload.crop_mode is not None:
                updates["crop_mode"] = payload.crop_mode
            if payload.hook_text is not None:
                cleaned = payload.hook_text.strip()
                updates["hook_text"] = cleaned if cleaned else None
            if payload.start_sec is not None:
                updates["start_sec"] = new_start
            if payload.end_sec is not None:
                updates["end_sec"] = new_end
            if (payload.start_sec is not None or payload.end_sec is not None) and clip.edit_segments:
                updates["edit_segments"] = _clamp_edit_segments(clip.edit_segments, new_start, new_end)
            if merged_wm is not None:
                updates["watermark"] = merged_wm
            if merged_outro is not None:
                updates["outro"] = merged_outro
            if updates:
                try:
                    clip = type(clip).model_validate(clip.model_copy(update=updates).model_dump())
                except Exception as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc

            job_work = job_cfg.paths.work_dir / manifest.job_id
            ws_roots = _allowed_workspace_roots(job_cfg)
            if clip.subtitles_path is None:
                clip.subtitles_path = job_work / "captions" / f"{clip.clip_id}.ass"
            clip.subtitles_path = _assert_path_confined(clip.subtitles_path, ws_roots)
            if clip.rendered_path is None:
                clip.rendered_path = job_work / "clips" / f"{clip.clip_id}.mp4"
            clip.rendered_path = _assert_path_confined(clip.rendered_path, ws_roots)

            tracking_doc = _load_tracking_for_job(manifest, config=job_cfg)
            clip_tracking = (
                next((c for c in tracking_doc.clips if c.clip_id == clip.clip_id), None)
                if tracking_doc is not None
                else None
            )
            if clip_tracking is not None:
                if clip.crop_mode == "blurred_bg":
                    clip_tracking = None
                elif clip_tracking.crop_mode != clip.crop_mode or any(
                    seg.crop_mode != clip.crop_mode for seg in clip_tracking.layout_segments
                ):
                    clip_tracking = clip_tracking.model_copy(
                        update={"crop_mode": clip.crop_mode, "layout_segments": []}
                    )

            renderer = CaptionRenderer(job_cfg)
            global_transcript = _load_transcript_for_job(manifest, config=job_cfg) or TranscriptDocument(
                backend=job_cfg.resolve_asr_backend(),
                audio_path=manifest.source_path,
            )
            clip_transcript = resolve_clip_transcript(clip, global_transcript, work_dir=job_work)

            if not (payload.use_raw_ass and clip.subtitles_path.is_file()):
                try:
                    renderer.generate_clip_subtitles(
                        clip,
                        clip_transcript,
                        clip.subtitles_path,
                        clip_tracking=clip_tracking,
                        work_dir=job_work,
                        hook_text=clip.hook_text,
                    )
                except (ImportError, OSError, ValueError) as exc:
                    raise HTTPException(status_code=500, detail=f"Subtitle generation failed: {exc}") from exc

            rendered_video = False
            active_video = _assert_path_confined(
                resolve_clip_video_path(clip, manifest.source_path),
                ws_roots,
            )
            if active_video.is_file() and _check_executable(job_cfg.binaries.ffmpeg):
                source_fps: float | None = tracking_doc.fps if tracking_doc is not None else None
                source_width: int | None = tracking_doc.frame_width if tracking_doc is not None else None
                container_start_sec = 0.0
                audio_start_time_sec: float | None = None
                has_audio = True
                if _module_installed("av"):
                    try:
                        from assembly.slicer import VideoSlicer

                        meta = VideoSlicer(job_cfg).inspect_media(active_video)
                        source_fps = meta.fps
                        source_width = meta.width
                        container_start_sec = meta.start_time_sec
                        audio_start_time_sec = meta.audio_start_time_sec
                        has_audio = meta.audio_codec is not None
                    except Exception as exc:
                        logger.debug("PyAV inspect_media skipped during rerender: %s", exc)

                audio_override, accompaniment_override = resolve_clip_audio_stems(
                    clip,
                    active_video=active_video,
                    fallback_vocals=manifest.vocals_path,
                    fallback_accompaniment=manifest.accompaniment_path,
                    require_existing=True,
                )
                try:
                    renderer.render_clip(
                        clip,
                        active_video,
                        clip.rendered_path,
                        clip_tracking=clip_tracking,
                        audio_override=audio_override,
                        accompaniment_path=accompaniment_override,
                        source_fps=source_fps,
                        source_width=source_width,
                        container_start_sec=container_start_sec,
                        audio_start_time_sec=audio_start_time_sec,
                        use_single_pass=True,
                        has_audio=has_audio,
                    )
                except (AssemblySubprocessError, OSError, FileNotFoundError) as exc:
                    raise HTTPException(status_code=500, detail=f"Clip re-render failed: {exc}") from exc
                clip.enhanced_path = None
                rendered_video = True

            manifest.clips[clip_idx] = clip
            if job_cfg.publish.enabled:
                words = _clip_local_words(clip, clip_transcript)
                PublishChecker(job_cfg).evaluate_clip(clip, manifest, transcript_words=words)
                report_path = job_cfg.paths.exports_dir / manifest.job_id / "publish_report.json"
                if report_path.is_file() or manifest.publish_report_path:
                    PublishChecker(job_cfg).evaluate_job(manifest, write_report=True)
            if job_cfg.scoreboard.enabled and job_cfg.scoreboard.auto_log_on_export:
                ScoreboardManager(job_cfg).log_job(manifest)

            manifest.save(manifest_file)
            dur_changed = abs(clip.duration_sec - old_dur) >= 0.25
            crop_changed = clip.crop_mode != old_crop
            hook_changed = (clip.hook_text or "") != (old_hook or "")
            if dur_changed or crop_changed or hook_changed:
                try:
                    from vision.creator_taste import CreatorTasteEngine, create_edit_event

                    CreatorTasteEngine(job_cfg).record_edit_event(
                        create_edit_event(
                            job_id=manifest.job_id,
                            clip_id=clip.clip_id,
                            action="rerender_clip",
                            old_duration_sec=old_dur,
                            new_duration_sec=clip.duration_sec,
                            delta_start_sec=clip.start_sec - old_start,
                            delta_end_sec=clip.end_sec - old_end,
                            old_crop_mode=old_crop,
                            new_crop_mode=clip.crop_mode,
                            hook_changed=hook_changed,
                            hook_text=clip.hook_text,
                        )
                    )
                except Exception as exc:
                    logger.debug("Creator Taste edit event skipped on rerender_clip: %s", exc)
            return {
                "clip": clip.model_dump(mode="json"),
                "rendered_video": rendered_video,
                "media_urls": _build_media_urls(manifest, config=job_cfg, media_secret=resolved_api_token),
            }

    @app.post("/api/jobs/{job_id}/compilation/rerender")
    def rerender_compilation(
        job_id: str,
        payload: CompilationRerenderPayload,
    ) -> dict[str, Any]:
        from assembly.captions import AssemblySubprocessError
        from assembly.compilation_renderer import CompilationRenderer

        manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
        with _job_lock(manifest.job_id):
            manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
            if manifest.compilation is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Job '{job_id}' does not contain a compilation spec.",
                )

            with config_lock:
                job_cfg = resolved_config.model_copy(deep=True)
            allowed_roots = _allowed_workspace_roots(job_cfg) + [
                job_cfg.assembly.branding.assets_dir.resolve()
            ]
            comp = manifest.compilation
            merged_wm = (
                _merge_watermark_config(
                    comp.watermark or job_cfg.assembly.branding.watermark,
                    payload.watermark,
                    assets_dir=job_cfg.assembly.branding.assets_dir,
                    allowed_roots=allowed_roots,
                )
                if (payload.watermark is not None or comp.watermark is not None)
                else None
            )
            merged_outro = (
                _merge_outro_config(
                    comp.outro or job_cfg.assembly.branding.outro,
                    payload.outro,
                    assets_dir=job_cfg.assembly.branding.assets_dir,
                    allowed_roots=allowed_roots,
                )
                if (payload.outro is not None or comp.outro is not None)
                else None
            )
            if merged_wm is not None:
                job_cfg.assembly.branding.watermark = merged_wm
                comp.watermark = merged_wm
            if merged_outro is not None:
                job_cfg.assembly.branding.outro = merged_outro
                comp.outro = merged_outro
            if payload.hook_text is not None:
                cleaned_hook = payload.hook_text.strip()
                comp.hook_text = cleaned_hook if cleaned_hook else None

            ws_roots = _allowed_workspace_roots(job_cfg)
            if comp.output_path is not None:
                _assert_path_confined(comp.output_path, ws_roots)
            if comp.subtitle_path is not None:
                _assert_path_confined(comp.subtitle_path, ws_roots)

            rendered_video = False
            has_sources = any(
                _assert_path_confined(seg.clip_source_path or manifest.source_path, ws_roots).is_file()
                for seg in comp.segments
            )
            if comp.segments and has_sources and _check_executable(job_cfg.binaries.ffmpeg):
                transcript_doc = _load_transcript_for_job(manifest, config=job_cfg)
                tracking_doc = _load_tracking_for_job(manifest, config=job_cfg)
                try:
                    CompilationRenderer(job_cfg).render_compilation(
                        manifest,
                        comp,
                        tracking_doc,
                        job_cfg,
                        transcript=transcript_doc,
                        hook_text=comp.hook_text,
                        crop_mode_override=payload.crop_mode,
                        dry_run=False,
                    )
                except (AssemblySubprocessError, OSError, FileNotFoundError, ValueError) as exc:
                    raise HTTPException(status_code=500, detail=f"Compilation re-render failed: {exc}") from exc
                rendered_video = True

            manifest.save(manifest_file)
            return {
                "compilation": comp.model_dump(mode="json"),
                "rendered_video": rendered_video,
                "media_urls": _build_media_urls(manifest, config=job_cfg, media_secret=resolved_api_token),
            }

    @app.get("/api/jobs/{job_id}/clips/{clip_id}/subtitles")
    def get_clip_subtitles(job_id: str, clip_id: str) -> dict[str, Any]:
        manifest, _ = _load_manifest_for_job(resolved_config, job_id)
        clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
        if clip is None:
            raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found in job '{job_id}'.")

        sub_path = clip.subtitles_path
        if sub_path is None:
            return {"clip_id": clip_id, "path": None, "content": ""}
        confined = _assert_path_confined(sub_path, _allowed_workspace_roots(resolved_config))
        if not confined.is_file():
            return {"clip_id": clip_id, "path": str(confined), "content": ""}
        return {
            "clip_id": clip_id,
            "path": str(confined),
            "content": confined.read_text(encoding="utf-8-sig"),
        }

    @app.put("/api/jobs/{job_id}/clips/{clip_id}/subtitles")
    def put_clip_subtitles(
        job_id: str,
        clip_id: str,
        payload: SubtitlesTextPayload,
    ) -> dict[str, Any]:
        manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
        with _job_lock(manifest.job_id):
            manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
            clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
            if clip is None:
                raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found in job '{job_id}'.")

            sub_path = clip.subtitles_path or (
                resolved_config.paths.work_dir / manifest.job_id / "captions" / f"{clip.clip_id}.ass"
            )
            confined = _assert_path_confined(sub_path, _allowed_workspace_roots(resolved_config))
            _atomic_write_text(confined, payload.content)
            if clip.subtitles_path != confined:
                clip.subtitles_path = confined
                manifest.save(manifest_file)
            return {"clip_id": clip_id, "path": str(confined), "saved": True}

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/translate")
    def translate_clip_subtitles(
        job_id: str,
        clip_id: str,
        payload: TranslateSubtitlesPayload,
    ) -> dict[str, Any]:
        from assembly.captions import CaptionRenderer, resolve_clip_transcript
        from assembly.translator import build_caption_translator, translate_ass_file

        manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
        with _job_lock(manifest.job_id):
            manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
            clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
            if clip is None:
                raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found in job '{job_id}'.")

            with config_lock:
                job_cfg = resolved_config.model_copy(deep=True)
            if payload.backend is not None:
                job_cfg.assembly.captions.multilang.backend = payload.backend

            job_work = job_cfg.paths.work_dir / manifest.job_id
            sub_path = clip.subtitles_path or (job_work / "captions" / f"{clip.clip_id}.ass")
            confined_src = _assert_path_confined(sub_path, _allowed_workspace_roots(job_cfg))
            if not confined_src.is_file():
                global_transcript = _load_transcript_for_job(manifest, config=job_cfg) or TranscriptDocument(
                    backend=job_cfg.resolve_asr_backend(),
                    audio_path=manifest.source_path,
                )
                clip_transcript = resolve_clip_transcript(clip, global_transcript, work_dir=job_work)
                CaptionRenderer(job_cfg).generate_clip_subtitles(
                    clip,
                    clip_transcript,
                    confined_src,
                    work_dir=job_work,
                    hook_text=clip.hook_text,
                )
                clip.subtitles_path = confined_src

            try:
                translator = build_caption_translator(job_cfg)
            except (ValueError, OSError, ImportError) as exc:
                raise HTTPException(status_code=422, detail=f"Failed to initialize translator: {exc}") from exc

            hook_cfg = job_cfg.assembly.captions.hook_overlay
            for raw_lang in payload.target_languages:
                try:
                    lang = _validate_safe_identifier(raw_lang.strip().lower(), "language")
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid language code '{raw_lang}'.") from exc
                out_ass = confined_src.with_name(f"{clip.clip_id}_{lang}.ass")
                try:
                    translate_ass_file(
                        confined_src,
                        lang,
                        translator,
                        out_ass,
                        hook_max_chars_per_line=hook_cfg.max_chars_per_line,
                        hook_max_lines=hook_cfg.max_lines,
                    )
                except Exception as exc:
                    raise HTTPException(status_code=422, detail=f"Subtitle translation failed: {exc}") from exc
                clip.multilang_subtitles[lang] = str(out_ass)

            manifest.save(manifest_file)
            return {
                "clip_id": clip.clip_id,
                "multilang_subtitles": clip.multilang_subtitles,
                "media_urls": _build_media_urls(manifest, config=job_cfg, media_secret=resolved_api_token),
            }

    @app.get("/api/jobs/{job_id}/media/{asset_key:path}")
    def get_media(job_id: str, asset_key: str) -> FileResponse:
        manifest, _ = _load_manifest_for_job(resolved_config, job_id)
        file_path, media_type = _resolve_manifest_media(
            manifest,
            asset_key,
            config=resolved_config,
        )
        return FileResponse(path=file_path, media_type=media_type, filename=file_path.name)

    @app.get("/api/jobs/{job_id}/sections/{section_path:path}")
    def get_section_file(job_id: str, section_path: str) -> FileResponse:
        _load_manifest_for_job(resolved_config, job_id)
        file_path, media_type = _resolve_job_section_file(resolved_config, job_id, section_path)
        return FileResponse(path=file_path, media_type=media_type, filename=file_path.name)

    @app.post("/api/jobs/{job_id}/exports/client")
    async def upload_client_export(
        job_id: str,
        request: Request,
        filename: str = Query(default="export.mp4"),
    ) -> dict[str, Any]:
        manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
        raw_name = Path(filename).name
        if _has_dangerous_double_extension(raw_name):
            raise HTTPException(
                status_code=400,
                detail=f"Unsafe or disallowed double-extension filename '{filename}'.",
            )
        try:
            safe_name = _validate_safe_identifier(raw_name, "filename")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid export filename '{filename}'.") from exc
        if not safe_name.lower().endswith(".mp4"):
            safe_name = f"{safe_name}.mp4"

        out_dir = resolved_config.paths.exports_dir / manifest.job_id / "web"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = _assert_path_confined(out_dir / safe_name, _allowed_workspace_roots(resolved_config))

        max_bytes = 512 * 1024 * 1024
        total_bytes = 0
        header_buf = bytearray()
        tmp_out = out_dir / f".{safe_name}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            with tmp_out.open("wb") as handle:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    if len(header_buf) < 32:
                        header_buf.extend(chunk[: 32 - len(header_buf)])
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise HTTPException(status_code=413, detail="Client export exceeds 512 MB limit.")
                    handle.write(chunk)
            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Empty Mediabunny export payload.")
            if not _validate_mp4_upload_bytes(bytes(header_buf)):
                raise HTTPException(
                    status_code=415,
                    detail="Uploaded file is not a valid MP4 container (invalid file signature).",
                )
            os.replace(tmp_out, out_path)
        finally:
            if tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass

        with _job_lock(manifest.job_id):
            manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
            existing = manifest.exports.get("web_mp4")
            if isinstance(existing, list):
                if out_path not in existing:
                    existing.append(out_path)
            elif isinstance(existing, Path):
                manifest.exports["web_mp4"] = [existing] if existing == out_path else [existing, out_path]
            else:
                manifest.exports["web_mp4"] = [out_path]
            manifest.save(manifest_file)

        return {
            "job_id": manifest.job_id,
            "saved_path": str(out_path),
            "size_bytes": total_bytes,
        }

    @app.post("/api/jobs/{job_id}/exports/nle")
    def export_nle_projects(job_id: str) -> dict[str, Any]:
        from post.project_exporters import ProjectExporter

        manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
        with _job_lock(manifest.job_id):
            manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
            exported = ProjectExporter(resolved_config).export_all(manifest)
            manifest.save(manifest_file)
            return {
                "job_id": manifest.job_id,
                "exported": {k: str(v) for k, v in exported.items()},
                "media_urls": _build_media_urls(manifest, config=resolved_config, media_secret=resolved_api_token),
            }

    @app.post("/api/jobs/{job_id}/exports/compilation")
    def export_editly_compilation(job_id: str) -> dict[str, Any]:
        from assembly.editly_builder import AssemblySubprocessError, EditlyCompilationBuilder

        manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
        with _job_lock(manifest.job_id):
            manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
            with config_lock:
                comp_cfg = resolved_config.model_copy(deep=True)
            comp_cfg.pipeline.enable_editly_compilation = True
            try:
                res = EditlyCompilationBuilder(comp_cfg).build_compilation(manifest, allow_fallback=False)
            except (ValueError, FileNotFoundError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except AssemblySubprocessError as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            manifest.save(manifest_file)
            return {
                "job_id": manifest.job_id,
                "result": res.model_dump(mode="json") if res is not None else None,
                "media_urls": _build_media_urls(manifest, config=comp_cfg, media_secret=resolved_api_token),
            }

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/enhance")
    def enhance_single_clip(
        job_id: str,
        clip_id: str,
        upscale: bool = Query(default=True),
        fps60: bool = Query(default=True),
    ) -> dict[str, Any]:
        from post.enhancer import PostSubprocessError, VideoEnhancer

        manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
        with _job_lock(manifest.job_id):
            manifest, manifest_file = _load_manifest_for_job(resolved_config, job_id)
            clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
            if clip is None:
                raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found in job '{job_id}'.")

            with config_lock:
                enh_cfg = resolved_config.model_copy(deep=True)
            enh_cfg.pipeline.enable_realesrgan = upscale
            enh_cfg.pipeline.enable_rife = fps60
            try:
                res = VideoEnhancer(enh_cfg).enhance_clip(clip, manifest, allow_fallback=True)
            except (ValueError, FileNotFoundError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except PostSubprocessError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc

            manifest.save(manifest_file)
            return {
                "clip": clip.model_dump(mode="json"),
                "enhance": res.model_dump(mode="json"),
                "media_urls": _build_media_urls(manifest, config=enh_cfg, media_secret=resolved_api_token),
            }

    @app.get("/api/jobs/{job_id}/publish-report")
    def get_publish_report(job_id: str) -> dict[str, Any]:
        from post.publish_checker import PublishChecker

        manifest, _ = _load_manifest_for_job(resolved_config, job_id)
        allowed_roots = _allowed_workspace_roots(resolved_config)
        candidates: list[Path] = []
        if manifest.publish_report_path:
            candidates.append(Path(manifest.publish_report_path))
        candidates.append(
            resolved_config.paths.exports_dir / manifest.job_id / "publish_report.json"
        )
        for cand in candidates:
            confined = _assert_path_confined(cand, allowed_roots)
            if confined.is_file():
                try:
                    return json.loads(confined.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    break
        return PublishChecker(resolved_config).evaluate_job(manifest, write_report=False)

    @app.get("/api/scoreboard")
    def get_scoreboard() -> dict[str, Any]:
        from post.scoreboard import ScoreboardManager

        manager = ScoreboardManager(resolved_config)
        entries = manager.load_entries()
        return {
            "entries": [entry.model_dump(mode="json") for entry in entries],
            "report": manager.build_report(entries=entries),
        }

    @app.post("/api/scoreboard/{clip_uid}", response_model=ScoreboardEntry)
    def post_scoreboard_update(
        clip_uid: str,
        payload: ScoreboardUpdatePayload,
    ) -> ScoreboardEntry:
        from post.scoreboard import ScoreboardManager

        cleaned_uid = clip_uid.strip()
        if (
            not cleaned_uid
            or "\x00" in cleaned_uid
            or "/" in cleaned_uid
            or "\\" in cleaned_uid
            or ".." in cleaned_uid
        ):
            raise HTTPException(status_code=400, detail=f"Invalid clip_uid '{clip_uid}'.")

        manager = ScoreboardManager(resolved_config)
        try:
            return manager.update_entry(
                cleaned_uid,
                posted_at=payload.posted_at,
                platform=payload.platform,
                post_url=payload.post_url,
                views_24h=payload.views_24h,
                views_72h=payload.views_72h,
                avg_watch_pct=payload.avg_watch_pct,
                likes=payload.likes,
                notes=payload.notes,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _taste_status_payload(profile: Any | None = None) -> dict[str, Any]:
        from vision.creator_taste import CreatorTasteEngine

        engine = CreatorTasteEngine(resolved_config)
        resolved_profile = profile if profile is not None else (engine.load_profile() or engine.fit())
        active = engine.load_active_profile() is not None
        edits = engine.load_edit_events()
        return {
            "config": resolved_config.creator_taste.model_dump(mode="json"),
            "profile": resolved_profile.model_dump(mode="json"),
            "active": active,
            "recent_edits_count": len(edits),
        }

    @app.get("/api/taste")
    def get_taste_status() -> dict[str, Any]:
        return _taste_status_payload()

    @app.post("/api/taste/fit")
    def post_taste_fit() -> dict[str, Any]:
        from vision.creator_taste import CreatorTasteEngine

        profile = CreatorTasteEngine(resolved_config).fit_and_save()
        return _taste_status_payload(profile)

    @app.post("/api/taste/reset")
    def post_taste_reset(clear_edits: bool = Query(default=False)) -> dict[str, Any]:
        from vision.creator_taste import CreatorTasteEngine

        profile = CreatorTasteEngine(resolved_config).reset(clear_edits=clear_edits)
        return _taste_status_payload(profile)

    @app.get("/api/packs")
    def list_packs() -> dict[str, Any]:
        from post.packs import PackManager

        manager = PackManager(resolved_config, config_path=config_path)
        items = manager.list_packs()
        enriched: list[dict[str, Any]] = []
        for item in items:
            pid = item["pack_id"]
            dl_base = f"/api/packs/{pid}/download"
            signed = _sign_media_url(dl_base, resolved_api_token)
            sep = "&" if "?" in signed else "?"
            enriched.append(
                {
                    **item,
                    "download_zip_url": f"{signed}{sep}format=zip",
                    "download_json_url": f"{signed}{sep}format=json",
                }
            )
        return {"packs": enriched}

    @app.get("/api/packs/{pack_id}")
    def get_pack(pack_id: str) -> dict[str, Any]:
        from post.packs import PackManager, validate_pack_id

        try:
            safe_id = validate_pack_id(pack_id)
            manager = PackManager(resolved_config, config_path=config_path)
            pack, is_builtin = manager.load_pack(safe_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"pack": pack.model_dump(mode="json"), "builtin": is_builtin}

    @app.get("/api/packs/{pack_id}/download")
    def download_pack(
        pack_id: str,
        format: Literal["zip", "json"] = Query(default="zip"),
    ) -> Response:
        from post.packs import (
            PackManager,
            serialize_pack_json,
            serialize_pack_zip,
            validate_pack_id,
        )

        try:
            safe_id = validate_pack_id(pack_id)
            manager = PackManager(resolved_config, config_path=config_path)
            pack, _ = manager.load_pack(safe_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if format == "json":
            payload_bytes = serialize_pack_json(pack)
            filename = f"{safe_id}.ocpack.json"
            media_type = "application/json"
        else:
            payload_bytes = serialize_pack_zip(pack)
            filename = f"{safe_id}.ocpack.zip"
            media_type = "application/zip"

        return Response(
            content=payload_bytes,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.post("/api/packs/export")
    def export_pack(payload: PackExportPayload) -> dict[str, Any]:
        from post.packs import PackManager, PackTooLargeError, slugify_pack_id, validate_pack_id

        with config_lock:
            manager = PackManager(resolved_config, config_path=config_path)
            try:
                pack_id = validate_pack_id(payload.pack_id) if payload.pack_id else slugify_pack_id(payload.name)
                pack = manager.build_pack_from_workspace(
                    pack_id=pack_id,
                    name=payload.name,
                    version=payload.version,
                    author=payload.author,
                    description=payload.description,
                    tags=payload.tags,
                    include_captions=payload.include_captions,
                    include_vocab=payload.include_vocab,
                    include_lexicons=payload.include_lexicons,
                    include_publish=payload.include_publish,
                    lexicon_names=payload.lexicon_names,
                )
                saved_path = manager.save_pack(pack)
            except PackTooLargeError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {
            "pack_id": pack.metadata.pack_id,
            "path": saved_path.as_posix(),
            "pack": pack.model_dump(mode="json"),
        }

    @app.post("/api/packs/import")
    async def import_pack(
        request: Request,
        filename: str = Query(default="pack.ocpack.zip"),
    ) -> dict[str, Any]:
        from post.packs import MAX_PACK_ARCHIVE_BYTES, PackManager, PackTooLargeError, parse_pack_bytes

        chunks: list[bytes] = []
        total_bytes = 0
        async for chunk in request.stream():
            total_bytes += len(chunk)
            if total_bytes > MAX_PACK_ARCHIVE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Pack archive exceeds maximum upload size ({MAX_PACK_ARCHIVE_BYTES} bytes).",
                )
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)

        safe_filename = Path(filename or "pack.ocpack.zip").name or "pack.ocpack.zip"
        try:
            pack = parse_pack_bytes(raw_bytes, filename=safe_filename)
        except PackTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        with config_lock:
            manager = PackManager(resolved_config, config_path=config_path)
            saved_path = manager.save_pack(pack)
        return {
            "pack_id": pack.metadata.pack_id,
            "path": saved_path.as_posix(),
            "pack": pack.model_dump(mode="json"),
        }

    @app.post("/api/packs/{pack_id}/apply")
    def apply_pack_route(pack_id: str, payload: PackApplyPayload) -> dict[str, Any]:
        from post.packs import PackManager, validate_pack_id

        with config_lock:
            try:
                safe_id = validate_pack_id(pack_id)
                manager = PackManager(resolved_config, config_path=config_path)
                pack, _ = manager.load_pack(safe_id)
                summary = manager.apply_pack(
                    pack,
                    mode=payload.mode,
                    components=payload.components,
                    persist_config=payload.persist_config,
                )
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return summary

    @app.delete("/api/packs/{pack_id}")
    def delete_pack_route(pack_id: str) -> dict[str, Any]:
        from post.packs import PackManager, validate_pack_id

        try:
            safe_id = validate_pack_id(pack_id)
            manager = PackManager(resolved_config, config_path=config_path)
            manager.delete_pack(safe_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"deleted": True, "pack_id": safe_id}

    @app.post("/api/discovery")
    def run_discovery(payload: DiscoveryRequestPayload) -> dict[str, Any]:
        from ingest.discovery import DiscoveryRadar

        cleaned_query = payload.query.strip()
        if "://" in cleaned_query:
            cleaned_query = _validate_http_url(cleaned_query, field_name="query", block_private_hosts=True)
        radar = DiscoveryRadar(resolved_config)
        try:
            candidates = radar.discover(
                cleaned_query,
                mode=payload.mode,
                hours=payload.hours,
                top=payload.top,
                fetch_limit=payload.fetch_limit,
                save_snapshot=payload.save_snapshot,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "query": payload.query,
            "mode": payload.mode,
            "candidates": [c.model_dump(mode="json") for c in candidates],
        }

    @app.get("/api/discovery/snapshots")
    def list_discovery_snapshots() -> list[dict[str, Any]]:
        work_dir = resolved_config.paths.work_dir
        if not work_dir.is_dir():
            return []
        snapshots: list[dict[str, Any]] = []
        for snap_path in sorted(work_dir.glob("discovery_*.json"), reverse=True)[:20]:
            try:
                data = json.loads(snap_path.read_text(encoding="utf-8"))
                snapshots.append(
                    {
                        "filename": snap_path.name,
                        "query": data.get("query", ""),
                        "mode": data.get("mode", "vod"),
                        "generated_at": data.get("generated_at", ""),
                        "candidates": data.get("candidates", []),
                    }
                )
            except Exception:
                continue
        return snapshots

    @app.get("/api/obs/status")
    def get_obs_status() -> dict[str, Any]:
        with obs_lock:
            running = bool(obs_state["running"])
            host = obs_state["host"] if running else resolved_config.integrations.obs_websocket.host
            port = obs_state["port"] if running else resolved_config.integrations.obs_websocket.port
            return {
                "running": running,
                "host": host,
                "port": port,
                "last_error": obs_state["last_error"],
                "recent_events": list(obs_state["recent_events"]),
            }

    @app.post("/api/obs/start")
    def start_obs_listener(payload: ObsStartPayload | None = None) -> dict[str, Any]:
        from ingest.obs_listener import OBSListener

        with obs_lock:
            if obs_state["running"] and obs_state["listener"] is not None:
                return {"running": True, "host": obs_state["host"], "port": obs_state["port"]}
            with config_lock:
                obs_cfg = resolved_config.model_copy(deep=True)

        if payload is not None:
            if payload.host:
                cleaned_obs_host = payload.host.strip()
                configured_obs_host = (resolved_config.integrations.obs_websocket.host or "").strip()
                if not _is_loopback_host(cleaned_obs_host) and cleaned_obs_host != configured_obs_host:
                    raise HTTPException(
                        status_code=403,
                        detail="Connecting OBS listener to arbitrary remote hosts is blocked over the web API.",
                    )
                obs_cfg.integrations.obs_websocket.host = cleaned_obs_host
            if payload.port is not None:
                obs_cfg.integrations.obs_websocket.port = payload.port

        def _on_complete(manifest: JobManifest) -> None:
            with obs_lock:
                obs_state["recent_events"].insert(
                    0,
                    {"job_id": manifest.job_id, "status": manifest.status.value, "at": datetime.now(timezone.utc).isoformat()},
                )
                obs_state["recent_events"] = obs_state["recent_events"][:20]

        def _on_error(_job: Any, exc: Exception) -> None:
            with obs_lock:
                obs_state["last_error"] = str(exc)

        listener = OBSListener(
            obs_cfg,
            password=payload.password if payload else None,
            dry_run=payload.dry_run if payload else False,
            on_job_complete=_on_complete,
            on_job_error=_on_error,
        )
        try:
            listener.start()
        except Exception as exc:
            with obs_lock:
                obs_state["last_error"] = str(exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        with obs_lock:
            if obs_state["running"] and obs_state["listener"] is not None:
                try:
                    listener.stop(drain=False)
                except Exception:
                    pass
                return {"running": True, "host": obs_state["host"], "port": obs_state["port"]}
            obs_state["listener"] = listener
            obs_state["running"] = True
            obs_state["host"] = obs_cfg.integrations.obs_websocket.host
            obs_state["port"] = obs_cfg.integrations.obs_websocket.port
            obs_state["last_error"] = None
            return {"running": True, "host": obs_state["host"], "port": obs_state["port"]}

    @app.post("/api/obs/stop")
    def stop_obs_listener() -> dict[str, Any]:
        with obs_lock:
            listener = obs_state["listener"]
            obs_state["listener"] = None
            obs_state["running"] = False
        if listener is not None:
            try:
                listener.stop(drain=False)
            except Exception as exc:
                with obs_lock:
                    obs_state["last_error"] = str(exc)
                raise HTTPException(status_code=500, detail=f"Failed stopping OBS listener: {exc}") from exc
        return {"running": False}

    @app.post("/api/obs/enqueue")
    def enqueue_obs_video(payload: ObsEnqueuePayload) -> dict[str, Any]:
        with obs_lock:
            listener = obs_state["listener"]
            running = bool(obs_state["running"])
        if listener is None or not running:
            raise HTTPException(status_code=400, detail="OBS listener is not running.")
        confined = _assert_path_confined(
            Path(payload.video_path),
            _allowed_workspace_roots(resolved_config),
        )
        if not confined.is_file():
            raise HTTPException(status_code=404, detail=f"Video file not found: '{payload.video_path}'.")
        queued = listener.enqueue_video(confined, trigger_event=payload.trigger_event)
        return {"queued": queued.model_dump(mode="json") if queued is not None else None}

    mount_path = opencut.mount_path
    frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    frontend_index = frontend_dist / "index.html"

    if frontend_index.is_file():
        assets_dir = frontend_dist / "assets"
        if assets_dir.is_dir():
            app.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="omniclips_frontend_assets",
            )

        @app.get("/", response_class=HTMLResponse)
        def serve_studio_root() -> HTMLResponse:
            return HTMLResponse(content=frontend_index.read_text(encoding="utf-8"))

        @app.get("/sw.js")
        def serve_service_worker() -> FileResponse:
            sw_file = frontend_dist / "sw.js"
            if not sw_file.is_file():
                raise HTTPException(status_code=404, detail="Service worker not found.")
            return FileResponse(
                sw_file,
                media_type="application/javascript",
                headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"},
            )

        @app.get("/theme-init.js")
        def serve_theme_init() -> FileResponse:
            theme_file = frontend_dist / "theme-init.js"
            if not theme_file.is_file():
                raise HTTPException(status_code=404, detail="Theme init script not found.")
            return FileResponse(theme_file, media_type="application/javascript")

        @app.get("/manifest.webmanifest")
        def serve_web_manifest() -> FileResponse:
            manifest_file = frontend_dist / "manifest.webmanifest"
            if not manifest_file.is_file():
                raise HTTPException(status_code=404, detail="Web manifest not found.")
            return FileResponse(manifest_file, media_type="application/manifest+json")

        @app.get("/favicon.svg")
        def serve_favicon() -> FileResponse:
            fav_file = frontend_dist / "favicon.svg"
            if not fav_file.is_file():
                raise HTTPException(status_code=404, detail="Favicon not found.")
            return FileResponse(fav_file, media_type="image/svg+xml")

    if opencut.static_dir is not None:
        app.mount(
            mount_path,
            StaticFiles(directory=str(opencut.static_dir), html=True),
            name="opencut_frontend",
        )
    elif frontend_index.is_file():
        @app.get(mount_path, response_class=HTMLResponse)
        def serve_studio_editor() -> HTMLResponse:
            return HTMLResponse(content=frontend_index.read_text(encoding="utf-8"))
    else:
        bootstrap_html = _render_bootstrap_html(opencut)

        @app.get(mount_path, response_class=HTMLResponse)
        def editor_bootstrap() -> HTMLResponse:
            return HTMLResponse(content=bootstrap_html)

        @app.get("/", response_class=HTMLResponse)
        def root_bootstrap() -> HTMLResponse:
            return HTMLResponse(content=bootstrap_html)

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the OmniClips Studio FastAPI web bridge."""
    parser = argparse.ArgumentParser(description="OmniClips Studio FastAPI + OpenCut + Mediabunny bridge")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint starting the local uvicorn FastAPI web bridge."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    import uvicorn

    app = create_app(config_path=args.config)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


_DEFAULT_APP: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Lazily construct default ASGI `app` for `uvicorn web.bridge:app` without side effects on import."""
    global _DEFAULT_APP
    if name == "app":
        if _DEFAULT_APP is None:
            _DEFAULT_APP = create_app()
        return _DEFAULT_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    sys.exit(main())
