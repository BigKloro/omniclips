"""Stage 1 ingestion via yt-dlp for YouTube VODs and active livestreams."""

import argparse
import json
import logging
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from pydantic import Field, ValidationError

from schemas import (
    AppConfig,
    DownloadedSection,
    HeatmapPoint,
    IngestConfig,
    JobManifest,
    SourceAsset,
    StrictBaseModel,
    VodMetadata,
)

logger = logging.getLogger("omniclips.ingest.ytdlp")

_ARCHIVE_SKIP_RE = re.compile(
    r"\[[^\]]+\]\s+([A-Za-z0-9_-]+):\s+has already been recorded in the archive"
)
_LIVE_ACTIVE_STATUSES = {"is_live", "is_upcoming", "post_live"}
_NON_MEDIA_SUFFIXES = {
    ".description",
    ".info.json",
    ".jpg",
    ".json",
    ".part",
    ".png",
    ".srt",
    ".vtt",
    ".webp",
    ".ytdl",
}
_VIDEO_MEDIA_SUFFIXES = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".ts"}
_AUDIO_MEDIA_SUFFIXES = {".m4a", ".mp3", ".wav", ".opus"}


def find_local_file_for_video_id(output_dir: Path, video_id: str) -> Path | None:
    """Locate an already-downloaded complete media file for `video_id`, ignoring partials."""
    vid = (video_id or "").strip()
    if not vid or not output_dir.is_dir():
        return None

    allowed_suffixes = _VIDEO_MEDIA_SUFFIXES | _AUDIO_MEDIA_SUFFIXES
    seen: set[Path] = set()
    video_candidates: list[Path] = []
    audio_candidates: list[Path] = []

    for pattern in (f"{vid}_*", f"{vid}.*"):
        for candidate in sorted(output_dir.glob(pattern)):
            if not candidate.is_file():
                continue
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            suffix = candidate.suffix.lower()
            if suffix not in allowed_suffixes or candidate.name.lower().endswith(".part"):
                continue
            if suffix in _VIDEO_MEDIA_SUFFIXES:
                video_candidates.append(candidate)
            else:
                audio_candidates.append(candidate)

    chosen_tier = video_candidates or audio_candidates
    if not chosen_tier:
        return None
    chosen_tier.sort(key=lambda p: (-p.stat().st_size, p.name))
    return chosen_tier[0]


class YtdlpError(RuntimeError):
    """Raised when yt-dlp fails or returns without a resolved media file."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        stderr: str,
        command: list[str],
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr
        self.command = command


class DuplicateDownloadError(RuntimeError):
    """Raised when archive.txt skips a URL and no local file can be located."""


class FetchResult(StrictBaseModel):
    """Outcome metadata returned by `YtdlpFetcher.fetch`."""

    url: str = Field(..., min_length=1)
    output_path: Path | None = None
    video_id: str | None = None
    skipped_duplicate: bool = False
    archive_path: Path | None = None
    command: list[str] = Field(default_factory=list)


def format_section_timestamp(seconds: float) -> str:
    """Format non-negative seconds as ``HH:MM:SS.mmm`` for ``yt-dlp --download-sections``."""
    value = float(seconds)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"Section timestamp must be a finite value >= 0.0, got {seconds!r}")
    total_ms = max(0, int(round(value * 1000.0)))
    total_secs, ms = divmod(total_ms, 1000)
    hours, rem_secs = divmod(total_secs, 3600)
    minutes, secs = divmod(rem_secs, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def format_section_spec(start_sec: float, end_sec: float) -> str:
    """Build a ``*HH:MM:SS.mmm-HH:MM:SS.mmm`` argument for ``yt-dlp --download-sections``."""
    start = float(start_sec)
    end = float(end_sec)
    if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
        raise ValueError(
            f"Section interval must satisfy end_sec ({end_sec}) > start_sec ({start_sec})"
        )
    return f"*{format_section_timestamp(start)}-{format_section_timestamp(end)}"


def _normalize_optional_score(score: Any) -> float | None:
    if score is None:
        return None
    val = float(score)
    if not math.isfinite(val):
        return None
    if -1e-6 <= val < 0.0:
        return 0.0
    if 1.0 < val <= 1.0 + 1e-6:
        return 1.0
    if 0.0 <= val <= 1.0:
        return val
    raise ValueError(f"peak_heatmap_value must be in [0.0, 1.0], got {score!r}")


def _merge_scored_windows(
    windows: Sequence[tuple[float, float] | tuple[float, float, float | None]],
    merge_gap_sec: float = 5.0,
    max_duration_sec: float | None = None,
    *,
    merge_adjacent: bool = True,
) -> list[tuple[float, float, float | None]]:
    """Clamp intervals to ``[0.0, max_duration_sec]``, sort, and optionally merge gaps/overlaps."""
    gap = float(merge_gap_sec)
    if not math.isfinite(gap) or gap < 0.0:
        raise ValueError(f"merge_gap_sec must be finite and >= 0.0, got {merge_gap_sec!r}")

    dur_cap: float | None = None
    if max_duration_sec is not None:
        dur_cap = float(max_duration_sec)
        if not math.isfinite(dur_cap):
            raise ValueError(f"max_duration_sec must be finite, got {max_duration_sec!r}")
        if dur_cap <= 0.0:
            return []

    normalized: list[tuple[float, float, float | None]] = []
    for item in windows:
        if len(item) == 2:
            raw_start, raw_end = item
            raw_score: float | None = None
        elif len(item) == 3:
            raw_start, raw_end, raw_score = item
        else:
            raise ValueError(f"Expected 2- or 3-tuple window, got {item!r}")

        start = float(raw_start)
        end = float(raw_end)
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
            continue

        start = max(0.0, start)
        if dur_cap is not None:
            start = min(start, dur_cap)
            end = min(end, dur_cap)
        if end <= start:
            continue

        normalized.append((start, end, _normalize_optional_score(raw_score)))

    if not normalized:
        return []
    if not merge_adjacent:
        return normalized

    normalized.sort(key=lambda win: (win[0], win[1]))
    merged: list[tuple[float, float, float | None]] = [normalized[0]]
    for start, end, score in normalized[1:]:
        prev_start, prev_end, prev_score = merged[-1]
        if start <= prev_end + gap + 1e-9:
            new_end = max(prev_end, end)
            if prev_score is not None and score is not None:
                new_score: float | None = max(prev_score, score)
            else:
                new_score = prev_score if prev_score is not None else score
            merged[-1] = (prev_start, new_end, new_score)
        else:
            merged.append((start, end, score))
    return merged


def merge_time_windows(
    windows: Sequence[tuple[float, float]],
    merge_gap_sec: float = 5.0,
    max_duration_sec: float | None = None,
) -> list[tuple[float, float]]:
    """Clamp intervals to ``[0.0, max_duration_sec]``, sort, and merge overlaps or small gaps."""
    return [
        (start, end)
        for start, end, _ in _merge_scored_windows(
            windows,
            merge_gap_sec=merge_gap_sec,
            max_duration_sec=max_duration_sec,
            merge_adjacent=True,
        )
    ]


def is_in_archive(
    archive_path: Path | str,
    extractor_key: str,
    video_id: str,
) -> bool:
    """Return True when ``<extractor_key> <video_id>`` is already recorded in ``archive_path``."""
    path = Path(archive_path)
    if not path.is_file():
        return False
    norm_key = extractor_key.strip().lower()
    norm_id = video_id.strip()
    if not norm_key or not norm_id:
        return False

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == norm_key and parts[1].strip() == norm_id:
            return True
    return False


def record_in_archive(
    archive_path: Path | str,
    extractor_key: str,
    video_id: str,
) -> bool:
    """Append ``<extractor_key> <video_id>`` to ``archive_path`` if absent; return True if added."""
    norm_key = extractor_key.strip().lower()
    norm_id = video_id.strip()
    if not norm_key or not norm_id:
        raise ValueError(
            f"extractor_key ({extractor_key!r}) and video_id ({video_id!r}) must be non-empty"
        )

    path = Path(archive_path)
    if is_in_archive(path, norm_key, norm_id):
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    needs_leading_newline = False
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as fh:
            fh.seek(-1, 2)
            needs_leading_newline = fh.read(1) not in (b"\n", b"\r")

    with path.open("a", encoding="utf-8", newline="\n") as fh:
        if needs_leading_newline:
            fh.write("\n")
        fh.write(f"{norm_key} {norm_id}\n")
    return True


def _positive_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or parsed <= 0.0:
        return None
    return parsed


def _positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _format_size_bytes(fmt: dict[str, Any], duration_sec: float) -> int | None:
    for key in ("filesize", "filesize_approx"):
        size = _positive_int(fmt.get(key))
        if size is not None:
            return size

    if duration_sec <= 0.0:
        return None
    kbps = _positive_float(fmt.get("tbr"))
    if kbps is None:
        vbr = _positive_float(fmt.get("vbr")) or 0.0
        abr = _positive_float(fmt.get("abr")) or 0.0
        if vbr + abr > 0.0:
            kbps = vbr + abr
    if kbps is None:
        return None
    est = int(round((kbps * 1000.0 / 8.0) * duration_sec))
    return est if est > 0 else None


def _estimate_best_filesize_bytes(
    info: dict[str, Any],
    *,
    max_video_height: int = 1080,
    duration_sec: float = 0.0,
) -> int | None:
    """Estimate full-VOD bytes for ``bestvideo[height<=max_video_height]+bestaudio``."""
    formats = info.get("formats")
    best_video: tuple[tuple[int, bool, float, int], int, int | None] | None = None
    best_audio: tuple[tuple[bool, float, int], int | None] | None = None
    best_muxed: tuple[tuple[int, bool, float, int], int, int | None] | None = None

    if isinstance(formats, list):
        for fmt in formats:
            if not isinstance(fmt, dict):
                continue
            ext = str(fmt.get("ext") or "").strip().lower()
            protocol = str(fmt.get("protocol") or "").strip().lower()
            vcodec = str(fmt.get("vcodec") or "").strip().lower()
            acodec = str(fmt.get("acodec") or "").strip().lower()

            if ext == "mhtml" or protocol == "mhtml":
                continue
            if vcodec == "none" and acodec == "none":
                continue

            height = _positive_int(fmt.get("height")) or 0
            has_video = (vcodec not in ("", "none")) or (vcodec == "" and height > 0)
            has_audio = (acodec not in ("", "none")) or (
                acodec == "" and (_positive_float(fmt.get("abr")) is not None or _positive_int(fmt.get("asr")) is not None)
            )
            if not has_video and not has_audio:
                continue

            size_bytes = _format_size_bytes(fmt, duration_sec)
            bitrate = (
                _positive_float(fmt.get("tbr"))
                or _positive_float(fmt.get("vbr"))
                or _positive_float(fmt.get("abr"))
                or 0.0
            )

            if has_video and not has_audio:
                if height > max_video_height:
                    continue
                rank = (height, size_bytes is not None, bitrate, size_bytes or 0)
                if best_video is None or rank > best_video[0]:
                    best_video = (rank, height, size_bytes)
            elif has_audio and not has_video:
                rank_a = (size_bytes is not None, bitrate, size_bytes or 0)
                if best_audio is None or rank_a > best_audio[0]:
                    best_audio = (rank_a, size_bytes)
            else:
                if height > max_video_height:
                    continue
                rank_m = (height, size_bytes is not None, bitrate, size_bytes or 0)
                if best_muxed is None or rank_m > best_muxed[0]:
                    best_muxed = (rank_m, height, size_bytes)

    dash_height = best_video[1] if best_video is not None else 0
    dash_size: int | None = None
    if best_video is not None and best_audio is not None:
        v_size, a_size = best_video[2], best_audio[1]
        if v_size is not None and a_size is not None:
            dash_size = v_size + a_size
        elif v_size is not None:
            dash_size = v_size
        elif a_size is not None:
            dash_size = a_size
    elif best_video is not None:
        dash_size = best_video[2]

    muxed_height = best_muxed[1] if best_muxed is not None else 0
    muxed_size = best_muxed[2] if best_muxed is not None else None

    if dash_size is not None and (muxed_size is None or dash_height >= muxed_height):
        return dash_size
    if muxed_size is not None:
        return muxed_size

    return _format_size_bytes(info, duration_sec)


def _parse_heatmap(raw_heatmap: Any) -> list[HeatmapPoint]:
    """Normalize yt-dlp ``heatmap`` JSON entries into validated, sorted ``HeatmapPoint`` objects."""
    if not isinstance(raw_heatmap, list):
        return []
    points: list[HeatmapPoint] = []
    for entry in raw_heatmap:
        if not isinstance(entry, dict):
            continue
        try:
            start = float(entry["start_time"])
            end = float(entry["end_time"])
            value = float(entry["value"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(end) and math.isfinite(value)):
            continue
        if -1e-6 <= value < 0.0:
            value = 0.0
        elif 1.0 < value <= 1.0 + 1e-6:
            value = 1.0
        try:
            points.append(HeatmapPoint(start_time=start, end_time=end, value=value))
        except (ValidationError, ValueError):
            continue
    points.sort(key=lambda pt: (pt.start_time, pt.end_time))
    return points


def _parse_single_json_stdout(stdout: str, command: list[str], stderr: str) -> dict[str, Any]:
    raw_text = stdout.strip()
    if raw_text:
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        for line in reversed(stdout.splitlines()):
            candidate = line.strip()
            if not candidate.startswith("{"):
                continue
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

    raise YtdlpError(
        "yt-dlp --dump-single-json returned invalid or empty JSON metadata.",
        returncode=0,
        stderr=stderr,
        command=command,
    )


def probe_vod_metadata(
    url: str,
    cookies_path: Path | str | None = None,
    *,
    ytdlp_bin: str = "yt-dlp",
    max_video_height: int = 1080,
) -> VodMetadata:
    """Probe VOD metadata and optional YouTube heatmap without downloading media or touching archive."""
    cmd: list[str] = [
        ytdlp_bin,
        "--skip-download",
        "--dump-single-json",
        "--no-playlist",
    ]
    if cookies_path is not None:
        cmd.extend(["--cookies", str(cookies_path)])
    cmd.extend(["--", url])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise YtdlpError(
            f"yt-dlp metadata probe failed (exit={proc.returncode}) for '{url}': {proc.stderr.strip()}",
            returncode=proc.returncode,
            stderr=proc.stderr,
            command=cmd,
        )

    info = _parse_single_json_stdout(proc.stdout, cmd, proc.stderr)
    video_id = str(info.get("id") or "").strip()
    if not video_id:
        raise YtdlpError(
            f"yt-dlp metadata JSON missing 'id' for '{url}'.",
            returncode=proc.returncode,
            stderr=proc.stderr,
            command=cmd,
        )

    extractor = str(info.get("extractor_key") or info.get("extractor") or "generic").strip().lower()
    if not extractor:
        extractor = "generic"

    title = str(info.get("title") or "").strip()
    raw_uploader = (
        info.get("channel")
        or info.get("uploader")
        or info.get("uploader_id")
        or info.get("creator")
        or ""
    )
    uploader = str(raw_uploader).strip() or None
    duration_sec = _positive_float(info.get("duration")) or 0.0
    live_status = str(info.get("live_status") or "").strip().lower()
    is_live = bool(info.get("is_live")) or live_status in _LIVE_ACTIVE_STATUSES
    estimated_filesize = _estimate_best_filesize_bytes(
        info,
        max_video_height=max_video_height,
        duration_sec=duration_sec,
    )
    heatmap = _parse_heatmap(info.get("heatmap"))

    return VodMetadata(
        video_id=video_id,
        extractor=extractor,
        title=title,
        uploader=uploader,
        duration_sec=duration_sec,
        is_live=is_live,
        estimated_filesize_bytes=estimated_filesize,
        heatmap=heatmap,
    )


def _resolve_downloaded_file(
    stdout: str,
    target_dir: Path,
    stem_prefix: str,
) -> Path | None:
    _, emitted_path = YtdlpFetcher._parse_emitted_result(stdout)
    if emitted_path is not None and emitted_path.is_file():
        return emitted_path
    if not target_dir.exists():
        return None
    candidates = [p for p in sorted(target_dir.glob(f"{stem_prefix}.*")) if p.is_file()]
    media_candidates = [p for p in candidates if p.suffix.lower() not in _NON_MEDIA_SUFFIXES]
    if media_candidates:
        return media_candidates[0]
    return None


def download_audio_only(
    url: str,
    output_dir: Path | str,
    cookies_path: Path | str | None = None,
    *,
    ytdlp_bin: str = "yt-dlp",
    ffmpeg_bin: str | None = None,
) -> tuple[Path, int]:
    """Download Pass 1 ``bestaudio/best`` stream without ``--download-archive``; return ``(path, bytes)``."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for stale_file in target_dir.glob("pass1_audio.*"):
        if stale_file.is_file():
            stale_file.unlink(missing_ok=True)

    cmd: list[str] = [
        ytdlp_bin,
        "--no-simulate",
        "--no-quiet",
        "--no-playlist",
        "--force-overwrites",
        "-f",
        "bestaudio/best",
        "--paths",
        str(target_dir),
        "-o",
        "pass1_audio.%(ext)s",
        "--print",
        "after_move:OMNICLIPS_RESULT:%(id)s\t%(filepath)s",
    ]
    if cookies_path is not None:
        cmd.extend(["--cookies", str(cookies_path)])
    if ffmpeg_bin and ffmpeg_bin != "ffmpeg":
        cmd.extend(["--ffmpeg-location", ffmpeg_bin])
    cmd.extend(["--", url])

    logger.info("Downloading Pass 1 audio-only stream into '%s'", target_dir)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise YtdlpError(
            f"yt-dlp Pass 1 audio download failed (exit={proc.returncode}) for '{url}': {proc.stderr.strip()}",
            returncode=proc.returncode,
            stderr=proc.stderr,
            command=cmd,
        )

    audio_path = _resolve_downloaded_file(proc.stdout, target_dir, "pass1_audio")
    if audio_path is None:
        raise YtdlpError(
            f"yt-dlp Pass 1 audio download exited 0 without an output filepath for '{url}'.",
            returncode=proc.returncode,
            stderr=proc.stderr,
            command=cmd,
        )

    filesize_bytes = audio_path.stat().st_size if audio_path.is_file() else 0
    return audio_path, filesize_bytes


def probe_media_duration_sec(file_path: Path | str, *, ffprobe_bin: str = "ffprobe") -> float | None:
    """Probe actual container duration in seconds via PyAV, or ``ffprobe`` if PyAV is unavailable."""
    path = Path(file_path)
    if not path.is_file() or path.stat().st_size == 0:
        return None

    try:
        import av
    except ImportError:
        av = None

    if av is not None:
        try:
            with av.open(str(path)) as container:
                if container.duration and container.duration > 0:
                    return round(float(container.duration) / float(av.time_base), 3)
                stream_durations = [
                    float(stream.duration * stream.time_base)
                    for stream in container.streams
                    if stream.duration and stream.time_base
                ]
                if stream_durations:
                    max_dur = max(stream_durations)
                    if max_dur > 0.0:
                        return round(max_dur, 3)
        except Exception:
            pass

    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    parsed = _positive_float(proc.stdout.strip())
    return round(parsed, 3) if parsed is not None else None


def download_sections(
    url: str,
    windows: Sequence[tuple[float, float] | tuple[float, float, float | None]],
    output_dir: Path | str,
    config: IngestConfig | None = None,
    cookies_path: Path | str | None = None,
    *,
    ytdlp_bin: str = "yt-dlp",
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str = "ffprobe",
    max_duration_sec: float | None = None,
    merge_windows: bool = True,
) -> list[DownloadedSection]:
    """Download merged VOD sections via ``--download-sections`` without touching ``archive.txt``."""
    ingest_cfg = config if config is not None else IngestConfig()
    prepared_windows = _merge_scored_windows(
        windows,
        merge_gap_sec=ingest_cfg.merge_gap_sec,
        max_duration_sec=max_duration_sec,
        merge_adjacent=merge_windows,
    )
    if not prepared_windows:
        return []

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    format_selector = (
        f"bestvideo[height<={ingest_cfg.max_video_height}]+bestaudio/"
        f"best[height<={ingest_cfg.max_video_height}]"
    )

    sections: list[DownloadedSection] = []
    total = len(prepared_windows)
    for idx, (start_sec, end_sec, peak_val) in enumerate(prepared_windows, start=1):
        section_id = f"section_{idx:03d}"
        section_spec = format_section_spec(start_sec, end_sec)
        for stale_file in target_dir.glob(f"{section_id}.*"):
            if stale_file.is_file():
                stale_file.unlink(missing_ok=True)

        cmd: list[str] = [
            ytdlp_bin,
            "--no-simulate",
            "--no-quiet",
            "--no-playlist",
            "--force-overwrites",
            "--download-sections",
            section_spec,
        ]
        if ingest_cfg.force_keyframes_at_cuts:
            cmd.append("--force-keyframes-at-cuts")
        if ingest_cfg.use_no_direct_merge:
            cmd.extend(["--compat-options", "no-direct-merge"])
        cmd.extend(
            [
                "-f",
                format_selector,
                "--merge-output-format",
                "mp4",
                "--paths",
                str(target_dir),
                "-o",
                f"{section_id}.%(ext)s",
                "--print",
                "after_move:OMNICLIPS_RESULT:%(id)s\t%(filepath)s",
            ]
        )
        if cookies_path is not None:
            cmd.extend(["--cookies", str(cookies_path)])
        if ffmpeg_bin and ffmpeg_bin != "ffmpeg":
            cmd.extend(["--ffmpeg-location", ffmpeg_bin])
        cmd.extend(["--", url])

        logger.info(
            "Downloading Pass 2 %s (%s) into '%s'",
            section_id,
            section_spec,
            target_dir,
        )
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise YtdlpError(
                f"yt-dlp section download failed for {section_id} ({section_spec}, exit={proc.returncode}): "
                f"{proc.stderr.strip()}",
                returncode=proc.returncode,
                stderr=proc.stderr,
                command=cmd,
            )

        file_path = _resolve_downloaded_file(proc.stdout, target_dir, section_id)
        if file_path is None:
            raise YtdlpError(
                f"yt-dlp section download for {section_id} exited 0 without returning an output path.",
                returncode=proc.returncode,
                stderr=proc.stderr,
                command=cmd,
            )

        filesize_bytes = file_path.stat().st_size if file_path.is_file() else 0
        actual_duration = probe_media_duration_sec(file_path, ffprobe_bin=ffprobe_bin)
        sections.append(
            DownloadedSection(
                section_id=section_id,
                vod_start_sec=start_sec,
                vod_end_sec=end_sec,
                file_path=file_path,
                actual_duration_sec=actual_duration,
                peak_heatmap_value=peak_val,
                filesize_bytes=filesize_bytes,
            )
        )

        if idx < total and ingest_cfg.inter_section_delay_sec > 0.0:
            time.sleep(ingest_cfg.inter_section_delay_sec)

    return sections


class YtdlpFetcher:
    """Downloads YouTube VODs or active livestreams into `./data/raw/` via yt-dlp."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def _resolve_binary(self) -> str:
        """Locate the configured yt-dlp executable on disk or PATH."""
        from audio.stem_cleaner import resolve_executable_path

        configured = self.config.binaries.yt_dlp
        resolved = resolve_executable_path(configured)
        if resolved is not None:
            return str(resolved)
        raise FileNotFoundError(
            f"yt-dlp executable '{configured}' not found. Install it with: pip install yt-dlp"
        )

    def _resolve_cookies(self, cookies_path: Path | None) -> Path | None:
        """Validate an explicit cookies file or auto-detect the configured cookies path."""
        if cookies_path is not None:
            if not cookies_path.is_file():
                raise FileNotFoundError(f"Netscape cookies file not found: '{cookies_path}'")
            return cookies_path
        default_cookies = self.config.paths.ytdlp_cookies
        return default_cookies if default_cookies.is_file() else None

    def build_command(
        self,
        url: str,
        *,
        output_dir: Path | None = None,
        live_from_start: bool = False,
        cookies_path: Path | None = None,
        archive_path: Path | None = None,
        use_archive: bool = True,
        format_selector: str = "bv*+ba/b",
        merge_output_format: str = "mp4",
        wait_for_video: int | None = None,
        binary: str | None = None,
    ) -> list[str]:
        """Construct the exact yt-dlp CLI argument vector without shell interpolation."""
        target_dir = output_dir or self.config.paths.raw_dir
        resolved_archive = archive_path or self.config.paths.ytdlp_archive
        resolved_cookies = self._resolve_cookies(cookies_path)

        cmd: list[str] = [
            binary or self.config.binaries.yt_dlp,
            "--no-playlist",
            "--no-simulate",
            "--no-quiet",
            "--restrict-filenames",
            "-f",
            format_selector,
            "--merge-output-format",
            merge_output_format,
            "--paths",
            str(target_dir),
            "-o",
            "%(id)s_%(title).80B.%(ext)s",
            "--print",
            "after_move:OMNICLIPS_RESULT:%(id)s\t%(filepath)s",
        ]

        if use_archive:
            cmd.extend(["--download-archive", str(resolved_archive)])
        if live_from_start:
            cmd.append("--live-from-start")
        if wait_for_video is not None:
            cmd.extend(["--wait-for-video", str(wait_for_video)])
        if resolved_cookies is not None:
            cmd.extend(["--cookies", str(resolved_cookies)])
        if self.config.binaries.ffmpeg != "ffmpeg":
            cmd.extend(["--ffmpeg-location", self.config.binaries.ffmpeg])

        cmd.extend(["--", url])
        return cmd

    @staticmethod
    def _find_archived_file(output_dir: Path, combined_output: str) -> tuple[str | None, Path | None]:
        """Extract the skipped video ID from yt-dlp output and locate any complete local copy."""
        match = _ARCHIVE_SKIP_RE.search(combined_output)
        if match is None:
            return None, None
        video_id = match.group(1)
        return video_id, find_local_file_for_video_id(output_dir, video_id)

    @staticmethod
    def _parse_emitted_result(stdout: str) -> tuple[str | None, Path | None]:
        """Parse the final `OMNICLIPS_RESULT:<id>\t<filepath>` marker emitted by yt-dlp."""
        last_record: tuple[str | None, Path | None] = (None, None)
        for line in stdout.splitlines():
            if not line.startswith("OMNICLIPS_RESULT:"):
                continue
            payload = line.removeprefix("OMNICLIPS_RESULT:")
            if "\t" not in payload:
                continue
            raw_id, raw_path = payload.split("\t", 1)
            filepath = raw_path.strip()
            if filepath:
                last_record = (raw_id.strip() or None, Path(filepath))
        return last_record

    def fetch(
        self,
        url: str,
        *,
        output_dir: Path | None = None,
        live_from_start: bool = False,
        cookies_path: Path | None = None,
        archive_path: Path | None = None,
        use_archive: bool = True,
        format_selector: str = "bv*+ba/b",
        merge_output_format: str = "mp4",
        wait_for_video: int | None = None,
    ) -> FetchResult:
        """Download a VOD or active livestream into `raw_dir` with archive deduplication."""
        resolved_binary = self._resolve_binary()
        target_dir = output_dir or self.config.paths.raw_dir
        resolved_archive = archive_path or self.config.paths.ytdlp_archive

        target_dir.mkdir(parents=True, exist_ok=True)
        if use_archive:
            resolved_archive.parent.mkdir(parents=True, exist_ok=True)

        cmd = self.build_command(
            url,
            output_dir=target_dir,
            live_from_start=live_from_start,
            cookies_path=cookies_path,
            archive_path=resolved_archive,
            use_archive=use_archive,
            format_selector=format_selector,
            merge_output_format=merge_output_format,
            wait_for_video=wait_for_video,
            binary=resolved_binary,
        )

        logger.info("Executing yt-dlp download into '%s' (live_from_start=%s)", target_dir, live_from_start)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise YtdlpError(
                f"yt-dlp failed (exit={proc.returncode}) for '{url}': {proc.stderr.strip()}",
                returncode=proc.returncode,
                stderr=proc.stderr,
                command=cmd,
            )

        video_id, output_path = self._parse_emitted_result(proc.stdout)
        if output_path is not None:
            return FetchResult(
                url=url,
                output_path=output_path,
                video_id=video_id,
                skipped_duplicate=False,
                archive_path=resolved_archive if use_archive else None,
                command=cmd,
            )

        combined_output = f"{proc.stdout}\n{proc.stderr}"
        if "has already been recorded in the archive" in combined_output:
            archived_id, existing_path = self._find_archived_file(target_dir, combined_output)
            logger.info(
                "yt-dlp skipped duplicate video_id=%s already in archive '%s' (local=%s)",
                archived_id,
                resolved_archive,
                existing_path,
            )
            return FetchResult(
                url=url,
                output_path=existing_path,
                video_id=archived_id,
                skipped_duplicate=True,
                archive_path=resolved_archive if use_archive else None,
                command=cmd,
            )

        raise YtdlpError(
            f"yt-dlp exited with code 0 but did not emit a downloaded filepath for '{url}'.",
            returncode=proc.returncode,
            stderr=proc.stderr,
            command=cmd,
        )

    def fetch_to_manifest(
        self,
        url: str,
        *,
        job_id: str | None = None,
        **fetch_kwargs: Any,
    ) -> JobManifest:
        """Download `url` and construct a validated `JobManifest` targeting the saved file."""
        result = self.fetch(url, **fetch_kwargs)
        if result.output_path is None:
            if result.skipped_duplicate:
                raise DuplicateDownloadError(
                    f"URL '{url}' (video_id={result.video_id}) already recorded in archive "
                    f"'{result.archive_path}' and no local video file was found."
                )
            raise YtdlpError(
                f"yt-dlp completed without returning an output file for '{url}'.",
                returncode=0,
                stderr="",
                command=result.command,
            )

        resolved_job_id = job_id or result.video_id or result.output_path.stem
        return JobManifest(job_id=resolved_job_id, source_path=result.output_path)

    def probe_vod_metadata(
        self,
        url: str,
        *,
        cookies_path: Path | None = None,
    ) -> VodMetadata:
        """Probe remote VOD metadata and optional heatmap using configured ``yt-dlp`` and cookies."""
        resolved_binary = self._resolve_binary()
        resolved_cookies = self._resolve_cookies(cookies_path)
        return probe_vod_metadata(
            url,
            cookies_path=resolved_cookies,
            ytdlp_bin=resolved_binary,
            max_video_height=self.config.ingest.max_video_height,
        )

    def download_audio_only(
        self,
        url: str,
        output_dir: Path,
        *,
        cookies_path: Path | None = None,
    ) -> tuple[Path, int]:
        """Download Pass 1 ``bestaudio/best`` stream into ``output_dir`` without touching archive."""
        resolved_binary = self._resolve_binary()
        resolved_cookies = self._resolve_cookies(cookies_path)
        return download_audio_only(
            url,
            output_dir,
            cookies_path=resolved_cookies,
            ytdlp_bin=resolved_binary,
            ffmpeg_bin=self.config.binaries.ffmpeg,
        )

    def download_sections(
        self,
        url: str,
        windows: Sequence[tuple[float, float] | tuple[float, float, float | None]],
        output_dir: Path,
        *,
        config: IngestConfig | None = None,
        cookies_path: Path | None = None,
        max_duration_sec: float | None = None,
        merge_windows: bool = True,
    ) -> list[DownloadedSection]:
        """Download merged VOD sections using configured ``ingest`` settings and ``yt-dlp`` binary."""
        resolved_binary = self._resolve_binary()
        resolved_cookies = self._resolve_cookies(cookies_path)
        return download_sections(
            url,
            windows,
            output_dir,
            config=config or self.config.ingest,
            cookies_path=resolved_cookies,
            ytdlp_bin=resolved_binary,
            ffmpeg_bin=self.config.binaries.ffmpeg,
            ffprobe_bin=self.config.binaries.ffprobe,
            max_duration_sec=max_duration_sec,
            merge_windows=merge_windows,
        )

    def find_local_file_for_video_id(
        self,
        video_id: str,
        *,
        output_dir: Path | None = None,
    ) -> Path | None:
        """Locate an already-downloaded complete media file for `video_id` in `raw_dir`."""
        return find_local_file_for_video_id(output_dir or self.config.paths.raw_dir, video_id)

    def is_in_archive(
        self,
        extractor_key: str,
        video_id: str,
        *,
        archive_path: Path | None = None,
    ) -> bool:
        """Check whether ``<extractor_key> <video_id>`` exists in the configured archive file."""
        return is_in_archive(archive_path or self.config.paths.ytdlp_archive, extractor_key, video_id)

    def record_in_archive(
        self,
        extractor_key: str,
        video_id: str,
        *,
        archive_path: Path | None = None,
    ) -> bool:
        """Record ``<extractor_key> <video_id>`` into the configured archive file post-success."""
        return record_in_archive(archive_path or self.config.paths.ytdlp_archive, extractor_key, video_id)


def ingest_multi_source_audio_pass1(
    urls: Sequence[str],
    work_dir: Path | str,
    config: AppConfig,
    *,
    cookies_path: Path | None = None,
    ignore_archive: bool = False,
    fetcher: YtdlpFetcher | None = None,
    manifest: JobManifest | None = None,
) -> list[SourceAsset]:
    """Probe metadata and download Pass 1 audio-only streams for multiple source URLs.

    Respects ``archive.txt`` during source probing without emitting ``--download-archive`` on
    audio-only or Pass 2 ``--download-sections`` pulls.
    """
    cleaned_urls: list[str] = []
    seen_urls: set[str] = set()
    for raw in urls:
        cleaned = (raw or "").strip()
        if cleaned and cleaned not in seen_urls:
            seen_urls.add(cleaned)
            cleaned_urls.append(cleaned)
    if not cleaned_urls:
        raise ValueError("ingest_multi_source_audio_pass1 requires at least one non-empty URL or path.")

    active_fetcher = fetcher or YtdlpFetcher(config)
    sources_root = Path(work_dir) / "sources"
    sources_root.mkdir(parents=True, exist_ok=True)

    assets: list[SourceAsset] = []
    skipped_archived: list[str] = []
    last_error: Exception | None = None

    for raw_url in cleaned_urls:
        if not raw_url.lower().startswith(("http://", "https://")):
            local_path = Path(raw_url)
            if local_path.is_file():
                source_id = f"src_{len(assets) + 1:02d}"
                dur = probe_media_duration_sec(local_path, ffprobe_bin=config.binaries.ffprobe)
                assets.append(
                    SourceAsset(
                        source_id=source_id,
                        local_path=local_path,
                        title=local_path.stem,
                        duration_sec=dur,
                        audio_source_path=local_path,
                    )
                )
                continue

        try:
            meta = active_fetcher.probe_vod_metadata(raw_url, cookies_path=cookies_path)
            if (not ignore_archive) and active_fetcher.is_in_archive(meta.extractor, meta.video_id):
                logger.info(
                    "[Stage 1] Skipping archived source '%s' (%s %s) in multi-source Pass 1.",
                    raw_url,
                    meta.extractor,
                    meta.video_id,
                )
                skipped_archived.append(raw_url)
                continue

            source_id = f"src_{len(assets) + 1:02d}"
            src_dir = sources_root / source_id
            src_dir.mkdir(parents=True, exist_ok=True)
            (src_dir / "vod_metadata.json").write_text(
                meta.model_dump_json(indent=2),
                encoding="utf-8",
            )
            audio_path, _ = active_fetcher.download_audio_only(
                raw_url,
                src_dir,
                cookies_path=cookies_path,
            )
            assets.append(
                SourceAsset(
                    source_id=source_id,
                    url=raw_url,
                    title=meta.title or meta.video_id,
                    creator_name=meta.uploader,
                    duration_sec=meta.duration_sec if meta.duration_sec > 0.0 else None,
                    audio_source_path=audio_path,
                )
            )
        except Exception as exc:
            logger.warning(
                "[Stage 1] Multi-source Pass 1 failed for '%s' (%s); continuing with remaining sources.",
                raw_url,
                exc,
            )
            last_error = exc

    if not assets:
        if skipped_archived and last_error is None:
            raise DuplicateDownloadError(
                f"All {len(skipped_archived)} multi-source URL(s) were already recorded in archive "
                f"'{config.paths.ytdlp_archive}'."
            )
        if last_error is not None:
            raise last_error

    if manifest is not None:
        manifest.extra_sources = list(assets)
    return assets


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 1 yt-dlp downloads."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 1 yt-dlp fetcher")
    parser.add_argument("url", help="YouTube VOD or livestream URL")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--output-dir", type=Path, help="Override download directory (defaults to paths.raw_dir)")
    parser.add_argument("--live-from-start", action="store_true", help="Download livestream from start")
    parser.add_argument("--cookies", type=Path, help="Path to Netscape cookies.txt file")
    parser.add_argument("--archive", type=Path, help="Override archive.txt deduplication path")
    parser.add_argument("--no-archive", action="store_true", help="Disable download-archive deduplication")
    parser.add_argument("--job-id", type=str, help="Optional JobManifest ID override")
    parser.add_argument("--dry-run", action="store_true", help="Print yt-dlp command without executing")
    parser.add_argument(
        "--run-pipeline",
        action="store_true",
        help="Invoke orchestrator.py after download completes",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Stage 1 yt-dlp media ingestion."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from orchestrator import OmniClipsOrchestrator, load_config

    config = load_config(args.config)
    fetcher = YtdlpFetcher(config)

    if args.dry_run:
        cmd = fetcher.build_command(
            args.url,
            output_dir=args.output_dir,
            live_from_start=args.live_from_start,
            cookies_path=args.cookies,
            archive_path=args.archive,
            use_archive=not args.no_archive,
        )
        logger.info("Dry-run yt-dlp command: %s", cmd)
        return 0

    manifest = fetcher.fetch_to_manifest(
        args.url,
        job_id=args.job_id,
        output_dir=args.output_dir,
        live_from_start=args.live_from_start,
        cookies_path=args.cookies,
        archive_path=args.archive,
        use_archive=not args.no_archive,
    )
    logger.info("Fetched source='%s' for job_id='%s'", manifest.source_path, manifest.job_id)

    if args.run_pipeline:
        result = OmniClipsOrchestrator(config).run(manifest)
        logger.info("Pipeline finished for job '%s' with status=%s", result.job_id, result.status.value)

    return 0


if __name__ == "__main__":
    sys.exit(main())
