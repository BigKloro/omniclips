"""Stage 4 pysubs2 `.ass` safe-zone captions, single-pass FFmpeg render, and R128 audio polish."""

import argparse
import json
import logging
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from pydantic import Field, model_validator

from schemas import (
    AppConfig,
    ClipAudioStats,
    ClipSpec,
    ClipTracking,
    CropBox,
    CropMode,
    FrameTracking,
    HookBoxStyle,
    HookOverlayConfig,
    JobManifest,
    SplitScreenLayout,
    StrictBaseModel,
    TrackingDocument,
    TranscriptDocument,
    WordTimestamp,
)

logger = logging.getLogger("omniclips.assembly.captions")


def resolve_clip_video_path(clip: ClipSpec, fallback_source: Path) -> Path:
    """Resolve active video path for ``clip`` (`clip.clip_source_path` in Two-Pass mode)."""
    return clip.clip_source_path if clip.clip_source_path is not None else fallback_source


def resolve_clip_audio_stems(
    clip: ClipSpec,
    *,
    active_video: Path,
    fallback_vocals: Path | None = None,
    fallback_accompaniment: Path | None = None,
    require_existing: bool = False,
) -> tuple[Path | None, Path | None]:
    """Resolve active vocals & accompaniment stems for ``clip``, rejecting ``active_video`` matches."""
    raw_vocals = clip.clip_vocals_path if clip.clip_vocals_path is not None else fallback_vocals
    raw_accomp = (
        clip.clip_accompaniment_path
        if clip.clip_accompaniment_path is not None
        else fallback_accompaniment
    )
    vocals = (
        raw_vocals
        if (
            raw_vocals is not None
            and raw_vocals != active_video
            and (not require_existing or raw_vocals.is_file())
        )
        else None
    )
    accomp = (
        raw_accomp
        if (
            raw_accomp is not None
            and raw_accomp != active_video
            and (not require_existing or raw_accomp.is_file())
        )
        else None
    )
    return vocals, accomp


def resolve_clip_transcript(
    clip: ClipSpec,
    fallback_transcript: TranscriptDocument,
    *,
    work_dir: Path | None = None,
    section_transcripts: dict[Path, TranscriptDocument] | None = None,
) -> TranscriptDocument:
    """Resolve exact section-local ``TranscriptDocument`` for ``clip`` if present."""
    if (
        section_transcripts is not None
        and clip.clip_source_path is not None
        and clip.clip_source_path in section_transcripts
    ):
        return section_transcripts[clip.clip_source_path]

    candidates: list[Path] = []
    if work_dir is not None:
        candidates.append(work_dir / "transcripts" / f"{clip.clip_id}.json")
    if clip.clip_source_path is not None:
        candidates.append(clip.clip_source_path.parent / clip.clip_source_path.stem / "transcript.json")

    for cand in candidates:
        if cand.is_file():
            try:
                return TranscriptDocument.load(cand)
            except Exception as exc:
                logger.warning("[Stage 4] Failed loading per-clip transcript '%s': %s", cand, exc)
    return fallback_transcript

_SENTENCE_END_RE = re.compile(r"[.!?][\"'\)\]]*$")
_LEADING_PUNCT_RE = re.compile(r"^([\"'“‘(\[{]+)")
_TRAILING_PUNCT_RE = re.compile(r"([\"'”’)\]},.!?;:]+)$")

SPEAKER_PALETTE: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "SPEAKER_00": ((255, 255, 255), (255, 230, 0)),
    "SPEAKER_01": ((125, 249, 255), (0, 255, 156)),
    "SPEAKER_02": ((255, 179, 230), (255, 107, 53)),
    "SPEAKER_03": ((216, 180, 254), (56, 189, 248)),
}
_ORDERED_PALETTE = list(SPEAKER_PALETTE.values())


class AssemblySubprocessError(RuntimeError):
    """Raised when FFmpeg or Editly exits with a non-zero status code."""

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


class CaptionChunk(StrictBaseModel):
    """Short 1-3 word caption phrase grouped by speaker and pacing."""

    speaker: str = Field(..., min_length=1)
    words: list[WordTimestamp] = Field(..., min_length=1)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "CaptionChunk":
        if self.end_sec < self.start_sec:
            raise ValueError(
                f"CaptionChunk must have end_sec ({self.end_sec}) >= start_sec ({self.start_sec})"
            )
        return self


def get_speaker_colors(
    speaker: str | None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return `(base_rgb, active_rgb)` colors for a pyannote speaker label."""
    if not speaker:
        return _ORDERED_PALETTE[0]
    if speaker in SPEAKER_PALETTE:
        return SPEAKER_PALETTE[speaker]
    digest = sum(ord(ch) for ch in speaker)
    return _ORDERED_PALETTE[digest % len(_ORDERED_PALETTE)]


_HEX_COLOR_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")


def parse_hex_rgb(hex_color: str | None) -> tuple[int, int, int] | None:
    """Parse a `#RRGGBB` or `RRGGBB` hex string into an `(r, g, b)` integer tuple."""
    if not hex_color:
        return None
    match = _HEX_COLOR_RE.match(hex_color.strip())
    if match is None:
        return None
    raw = match.group(1)
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def rgb_to_ass_bgr(r: int, g: int, b: int) -> str:
    """Convert `(r, g, b)` integers to an ASS inline hex color `&HBBGGRR&`."""
    return f"&H{b:02X}{g:02X}{r:02X}&"


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a file path for FFmpeg's single-quoted `ass=filename='...'` filtergraph syntax."""
    escaped = path.as_posix()
    escaped = escaped.replace("\\", "\\\\")
    escaped = escaped.replace(":", "\\:")
    escaped = escaped.replace("'", "'\\\\\\''")
    escaped = escaped.replace("[", "\\[").replace("]", "\\]")
    return escaped


def _build_ass_filter(subtitles_ass: Path, fonts_dir: Path | None = None) -> str:
    escaped_ass = escape_ffmpeg_filter_path(subtitles_ass)
    if fonts_dir is not None:
        escaped_fonts = escape_ffmpeg_filter_path(fonts_dir)
        return f"ass=filename='{escaped_ass}':fontsdir='{escaped_fonts}'"
    return f"ass=filename='{escaped_ass}'"


def _escape_ass_word(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _split_word_punctuation(token: str) -> tuple[str, str, str]:
    lead_match = _LEADING_PUNCT_RE.match(token)
    lead = lead_match.group(1) if lead_match else ""
    rest = token[len(lead) :]
    trail_match = _TRAILING_PUNCT_RE.search(rest)
    trail = trail_match.group(1) if trail_match else ""
    core = rest[: len(rest) - len(trail)] if trail else rest
    return lead, core, trail


def normalize_transcript_words(
    words: list[dict[str, Any]],
    overrides_path: str | Path | None,
) -> list[dict[str, Any]]:
    """Apply case-insensitive dictionary replacements while preserving word timestamps."""
    if not words:
        return []
    if not overrides_path:
        return [dict(w) for w in words]

    path = Path(overrides_path)
    if not path.is_file():
        return [dict(w) for w in words]

    raw_mapping = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw_mapping, dict):
        raise ValueError(
            f"Vocab overrides file '{path}' must contain a JSON object mapping strings to strings."
        )

    norm_map: dict[str, str] = {}
    for raw_key, raw_val in raw_mapping.items():
        norm_key = " ".join(str(raw_key).strip().lower().split())
        norm_val = str(raw_val).strip()
        if norm_key and norm_val:
            norm_map[norm_key] = norm_val

    if not norm_map:
        return [dict(w) for w in words]

    max_phrase_len = max(len(k.split()) for k in norm_map)
    normalized: list[dict[str, Any]] = []
    idx = 0
    total = len(words)

    while idx < total:
        matched_span = 0
        matched_replacement = ""
        matched_lead = ""
        matched_trail = ""

        upper_k = min(max_phrase_len, total - idx)
        for k in range(upper_k, 1, -1):
            span = words[idx : idx + k]
            if len({w.get("speaker") for w in span}) > 1:
                continue

            raw_tokens = [str(w.get("word", "")).strip() for w in span]
            raw_phrase = " ".join(t.lower() for t in raw_tokens if t)
            if raw_phrase in norm_map and len(raw_tokens) == k:
                matched_span = k
                matched_replacement = norm_map[raw_phrase]
                matched_lead = ""
                matched_trail = ""
                break

            split_parts = [_split_word_punctuation(t) for t in raw_tokens]
            if any(not core for _, core, _ in split_parts):
                continue
            if any(trail for _, _, trail in split_parts[:-1]):
                continue
            if any(lead for lead, _, _ in split_parts[1:]):
                continue

            core_phrase = " ".join(core.lower() for _, core, _ in split_parts)
            if core_phrase in norm_map:
                matched_span = k
                matched_replacement = norm_map[core_phrase]
                matched_lead = split_parts[0][0]
                matched_trail = split_parts[-1][2]
                break

        if matched_span > 1:
            span = words[idx : idx + matched_span]
            rep_tokens = matched_replacement.split()
            if len(rep_tokens) == matched_span:
                for offset, orig in enumerate(span):
                    entry = dict(orig)
                    tok = rep_tokens[offset]
                    if offset == 0:
                        tok = f"{matched_lead}{tok}"
                    if offset == matched_span - 1:
                        tok = f"{tok}{matched_trail}"
                    entry["word"] = tok
                    normalized.append(entry)
            else:
                merged = dict(span[0])
                merged["word"] = f"{matched_lead}{matched_replacement}{matched_trail}"
                merged["start"] = span[0]["start"]
                merged["end"] = span[-1]["end"]
                probs = [
                    float(w["probability"])
                    for w in span
                    if w.get("probability") is not None
                ]
                if probs:
                    merged["probability"] = round(sum(probs) / len(probs), 4)
                normalized.append(merged)
            idx += matched_span
            continue

        entry = dict(words[idx])
        raw_word = str(entry.get("word", "")).strip()
        raw_lower = " ".join(raw_word.lower().split())
        if raw_lower in norm_map:
            entry["word"] = norm_map[raw_lower]
        else:
            lead, core, trail = _split_word_punctuation(raw_word)
            core_lower = " ".join(core.lower().split())
            if core_lower and core_lower in norm_map:
                entry["word"] = f"{lead}{norm_map[core_lower]}{trail}"
        normalized.append(entry)
        idx += 1

    return normalized


def _chunk_char_len(words: Sequence[WordTimestamp]) -> int:
    return sum(len(w.word.strip()) for w in words) + max(0, len(words) - 1)


def _group_relative_words_into_chunks(
    rel_words: Sequence[WordTimestamp],
    *,
    group_keys: Sequence[Any] | None = None,
    max_words_per_chunk: int = 3,
    max_chars_per_chunk: int = 18,
    pause_split_sec: float = 0.45,
    balance_orphans: bool = True,
) -> list[tuple[CaptionChunk, Any]]:
    """Group clip-relative words into balanced caption chunks respecting optional segment keys."""
    if not rel_words:
        return []

    keys = list(group_keys) if group_keys is not None else [None] * len(rel_words)
    raw_groups: list[tuple[str, Any, list[WordTimestamp]]] = []
    buf: list[WordTimestamp] = []
    curr_speaker = rel_words[0].speaker or "SPEAKER_00"
    curr_key = keys[0]

    def flush() -> None:
        nonlocal buf
        if buf:
            raw_groups.append((curr_speaker, curr_key, list(buf)))
            buf = []

    for word, g_key in zip(rel_words, keys):
        w_speaker = word.speaker or "SPEAKER_00"
        if buf:
            gap = word.start - buf[-1].end
            projected_chars = _chunk_char_len(buf) + 1 + len(word.word.strip())
            if (
                len(buf) >= max_words_per_chunk
                or w_speaker != curr_speaker
                or g_key != curr_key
                or gap > pause_split_sec
                or (max_chars_per_chunk > 0 and projected_chars > max_chars_per_chunk)
            ):
                flush()
                curr_speaker = w_speaker
                curr_key = g_key
        else:
            curr_speaker = w_speaker
            curr_key = g_key

        buf.append(word)
        if _SENTENCE_END_RE.search(word.word):
            flush()

    flush()

    if balance_orphans and max_words_per_chunk >= 3:
        idx = 0
        while idx + 1 < len(raw_groups):
            sp_a, key_a, words_a = raw_groups[idx]
            sp_b, key_b, words_b = raw_groups[idx + 1]
            if (
                sp_a == sp_b
                and key_a == key_b
                and len(words_a) == 3
                and len(words_b) == 1
                and not _SENTENCE_END_RE.search(words_a[-1].word)
                and (words_b[0].start - words_a[-1].end) <= pause_split_sec
            ):
                shifted = [words_a[-1], words_b[0]]
                if max_chars_per_chunk <= 0 or _chunk_char_len(shifted) <= max_chars_per_chunk:
                    raw_groups[idx] = (sp_a, key_a, words_a[:-1])
                    raw_groups[idx + 1] = (sp_b, key_b, shifted)
            idx += 1

    return [
        (
            CaptionChunk(
                speaker=sp,
                words=grp,
                start_sec=grp[0].start,
                end_sec=grp[-1].end,
            ),
            g_key,
        )
        for sp, g_key, grp in raw_groups
    ]


def chunk_words_for_clip(
    words: Sequence[WordTimestamp],
    clip_start_sec: float,
    clip_end_sec: float,
    *,
    max_words_per_chunk: int = 3,
    max_chars_per_chunk: int = 18,
    pause_split_sec: float = 0.45,
    balance_orphans: bool = True,
) -> list[CaptionChunk]:
    """Slice transcript words to `[clip_start_sec, clip_end_sec]`, wrap by char budget & balance orphans."""
    clip_duration = max(0.0, clip_end_sec - clip_start_sec)
    rel_words: list[WordTimestamp] = []
    for word in words:
        if word.end <= clip_start_sec or word.start >= clip_end_sec:
            continue
        rel_start = round(max(0.0, word.start - clip_start_sec), 3)
        rel_end = round(max(rel_start, min(clip_duration, word.end - clip_start_sec)), 3)
        rel_words.append(word.model_copy(update={"start": rel_start, "end": rel_end}))

    grouped = _group_relative_words_into_chunks(
        rel_words,
        max_words_per_chunk=max_words_per_chunk,
        max_chars_per_chunk=max_chars_per_chunk,
        pause_split_sec=pause_split_sec,
        balance_orphans=balance_orphans,
    )
    return [chunk for chunk, _ in grouped]


def format_active_word_ass_text(
    words: Sequence[WordTimestamp],
    active_index: int,
    *,
    base_rgb: tuple[int, int, int],
    active_rgb: tuple[int, int, int],
    active_word_scale_y: int = 106,
    uppercase: bool = False,
) -> str:
    """Format an ASS line highlighting `words[active_index]` with jitter-free vertical emphasis."""
    base_bgr = rgb_to_ass_bgr(*base_rgb)
    active_bgr = rgb_to_ass_bgr(*active_rgb)

    parts: list[str] = []
    for idx, word in enumerate(words):
        raw = word.word.upper() if uppercase else word.word
        safe = _escape_ass_word(raw)
        if idx == active_index:
            parts.append(
                f"{{\\c{active_bgr}\\fscy{active_word_scale_y}}}{safe}{{\\c{base_bgr}\\fscy100}}"
            )
        else:
            parts.append(safe)
    return " ".join(parts)


def _median_crop_box(boxes: Sequence[CropBox]) -> CropBox:
    mid = len(boxes) // 2
    x = sorted(b.x for b in boxes)[mid]
    y = sorted(b.y for b in boxes)[mid]
    w = sorted(b.width for b in boxes)[mid]
    h = sorted(b.height for b in boxes)[mid]
    max_right = max(b.x + b.width for b in boxes)
    max_bottom = max(b.y + b.height for b in boxes)
    return CropBox(
        x=max(0, min(x, max(0, max_right - w))),
        y=max(0, min(y, max(0, max_bottom - h))),
        width=w,
        height=h,
    )


def _median_split_layout(layouts: Sequence[SplitScreenLayout]) -> SplitScreenLayout:
    mid = len(layouts) // 2
    rep = layouts[mid]
    return SplitScreenLayout(
        facecam_crop=_median_crop_box([l.facecam_crop for l in layouts]),
        gameplay_crop=_median_crop_box([l.gameplay_crop for l in layouts]),
        facecam_corner=rep.facecam_corner,
        facecam_ratio=rep.facecam_ratio,
        gameplay_ratio=rep.gameplay_ratio,
    )


def _resolve_clip_layout(
    clip: ClipSpec,
    clip_tracking: ClipTracking | None,
    *,
    default_facecam_ratio: float = 0.35,
) -> tuple[CropMode, SplitScreenLayout | None, CropBox | None, CropBox | None, float]:
    """Resolve effective `(crop_mode, split_layout, primary_crop, facecam_only_crop, facecam_ratio)`."""
    if clip.crop_mode == "blurred_bg":
        return "blurred_bg", None, None, None, default_facecam_ratio
    if clip_tracking is None:
        return clip.crop_mode, None, None, None, default_facecam_ratio

    if clip_tracking.layout_segments:
        seg = clip_tracking.layout_segments[0]
        split_layout = seg.split_layout
        primary_crop = seg.primary_crop
        if primary_crop is None and clip_tracking.frames:
            primary_crop = _median_crop_box([f.primary_crop for f in clip_tracking.frames])
        fc_only = split_layout.facecam_crop if split_layout is not None else clip_tracking.calibrated_webcam_box
        ratio = (
            seg.facecam_ratio
            if seg.facecam_ratio is not None
            else (split_layout.facecam_ratio if split_layout is not None else default_facecam_ratio)
        )
        return seg.crop_mode, split_layout, primary_crop, fc_only, ratio

    frames = clip_tracking.frames
    splits = [f.split_layout for f in frames if f.split_layout is not None]
    split_layout = _median_split_layout(splits) if splits else None
    primary_crop = _median_crop_box([f.primary_crop for f in frames]) if frames else None
    fc_only = (
        split_layout.facecam_crop
        if split_layout is not None
        else clip_tracking.calibrated_webcam_box
    )
    ratio = split_layout.facecam_ratio if split_layout is not None else default_facecam_ratio
    return clip_tracking.crop_mode, split_layout, primary_crop, fc_only, ratio


@dataclass(frozen=True, slots=True)
class TimelineSubSpan:
    """Canonical intersection of `EditSegment` and `LayoutSegment` with compacted timeline bounds."""

    source_start_sec: float
    source_end_sec: float
    out_start_sec: float
    out_end_sec: float
    edit_index: int
    is_jump_cut_before: bool
    crop_mode: CropMode
    facecam_ratio: float
    split_layout: SplitScreenLayout | None
    primary_crop: CropBox | None
    facecam_only_crop: CropBox | None


def build_compacted_timeline_map(
    clip: ClipSpec,
    clip_tracking: ClipTracking | None = None,
    *,
    default_facecam_ratio: float = 0.35,
    jump_cut_crossfade_ms: int = 15,
) -> list[TimelineSubSpan]:
    """Intersect source-relative `EditSegment` and `LayoutSegment` spans onto compacted output time."""
    edit_spans: list[tuple[float, float]] = (
        [(float(seg.start_sec), float(seg.end_sec)) for seg in clip.edit_segments]
        if clip.edit_segments
        else [(float(clip.start_sec), float(clip.end_sec))]
    )

    fb_mode, fb_split, fb_primary, fb_fc_only, fb_ratio = _resolve_clip_layout(
        clip,
        clip_tracking,
        default_facecam_ratio=default_facecam_ratio,
    )

    layout_spans: list[
        tuple[
            float,
            float,
            CropMode,
            float,
            SplitScreenLayout | None,
            CropBox | None,
            CropBox | None,
        ]
    ] = []

    if clip.crop_mode != "blurred_bg" and clip_tracking is not None and clip_tracking.layout_segments:
        sorted_segs = sorted(clip_tracking.layout_segments, key=lambda s: (s.start_sec, s.end_sec))
        cursor = float(clip.start_sec)
        for seg in sorted_segs:
            seg_s = max(float(clip.start_sec), float(seg.start_sec))
            seg_e = min(float(clip.end_sec), float(seg.end_sec))
            if seg_e <= seg_s + 1e-6:
                continue
            if seg_s > cursor + 1e-3:
                layout_spans.append(
                    (cursor, seg_s, fb_mode, fb_ratio, fb_split, fb_primary, fb_fc_only)
                )
            s_split = seg.split_layout if seg.split_layout is not None else (
                fb_split if seg.crop_mode == "split_facecam_gameplay" else None
            )
            s_primary = seg.primary_crop if seg.primary_crop is not None else fb_primary
            s_fc_only = (
                seg.primary_crop
                or (seg.split_layout.facecam_crop if seg.split_layout is not None else None)
                or clip_tracking.calibrated_webcam_box
                or fb_fc_only
            )
            s_ratio = (
                float(seg.facecam_ratio)
                if seg.facecam_ratio is not None
                else (float(s_split.facecam_ratio) if s_split is not None else float(fb_ratio))
            )
            clipped_s = max(cursor, seg_s)
            if seg_e > clipped_s + 1e-6:
                layout_spans.append(
                    (clipped_s, seg_e, seg.crop_mode, s_ratio, s_split, s_primary, s_fc_only)
                )
                cursor = seg_e
        if cursor < float(clip.end_sec) - 1e-3:
            layout_spans.append(
                (cursor, float(clip.end_sec), fb_mode, fb_ratio, fb_split, fb_primary, fb_fc_only)
            )

    if not layout_spans:
        layout_spans = [
            (
                float(clip.start_sec),
                float(clip.end_sec),
                fb_mode,
                float(fb_ratio),
                fb_split,
                fb_primary,
                fb_fc_only,
            )
        ]

    xf_sec = max(0.0, float(jump_cut_crossfade_ms) / 1000.0)
    result: list[TimelineSubSpan] = []
    out_cursor = 0.0
    prev_edit_end: float | None = None

    for edit_idx, (es, ee) in enumerate(edit_spans):
        edit_dur = ee - es
        if edit_dur <= 1e-3:
            continue
        first_in_edit = True
        for ls, le, mode, ratio, split_l, prim_c, fc_only_c in layout_spans:
            sub_s = max(es, ls)
            sub_e = min(ee, le)
            if sub_e - sub_s <= 1e-3:
                continue

            is_jump_cut = False
            if first_in_edit and prev_edit_end is not None:
                gap = es - prev_edit_end
                if gap > 1e-3:
                    is_jump_cut = True
                    prev_dur = prev_edit_end - edit_spans[edit_idx - 1][0]
                    if xf_sec > 0.0 and prev_dur > 2.0 * xf_sec and edit_dur > 2.0 * xf_sec:
                        covered = min(xf_sec, gap)
                        residual_shrink = max(0.0, xf_sec - covered)
                        out_cursor = max(0.0, out_cursor - residual_shrink)

            out_s = round(out_cursor, 4)
            out_e = round(out_s + (sub_e - sub_s), 4)
            out_cursor = out_e
            result.append(
                TimelineSubSpan(
                    source_start_sec=round(sub_s, 4),
                    source_end_sec=round(sub_e, 4),
                    out_start_sec=out_s,
                    out_end_sec=out_e,
                    edit_index=edit_idx,
                    is_jump_cut_before=is_jump_cut if first_in_edit else False,
                    crop_mode=mode,
                    facecam_ratio=ratio,
                    split_layout=split_l,
                    primary_crop=prim_c,
                    facecam_only_crop=fc_only_c,
                )
            )
            first_in_edit = False
        prev_edit_end = ee

    return result


def remap_source_time_to_compacted(
    source_sec: float,
    spans: Sequence[TimelineSubSpan],
    *,
    prefer_start: bool = True,
) -> tuple[float, TimelineSubSpan] | None:
    """Remap a source-relative timestamp onto compacted post-jump-cut timeline seconds."""
    if not spans:
        return None
    matches = [
        span
        for span in spans
        if (span.source_start_sec - 1e-6) <= source_sec <= (span.source_end_sec + 1e-6)
    ]
    if not matches:
        return None
    chosen = matches[-1] if (prefer_start and len(matches) > 1) else matches[0]
    offset = max(0.0, min(chosen.source_end_sec - chosen.source_start_sec, source_sec - chosen.source_start_sec))
    return round(chosen.out_start_sec + offset, 4), chosen


def _extract_frame_pan_x(frame: FrameTracking, *, use_gameplay_crop: bool) -> int:
    if use_gameplay_crop and frame.split_layout is not None:
        return frame.split_layout.gameplay_crop.x
    return frame.primary_crop.x


def _downsample_preserving_scene_cuts(
    frames: Sequence[FrameTracking],
    max_points: int,
) -> list[FrameTracking]:
    n = len(frames)
    if n <= max_points:
        return list(frames)

    must_keep: set[int] = {0, n - 1}
    for idx, frame in enumerate(frames):
        if frame.scene_cut:
            must_keep.add(idx)
            if idx > 0:
                must_keep.add(idx - 1)

    if len(must_keep) >= max_points:
        sorted_must = sorted(must_keep)
        if len(sorted_must) == max_points:
            return [frames[i] for i in sorted_must]
        kept = [sorted_must[0]]
        middle = sorted_must[1:-1]
        step = max(1.0, len(middle) / max(1, max_points - 2))
        pos = 0.0
        while len(kept) < max_points - 1 and int(round(pos)) < len(middle):
            cand = middle[int(round(pos))]
            if cand not in kept:
                kept.append(cand)
            pos += step
        if sorted_must[-1] not in kept:
            kept.append(sorted_must[-1])
        return [frames[i] for i in sorted(kept)]

    selected = set(must_keep)
    step = (n - 1) / float(max(1, max_points - 1))
    cursor = 0.0
    while len(selected) < max_points and cursor <= n - 1 + 1e-6:
        selected.add(min(n - 1, int(round(cursor))))
        cursor += step
    return [frames[i] for i in sorted(selected)]


def _build_pan_x_expression(
    frames: Sequence[FrameTracking],
    clip_start_sec: float,
    *,
    use_gameplay_crop: bool = False,
    max_x: int | None = None,
    max_points: int = 32,
) -> str:
    """Build scene-cut-safe, bounds-clamped piecewise FFmpeg `crop` `x` expression."""
    if not frames:
        return "0"

    def _clamp(val: int) -> int:
        clamped = max(0, int(val))
        return min(max_x, clamped) if max_x is not None else clamped

    xs = [_clamp(_extract_frame_pan_x(f, use_gameplay_crop=use_gameplay_crop)) for f in frames]
    if max(xs) - min(xs) <= 4:
        return str(_clamp(int(round(median(xs)))))

    sampled = _downsample_preserving_scene_cuts(frames, max_points=max_points)
    last_x = _clamp(_extract_frame_pan_x(sampled[-1], use_gameplay_crop=use_gameplay_crop))
    expr = str(last_x)

    for idx in range(len(sampled) - 2, -1, -1):
        f0 = sampled[idx]
        f1 = sampled[idx + 1]
        t0 = max(0.0, f0.timestamp_sec - clip_start_sec)
        t1 = max(t0 + 0.001, f1.timestamp_sec - clip_start_sec)
        x0 = _clamp(_extract_frame_pan_x(f0, use_gameplay_crop=use_gameplay_crop))
        x1 = _clamp(_extract_frame_pan_x(f1, use_gameplay_crop=use_gameplay_crop))

        if f1.scene_cut or x0 == x1:
            segment_expr = str(x0)
        else:
            dt = round(t1 - t0, 4)
            dx = x1 - x0
            segment_expr = f"{x0}+{dx}*(t-{t0:.3f})/{dt}"
        expr = f"if(lt(t,{t1:.3f}),{segment_expr},{expr})"

    first_t = max(0.0, sampled[0].timestamp_sec - clip_start_sec)
    first_x = _clamp(_extract_frame_pan_x(sampled[0], use_gameplay_crop=use_gameplay_crop))
    if first_t > 0.0:
        expr = f"if(lt(t,{first_t:.3f}),{first_x},{expr})"

    if max_x is not None and not expr.isdigit():
        expr = f"clip({expr},0,{max_x})"
    return expr


def _quantize_cs_ms(sec: float) -> int:
    """Quantize seconds to exact 10ms ASS centisecond ticks."""
    return max(0, int(round(max(0.0, sec) * 100.0)) * 10)


def extract_local_hook_phrase(
    words: Sequence[WordTimestamp],
    clip_title: str | None = None,
    *,
    window_sec: float = 4.0,
    min_words: int = 4,
    max_words: int = 8,
) -> str | None:
    """Deterministically extract a punchy 4-8 word opening hook phrase at $0 cost."""
    opening = [w for w in words if w.start <= window_sec]
    if not opening:
        opening = list(words[:max_words])

    tokens: list[str] = []
    for word in opening:
        tok = word.word.strip()
        if not tok:
            continue
        tokens.append(tok)
        if len(tokens) >= max_words:
            break
        if len(tokens) >= min_words and tok[-1] in ".!?":
            break

    if tokens:
        tokens[-1] = tokens[-1].rstrip(",;:")
        tokens = [t for t in tokens if t]

    if len(tokens) < 2 and clip_title:
        title_tokens = clip_title.strip().split()[:max_words]
        if title_tokens:
            tokens = title_tokens

    phrase = " ".join(tokens).strip()
    return phrase or None


def resolve_hook_text(
    clip: ClipSpec,
    hook_cfg: HookOverlayConfig,
    *,
    explicit_override: str | None = None,
    opening_words: Sequence[WordTimestamp] = (),
) -> str | None:
    """Resolve hook title text: explicit override -> clip.hook_text -> local extraction."""
    if not hook_cfg.enabled:
        return None
    if explicit_override is not None and explicit_override.strip():
        return explicit_override.strip()
    if clip.hook_text is not None and clip.hook_text.strip():
        return clip.hook_text.strip()
    if hook_cfg.auto_generate_local:
        return extract_local_hook_phrase(opening_words, clip.title)
    return None


def wrap_hook_title_lines(
    text: str,
    *,
    max_chars_per_line: int = 22,
    max_lines: int = 2,
) -> list[str]:
    """Word-wrap hook title text to at most `max_lines` lines within `max_chars_per_line`."""
    collapsed = " ".join(text.split())
    if not collapsed or max_chars_per_line <= 0 or max_lines <= 0:
        return []

    tokens: list[str] = []
    for raw_word in collapsed.split(" "):
        if len(raw_word) <= max_chars_per_line:
            tokens.append(raw_word)
        elif any(ord(ch) > 0x2E80 for ch in raw_word):
            for start_i in range(0, len(raw_word), max_chars_per_line):
                tokens.append(raw_word[start_i : start_i + max_chars_per_line])
        else:
            tokens.append(raw_word[:max_chars_per_line])

    lines: list[str] = []
    current = ""
    for word in tokens:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars_per_line:
            current = f"{current} {word}"
        else:
            lines.append(current)
            if len(lines) >= max_lines:
                current = ""
                break
            current = word

    if current and len(lines) < max_lines:
        lines.append(current)
    return lines


def format_hook_title_ass_text(
    lines: Sequence[str],
    *,
    fade_in_ms: int = 120,
    fade_out_ms: int = 180,
) -> str:
    """Format wrapped HookTitle lines with ASS line breaks and optional fade tags."""
    escaped = [_escape_ass_word(line) for line in lines if line]
    body = r"\N".join(escaped)
    if not body:
        return ""
    if fade_in_ms > 0 or fade_out_ms > 0:
        return f"{{\\fad({fade_in_ms},{fade_out_ms})}}{body}"
    return body


def compute_counter_badge_layout(
    pysubs2: Any,
    *,
    cap_cfg: Any = None,
    hook_marginv: int | None = None,
    hook_box_height: int = 0,
    counter_font_size: float = 54.0,
) -> tuple[Any, int, int, int]:
    """Compute non-overlapping top-right `(alignment, marginv, marginl, marginr)` for `CounterBadge`."""
    alignment = getattr(pysubs2.Alignment, "TOP_RIGHT", 9)
    marginl = 80
    marginr = int(getattr(cap_cfg, "split_margin_r", 150)) if cap_cfg is not None else 150
    marginr = max(60, min(160, marginr))
    est_counter_height = int(round(float(counter_font_size) * 1.25)) + 20
    marginv = 140

    if hook_marginv is not None and (marginv + est_counter_height + 16) > hook_marginv:
        above_mv = hook_marginv - est_counter_height - 16
        if above_mv >= 48:
            marginv = above_mv
        else:
            marginv = hook_marginv + max(0, int(hook_box_height)) + 16

    return alignment, marginv, marginl, marginr


def format_creator_credit_text(raw_credit: str | None) -> str:
    """Normalize a creator handle/name to subtle ``cr: @Creator`` overlay text."""
    if not raw_credit:
        return ""
    cleaned = raw_credit.strip()
    if cleaned.lower().startswith("cr:"):
        cleaned = cleaned[3:].strip()
    cleaned = cleaned.lstrip("@").strip()
    return f"cr: @{cleaned}" if cleaned else ""


def compute_chapter_badge_layout(
    pysubs2: Any,
    *,
    cap_cfg: Any = None,
    hook_marginv: int | None = None,
    hook_box_height: int = 0,
    chapter_font_size: float = 42.0,
) -> tuple[Any, int, int, int]:
    """Compute upper safe-zone `(alignment, marginv, marginl, marginr)` for `ChapterBadge`."""
    alignment = getattr(pysubs2.Alignment, "TOP_LEFT", 7)
    marginl = max(60, int(getattr(cap_cfg, "fullscreen_margin_l", 80)) if cap_cfg is not None else 80)
    marginr = max(160, int(getattr(cap_cfg, "fullscreen_margin_r", 180)) if cap_cfg is not None else 180)
    est_height = int(round(float(chapter_font_size) * 1.25)) + 20
    marginv = 148

    if hook_marginv is not None and (marginv + est_height + 16) > hook_marginv:
        above_mv = hook_marginv - est_height - 16
        if above_mv >= 56:
            marginv = above_mv
        else:
            marginv = hook_marginv + max(0, int(hook_box_height)) + 16

    return alignment, marginv, marginl, marginr


def compute_creator_credit_layout(
    pysubs2: Any,
    *,
    cap_cfg: Any = None,
    credit_font_size: float = 30.0,
) -> tuple[Any, int, int, int]:
    """Compute subtle bottom-left safe-zone `(alignment, marginv, marginl, marginr)` for `CreatorCredit`."""
    alignment = getattr(pysubs2.Alignment, "BOTTOM_LEFT", 1)
    marginl = 72
    marginr = 220
    marginv = 340
    est_height = int(round(float(credit_font_size) * 1.4)) + 16

    if cap_cfg is not None:
        fs_mv = int(getattr(cap_cfg, "fullscreen_margin_v", 480))
        if fs_mv < marginv + est_height + 16:
            marginv = max(180, fs_mv - est_height - 16)

    return alignment, marginv, marginl, marginr


class CaptionRenderer:
    """Generates safe-zone `.ass` subtitles and renders frame-accurate, loudnormed vertical MP4s."""

    def __init__(
        self,
        config: AppConfig,
        *,
        pysubs2_module: Any = None,
        font_name: str | None = None,
        font_size: float | None = None,
    ) -> None:
        self.config = config
        self._pysubs2 = pysubs2_module
        cap_cfg = config.assembly.captions
        self.font_name = font_name if font_name is not None else cap_cfg.font_name
        self.font_size = font_size if font_size is not None else cap_cfg.font_size

    def _load_pysubs2(self) -> Any:
        if self._pysubs2 is not None:
            return self._pysubs2
        try:
            import pysubs2
        except ImportError as exc:
            raise ImportError(
                "pysubs2 is required for CaptionRenderer. Install it with: pip install pysubs2"
            ) from exc
        return pysubs2

    def _resolve_ffmpeg(self) -> str:
        configured = self.config.binaries.ffmpeg
        candidate = Path(configured)
        if candidate.exists():
            return str(candidate)
        resolved = shutil.which(configured)
        if resolved is not None:
            return resolved
        raise FileNotFoundError(
            f"FFmpeg binary '{configured}' not found. Ensure ffmpeg (with libass) is installed and on PATH."
        )

    def _compute_safe_zone_layout(
        self,
        pysubs2: Any,
        *,
        crop_mode: CropMode,
        facecam_ratio: float,
    ) -> tuple[Any, int, int, int]:
        """Compute `(alignment, marginv, marginl, marginr)` for 1080x1920 mobile safe zones."""
        cap_cfg = self.config.assembly.captions
        mode = cap_cfg.anchor_mode
        if mode == "auto":
            mode = "split_seam" if crop_mode == "split_facecam_gameplay" else "lower_third"

        if mode == "split_seam":
            alignment = getattr(pysubs2.Alignment, "TOP_CENTER", 8)
            raw_mv = (
                int(round(1920.0 * facecam_ratio))
                - int(round(self.font_size * 0.55))
                + cap_cfg.split_seam_offset_px
            )
            max_two_line_mv = max(230, 1440 - int(round(self.font_size * 2.4)))
            marginv = max(230, min(raw_mv, max_two_line_mv))
            return alignment, marginv, cap_cfg.split_margin_l, cap_cfg.split_margin_r

        if mode == "center":
            alignment = getattr(pysubs2.Alignment, "MIDDLE_CENTER", 5)
            return alignment, 0, cap_cfg.split_margin_l, cap_cfg.split_margin_r

        alignment = getattr(pysubs2.Alignment, "BOTTOM_CENTER", 2)
        return (
            alignment,
            cap_cfg.fullscreen_margin_v,
            cap_cfg.fullscreen_margin_l,
            cap_cfg.fullscreen_margin_r,
        )

    @staticmethod
    def _estimate_hook_box_height(
        num_lines: int,
        font_size: float,
        box_style: HookBoxStyle,
    ) -> int:
        """Estimate vertical pixel height of the HookTitle banner box."""
        box_pad = 24 if box_style == "pill" else 8
        return int(round(max(1, num_lines) * font_size * 1.25)) + box_pad

    def _compute_hook_title_layout(
        self,
        pysubs2: Any,
        *,
        crop_mode: CropMode,
        facecam_ratio: float,
        num_lines: int,
    ) -> tuple[Any, int, int, int]:
        """Compute non-colliding `(alignment, marginv, marginl, marginr)` for HookTitle."""
        alignment = getattr(pysubs2.Alignment, "TOP_CENTER", 8)
        cap_cfg = self.config.assembly.captions
        hook_cfg = cap_cfg.hook_overlay
        est_height = self._estimate_hook_box_height(
            num_lines,
            hook_cfg.font_size,
            hook_cfg.box_style,
        )

        if crop_mode == "split_facecam_gameplay":
            seam_y = int(round(1920.0 * facecam_ratio))
            _, dialogue_mv, _, _ = self._compute_safe_zone_layout(
                pysubs2,
                crop_mode=crop_mode,
                facecam_ratio=facecam_ratio,
            )
            anchor_y = min(seam_y, dialogue_mv) if cap_cfg.anchor_mode in ("auto", "split_seam") else seam_y
            marginv = max(180, anchor_y - est_height - hook_cfg.seam_gap_px)
            return alignment, marginv, cap_cfg.split_margin_l, cap_cfg.split_margin_r

        return (
            alignment,
            hook_cfg.fullscreen_margin_v,
            cap_cfg.fullscreen_margin_l,
            cap_cfg.fullscreen_margin_r,
        )

    def generate_clip_subtitles(
        self,
        clip: ClipSpec,
        transcript: TranscriptDocument,
        output_ass: Path,
        *,
        clip_tracking: ClipTracking | None = None,
        max_words_per_chunk: int | None = None,
        overrides_path: str | Path | None = None,
        section_transcripts: dict[Path, TranscriptDocument] | None = None,
        work_dir: Path | None = None,
        hook_text: str | None = None,
    ) -> Path:
        """Generate a safe-zone-anchored, piecewise-remapped, non-overlapping `.ass` script."""
        pysubs2 = self._load_pysubs2()
        cap_cfg = self.config.assembly.captions
        audio_cfg = self.config.assembly.audio
        subs = pysubs2.SSAFile()
        subs.info["PlayResX"] = "1080"
        subs.info["PlayResY"] = "1920"
        subs.info["WrapStyle"] = "0"

        active_transcript = resolve_clip_transcript(
            clip,
            transcript,
            work_dir=work_dir,
            section_transcripts=section_transcripts,
        )
        all_words = active_transcript.words or [
            w for seg in active_transcript.segments for w in seg.words
        ]
        effective_overrides = (
            self.config.audio.vocab_overrides_path if overrides_path is None else overrides_path
        )
        if effective_overrides and all_words:
            normalized_dicts = normalize_transcript_words(
                [w.model_dump() for w in all_words],
                str(effective_overrides),
            )
            all_words = [WordTimestamp.model_validate(item) for item in normalized_dicts]

        spans = build_compacted_timeline_map(
            clip,
            clip_tracking,
            default_facecam_ratio=self.config.vision.calibration.facecam_ratio,
            jump_cut_crossfade_ms=audio_cfg.jump_cut_crossfade_ms,
        )
        total_out_sec = (
            spans[-1].out_end_sec if spans else clip.effective_duration_sec
        )

        if clip.section_offset_sec > 0.0 and spans and all_words:
            local_s = spans[0].source_start_sec
            local_e = spans[-1].source_end_sec
            has_local = any(w.end > local_s + 1e-6 and w.start < local_e - 1e-6 for w in all_words)
            if not has_local:
                off = float(clip.section_offset_sec)
                vod_s = off + local_s
                vod_e = off + local_e
                rebased: list[WordTimestamp] = []
                for w in all_words:
                    if w.end <= vod_s + 1e-6 or w.start >= vod_e - 1e-6:
                        continue
                    ws = round(max(0.0, w.start - off), 3)
                    we = round(max(ws, w.end - off), 3)
                    rebased.append(w.model_copy(update={"start": ws, "end": we}))
                if rebased:
                    all_words = rebased

        edit_groups: dict[int, list[TimelineSubSpan]] = {}
        for span in spans:
            edit_groups.setdefault(span.edit_index, []).append(span)

        remapped_words: list[WordTimestamp] = []
        group_keys: list[tuple[int, CropMode, float, tuple[int, int, int, int]]] = []
        for word in all_words:
            best_edit_idx: int | None = None
            best_overlap = 0.0
            for e_idx, g_spans in edit_groups.items():
                e_src_s = g_spans[0].source_start_sec
                e_src_e = g_spans[-1].source_end_sec
                overlap = min(word.end, e_src_e) - max(word.start, e_src_s)
                if overlap > 1e-6 and overlap > best_overlap:
                    best_overlap = overlap
                    best_edit_idx = e_idx
                elif best_edit_idx is None and word.end == word.start and e_src_s <= word.start <= e_src_e:
                    best_edit_idx = e_idx

            if best_edit_idx is None:
                continue

            g_spans = edit_groups[best_edit_idx]
            e_src_s = g_spans[0].source_start_sec
            e_src_e = g_spans[-1].source_end_sec
            e_out_s = g_spans[0].out_start_sec
            e_out_e = g_spans[-1].out_end_sec

            cs = max(e_src_s, word.start)
            ce = max(cs, min(e_src_e, word.end))
            mid = 0.5 * (cs + ce)

            active_span = g_spans[0]
            for idx_s, sp in enumerate(g_spans):
                if (sp.source_start_sec - 1e-6) <= mid and (
                    mid < sp.source_end_sec or idx_s == len(g_spans) - 1
                ):
                    active_span = sp
                    break

            mapped_s = remap_source_time_to_compacted(cs, g_spans, prefer_start=True)
            mapped_e = remap_source_time_to_compacted(ce, g_spans, prefer_start=False)
            out_s = mapped_s[0] if mapped_s is not None else e_out_s
            out_e = mapped_e[0] if mapped_e is not None else out_s
            out_s = round(max(e_out_s, min(e_out_e, out_s)), 3)
            out_e = round(max(out_s, min(e_out_e, out_e)), 3)

            alignment, marginv, marginl, marginr = self._compute_safe_zone_layout(
                pysubs2,
                crop_mode=active_span.crop_mode,
                facecam_ratio=active_span.facecam_ratio,
            )
            layout_tuple = (int(alignment), int(marginv), int(marginl), int(marginr))

            remapped_words.append(word.model_copy(update={"start": out_s, "end": out_e}))
            group_keys.append((best_edit_idx, active_span.crop_mode, active_span.facecam_ratio, layout_tuple))

        resolved_max_words = (
            max_words_per_chunk if max_words_per_chunk is not None else cap_cfg.max_words_per_chunk
        )
        grouped_chunks = _group_relative_words_into_chunks(
            remapped_words,
            group_keys=group_keys,
            max_words_per_chunk=resolved_max_words,
            max_chars_per_chunk=cap_cfg.max_chars_per_chunk,
            pause_split_sec=cap_cfg.pause_split_sec,
            balance_orphans=cap_cfg.balance_orphans,
        )

        distinct_layouts = {g_key[3] for _, g_key in grouped_chunks}
        multi_style = len(distinct_layouts) > 1
        effective_mode = spans[0].crop_mode if spans else clip.crop_mode

        clip_end_ms = max(10, _quantize_cs_ms(total_out_sec))
        min_word_ms = max(10, _quantize_cs_ms(cap_cfg.min_word_display_sec))

        raw_events: list[tuple[int, int, str, str]] = []
        registered_styles: set[str] = set()
        for chunk, g_key in grouped_chunks:
            _, _, chunk_fc_ratio, (align_int, marginv, marginl, marginr) = g_key
            safe_speaker = re.sub(r"[^A-Za-z0-9_]+", "_", chunk.speaker)
            if not multi_style:
                style_name = f"Speaker_{safe_speaker}"
            elif align_int == 8:
                style_name = f"Speaker_{safe_speaker}_split_{int(round(chunk_fc_ratio * 100))}"
            elif align_int == 2:
                style_name = f"Speaker_{safe_speaker}_lower_third"
            else:
                style_name = f"Speaker_{safe_speaker}_align_{align_int}"
            base_rgb, active_rgb = get_speaker_colors(chunk.speaker)
            custom_active_rgb = parse_hex_rgb(cap_cfg.active_word_color)
            if custom_active_rgb is not None:
                active_rgb = custom_active_rgb

            if style_name not in registered_styles:
                subs.styles[style_name] = pysubs2.SSAStyle(
                    fontname=self.font_name,
                    fontsize=self.font_size,
                    primarycolor=pysubs2.Color(*base_rgb, 0),
                    outlinecolor=pysubs2.Color(0, 0, 0, 0),
                    backcolor=pysubs2.Color(0, 0, 0, 128),
                    bold=True,
                    outline=cap_cfg.outline,
                    shadow=cap_cfg.shadow,
                    alignment=align_int,
                    marginl=marginl,
                    marginr=marginr,
                    marginv=marginv,
                )
                registered_styles.add(style_name)

            for idx, word in enumerate(chunk.words):
                ev_start_ms = _quantize_cs_ms(word.start)
                next_boundary = (
                    chunk.words[idx + 1].start if idx + 1 < len(chunk.words) else chunk.end_sec
                )
                raw_end_ms = _quantize_cs_ms(max(word.end, next_boundary))
                ev_end_ms = min(clip_end_ms, max(ev_start_ms + min_word_ms, raw_end_ms))
                if ev_end_ms <= ev_start_ms:
                    ev_end_ms = ev_start_ms + 10
                ass_text = format_active_word_ass_text(
                    chunk.words,
                    idx,
                    base_rgb=base_rgb,
                    active_rgb=active_rgb,
                    active_word_scale_y=cap_cfg.active_word_scale_y,
                    uppercase=cap_cfg.uppercase,
                )
                raw_events.append((ev_start_ms, ev_end_ms, ass_text, style_name))

        raw_events.sort(key=lambda item: (item[0], item[1]))
        clamped_events: list[tuple[int, int, str, str]] = []
        for s_ms, e_ms, text, style_name in raw_events:
            if clamped_events:
                prev_s, prev_e, prev_txt, prev_style = clamped_events[-1]
                if s_ms <= prev_s:
                    s_ms = prev_s + 10
                if prev_e > s_ms:
                    clamped_events[-1] = (prev_s, s_ms, prev_txt, prev_style)
                e_ms = max(s_ms + 10, e_ms)
            clamped_events.append((s_ms, e_ms, text, style_name))

        for s_ms, e_ms, text, style_name in clamped_events:
            subs.append(
                pysubs2.SSAEvent(
                    start=s_ms,
                    end=e_ms,
                    text=text,
                    style=style_name,
                    layer=0,
                )
            )

        hook_cfg = cap_cfg.hook_overlay
        resolved_hook = resolve_hook_text(
            clip,
            hook_cfg,
            explicit_override=hook_text,
            opening_words=remapped_words,
        )
        if resolved_hook:
            wrapped_lines = wrap_hook_title_lines(
                resolved_hook,
                max_chars_per_line=hook_cfg.max_chars_per_line,
                max_lines=hook_cfg.max_lines,
            )
            if wrapped_lines:
                opening_mode = spans[0].crop_mode if spans else clip.crop_mode
                opening_fc_ratio = (
                    spans[0].facecam_ratio
                    if spans
                    else self.config.vision.calibration.facecam_ratio
                )
                hook_align, hook_mv, hook_ml, hook_mr = self._compute_hook_title_layout(
                    pysubs2,
                    crop_mode=opening_mode,
                    facecam_ratio=opening_fc_ratio,
                    num_lines=len(wrapped_lines),
                )
                hook_font = hook_cfg.font_name or self.font_name
                if hook_cfg.box_style == "pill":
                    subs.styles["HookTitle"] = pysubs2.SSAStyle(
                        fontname=hook_font,
                        fontsize=hook_cfg.font_size,
                        primarycolor=pysubs2.Color(255, 255, 255, 0),
                        outlinecolor=pysubs2.Color(15, 15, 20, 32),
                        backcolor=pysubs2.Color(0, 0, 0, 96),
                        bold=True,
                        borderstyle=3,
                        outline=14.0,
                        shadow=0.0,
                        alignment=hook_align,
                        marginl=hook_ml,
                        marginr=hook_mr,
                        marginv=hook_mv,
                    )
                else:
                    subs.styles["HookTitle"] = pysubs2.SSAStyle(
                        fontname=hook_font,
                        fontsize=hook_cfg.font_size,
                        primarycolor=pysubs2.Color(255, 255, 255, 0),
                        outlinecolor=pysubs2.Color(0, 0, 0, 0),
                        backcolor=pysubs2.Color(0, 0, 0, 128),
                        bold=True,
                        borderstyle=1,
                        outline=max(8.0, cap_cfg.outline),
                        shadow=max(4.0, cap_cfg.shadow),
                        alignment=hook_align,
                        marginl=hook_ml,
                        marginr=hook_mr,
                        marginv=hook_mv,
                    )
                hook_end_ms = max(10, min(_quantize_cs_ms(hook_cfg.duration_sec), clip_end_ms))
                hook_ass_text = format_hook_title_ass_text(
                    wrapped_lines,
                    fade_in_ms=hook_cfg.fade_in_ms,
                    fade_out_ms=hook_cfg.fade_out_ms,
                )
                if hook_ass_text:
                    subs.append(
                        pysubs2.SSAEvent(
                            start=0,
                            end=hook_end_ms,
                            text=hook_ass_text,
                            style="HookTitle",
                            layer=1,
                        )
                    )

        output_ass.parent.mkdir(parents=True, exist_ok=True)
        subs.save(str(output_ass), encoding="utf-8")
        clip.subtitles_path = output_ass

        ml_cfg = cap_cfg.multilang
        if ml_cfg.enabled and ml_cfg.target_languages:
            from assembly.translator import build_caption_translator, translate_ass_file

            translator = build_caption_translator(self.config)
            for raw_lang in ml_cfg.target_languages:
                lang = raw_lang.strip()
                if not lang:
                    continue
                lang_ass = output_ass.with_name(f"{clip.clip_id}.{lang}.ass")
                translate_ass_file(
                    output_ass,
                    lang,
                    translator,
                    lang_ass,
                    hook_max_chars_per_line=cap_cfg.hook_overlay.max_chars_per_line,
                    hook_max_lines=cap_cfg.hook_overlay.max_lines,
                )
                clip.multilang_subtitles[lang] = str(lang_ass)

        logger.info(
            "[Stage 4] Generated .ass subtitles (%d chunks, %d events, mode=%s) -> '%s'",
            len(grouped_chunks),
            len(clamped_events),
            effective_mode,
            output_ass,
        )
        return output_ass

    def _build_audio_inputs_and_prechain(
        self,
        clip: ClipSpec,
        input_video: Path,
        *,
        audio_override: Path | None,
        accompaniment_path: Path | None,
        trim_lead_sec: float,
        container_start_sec: float,
        audio_start_time_sec: float | None,
        single_pass: bool,
        has_audio: bool,
    ) -> tuple[list[str], str, str]:
        """Return `(extra_input_args, pre_loudnorm_filter_expr, pre_loudnorm_pad)`."""
        if not has_audio:
            return [], "", ""

        audio_cfg = self.config.assembly.audio
        slicing_cfg = self.config.assembly.slicing
        extra_inputs: list[str] = []

        vocals_ready = (
            audio_override is not None
            and audio_override != input_video
        )
        acc_ready = (
            accompaniment_path is not None
            and accompaniment_path != input_video
        )
        use_remix = audio_cfg.stem_mix_mode == "remixed_stems" and vocals_ready and acc_ready
        use_vocals_only = (
            audio_cfg.stem_mix_mode in ("remixed_stems", "vocals_only")
            and vocals_ready
            and not use_remix
        )

        edit_spans: list[tuple[float, float]] = (
            [(float(seg.start_sec), float(seg.end_sec)) for seg in clip.edit_segments]
            if clip.edit_segments
            else [(float(clip.start_sec), float(clip.end_sec))]
        )

        wav_offset = (
            (audio_start_time_sec - container_start_sec)
            if audio_start_time_sec is not None
            else 0.0
        )
        first_wav_start = max(0.0, edit_spans[0][0] - wav_offset)
        async_part = ",aresample=async=1:first_pts=0" if slicing_cfg.audio_async_sync else ""
        sr = audio_cfg.sample_rate
        acc_gain = audio_cfg.accompaniment_gain_db

        wav_preseek = 0.0
        if use_remix and audio_override is not None and accompaniment_path is not None:
            wav_preseek = max(0.0, first_wav_start - slicing_cfg.coarse_preseek_sec)
            if wav_preseek > 0.0:
                extra_inputs.extend(["-ss", f"{wav_preseek:.3f}"])
            extra_inputs.extend(["-i", str(audio_override)])
            if wav_preseek > 0.0:
                extra_inputs.extend(["-ss", f"{wav_preseek:.3f}"])
            extra_inputs.extend(["-i", str(accompaniment_path)])
        elif use_vocals_only and audio_override is not None:
            wav_preseek = max(0.0, first_wav_start - slicing_cfg.coarse_preseek_sec)
            if wav_preseek > 0.0:
                extra_inputs.extend(["-ss", f"{wav_preseek:.3f}"])
            extra_inputs.extend(["-i", str(audio_override)])

        effective_wav_offset = wav_offset + (0.0 if single_pass else wav_preseek)

        if len(edit_spans) == 1:
            es, ee = edit_spans[0]
            wav_start = max(0.0, es - effective_wav_offset)
            wav_end = max(wav_start + 0.01, ee - effective_wav_offset)
            if use_remix:
                chain = (
                    f"[1:a]atrim=start={wav_start:.3f}:end={wav_end:.3f},asetpts=PTS-STARTPTS,"
                    f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,volume=0dB[voc];"
                    f"[2:a]atrim=start={wav_start:.3f}:end={wav_end:.3f},asetpts=PTS-STARTPTS,"
                    f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,volume={acc_gain:.2f}dB[acc];"
                    f"[voc][acc]amix=inputs=2:duration=shortest:normalize=0:dropout_transition=0{async_part}"
                )
            elif use_vocals_only:
                chain = (
                    f"[1:a]atrim=start={wav_start:.3f}:end={wav_end:.3f},asetpts=PTS-STARTPTS,"
                    f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo{async_part}"
                )
            else:
                a_start = es if single_pass else (trim_lead_sec + (es - clip.start_sec))
                a_end = ee if single_pass else (trim_lead_sec + (ee - clip.start_sec))
                chain = f"[0:a]atrim=start={a_start:.3f}:end={a_end:.3f},asetpts=PTS-STARTPTS{async_part}"

            if audio_cfg.enable_highpass:
                chain += f",highpass=f={audio_cfg.highpass_hz}"
            if audio_cfg.enable_voice_compressor:
                chain += ",acompressor=threshold=-20dB:ratio=3:attack=5:release=50:makeup=1"
            chain += "[apre]"
            return extra_inputs, chain, "[apre]"

        k_count = len(edit_spans)
        xf_sec = max(0.0, float(audio_cfg.jump_cut_crossfade_ms) / 1000.0)
        left_pads = [0.0] * k_count
        right_pads = [0.0] * k_count
        boundary_use_xf: list[bool] = []

        for b_idx in range(k_count - 1):
            cur_s, cur_e = edit_spans[b_idx]
            nxt_s, nxt_e = edit_spans[b_idx + 1]
            gap = nxt_s - cur_e
            use_xf = (
                gap > 1e-3
                and xf_sec > 0.0
                and (cur_e - cur_s) > 2.0 * xf_sec
                and (nxt_e - nxt_s) > 2.0 * xf_sec
            )
            boundary_use_xf.append(use_xf)
            if use_xf:
                half_pad = min(0.5 * xf_sec, 0.5 * gap)
                right_pads[b_idx] = half_pad
                left_pads[b_idx + 1] = half_pad

        parts: list[str] = []
        if use_remix:
            parts.append(f"[1:a]asplit={k_count}" + "".join(f"[vocin{k}]" for k in range(k_count)))
            parts.append(f"[2:a]asplit={k_count}" + "".join(f"[accin{k}]" for k in range(k_count)))
        elif use_vocals_only:
            parts.append(f"[1:a]asplit={k_count}" + "".join(f"[vocin{k}]" for k in range(k_count)))
        else:
            parts.append(f"[0:a]asplit={k_count}" + "".join(f"[ain{k}]" for k in range(k_count)))

        for k, (es, ee) in enumerate(edit_spans):
            s_padded = max(0.0, es - left_pads[k])
            e_padded = ee + right_pads[k]
            if use_remix:
                ws = max(0.0, s_padded - effective_wav_offset)
                we = max(ws + 0.01, e_padded - effective_wav_offset)
                parts.append(
                    f"[vocin{k}]atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS,"
                    f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,volume=0dB[voc{k}]"
                )
                parts.append(
                    f"[accin{k}]atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS,"
                    f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,volume={acc_gain:.2f}dB[acc{k}]"
                )
                parts.append(
                    f"[voc{k}][acc{k}]amix=inputs=2:duration=shortest:normalize=0:dropout_transition=0{async_part}[aseg{k}]"
                )
            elif use_vocals_only:
                ws = max(0.0, s_padded - effective_wav_offset)
                we = max(ws + 0.01, e_padded - effective_wav_offset)
                parts.append(
                    f"[vocin{k}]atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS,"
                    f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo{async_part}[aseg{k}]"
                )
            else:
                a_s = s_padded if single_pass else max(0.0, trim_lead_sec + (s_padded - clip.start_sec))
                a_e = e_padded if single_pass else max(a_s + 0.01, trim_lead_sec + (e_padded - clip.start_sec))
                parts.append(
                    f"[ain{k}]atrim=start={a_s:.3f}:end={a_e:.3f},asetpts=PTS-STARTPTS{async_part}[aseg{k}]"
                )

        cur_pad = "[aseg0]"
        for k in range(1, k_count):
            out_pad = "[ajoin]" if k == k_count - 1 else f"[axf{k}]"
            if boundary_use_xf[k - 1]:
                parts.append(
                    f"{cur_pad}[aseg{k}]acrossfade=d={xf_sec:.3f}:c1=qsin:c2=qsin{out_pad}"
                )
            else:
                parts.append(f"{cur_pad}[aseg{k}]concat=n=2:v=0:a=1{out_pad}")
            cur_pad = out_pad

        pre_post: list[str] = []
        if audio_cfg.enable_highpass:
            pre_post.append(f"highpass=f={audio_cfg.highpass_hz}")
        if audio_cfg.enable_voice_compressor:
            pre_post.append("acompressor=threshold=-20dB:ratio=3:attack=5:release=50:makeup=1")
        if pre_post:
            parts.append(f"{cur_pad}{','.join(pre_post)}[apre]")
            final_pad = "[apre]"
        else:
            final_pad = cur_pad

        return extra_inputs, ";".join(parts), final_pad

    def _resolve_effective_render_media(
        self,
        clip: ClipSpec,
        input_video: Path,
        *,
        audio_override: Path | None,
        accompaniment_path: Path | None,
        use_single_pass: bool | None,
    ) -> tuple[bool, Path, Path | None, Path | None]:
        slicing_cfg = self.config.assembly.slicing
        single_pass = (
            use_single_pass
            if use_single_pass is not None
            else (not slicing_cfg.use_intermediate_raw_slice)
        )
        effective_video = (
            resolve_clip_video_path(clip, input_video) if single_pass else input_video
        )
        effective_vocals, effective_accomp = resolve_clip_audio_stems(
            clip,
            active_video=effective_video,
            fallback_vocals=audio_override,
            fallback_accompaniment=accompaniment_path,
            require_existing=False,
        )
        return single_pass, effective_video, effective_vocals, effective_accomp

    def _build_loudnorm_pass1_command(
        self,
        input_video: Path,
        clip: ClipSpec,
        *,
        audio_override: Path | None = None,
        accompaniment_path: Path | None = None,
        trim_lead_sec: float = 0.0,
        container_start_sec: float = 0.0,
        audio_start_time_sec: float | None = None,
        use_single_pass: bool | None = None,
        ffmpeg_bin: str | None = None,
    ) -> list[str]:
        slicing_cfg = self.config.assembly.slicing
        audio_cfg = self.config.assembly.audio
        single_pass, effective_video, effective_vocals, effective_accomp = (
            self._resolve_effective_render_media(
                clip,
                input_video,
                audio_override=audio_override,
                accompaniment_path=accompaniment_path,
                use_single_pass=use_single_pass,
            )
        )

        first_start = clip.edit_segments[0].start_sec if clip.edit_segments else clip.start_sec
        cmd: list[str] = [ffmpeg_bin or self.config.binaries.ffmpeg, "-hide_banner", "-nostats"]
        if single_pass:
            cmd.extend(["-copyts", "-start_at_zero"])
            coarse_ss = max(0.0, first_start - slicing_cfg.coarse_preseek_sec)
            if coarse_ss > 0.0:
                cmd.extend(["-ss", f"{coarse_ss:.3f}"])
        cmd.extend(["-i", str(effective_video)])

        extra_inputs, pre_chain, pre_pad = self._build_audio_inputs_and_prechain(
            clip,
            effective_video,
            audio_override=effective_vocals,
            accompaniment_path=effective_accomp,
            trim_lead_sec=trim_lead_sec,
            container_start_sec=container_start_sec,
            audio_start_time_sec=audio_start_time_sec,
            single_pass=single_pass,
            has_audio=True,
        )
        cmd.extend(extra_inputs)
        fc = (
            f"{pre_chain};{pre_pad}loudnorm="
            f"I={audio_cfg.target_lufs:.1f}:TP={audio_cfg.true_peak_dbtp:.1f}:"
            f"LRA={audio_cfg.loudness_range_lu:.1f}:print_format=json"
        )
        cmd.extend(["-vn", "-filter_complex", fc, "-f", "null", "-"])
        return cmd

    @staticmethod
    def _parse_loudnorm_json(stderr: str) -> dict[str, float] | None:
        matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, flags=re.DOTALL)
        if not matches:
            return None
        try:
            payload = json.loads(matches[-1])
        except json.JSONDecodeError:
            return None

        required = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
        parsed: dict[str, float] = {}
        for key in required:
            raw_val = payload.get(key)
            if raw_val is None:
                return None
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(val):
                return None
            parsed[key] = val

        if parsed["input_i"] <= -70.0:
            return None
        return parsed

    def measure_loudnorm_pass1(
        self,
        input_video: Path,
        clip: ClipSpec,
        *,
        audio_override: Path | None = None,
        accompaniment_path: Path | None = None,
        trim_lead_sec: float = 0.0,
        container_start_sec: float = 0.0,
        audio_start_time_sec: float | None = None,
        use_single_pass: bool | None = None,
        ffmpeg_bin: str | None = None,
    ) -> dict[str, float] | None:
        """Run pass-1 `-vn` loudnorm probe on exact clip audio chain; return `None` if silent."""
        cmd = self._build_loudnorm_pass1_command(
            input_video,
            clip,
            audio_override=audio_override,
            accompaniment_path=accompaniment_path,
            trim_lead_sec=trim_lead_sec,
            container_start_sec=container_start_sec,
            audio_start_time_sec=audio_start_time_sec,
            use_single_pass=use_single_pass,
            ffmpeg_bin=ffmpeg_bin,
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
            logger.warning(
                "[Stage 4] Loudnorm pass-1 skipped for '%s' (exit=%d)",
                clip.clip_id,
                proc.returncode,
            )
            return None
        return self._parse_loudnorm_json(proc.stderr)

    @staticmethod
    def _build_subsegment_video_filter(
        v_chain: str,
        sub: TimelineSubSpan,
        *,
        seg_idx: int | None,
        frames: Sequence[FrameTracking] | None,
        src_w: int,
        src_h: int | None = None,
        output_width: int,
        output_height: int,
        tail: str,
        blurred_bg_sigma: float = 24.0,
    ) -> str:
        """Build per-sub-segment crop/scale FFmpeg video filtergraph."""
        sfx = "" if seg_idx is None else str(seg_idx)
        seg_frames = (
            [
                f
                for f in frames
                if (sub.source_start_sec - 0.5) <= f.timestamp_sec <= (sub.source_end_sec + 0.5)
            ]
            if frames
            else []
        )

        if sub.crop_mode == "blurred_bg":
            sigma = max(4.0, min(60.0, float(blurred_bg_sigma)))
            is_taller_than_output = (
                src_h is not None and src_h > 0 and (src_h * output_width) > (src_w * output_height)
            )
            fg_scale = (
                f"scale={output_width}:{output_height}:force_original_aspect_ratio=decrease,"
                "scale=trunc(iw/2)*2:trunc(ih/2)*2"
                if is_taller_than_output
                else f"scale={output_width}:-2:force_original_aspect_ratio=decrease"
            )
            return (
                f"{v_chain},split=2[bg_in{sfx}][fg_in{sfx}];"
                f"[bg_in{sfx}]scale={output_width}:{output_height}:force_original_aspect_ratio=increase,"
                f"crop={output_width}:{output_height},gblur=sigma={sigma:g}[bg{sfx}];"
                f"[fg_in{sfx}]{fg_scale}[fg{sfx}];"
                f"[bg{sfx}][fg{sfx}]overlay=(W-w)/2:(H-h)/2,setsar=1{tail}"
            )

        if sub.crop_mode == "split_facecam_gameplay" and sub.split_layout is not None:
            top_h = int(round(output_height * sub.split_layout.facecam_ratio))
            top_h -= top_h % 2
            bot_h = output_height - top_h
            fc = sub.split_layout.facecam_crop
            gp = sub.split_layout.gameplay_crop
            max_gp_x = max(0, src_w - gp.width)
            matching_gp_frames = [
                f
                for f in seg_frames
                if f.split_layout is not None and f.split_layout.gameplay_crop.width == gp.width
            ]
            if matching_gp_frames:
                gp_x_expr = _build_pan_x_expression(
                    matching_gp_frames,
                    sub.source_start_sec,
                    use_gameplay_crop=True,
                    max_x=max_gp_x,
                )
            else:
                gp_x_expr = str(max(0, min(gp.x, max_gp_x)))

            return (
                f"{v_chain},split=2[vtop{sfx}][vbot{sfx}];"
                f"[vtop{sfx}]crop=w={fc.width}:h={fc.height}:x={fc.x}:y={fc.y},"
                f"scale={output_width}:{top_h}:flags=lanczos,setsar=1[top{sfx}];"
                f"[vbot{sfx}]crop=w={gp.width}:h={gp.height}:x='{gp_x_expr}':y={gp.y},"
                f"scale={output_width}:{bot_h}:flags=lanczos,setsar=1[bot{sfx}];"
                f"[top{sfx}][bot{sfx}]vstack=inputs=2{tail}"
            )

        punch_crop = sub.primary_crop or sub.facecam_only_crop
        if sub.crop_mode == "facecam_punchin" and punch_crop is not None:
            return (
                f"{v_chain},crop=w={punch_crop.width}:h={punch_crop.height}:x={punch_crop.x}:y={punch_crop.y},"
                f"scale={output_width}:{output_height}:flags=lanczos,setsar=1{tail}"
            )

        if sub.crop_mode == "vertical_9_16" and sub.primary_crop is not None:
            max_pc_x = max(0, src_w - sub.primary_crop.width)
            if seg_frames:
                x_expr = _build_pan_x_expression(
                    seg_frames,
                    sub.source_start_sec,
                    use_gameplay_crop=False,
                    max_x=max_pc_x,
                )
            else:
                x_expr = str(max(0, min(sub.primary_crop.x, max_pc_x)))
            return (
                f"{v_chain},crop=w={sub.primary_crop.width}:h={sub.primary_crop.height}:x='{x_expr}':y={sub.primary_crop.y},"
                f"scale={output_width}:{output_height}:flags=lanczos,setsar=1{tail}"
            )

        return (
            f"{v_chain},scale={output_width}:{output_height}:force_original_aspect_ratio=increase,"
            f"crop={output_width}:{output_height},setsar=1{tail}"
        )

    def build_render_command(
        self,
        input_video: Path,
        subtitles_ass: Path,
        output_mp4: Path,
        clip: ClipSpec,
        *,
        clip_tracking: ClipTracking | None = None,
        audio_override: Path | None = None,
        accompaniment_path: Path | None = None,
        trim_lead_sec: float = 0.0,
        source_fps: float | None = None,
        source_width: int | None = None,
        source_height: int | None = None,
        container_start_sec: float = 0.0,
        audio_start_time_sec: float | None = None,
        use_single_pass: bool | None = None,
        has_audio: bool = True,
        loudnorm_stats: dict[str, float] | None = None,
        output_width: int = 1080,
        output_height: int = 1920,
        crf: int = 18,
        preset: str = "medium",
        ffmpeg_bin: str | None = None,
        dry_run: bool = False,
    ) -> list[str]:
        """Build frame-accurate single-pass `-filter_complex` command with dynamic pan, concat, R128 & branding."""
        from assembly.branding import (
            append_branding_filters,
            count_ffmpeg_inputs,
            resolve_effective_branding,
        )

        slicing_cfg = self.config.assembly.slicing
        cap_cfg = self.config.assembly.captions
        audio_cfg = self.config.assembly.audio
        single_pass, effective_video, effective_vocals, effective_accomp = (
            self._resolve_effective_render_media(
                clip,
                input_video,
                audio_override=audio_override,
                accompaniment_path=accompaniment_path,
                use_single_pass=use_single_pass,
            )
        )

        first_start = clip.edit_segments[0].start_sec if clip.edit_segments else clip.start_sec
        cmd: list[str] = [ffmpeg_bin or self.config.binaries.ffmpeg, "-y"]
        if single_pass:
            cmd.extend(["-copyts", "-start_at_zero"])
            coarse_ss = max(0.0, first_start - slicing_cfg.coarse_preseek_sec)
            if coarse_ss > 0.0:
                cmd.extend(["-ss", f"{coarse_ss:.3f}"])
        cmd.extend(["-i", str(effective_video)])

        extra_inputs, pre_audio_chain, pre_audio_pad = self._build_audio_inputs_and_prechain(
            clip,
            effective_video,
            audio_override=effective_vocals,
            accompaniment_path=effective_accomp,
            trim_lead_sec=trim_lead_sec,
            container_start_sec=container_start_sec,
            audio_start_time_sec=audio_start_time_sec,
            single_pass=single_pass,
            has_audio=has_audio,
        )
        cmd.extend(extra_inputs)

        render_spans = build_compacted_timeline_map(
            clip,
            clip_tracking,
            default_facecam_ratio=self.config.vision.calibration.facecam_ratio,
            jump_cut_crossfade_ms=audio_cfg.jump_cut_crossfade_ms,
        )
        total_out_sec = (
            render_spans[-1].out_end_sec if render_spans else clip.effective_duration_sec
        )

        target_fps = slicing_cfg.target_fps or source_fps
        fps_part = (
            f",fps={target_fps:g}"
            if (slicing_cfg.enforce_cfr and target_fps is not None and target_fps > 0.0)
            else ""
        )
        wm_cfg, outro_cfg = resolve_effective_branding(self.config, clip=clip)
        has_valid_audio = bool(has_audio and pre_audio_chain)
        brand_inputs, brand_filters, brand_vpad, brand_apad = append_branding_filters(
            "[vmain]",
            "[amain]" if has_valid_audio else None,
            next_input_idx=count_ffmpeg_inputs(cmd),
            watermark=wm_cfg,
            outro=outro_cfg,
            assets_dir=self.config.assembly.branding.assets_dir,
            output_width=output_width,
            output_height=output_height,
            target_fps=target_fps or 30.0,
            sample_rate=audio_cfg.sample_rate,
            dry_run=dry_run,
            ffprobe_bin=self.config.binaries.ffprobe,
        )
        branding_active = bool(brand_filters)
        if branding_active:
            cmd.extend(brand_inputs)
            v_base_pad = "[vmain]"
            a_base_pad = "[amain]"
            map_vpad = brand_vpad
            map_apad = brand_apad
        else:
            v_base_pad = "[vout]"
            a_base_pad = "[aout]"
            map_vpad = "[vout]"
            map_apad = "[aout]" if has_valid_audio else None

        ass_filter = _build_ass_filter(subtitles_ass, cap_cfg.fonts_dir)
        src_w = source_width or 1920
        frames = clip_tracking.frames if clip_tracking is not None else None

        if len(render_spans) == 1:
            sub = render_spans[0]
            v_start = (
                sub.source_start_sec
                if single_pass
                else (trim_lead_sec + (sub.source_start_sec - clip.start_sec))
            )
            v_end = (
                sub.source_end_sec
                if single_pass
                else (trim_lead_sec + (sub.source_end_sec - clip.start_sec))
            )
            v_chain = f"[0:v]trim=start={v_start:.3f}:end={v_end:.3f},setpts=PTS-STARTPTS{fps_part}"
            video_fc = self._build_subsegment_video_filter(
                v_chain,
                sub,
                seg_idx=None,
                frames=frames,
                src_w=src_w,
                src_h=source_height,
                output_width=output_width,
                output_height=output_height,
                tail=f",{ass_filter}{v_base_pad}",
                blurred_bg_sigma=cap_cfg.blurred_bg_sigma,
            )
        else:
            n_segs = len(render_spans)
            v_parts = [f"[0:v]split={n_segs}" + "".join(f"[vin{i}]" for i in range(n_segs))]
            for idx_s, sub in enumerate(render_spans):
                v_start = (
                    sub.source_start_sec
                    if single_pass
                    else (trim_lead_sec + (sub.source_start_sec - clip.start_sec))
                )
                v_end = (
                    sub.source_end_sec
                    if single_pass
                    else (trim_lead_sec + (sub.source_end_sec - clip.start_sec))
                )
                v_chain = (
                    f"[vin{idx_s}]trim=start={v_start:.3f}:end={v_end:.3f},setpts=PTS-STARTPTS{fps_part}"
                )
                v_parts.append(
                    self._build_subsegment_video_filter(
                        v_chain,
                        sub,
                        seg_idx=idx_s,
                        frames=frames,
                        src_w=src_w,
                        src_h=source_height,
                        output_width=output_width,
                        output_height=output_height,
                        tail=f"[vseg{idx_s}]",
                        blurred_bg_sigma=cap_cfg.blurred_bg_sigma,
                    )
                )
            concat_inputs = "".join(f"[vseg{i}]" for i in range(n_segs))
            v_parts.append(f"{concat_inputs}concat=n={n_segs}:v=1:a=0,{ass_filter}{v_base_pad}")
            video_fc = ";".join(v_parts)

        filter_parts = [video_fc]
        if has_valid_audio:
            post_filters: list[str] = []
            if audio_cfg.loudnorm_mode == "two_pass" and loudnorm_stats is not None:
                post_filters.append(
                    "loudnorm="
                    f"I={audio_cfg.target_lufs:.1f}:TP={audio_cfg.true_peak_dbtp:.1f}:"
                    f"LRA={audio_cfg.loudness_range_lu:.1f}:"
                    f"measured_I={loudnorm_stats['input_i']:.2f}:"
                    f"measured_TP={loudnorm_stats['input_tp']:.2f}:"
                    f"measured_LRA={loudnorm_stats['input_lra']:.2f}:"
                    f"measured_thresh={loudnorm_stats['input_thresh']:.2f}:"
                    f"offset={loudnorm_stats['target_offset']:.2f}:linear=true"
                )
            elif audio_cfg.loudnorm_mode == "single_pass":
                post_filters.append(
                    f"loudnorm=I={audio_cfg.target_lufs:.1f}:TP={audio_cfg.true_peak_dbtp:.1f}:"
                    f"LRA={audio_cfg.loudness_range_lu:.1f}"
                )

            post_filters.append(f"aresample={audio_cfg.sample_rate}")
            fade_in_sec = audio_cfg.fade_in_ms / 1000.0
            fade_out_sec = audio_cfg.fade_out_ms / 1000.0
            if fade_in_sec > 0.0:
                post_filters.append(f"afade=t=in:st=0:d={fade_in_sec:.3f}:curve=qsin")
            if fade_out_sec > 0.0 and total_out_sec > fade_out_sec:
                fade_out_st = max(0.0, total_out_sec - fade_out_sec)
                post_filters.append(
                    f"afade=t=out:st={fade_out_st:.3f}:d={fade_out_sec:.3f}:curve=qsin"
                )
            if loudnorm_stats is not None:
                tp_limit_linear = max(0.0625, min(1.0, 10.0 ** ((audio_cfg.true_peak_dbtp - 0.5) / 20.0)))
                post_filters.append(f"alimiter=limit={tp_limit_linear:.4f}:level=0:attack=3:release=50")

            audio_fc = f"{pre_audio_chain};{pre_audio_pad}{','.join(post_filters)}{a_base_pad}"
            filter_parts.append(audio_fc)
            if branding_active:
                filter_parts.extend(brand_filters)
            cmd.extend(
                [
                    "-filter_complex",
                    ";".join(filter_parts),
                    "-map",
                    map_vpad,
                    "-map",
                    map_apad or "[aout]",
                ]
            )
        else:
            if branding_active:
                filter_parts.extend(brand_filters)
            cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", map_vpad])

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                preset,
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
            ]
        )
        if has_audio:
            cmd.extend(
                [
                    "-c:a",
                    "aac",
                    "-ar",
                    str(audio_cfg.sample_rate),
                    "-ac",
                    str(audio_cfg.channels),
                    "-b:a",
                    audio_cfg.bitrate,
                ]
            )
        else:
            cmd.append("-an")

        cmd.extend(["-movflags", "+faststart", str(output_mp4)])
        return cmd

    def render_clip(
        self,
        clip: ClipSpec,
        input_video: Path,
        output_mp4: Path,
        *,
        clip_tracking: ClipTracking | None = None,
        audio_override: Path | None = None,
        accompaniment_path: Path | None = None,
        trim_lead_sec: float = 0.0,
        source_fps: float | None = None,
        source_width: int | None = None,
        source_height: int | None = None,
        container_start_sec: float = 0.0,
        audio_start_time_sec: float | None = None,
        use_single_pass: bool | None = None,
        has_audio: bool = True,
        dry_run: bool = False,
    ) -> Path:
        """Burn `.ass` captions, dynamic crops, and 2-pass R128 loudnorm into `output_mp4`."""
        if clip.subtitles_path is None:
            raise ValueError(f"ClipSpec '{clip.clip_id}' requires `subtitles_path` before rendering.")
        if not dry_run and not clip.subtitles_path.is_file():
            raise FileNotFoundError(
                f"Subtitles file not found for clip '{clip.clip_id}': '{clip.subtitles_path}'"
            )

        ffmpeg_bin = self.config.binaries.ffmpeg if dry_run else self._resolve_ffmpeg()
        audio_cfg = self.config.assembly.audio
        loudnorm_stats: dict[str, float] | None = None

        if not dry_run and has_audio and audio_cfg.loudnorm_mode == "two_pass":
            loudnorm_stats = self.measure_loudnorm_pass1(
                input_video,
                clip,
                audio_override=audio_override,
                accompaniment_path=accompaniment_path,
                trim_lead_sec=trim_lead_sec,
                container_start_sec=container_start_sec,
                audio_start_time_sec=audio_start_time_sec,
                use_single_pass=use_single_pass,
                ffmpeg_bin=ffmpeg_bin,
            )
            if loudnorm_stats is not None:
                applied_gain = min(
                    audio_cfg.target_lufs - loudnorm_stats["input_i"],
                    audio_cfg.true_peak_dbtp - loudnorm_stats["input_tp"],
                )
                clip.audio_stats = ClipAudioStats(
                    input_lufs=round(loudnorm_stats["input_i"], 2),
                    input_true_peak_dbtp=round(loudnorm_stats["input_tp"], 2),
                    input_lra_lu=round(loudnorm_stats["input_lra"], 2),
                    applied_gain_db=round(applied_gain, 2),
                )

        from assembly.branding import resolve_effective_branding

        wm_cfg, outro_cfg = resolve_effective_branding(self.config, clip=clip)
        if wm_cfg.enabled:
            clip.watermark = wm_cfg
        if outro_cfg.enabled:
            clip.outro = outro_cfg

        if not dry_run and source_height is None and input_video.is_file():
            try:
                from assembly.slicer import VideoSlicer

                meta = VideoSlicer(self.config).inspect_media(input_video)
                if source_width is None and meta.width > 0:
                    source_width = meta.width
                if meta.height > 0:
                    source_height = meta.height
            except Exception:
                pass

        cmd = self.build_render_command(
            input_video,
            clip.subtitles_path,
            output_mp4,
            clip,
            clip_tracking=clip_tracking,
            audio_override=audio_override,
            accompaniment_path=accompaniment_path,
            trim_lead_sec=trim_lead_sec,
            source_fps=source_fps,
            source_width=source_width,
            source_height=source_height,
            container_start_sec=container_start_sec,
            audio_start_time_sec=audio_start_time_sec,
            use_single_pass=use_single_pass,
            has_audio=has_audio,
            loudnorm_stats=loudnorm_stats,
            ffmpeg_bin=ffmpeg_bin,
            dry_run=dry_run,
        )

        if dry_run:
            clip.rendered_path = output_mp4
            logger.info("[Stage 4] Dry-run FFmpeg render command: %s", cmd)
        else:
            output_mp4.parent.mkdir(parents=True, exist_ok=True)
            logger.info("[Stage 4] Rendering vertical clip '%s' -> '%s'", clip.clip_id, output_mp4)
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode != 0:
                raise AssemblySubprocessError(
                    f"FFmpeg render failed (exit={proc.returncode}) for '{clip.clip_id}': {proc.stderr.strip()}",
                    returncode=proc.returncode,
                    stderr=proc.stderr,
                    command=cmd,
                )
            clip.rendered_path = output_mp4

        ml_cfg = self.config.assembly.captions.multilang
        if ml_cfg.enabled and ml_cfg.render_translated_videos and clip.multilang_subtitles:
            for lang, lang_ass_str in clip.multilang_subtitles.items():
                lang_ass = Path(lang_ass_str)
                if not dry_run and not lang_ass.is_file():
                    logger.warning(
                        "[Stage 4] Skipping translated video for '%s' (%s): missing '%s'",
                        clip.clip_id,
                        lang,
                        lang_ass,
                    )
                    continue
                lang_mp4 = output_mp4.with_name(f"{clip.clip_id}_{lang}.mp4")
                lang_cmd = self.build_render_command(
                    input_video,
                    lang_ass,
                    lang_mp4,
                    clip,
                    clip_tracking=clip_tracking,
                    audio_override=audio_override,
                    accompaniment_path=accompaniment_path,
                    trim_lead_sec=trim_lead_sec,
                    source_fps=source_fps,
                    source_width=source_width,
                    container_start_sec=container_start_sec,
                    audio_start_time_sec=audio_start_time_sec,
                    use_single_pass=use_single_pass,
                    has_audio=has_audio,
                    loudnorm_stats=loudnorm_stats,
                    ffmpeg_bin=ffmpeg_bin,
                    dry_run=dry_run,
                )
                if dry_run:
                    logger.info("[Stage 4] Dry-run translated render (%s): %s", lang, lang_cmd)
                    continue
                lang_mp4.parent.mkdir(parents=True, exist_ok=True)
                lang_proc = subprocess.run(
                    lang_cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                if lang_proc.returncode != 0:
                    raise AssemblySubprocessError(
                        f"FFmpeg translated render ({lang}) failed (exit={lang_proc.returncode}) "
                        f"for '{clip.clip_id}': {lang_proc.stderr.strip()}",
                        returncode=lang_proc.returncode,
                        stderr=lang_proc.stderr,
                        command=lang_cmd,
                    )

        return output_mp4


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 4 captioning and FFmpeg assembly."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 4 caption renderer")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--manifest", type=Path, required=True, help="JobManifest JSON file")
    parser.add_argument("--clip-id", type=str, help="Render only the specified clip_id")
    parser.add_argument("--subtitles-only", action="store_true", help="Only emit .ass subtitle files")
    parser.add_argument("--vocab-overrides", type=Path, default=None, help="Path to vocab_overrides.json")
    parser.add_argument("--dry-run", action="store_true", help="Log commands without running FFmpeg")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone Stage 4 captioning and FFmpeg rendering."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from assembly.slicer import VideoSlicer
    from orchestrator import load_config

    config = load_config(args.config)
    manifest = JobManifest.load(args.manifest)
    if manifest.transcript_path is None or not manifest.transcript_path.is_file():
        raise FileNotFoundError(f"Transcript JSON required: '{manifest.transcript_path}'")

    transcript = TranscriptDocument.load(manifest.transcript_path)
    tracking_doc = (
        TrackingDocument.load(manifest.tracking_data_path)
        if manifest.tracking_data_path and manifest.tracking_data_path.is_file()
        else None
    )
    tracking_map = {c.clip_id: c for c in tracking_doc.clips} if tracking_doc else {}

    fallback_fps = tracking_doc.fps if tracking_doc is not None else None
    fallback_width = tracking_doc.frame_width if tracking_doc is not None else None
    slicer = VideoSlicer(config)
    media_meta_cache: dict[Path, Any] = {}

    def _inspect_cached(video_path: Path) -> Any:
        if video_path in media_meta_cache:
            return media_meta_cache[video_path]
        if video_path.is_file():
            try:
                meta_val = slicer.inspect_media(video_path)
                media_meta_cache[video_path] = meta_val
                return meta_val
            except Exception as exc:
                logger.debug("[Stage 4] Media inspection fallback for '%s': %s", video_path, exc)
        media_meta_cache[video_path] = None
        return None

    renderer = CaptionRenderer(config)
    job_work = config.paths.work_dir / manifest.job_id

    for clip in manifest.clips:
        if args.clip_id and clip.clip_id != args.clip_id:
            continue
        clip_tracking = tracking_map.get(clip.clip_id)
        ass_path = clip.subtitles_path or (job_work / "captions" / f"{clip.clip_id}.ass")
        if not args.dry_run:
            renderer.generate_clip_subtitles(
                clip,
                transcript,
                ass_path,
                clip_tracking=clip_tracking,
                overrides_path=args.vocab_overrides,
                work_dir=job_work,
            )
        else:
            clip.subtitles_path = ass_path

        if not args.subtitles_only:
            out_mp4 = clip.rendered_path or (job_work / "clips" / f"{clip.clip_id}.mp4")
            active_video = resolve_clip_video_path(clip, manifest.source_path)
            clip_meta = _inspect_cached(active_video)
            audio_override, acc_override = resolve_clip_audio_stems(
                clip,
                active_video=active_video,
                fallback_vocals=manifest.vocals_path,
                fallback_accompaniment=manifest.accompaniment_path,
                require_existing=True,
            )
            renderer.render_clip(
                clip,
                active_video,
                out_mp4,
                clip_tracking=clip_tracking,
                audio_override=audio_override,
                accompaniment_path=acc_override,
                source_fps=clip_meta.fps if clip_meta is not None else fallback_fps,
                source_width=clip_meta.width if clip_meta is not None else fallback_width,
                container_start_sec=clip_meta.start_time_sec if clip_meta is not None else 0.0,
                audio_start_time_sec=clip_meta.audio_start_time_sec if clip_meta is not None else None,
                has_audio=(clip_meta.audio_codec is not None) if clip_meta is not None else True,
                dry_run=args.dry_run,
            )

    if not args.dry_run:
        manifest.save(args.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
