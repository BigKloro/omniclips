"""Stage 3 viral highlight selection combining local RMS/hook heuristics and Gemini Flash."""

import argparse
import logging
import math
import os
import re
import statistics
import sys
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from pydantic import BaseModel, Field

from schemas import (
    AppConfig,
    ClipSpec,
    CreatorTasteProfile,
    CropMode,
    EditSegment,
    HeatmapPoint,
    IngestConfig,
    JobManifest,
    PublishCheckReport,
    PublishConfig,
    PublishTier,
    TranscriptDocument,
    WordTimestamp,
)
from vision.creator_taste import (
    CreatorTasteEngine,
    extract_taste_keywords,
    format_taste_prompt_guidance,
)
from vision.llm_client import (
    LlmClient,
    LlmUnavailableError,
    build_hardened_system_instruction,
    wrap_untrusted_data,
)

logger = logging.getLogger("omniclips.vision.highlight_finder")

_MAX_HEATMAP_BOOST_PTS = 6.0

_SENTENCE_END_RE = re.compile(r"[.!?][\"'\)\]]*$")
_CLAUSE_END_RE = re.compile(r"[,;:—–-][\"'\)\]]*$")
_HOOK_LEXICON = frozenset(
    {
        "actually",
        "anjir",
        "bro",
        "clutch",
        "crazy",
        "finally",
        "gila",
        "insane",
        "listen",
        "literally",
        "never",
        "nobody",
        "omg",
        "parah",
        "secret",
        "serius",
        "stop",
        "unbelievable",
        "wait",
        "watch",
        "what",
        "why",
        "wtf",
    }
)
_FILLER_START_WORDS = frozenset(
    {
        "uh",
        "uhh",
        "um",
        "umm",
        "er",
        "erm",
        "hmm",
        "hm",
        "eh",
        "anu",
        "eem",
        "like",
        "so",
        "and",
        "but",
        "or",
        "dan",
        "tapi",
        "terus",
        "jadi",
        "nah",
        "ya",
        "kayak",
        "gitu",
    }
)


@dataclass(slots=True)
class AudioRmsEnvelope:
    """Fixed-hop dBFS RMS envelope extracted locally via PyAV + NumPy ($0 cost)."""

    hop_sec: float
    rms_db: list[float]
    duration_sec: float

    def slice_db(self, start_sec: float, end_sec: float) -> list[float]:
        """Return RMS dBFS bins overlapping `[start_sec, end_sec]`."""
        if not self.rms_db or self.hop_sec <= 0.0 or end_sec <= start_sec:
            return []
        lo = max(0, int(math.floor(start_sec / self.hop_sec)))
        hi = min(len(self.rms_db), max(lo + 1, int(math.ceil(end_sec / self.hop_sec))))
        return self.rms_db[lo:hi]

    def median_db(self, start_sec: float, end_sec: float) -> float | None:
        bins = self.slice_db(start_sec, end_sec)
        return float(statistics.median(bins)) if bins else None

    def peak_db(self, start_sec: float, end_sec: float) -> float | None:
        bins = self.slice_db(start_sec, end_sec)
        return float(max(bins)) if bins else None

    def p90_db(self, start_sec: float, end_sec: float) -> float | None:
        bins = sorted(self.slice_db(start_sec, end_sec))
        if not bins:
            return None
        idx = min(len(bins) - 1, int(math.floor(0.90 * (len(bins) - 1))))
        return float(bins[idx])

    def global_median_db(self) -> float | None:
        if not self.rms_db:
            return None
        return float(statistics.median(self.rms_db))


def extract_audio_rms_envelope(
    media_path: Path,
    *,
    hop_sec: float = 0.10,
    av_module: Any = None,
    np_module: Any = None,
) -> AudioRmsEnvelope | None:
    """Extract a local $0 mono 16kHz RMS dBFS envelope via PyAV + NumPy."""
    if not media_path.is_file() or hop_sec <= 0.0:
        return None

    av = av_module
    np = np_module
    if av is None:
        try:
            import av as _av

            av = _av
        except ImportError:
            logger.debug("[Stage 3] PyAV unavailable; skipping local RMS envelope extraction.")
            return None
    if np is None:
        try:
            import numpy as _np

            np = _np
        except ImportError:
            logger.debug("[Stage 3] NumPy unavailable; skipping local RMS envelope extraction.")
            return None

    target_rate = 16000
    hop_samples = max(160, int(round(target_rate * hop_sec)))
    rms_db: list[float] = []
    carry: Any = np.empty(0, dtype=np.float32)
    total_samples = 0

    try:
        with av.open(str(media_path)) as container:
            if not container.streams.audio:
                return None
            audio_stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_rate)

            for frame in container.decode(audio_stream):
                resampled_frames = resampler.resample(frame)
                if not isinstance(resampled_frames, (list, tuple)):
                    resampled_frames = [resampled_frames] if resampled_frames is not None else []
                for rf in resampled_frames:
                    arr = rf.to_ndarray()
                    samples = np.asarray(arr, dtype=np.float32).reshape(-1)
                    if samples.size == 0:
                        continue
                    total_samples += int(samples.size)
                    buf = np.concatenate([carry, samples]) if carry.size > 0 else samples
                    n_full = buf.size // hop_samples
                    if n_full > 0:
                        blocks = buf[: n_full * hop_samples].reshape(n_full, hop_samples)
                        rms_vals = np.sqrt(np.mean(blocks * blocks, axis=1))
                        db_vals = np.maximum(-80.0, 20.0 * np.log10(np.maximum(1e-4, rms_vals)))
                        rms_db.extend(round(float(v), 2) for v in db_vals)
                    carry = buf[n_full * hop_samples :]

            if carry.size > 0:
                tail_rms = float(np.sqrt(np.mean(carry * carry)))
                tail_db = max(-80.0, 20.0 * math.log10(max(1e-4, tail_rms)))
                rms_db.append(round(tail_db, 2))
    except Exception as exc:
        logger.warning("[Stage 3] Failed extracting RMS envelope from '%s': %s", media_path, exc)
        return None

    if not rms_db:
        return None
    duration_sec = max(len(rms_db) * hop_sec, total_samples / float(target_rate))
    return AudioRmsEnvelope(hop_sec=hop_sec, rms_db=rms_db, duration_sec=round(duration_sec, 3))


class GeminiHighlightCandidate(BaseModel):
    """Structured highlight candidate schema returned by Gemini Flash."""

    start_sec: float = Field(ge=0.0, description="Approximate start timestamp in seconds.")
    end_sec: float = Field(ge=0.0, description="Approximate end timestamp in seconds (30-58s after start).")
    title: str = Field(min_length=1, description="Punchy short-form title/hook (<= 70 chars).")
    virality_score: float = Field(ge=0.0, le=100.0, description="Predicted short-form engagement score (0-100).")
    rationale: str = Field(min_length=1, description="Why this segment has a strong hook, payoff, or loop.")
    suggested_crop_mode: CropMode = Field(
        default="split_facecam_gameplay",
        description="Recommended framing: vertical_9_16, split_facecam_gameplay, or fullscreen.",
    )


class GeminiHighlightResponse(BaseModel):
    """Structured response envelope for Gemini highlight selection."""

    clips: list[GeminiHighlightCandidate] = Field(
        default_factory=list,
        description="Ranked list of non-overlapping 30-58s highlight candidates.",
    )


def _is_sentence_end(word: str) -> bool:
    return bool(_SENTENCE_END_RE.search(word.strip()))


def _is_clause_end(word: str) -> bool:
    return bool(_CLAUSE_END_RE.search(word.strip()))


def _clean_token(word: str) -> str:
    return re.sub(r"[^\w]", "", word.strip().lower(), flags=re.UNICODE)


def _is_strong_start(
    words: Sequence[WordTimestamp],
    idx: int,
    *,
    pause_boundary_sec: float = 0.45,
) -> bool:
    if idx <= 0:
        return True
    if _is_sentence_end(words[idx - 1].word):
        return True
    return (words[idx].start - words[idx - 1].end) >= pause_boundary_sec


def _is_clause_start(words: Sequence[WordTimestamp], idx: int) -> bool:
    return idx > 0 and _is_clause_end(words[idx - 1].word)


def _is_strong_end(
    words: Sequence[WordTimestamp],
    idx: int,
    *,
    pause_boundary_sec: float = 0.45,
) -> bool:
    if idx >= len(words) - 1:
        return True
    if _is_sentence_end(words[idx].word):
        return True
    return (words[idx + 1].start - words[idx].end) >= pause_boundary_sec


def _nearest_word_index(words: Sequence[WordTimestamp], target_sec: float) -> int:
    starts = [w.start for w in words]
    pos = bisect_left(starts, target_sec)
    if pos <= 0:
        return 0
    if pos >= len(words):
        return len(words) - 1
    before = pos - 1
    return before if abs(target_sec - words[before].start) <= abs(words[pos].start - target_sec) else pos


def _nearest_word_end_index(words: Sequence[WordTimestamp], target_sec: float) -> int:
    ends = [w.end for w in words]
    pos = bisect_left(ends, target_sec)
    if pos <= 0:
        return 0
    if pos >= len(words):
        return len(words) - 1
    before = pos - 1
    return before if abs(target_sec - words[before].end) <= abs(words[pos].end - target_sec) else pos


def snap_to_word_boundaries(
    words: Sequence[WordTimestamp],
    raw_start: float,
    raw_end: float,
    *,
    min_duration_sec: float = 30.0,
    max_duration_sec: float = 58.0,
    snap_window_sec: float = 2.0,
    pause_boundary_sec: float = 0.45,
) -> tuple[float, float, list[WordTimestamp]] | None:
    """Snap `[raw_start, raw_end]` to clean sentence/pause word boundaries."""
    if not words:
        return None

    total_span = words[-1].end - words[0].start
    if total_span < min_duration_sec:
        return None

    safe_raw_end = max(raw_start, raw_end)
    start_idx = _nearest_word_index(words, raw_start)
    end_idx = max(start_idx, _nearest_word_end_index(words, safe_raw_end))

    found_start: int | None = None
    for idx in range(start_idx, -1, -1):
        if raw_start - words[idx].start > snap_window_sec:
            break
        if _is_strong_start(words, idx, pause_boundary_sec=pause_boundary_sec):
            found_start = idx
            break
    if found_start is None:
        for idx in range(start_idx + 1, len(words)):
            if words[idx].start - raw_start > snap_window_sec:
                break
            if _is_strong_start(words, idx, pause_boundary_sec=pause_boundary_sec):
                found_start = idx
                break
    if found_start is None:
        for idx in range(start_idx, -1, -1):
            if raw_start - words[idx].start > snap_window_sec:
                break
            if _is_clause_start(words, idx):
                found_start = idx
                break
    if found_start is not None:
        start_idx = found_start

    end_idx = max(start_idx, end_idx)
    strong_end_candidates: list[int] = []
    clause_end_candidates: list[int] = []

    for idx in range(end_idx, len(words)):
        if words[idx].end - safe_raw_end > snap_window_sec:
            break
        if _is_strong_end(words, idx, pause_boundary_sec=pause_boundary_sec):
            strong_end_candidates.append(idx)
            break
        if _is_clause_end(words[idx].word):
            clause_end_candidates.append(idx)

    for idx in range(end_idx - 1, start_idx - 1, -1):
        if safe_raw_end - words[idx].end > snap_window_sec:
            break
        if _is_strong_end(words, idx, pause_boundary_sec=pause_boundary_sec):
            strong_end_candidates.append(idx)
            break
        if _is_clause_end(words[idx].word):
            clause_end_candidates.append(idx)

    if strong_end_candidates:
        end_idx = min(
            strong_end_candidates,
            key=lambda idx: (
                abs(words[idx].end - safe_raw_end),
                0 if _is_sentence_end(words[idx].word) else 1,
            ),
        )
    elif clause_end_candidates:
        end_idx = min(clause_end_candidates, key=lambda idx: abs(words[idx].end - safe_raw_end))

    def span_len(s: int, e: int) -> float:
        return words[e].end - words[s].start

    if span_len(start_idx, end_idx) > max_duration_sec:
        best_strong_end: int | None = None
        best_clause_end: int | None = None
        fallback_end: int | None = None

        for idx in range(end_idx, start_idx - 1, -1):
            dur = span_len(start_idx, idx)
            if dur > max_duration_sec:
                continue
            if fallback_end is None:
                fallback_end = idx
            if dur < min_duration_sec:
                break
            if _is_strong_end(words, idx, pause_boundary_sec=pause_boundary_sec):
                best_strong_end = idx
                break
            if best_clause_end is None and _is_clause_end(words[idx].word):
                best_clause_end = idx

        if best_strong_end is not None:
            end_idx = best_strong_end
        elif best_clause_end is not None:
            end_idx = best_clause_end
        elif fallback_end is not None:
            end_idx = fallback_end

        if span_len(start_idx, end_idx) > max_duration_sec:
            clean_starts = [
                idx
                for idx in range(start_idx + 1, end_idx + 1)
                if _is_strong_start(words, idx, pause_boundary_sec=pause_boundary_sec)
                and min_duration_sec <= span_len(idx, end_idx) <= max_duration_sec
            ]
            if clean_starts:
                start_idx = clean_starts[0]
            else:
                while start_idx < end_idx and span_len(start_idx, end_idx) > max_duration_sec:
                    start_idx += 1

    if span_len(start_idx, end_idx) < min_duration_sec:
        fwd_strong: int | None = None
        fwd_clause: int | None = None
        fwd_any: int | None = None

        for idx in range(end_idx + 1, len(words)):
            dur = span_len(start_idx, idx)
            if dur > max_duration_sec:
                break
            if dur >= min_duration_sec:
                if fwd_any is None:
                    fwd_any = idx
                if _is_strong_end(words, idx, pause_boundary_sec=pause_boundary_sec):
                    fwd_strong = idx
                    break
                if fwd_clause is None and _is_clause_end(words[idx].word):
                    fwd_clause = idx

        if fwd_strong is not None:
            end_idx = fwd_strong
        elif fwd_clause is not None:
            end_idx = fwd_clause
        elif fwd_any is not None:
            end_idx = fwd_any
        else:
            end_idx = len(words) - 1
            while end_idx > start_idx and span_len(start_idx, end_idx) > max_duration_sec:
                end_idx -= 1

            clean_back = [
                idx
                for idx in range(start_idx - 1, -1, -1)
                if min_duration_sec <= span_len(idx, end_idx) <= max_duration_sec
                and _is_strong_start(words, idx, pause_boundary_sec=pause_boundary_sec)
            ]
            if clean_back:
                start_idx = clean_back[0]
            else:
                clause_back = [
                    idx
                    for idx in range(start_idx - 1, -1, -1)
                    if min_duration_sec <= span_len(idx, end_idx) <= max_duration_sec
                    and _is_clause_start(words, idx)
                ]
                if clause_back:
                    start_idx = clause_back[0]
                else:
                    while start_idx > 0 and span_len(start_idx, end_idx) < min_duration_sec:
                        if span_len(start_idx - 1, end_idx) > max_duration_sec:
                            break
                        start_idx -= 1

    final_dur = span_len(start_idx, end_idx)
    if final_dur < min_duration_sec or final_dur > max_duration_sec:
        return None

    return words[start_idx].start, words[end_idx].end, list(words[start_idx : end_idx + 1])


def apply_pre_post_roll(
    words: Sequence[WordTimestamp],
    start_idx: int,
    end_idx: int,
    *,
    pre_roll_sec: float = 0.20,
    post_roll_sec: float = 0.35,
    post_roll_max_tail_sec: float = 1.00,
    boundary_word_clearance_sec: float = 0.08,
    max_duration_sec: float = 58.0,
    media_duration_sec: float | None = None,
    rms_envelope: AudioRmsEnvelope | None = None,
) -> tuple[float, float, float, float]:
    """Apply clearance-safe, max-duration-clamped pre-roll and RMS-extendable post-roll."""
    base_start = words[start_idx].start
    base_end = words[end_idx].end
    base_dur = max(0.0, base_end - base_start)
    remaining_budget = max(0.0, max_duration_sec - base_dur)

    min_allowed_start = 0.0
    if start_idx > 0:
        min_allowed_start = max(0.0, words[start_idx - 1].end + boundary_word_clearance_sec)
    max_safe_pre = max(0.0, base_start - min_allowed_start)
    applied_pre = min(pre_roll_sec, max_safe_pre, remaining_budget)
    remaining_budget = max(0.0, remaining_budget - applied_pre)

    max_allowed_end = media_duration_sec if media_duration_sec is not None else float("inf")
    if end_idx + 1 < len(words):
        next_limit = words[end_idx + 1].start - boundary_word_clearance_sec
        max_allowed_end = min(max_allowed_end, next_limit)
    max_safe_post = max(0.0, max_allowed_end - base_end)

    desired_post = post_roll_sec
    if rms_envelope is not None and post_roll_max_tail_sec > post_roll_sec and max_safe_post > post_roll_sec:
        clip_med = rms_envelope.median_db(base_start, base_end)
        if clip_med is not None:
            tail_limit = min(post_roll_max_tail_sec, max_safe_post, remaining_budget)
            extended_post = post_roll_sec
            cursor = base_end + post_roll_sec
            while cursor + rms_envelope.hop_sec <= base_end + tail_limit + 1e-6:
                bin_db = rms_envelope.median_db(cursor, cursor + rms_envelope.hop_sec)
                if bin_db is not None and bin_db >= (clip_med - 6.0):
                    extended_post += rms_envelope.hop_sec
                    cursor += rms_envelope.hop_sec
                else:
                    break
            desired_post = min(post_roll_max_tail_sec, extended_post)

    applied_post = min(desired_post, max_safe_post, remaining_budget)
    padded_start = round(max(0.0, base_start - applied_pre), 3)
    padded_end = round(base_end + applied_post, 3)
    return padded_start, padded_end, round(applied_pre, 3), round(applied_post, 3)


def analyze_dead_air(
    words: Sequence[WordTimestamp],
    start_sec: float,
    end_sec: float,
    *,
    dead_air_min_gap_sec: float = 1.5,
    dead_air_db_below_median: float = 6.0,
    hook_window_sec: float = 3.0,
    rms_envelope: AudioRmsEnvelope | None = None,
) -> tuple[float, list[tuple[float, float]], float]:
    """Identify genuinely quiet dead-air gaps while strictly protecting loud SFX climaxes."""
    duration = max(0.0, end_sec - start_sec)
    if duration <= 0.0 or not words:
        return 0.0, [], 0.0

    raw_gaps: list[tuple[float, float]] = []
    if words[0].start - start_sec >= dead_air_min_gap_sec:
        raw_gaps.append((start_sec, words[0].start))
    for i in range(len(words) - 1):
        gap = words[i + 1].start - words[i].end
        if gap >= dead_air_min_gap_sec:
            raw_gaps.append((words[i].end, words[i + 1].start))
    if end_sec - words[-1].end >= dead_air_min_gap_sec:
        raw_gaps.append((words[-1].end, end_sec))

    if not raw_gaps:
        return 0.0, [], 0.0

    clip_median_db = rms_envelope.median_db(start_sec, end_sec) if rms_envelope is not None else None
    quiet_gaps: list[tuple[float, float]] = []
    for gs, ge in raw_gaps:
        if rms_envelope is not None and clip_median_db is not None:
            gap_len = ge - gs
            if gap_len > 3.0 * rms_envelope.hop_sec:
                margin = min(rms_envelope.hop_sec, 0.25 * gap_len) + 1e-4
                probe_s = gs + margin
                probe_e = ge - margin
            else:
                probe_s, probe_e = gs, ge
            gap_med = rms_envelope.median_db(probe_s, probe_e)
            gap_peak = rms_envelope.peak_db(probe_s, probe_e)
            if gap_med is not None and gap_peak is not None:
                is_quiet = (
                    gap_med <= (clip_median_db - dead_air_db_below_median)
                    and gap_peak <= (clip_median_db - 2.0)
                )
                if not is_quiet:
                    continue
        quiet_gaps.append((round(gs, 3), round(ge, 3)))

    total_quiet = sum(ge - gs for gs, ge in quiet_gaps)
    hook_end = start_sec + hook_window_sec
    early_quiet = sum(max(0.0, min(ge, hook_end) - max(gs, start_sec)) for gs, ge in quiet_gaps)
    dead_air_ratio = round(min(1.0, total_quiet / duration), 4)
    return dead_air_ratio, quiet_gaps, round(early_quiet, 3)


def compute_dead_air_edit_segments(
    words: Sequence[WordTimestamp],
    start_sec: float,
    end_sec: float,
    *,
    dead_air_min_gap_sec: float = 1.5,
    dead_air_db_below_median: float = 6.0,
    jump_cut_keep_pad_sec: float = 0.20,
    rms_envelope: AudioRmsEnvelope | None = None,
) -> list[EditSegment]:
    """Compute ordered, non-overlapping source-relative `EditSegment` spans keeping speech & loud SFX."""
    s0 = round(max(0.0, float(start_sec)), 3)
    e0 = round(float(end_sec), 3)
    if e0 <= s0:
        return []
    if rms_envelope is None or not words:
        return [EditSegment(start_sec=s0, end_sec=e0)]

    clip_words = [w for w in words if w.end > s0 and w.start < e0]
    if not clip_words:
        return [EditSegment(start_sec=s0, end_sec=e0)]

    _, quiet_gaps, _ = analyze_dead_air(
        clip_words,
        s0,
        e0,
        dead_air_min_gap_sec=dead_air_min_gap_sec,
        dead_air_db_below_median=dead_air_db_below_median,
        rms_envelope=rms_envelope,
    )
    if not quiet_gaps:
        return [EditSegment(start_sec=s0, end_sec=e0)]

    pad = max(0.0, float(jump_cut_keep_pad_sec))
    raw_cuts: list[tuple[float, float]] = []
    for gs, ge in quiet_gaps:
        is_leading = gs <= s0 + 1e-3
        is_trailing = ge >= e0 - 1e-3
        cut_s = s0 if is_leading else round(max(s0, gs + pad), 3)
        cut_e = e0 if is_trailing else round(min(e0, ge - pad), 3)
        if cut_s - s0 < 0.05:
            cut_s = s0
        if e0 - cut_e < 0.05:
            cut_e = e0
        if cut_e - cut_s >= 0.10:
            raw_cuts.append((cut_s, cut_e))

    if not raw_cuts:
        return [EditSegment(start_sec=s0, end_sec=e0)]

    raw_cuts.sort(key=lambda item: (item[0], item[1]))
    merged_cuts: list[tuple[float, float]] = []
    for cs, ce in raw_cuts:
        if merged_cuts and cs <= merged_cuts[-1][1] + 1e-3:
            merged_cuts[-1] = (merged_cuts[-1][0], max(merged_cuts[-1][1], ce))
        else:
            merged_cuts.append((cs, ce))

    kept: list[EditSegment] = []
    cursor = s0
    for cs, ce in merged_cuts:
        if cs > cursor + 1e-3:
            ks = round(max(s0, cursor), 3)
            ke = round(min(e0, cs), 3)
            if ke > ks + 1e-3:
                kept.append(EditSegment(start_sec=ks, end_sec=ke))
        cursor = max(cursor, ce)
    if e0 > cursor + 1e-3:
        ks = round(max(s0, cursor), 3)
        if e0 > ks + 1e-3:
            kept.append(EditSegment(start_sec=ks, end_sec=e0))

    if not kept:
        return [EditSegment(start_sec=s0, end_sec=e0)]
    return kept


def score_hook_window(
    words: Sequence[WordTimestamp],
    start_sec: float,
    end_sec: float,
    *,
    all_words: Sequence[WordTimestamp] | None = None,
    start_idx: int | None = None,
    hook_window_sec: float = 3.0,
    pause_boundary_sec: float = 0.45,
    dead_air_min_gap_sec: float = 1.5,
    dead_air_db_below_median: float = 6.0,
    rms_envelope: AudioRmsEnvelope | None = None,
    global_median_db: float | None = None,
) -> float:
    """Compute language-agnostic 0-100 quality score for the opening `0-3s` hook window."""
    if not words or end_sec <= start_sec:
        return 0.0

    hook_end = min(end_sec, start_sec + hook_window_sec)
    hook_words = [w for w in words if w.start < hook_end and w.end > start_sec]
    if not hook_words:
        return 0.0

    if all_words is not None and start_idx is not None:
        clean_start = _is_strong_start(all_words, start_idx, pause_boundary_sec=pause_boundary_sec)
        clause_start = _is_clause_start(all_words, start_idx)
    else:
        first_tok = hook_words[0].word.strip()
        clean_start = bool(first_tok and (first_tok[0].isupper() or first_tok[0] in "\"'“"))
        clause_start = False

    start_pts = 30.0 if clean_start else (16.0 if clause_start else 4.0)

    first_clean = _clean_token(hook_words[0].word)
    filler_pts = 4.0 if first_clean in _FILLER_START_WORDS else 20.0

    early_span = max(0.5, hook_end - start_sec)
    early_wps = len(hook_words) / early_span
    pacing_pts = max(0.0, 1.0 - abs(early_wps - 2.6) / 2.6) * 14.0
    punct_hits = sum(1 for w in hook_words if "!" in w.word or "?" in w.word)
    lex_hits = sum(1 for w in hook_words if _clean_token(w.word) in _HOOK_LEXICON)
    expressive_pts = min(6.0, punct_hits * 2.5 + lex_hits * 2.0)

    if rms_envelope is not None:
        hook_p90 = rms_envelope.p90_db(start_sec, hook_end)
        ref_db = (
            global_median_db
            if global_median_db is not None
            else rms_envelope.median_db(start_sec, end_sec)
        )
        if hook_p90 is not None and ref_db is not None:
            lift_db = hook_p90 - ref_db
            rms_pts = max(0.0, min(10.0, ((lift_db + 3.0) / 9.0) * 10.0))
        else:
            rms_pts = 5.0
    else:
        rms_pts = 5.0

    _, _, early_dead_air = analyze_dead_air(
        hook_words,
        start_sec,
        hook_end,
        dead_air_min_gap_sec=dead_air_min_gap_sec,
        dead_air_db_below_median=dead_air_db_below_median,
        hook_window_sec=hook_window_sec,
        rms_envelope=rms_envelope,
    )
    if early_dead_air <= 0.0:
        dead_air_pts = 20.0
    else:
        dead_air_pts = max(0.0, 20.0 - (early_dead_air / hook_window_sec) * 28.0)

    total = start_pts + filler_pts + pacing_pts + expressive_pts + rms_pts + dead_air_pts
    return round(max(0.0, min(100.0, total)), 2)


def _resolve_heatmap_boost(
    start_sec: float,
    end_sec: float,
    *,
    section_heatmap_score: float | None = None,
    heatmap_points: Sequence[HeatmapPoint] | None = None,
    section_offset_sec: float = 0.0,
) -> tuple[float, float | None]:
    """Return bounded ``[0, _MAX_HEATMAP_BOOST_PTS]`` tie-breaking boost and raw heatmap score."""
    resolved_hm: float | None = None
    if heatmap_points:
        vod_s = float(section_offset_sec) + float(start_sec)
        vod_e = float(section_offset_sec) + float(end_sec)
        overlapping = [
            pt.value
            for pt in heatmap_points
            if pt.end_time > vod_s and pt.start_time < vod_e
        ]
        if overlapping:
            resolved_hm = max(overlapping)
    if resolved_hm is None:
        resolved_hm = section_heatmap_score
    if resolved_hm is None:
        return 0.0, None
    clamped = max(0.0, min(1.0, float(resolved_hm)))
    return round(clamped * _MAX_HEATMAP_BOOST_PTS, 2), round(clamped, 4)


def extract_heatmap_sections(
    heatmap: Sequence[HeatmapPoint],
    vod_duration_sec: float,
    ingest_config: IngestConfig | None = None,
) -> list[tuple[float, float, float]]:
    """Select padded, non-overlapping VOD windows around top YouTube heatmap peaks.

    Returns ``(start_sec, end_sec, peak_heatmap_value)`` tuples, or ``[]`` when fewer
    than ``ingest_config.heatmap_min_peaks`` distinct qualifying peaks exist.
    """
    cfg = ingest_config if ingest_config is not None else IngestConfig()
    if not heatmap or vod_duration_sec <= 0.0:
        return []

    pts = sorted(heatmap, key=lambda p: (p.start_time, p.end_time))
    candidates: list[tuple[float, float, float]] = []
    n = len(pts)
    idx = 0
    while idx < n:
        val = pts[idx].value
        end_idx = idx
        while (
            end_idx + 1 < n
            and abs(pts[end_idx + 1].start_time - pts[end_idx].end_time) <= 0.5
            and abs(pts[end_idx + 1].value - val) <= 1e-9
        ):
            end_idx += 1

        has_adj_left = idx > 0 and abs(pts[idx].start_time - pts[idx - 1].end_time) <= 0.5
        has_adj_right = (
            end_idx + 1 < n and abs(pts[end_idx + 1].start_time - pts[end_idx].end_time) <= 0.5
        )
        left_ok = (not has_adj_left) or (pts[idx - 1].value < val - 1e-9)
        right_ok = (not has_adj_right) or (pts[end_idx + 1].value < val - 1e-9)
        if left_ok and right_ok and val >= cfg.heatmap_peak_threshold:
            center_t = 0.5 * (pts[idx].start_time + pts[end_idx].end_time)
            left_v = pts[idx - 1].value if has_adj_left else 0.0
            right_v = pts[end_idx + 1].value if has_adj_right else 0.0
            prom = val - min(left_v, right_v)
            candidates.append((center_t, val, prom))

        idx = end_idx + 1

    if not candidates:
        return []

    candidates.sort(key=lambda item: (item[1], item[2], -item[0]), reverse=True)
    selected_peaks: list[tuple[float, float]] = []
    for center_t, val, _ in candidates:
        if all(
            abs(center_t - kept_t) >= cfg.heatmap_min_peak_distance_sec - 1e-9
            for kept_t, _ in selected_peaks
        ):
            selected_peaks.append((center_t, val))

    if len(selected_peaks) < cfg.heatmap_min_peaks:
        return []

    selected_peaks = selected_peaks[: cfg.heatmap_max_candidate_sections]
    pad = cfg.heatmap_window_pad_sec
    expanded: list[tuple[float, float, float]] = []
    for center_t, val in selected_peaks:
        win_s = max(0.0, center_t - pad)
        win_e = min(float(vod_duration_sec), center_t + pad)
        if win_e > win_s:
            expanded.append((win_s, win_e, val))

    if not expanded:
        return []

    from ingest.ytdlp_fetcher import merge_time_windows

    merged_spans = merge_time_windows(
        [(s, e) for s, e, _ in expanded],
        merge_gap_sec=cfg.merge_gap_sec,
        max_duration_sec=vod_duration_sec,
    )
    merged_scored: list[tuple[float, float, float]] = []
    for m_start, m_end in merged_spans:
        overlapping_vals = [
            val for s, e, val in expanded if e > m_start - 1e-6 and s < m_end + 1e-6
        ]
        peak_val = max(overlapping_vals) if overlapping_vals else 0.0
        merged_scored.append((round(m_start, 3), round(m_end, 3), round(peak_val, 4)))
    return merged_scored


def compute_candidate_feature_scores(
    words: Sequence[WordTimestamp],
    start_sec: float,
    end_sec: float,
    *,
    min_duration_sec: float = 30.0,
    max_duration_sec: float = 58.0,
    rms_envelope: AudioRmsEnvelope | None = None,
    hook_window_sec: float = 3.0,
    dead_air_min_gap_sec: float = 1.5,
    dead_air_db_below_median: float = 6.0,
    all_words: Sequence[WordTimestamp] | None = None,
    start_idx: int | None = None,
    global_median_db: float | None = None,
    section_heatmap_score: float | None = None,
    heatmap_points: Sequence[HeatmapPoint] | None = None,
    section_offset_sec: float = 0.0,
) -> dict[str, float]:
    """Return individual scoring component values for a candidate window (used by Creator Taste)."""
    duration = end_sec - start_sec
    if duration <= 0.0 or duration < min_duration_sec or duration > max_duration_sec or not words:
        return {}

    duration_score = max(0.0, 1.0 - abs(duration - 45.0) / 22.0) * 20.0

    wps = len(words) / duration
    pacing_score = max(0.0, 1.0 - abs(wps - 2.9) / 2.2) * 20.0

    hook_hits = 0
    punct_hits = 0
    for word in words:
        cleaned = _clean_token(word.word)
        if cleaned in _HOOK_LEXICON:
            hook_hits += 1
        if "!" in word.word or "?" in word.word:
            punct_hits += 1
    energy_ratio = (hook_hits + 0.8 * punct_hits) / max(1, len(words))
    lexical_energy_score = min(15.0, energy_ratio * 150.0)

    if rms_envelope is not None:
        clip_med = rms_envelope.median_db(start_sec, end_sec)
        clip_p90 = rms_envelope.p90_db(start_sec, end_sec)
        ref_db = global_median_db if global_median_db is not None else clip_med
        if clip_med is not None and clip_p90 is not None and ref_db is not None:
            level_lift = max(0.0, min(8.0, ((clip_p90 - ref_db + 2.0) / 10.0) * 8.0))
            dynamic_range = max(0.0, min(7.0, ((clip_p90 - clip_med) / 10.0) * 7.0))
            rms_score = level_lift + dynamic_range
        else:
            rms_score = 7.5
    else:
        rms_score = 7.5

    hook_score = score_hook_window(
        words,
        start_sec,
        end_sec,
        all_words=all_words,
        start_idx=start_idx,
        hook_window_sec=hook_window_sec,
        dead_air_min_gap_sec=dead_air_min_gap_sec,
        dead_air_db_below_median=dead_air_db_below_median,
        rms_envelope=rms_envelope,
        global_median_db=global_median_db,
    )
    hook_component = (hook_score / 100.0) * 20.0

    speakers = {w.speaker for w in words if w.speaker}
    speaker_bonus = 5.0 if len(speakers) >= 2 else (2.5 if len(speakers) == 1 else 2.0)
    boundary_score = 5.0 if _is_sentence_end(words[-1].word) else 1.5

    dead_air_ratio, _, early_dead_air = analyze_dead_air(
        words,
        start_sec,
        end_sec,
        dead_air_min_gap_sec=dead_air_min_gap_sec,
        dead_air_db_below_median=dead_air_db_below_median,
        hook_window_sec=hook_window_sec,
        rms_envelope=rms_envelope,
    )
    dead_air_penalty = min(22.0, dead_air_ratio * 35.0 + (8.0 if early_dead_air >= 1.0 else 0.0))

    hm_boost, _ = _resolve_heatmap_boost(
        start_sec,
        end_sec,
        section_heatmap_score=section_heatmap_score,
        heatmap_points=heatmap_points,
        section_offset_sec=section_offset_sec,
    )

    base_total = (
        duration_score
        + pacing_score
        + lexical_energy_score
        + rms_score
        + hook_component
        + speaker_bonus
        + boundary_score
        + hm_boost
        - dead_air_penalty
    )
    return {
        "duration_sec": round(duration, 3),
        "wps": round(wps, 3),
        "duration_score": round(duration_score, 3),
        "pacing_score": round(pacing_score, 3),
        "lexical_energy_score": round(lexical_energy_score, 3),
        "rms_score": round(rms_score, 3),
        "hook_score": round(hook_score, 3),
        "hook_component": round(hook_component, 3),
        "speaker_bonus": round(speaker_bonus, 3),
        "speaker_count": float(len(speakers)),
        "boundary_score": round(boundary_score, 3),
        "dead_air_ratio": round(dead_air_ratio, 4),
        "dead_air_penalty": round(dead_air_penalty, 3),
        "hm_boost": round(hm_boost, 3),
        "base_total": round(max(0.0, min(100.0, base_total)), 2),
    }


def _apply_creator_taste_adjustment(
    features: dict[str, float],
    words: Sequence[WordTimestamp],
    *,
    taste_profile: CreatorTasteProfile | None,
    max_taste_adjustment: float = 12.0,
    title_or_hook: str | None = None,
    crop_mode: CropMode | None = None,
) -> tuple[float, float]:
    """Return `(adjusted_score, net_taste_delta)` preserving exact baseline when inactive."""
    base = float(features.get("base_total", 0.0))
    if taste_profile is None or taste_profile.confidence <= 0.0:
        return base, 0.0

    conf = float(taste_profile.confidence)
    w = taste_profile.weights
    duration = float(features["duration_sec"])
    wps = float(features["wps"])

    # Smoothly shift optimal duration/pacing centers toward learned targets weighted by confidence
    dur_target = 45.0 * (1.0 - conf) + float(taste_profile.preferred_duration_sec) * conf
    dur_score = max(0.0, 1.0 - abs(duration - dur_target) / 22.0) * 20.0 * w.duration

    wps_target = 2.9 * (1.0 - conf) + float(taste_profile.preferred_wps) * conf
    wps_score = max(0.0, 1.0 - abs(wps - wps_target) / 2.2) * 20.0 * w.pacing

    adjusted = (
        dur_score
        + wps_score
        + float(features["lexical_energy_score"]) * w.lexical_energy
        + float(features["rms_score"]) * w.rms_dynamics
        + float(features["hook_component"]) * w.hook_quality
        + float(features["speaker_bonus"]) * w.speaker_banter
        + float(features["boundary_score"])
        + float(features["hm_boost"]) * w.heatmap
        - float(features["dead_air_penalty"]) * w.dead_air_penalty
    )

    if crop_mode and crop_mode in taste_profile.crop_mode_bias:
        adjusted += float(taste_profile.crop_mode_bias[crop_mode]) * conf

    kw_text = " ".join(w_obj.word for w_obj in words[:24])
    if title_or_hook:
        kw_text = f"{title_or_hook} {kw_text}"
    tokens = extract_taste_keywords(kw_text)
    kw_delta = 0.0
    for tok in tokens:
        if tok in taste_profile.boost_keywords:
            kw_delta += float(taste_profile.boost_keywords[tok])
        if tok in taste_profile.penalty_keywords:
            kw_delta += float(taste_profile.penalty_keywords[tok])
    kw_delta = max(-4.0, min(4.0, kw_delta * conf))
    adjusted += kw_delta

    cap = max(0.0, float(max_taste_adjustment))
    delta = max(-cap, min(cap, adjusted - base))
    final_score = round(max(0.0, min(100.0, base + delta)), 2)
    actual_delta = round(final_score - base, 2)
    return final_score, actual_delta


def score_candidate_window(
    words: Sequence[WordTimestamp],
    start_sec: float,
    end_sec: float,
    *,
    min_duration_sec: float = 30.0,
    max_duration_sec: float = 58.0,
    rms_envelope: AudioRmsEnvelope | None = None,
    hook_window_sec: float = 3.0,
    dead_air_min_gap_sec: float = 1.5,
    dead_air_db_below_median: float = 6.0,
    all_words: Sequence[WordTimestamp] | None = None,
    start_idx: int | None = None,
    global_median_db: float | None = None,
    section_heatmap_score: float | None = None,
    heatmap_points: Sequence[HeatmapPoint] | None = None,
    section_offset_sec: float = 0.0,
    taste_profile: CreatorTasteProfile | None = None,
    max_taste_adjustment: float = 12.0,
    crop_mode: CropMode | None = None,
) -> float:
    """Compute a 0-100 highlight score combining pacing, 0-3s hook, RMS dynamics, dead-air & taste."""
    features = compute_candidate_feature_scores(
        words,
        start_sec,
        end_sec,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        rms_envelope=rms_envelope,
        hook_window_sec=hook_window_sec,
        dead_air_min_gap_sec=dead_air_min_gap_sec,
        dead_air_db_below_median=dead_air_db_below_median,
        all_words=all_words,
        start_idx=start_idx,
        global_median_db=global_median_db,
        section_heatmap_score=section_heatmap_score,
        heatmap_points=heatmap_points,
        section_offset_sec=section_offset_sec,
    )
    if not features:
        return 0.0
    final_score, _ = _apply_creator_taste_adjustment(
        features,
        words,
        taste_profile=taste_profile,
        max_taste_adjustment=max_taste_adjustment,
        crop_mode=crop_mode,
    )
    return final_score


def infer_crop_mode(
    words: Sequence[WordTimestamp],
    *,
    suggested_mode: CropMode | None = None,
    has_corner_webcam: bool | None = None,
    preferred_crop_mode: CropMode | None = None,
) -> CropMode:
    """Determine the preferred vertical crop layout from webcam presence, taste, or transcript."""
    if has_corner_webcam is True:
        return "split_facecam_gameplay"
    if has_corner_webcam is False:
        return "vertical_9_16"
    if suggested_mode is not None:
        return suggested_mode
    if preferred_crop_mode is not None:
        return preferred_crop_mode
    speakers = {w.speaker for w in words if w.speaker}
    return "split_facecam_gameplay" if len(speakers) <= 2 else "vertical_9_16"


def _overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0.0:
        return 0.0
    min_dur = min(max(0.0, a_end - a_start), max(0.0, b_end - b_start))
    return (inter / min_dur) if min_dur > 0.0 else 0.0


def _collect_anchor_times(
    words: Sequence[WordTimestamp],
    *,
    min_duration_sec: float,
    pause_boundary_sec: float = 0.45,
    rms_envelope: AudioRmsEnvelope | None = None,
) -> list[float]:
    """Build candidate start timestamps from clean sentence/pause anchors and RMS energy peaks."""
    if not words:
        return []
    max_start = words[-1].end - min_duration_sec
    if max_start < words[0].start:
        return []

    anchors: list[float] = [words[0].start]
    last_anchor = words[0].start

    for idx in range(1, len(words)):
        t = words[idx].start
        if t > max_start:
            break
        if _is_strong_start(words, idx, pause_boundary_sec=pause_boundary_sec) and (t - last_anchor) >= 4.0:
            anchors.append(t)
            last_anchor = t

    if rms_envelope is not None and rms_envelope.rms_db:
        g_med = rms_envelope.global_median_db() or -40.0
        for idx, db in enumerate(rms_envelope.rms_db):
            if db >= g_med + 4.5:
                t_peak = idx * rms_envelope.hop_sec
                t_cand = max(words[0].start, t_peak - 2.0)
                if t_cand <= max_start and all(abs(t_cand - prev) >= 6.0 for prev in anchors):
                    anchors.append(t_cand)

    if len(anchors) <= 1:
        cursor = words[0].start + 10.0
        while cursor <= max_start:
            anchors.append(cursor)
            cursor += 10.0

    anchors.sort()
    return anchors


def generate_heuristic_candidates(
    transcript: TranscriptDocument,
    *,
    min_duration_sec: float = 30.0,
    max_duration_sec: float = 58.0,
    max_clips: int = 5,
    target_duration_sec: float = 45.0,
    snap_window_sec: float = 2.0,
    pause_boundary_sec: float = 0.45,
    max_overlap_ratio: float = 0.15,
    hook_window_sec: float = 3.0,
    dead_air_min_gap_sec: float = 1.5,
    dead_air_db_below_median: float = 6.0,
    rms_envelope: AudioRmsEnvelope | None = None,
    section_heatmap_score: float | None = None,
    heatmap_points: Sequence[HeatmapPoint] | None = None,
    section_offset_sec: float = 0.0,
    taste_profile: CreatorTasteProfile | None = None,
    max_taste_adjustment: float = 12.0,
) -> list[GeminiHighlightCandidate]:
    """Generate scored non-overlapping highlight candidates from anchors + local RMS + taste."""
    words = transcript.words or [w for seg in transcript.segments for w in seg.words]
    if not words or (words[-1].end - words[0].start) < min_duration_sec:
        return []

    max_end = words[-1].end
    anchors = _collect_anchor_times(
        words,
        min_duration_sec=min_duration_sec,
        pause_boundary_sec=pause_boundary_sec,
        rms_envelope=rms_envelope,
    )
    global_med = rms_envelope.global_median_db() if rms_envelope is not None else None
    pref_crop = (
        taste_profile.preferred_crop_mode
        if (taste_profile is not None and taste_profile.confidence >= 0.35)
        else None
    )

    scored_windows: list[tuple[float, float, float, list[WordTimestamp]]] = []
    seen_spans: set[tuple[float, float]] = set()
    for anchor_t in anchors:
        snapped = snap_to_word_boundaries(
            words,
            anchor_t,
            min(max_end, anchor_t + target_duration_sec),
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            snap_window_sec=snap_window_sec,
            pause_boundary_sec=pause_boundary_sec,
        )
        if snapped is None:
            continue
        s_sec, e_sec, seg_words = snapped
        span_key = (round(s_sec, 3), round(e_sec, 3))
        if span_key in seen_spans:
            continue
        seen_spans.add(span_key)

        start_idx = _nearest_word_index(words, seg_words[0].start)
        score = score_candidate_window(
            seg_words,
            s_sec,
            e_sec,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            rms_envelope=rms_envelope,
            hook_window_sec=hook_window_sec,
            dead_air_min_gap_sec=dead_air_min_gap_sec,
            dead_air_db_below_median=dead_air_db_below_median,
            all_words=words,
            start_idx=start_idx,
            global_median_db=global_med,
            section_heatmap_score=section_heatmap_score,
            heatmap_points=heatmap_points,
            section_offset_sec=section_offset_sec,
            taste_profile=taste_profile,
            max_taste_adjustment=max_taste_adjustment,
            crop_mode=infer_crop_mode(seg_words, preferred_crop_mode=pref_crop),
        )
        scored_windows.append((score, s_sec, e_sec, seg_words))

    scored_windows.sort(key=lambda item: item[0], reverse=True)
    selected: list[GeminiHighlightCandidate] = []
    for score, s_sec, e_sec, seg_words in scored_windows:
        if any(
            _overlap_ratio(s_sec, e_sec, prev.start_sec, prev.end_sec) > max_overlap_ratio
            for prev in selected
        ):
            continue
        preview = " ".join(w.word for w in seg_words[:8]).strip()
        title = (preview[:64] + "...") if len(preview) > 64 else (preview or "Highlight Clip")
        selected.append(
            GeminiHighlightCandidate(
                start_sec=s_sec,
                end_sec=e_sec,
                title=title,
                virality_score=score,
                rationale="Local RMS dynamics, 0-3s hook quality, pacing, and boundary alignment score.",
                suggested_crop_mode=infer_crop_mode(seg_words, preferred_crop_mode=pref_crop),
            )
        )
        if len(selected) >= max_clips:
            break

    return selected


@dataclass(frozen=True, slots=True)
class TranscriptWindow:
    """Audio-annotated sliding-window transcript slice for bounded Gemini prompting."""

    window_index: int
    start_sec: float
    end_sec: float
    transcript_block: str


def build_transcript_prompt_windows(
    transcript: TranscriptDocument,
    *,
    window_sec: float = 900.0,
    overlap_sec: float = 60.0,
    rms_envelope: AudioRmsEnvelope | None = None,
) -> list[TranscriptWindow]:
    """Slice transcript into audio-annotated sliding windows (default 15m with 1m overlap)."""
    utterances: list[tuple[float, float, str]] = []
    if transcript.segments:
        for seg in transcript.segments:
            text = seg.text.strip()
            if not text:
                continue
            speaker_tag = f" ({seg.speaker})" if seg.speaker else ""
            utterances.append(
                (float(seg.start), float(seg.end), f"[{seg.start:.2f}-{seg.end:.2f}]{speaker_tag}: {text}")
            )
    elif transcript.words:
        buf: list[WordTimestamp] = []

        def _flush_words() -> None:
            if not buf:
                return
            u_s = float(buf[0].start)
            u_e = float(buf[-1].end)
            sp = buf[0].speaker
            speaker_tag = f" ({sp})" if sp else ""
            text = " ".join(w.word.strip() for w in buf if w.word.strip())
            if text:
                utterances.append((u_s, u_e, f"[{u_s:.2f}-{u_e:.2f}]{speaker_tag}: {text}"))
            buf.clear()

        for word in transcript.words:
            if buf:
                gap = word.start - buf[-1].end
                span = word.end - buf[0].start
                if (
                    len(buf) >= 24
                    or span >= 10.0
                    or gap >= 0.8
                    or word.speaker != buf[0].speaker
                ):
                    _flush_words()
            buf.append(word)
            if _is_sentence_end(word.word):
                _flush_words()
        _flush_words()

    if not utterances:
        return []

    g_med = rms_envelope.global_median_db() if rms_envelope is not None else None
    annotated: list[tuple[float, float, str]] = []
    for u_s, u_e, line in utterances:
        if rms_envelope is not None and g_med is not None:
            u_med = rms_envelope.median_db(u_s, u_e)
            u_p90 = rms_envelope.p90_db(u_s, u_e)
            if u_med is not None and u_p90 is not None:
                if u_p90 >= g_med + 4.5:
                    line = f"{line} [AUDIO: PEAK {u_p90:.1f}dB]"
                elif u_med <= g_med - 6.0:
                    line = f"{line} [AUDIO: QUIET {u_med:.1f}dB]"
                else:
                    line = f"{line} [AUDIO: {u_med:.1f}dB]"
        annotated.append((u_s, u_e, line))

    t_min = annotated[0][0]
    t_max = max(e for _, e, _ in annotated)
    if window_sec <= 0.0 or (t_max - t_min) <= window_sec:
        return [
            TranscriptWindow(
                window_index=0,
                start_sec=round(t_min, 3),
                end_sec=round(t_max, 3),
                transcript_block="\n".join(line for _, _, line in annotated),
            )
        ]

    step = max(60.0, float(window_sec) - max(0.0, float(overlap_sec)))
    windows: list[TranscriptWindow] = []
    cursor = t_min
    while cursor < t_max - 1e-6:
        win_s = cursor
        win_e = min(t_max, win_s + window_sec)
        win_lines = [line for u_s, u_e, line in annotated if u_e > win_s and u_s < win_e]
        if win_lines:
            windows.append(
                TranscriptWindow(
                    window_index=len(windows),
                    start_sec=round(win_s, 3),
                    end_sec=round(win_e, 3),
                    transcript_block="\n".join(win_lines),
                )
            )
        if win_e >= t_max - 1e-6:
            break
        cursor += step

    return windows


def stitch_contact_sheet_jpeg(
    frames: Sequence[Any],
    *,
    sheet_width: int = 640,
    sheet_height: int = 360,
    jpeg_quality: int = 70,
    cv2_module: Any = None,
    np_module: Any = None,
) -> bytes:
    """Stitch up to 4+ BGR frames into a `640x360` 2x2 JPEG contact sheet via OpenCV (no Pillow)."""
    cv2 = cv2_module
    np = np_module
    if cv2 is None:
        import cv2 as _cv2

        cv2 = _cv2
    if np is None:
        import numpy as _np

        np = _np

    canvas = np.zeros((sheet_height, sheet_width, 3), dtype=np.uint8)
    n = len(frames)
    if n <= 4:
        cols, rows = 2, 2
    else:
        cols = max(2, math.ceil(math.sqrt(n)))
        rows = max(2, math.ceil(n / cols))

    cell_w = max(1, sheet_width // cols)
    cell_h = max(1, sheet_height // rows)

    for idx, raw_frame in enumerate(frames[: cols * rows]):
        if raw_frame is None:
            continue
        frame = raw_frame
        if getattr(frame, "ndim", 3) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        resized = cv2.resize(frame, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        r_idx = idx // cols
        c_idx = idx % cols
        y0 = r_idx * cell_h
        x0 = c_idx * cell_w
        canvas[y0 : y0 + cell_h, x0 : x0 + cell_w] = resized

    ok, encoded = cv2.imencode(
        ".jpg",
        canvas,
        [int(cv2.IMWRITE_JPEG_QUALITY), max(10, min(100, int(jpeg_quality)))],
    )
    if not ok:
        raise RuntimeError("OpenCV failed to encode JPEG contact sheet.")
    return encoded.tobytes() if hasattr(encoded, "tobytes") else bytes(encoded)


def extract_vlm_contact_sheets(
    video_path: Path,
    candidates: Sequence[GeminiHighlightCandidate],
    *,
    frames_per_candidate: int = 4,
    max_contact_sheets: int = 8,
    jpeg_quality: int = 70,
    sheet_width: int = 640,
    sheet_height: int = 360,
    cv2_module: Any = None,
    np_module: Any = None,
) -> list[tuple[float, float, str, bytes]]:
    """Sample keyframes per candidate and encode 640x360 JPEG contact sheets via OpenCV."""
    if not video_path.is_file() or not candidates or max_contact_sheets <= 0 or frames_per_candidate <= 0:
        return []

    cv2 = cv2_module
    np = np_module
    if cv2 is None:
        try:
            import cv2 as _cv2

            cv2 = _cv2
        except ImportError:
            logger.debug("[Stage 3] OpenCV unavailable; skipping VLM contact sheets.")
            return []
    if np is None:
        try:
            import numpy as _np

            np = _np
        except ImportError:
            logger.debug("[Stage 3] NumPy unavailable; skipping VLM contact sheets.")
            return []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return []

    sheets: list[tuple[float, float, str, bytes]] = []
    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 30.0
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        for cand in candidates[:max_contact_sheets]:
            span = max(0.01, cand.end_sec - cand.start_sec)
            sampled_frames: list[Any] = []
            for k in range(frames_per_candidate):
                ts = cand.start_sec + ((k + 0.5) / float(frames_per_candidate)) * span
                frame_idx = max(0, min(total_frames - 1, int(round(ts * fps))))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    sampled_frames.append(frame)
            if sampled_frames:
                jpg = stitch_contact_sheet_jpeg(
                    sampled_frames,
                    sheet_width=sheet_width,
                    sheet_height=sheet_height,
                    jpeg_quality=jpeg_quality,
                    cv2_module=cv2,
                    np_module=np,
                )
                caption = f"Candidate [{cand.start_sec:.2f}s-{cand.end_sec:.2f}s]: {cand.title}"
                sheets.append((cand.start_sec, cand.end_sec, caption, jpg))
    finally:
        cap.release()

    return sheets


def select_global_section_clips(
    section_clip_lists: Sequence[Sequence[ClipSpec]],
    *,
    max_clips: int = 5,
    max_overlap_ratio: float = 0.15,
) -> list[ClipSpec]:
    """Select top ``max_clips`` globally across section candidate lists with VOD-global deduplication."""
    if max_clips <= 0:
        return []

    flat = [clip for group in section_clip_lists for clip in group]
    if not flat:
        return []

    def _vod_span(c: ClipSpec) -> tuple[float, float]:
        vs = c.vod_start_sec if c.vod_start_sec is not None else (c.section_offset_sec + c.start_sec)
        ve = c.vod_end_sec if c.vod_end_sec is not None else (c.section_offset_sec + c.end_sec)
        return float(vs), float(ve)

    flat.sort(
        key=lambda c: (
            float(c.virality_score or 0.0),
            float(c.hook_score or 0.0),
            float(c.heatmap_score or 0.0),
            -_vod_span(c)[0],
        ),
        reverse=True,
    )

    selected: list[ClipSpec] = []
    selected_spans: list[tuple[float, float]] = []
    for cand in flat:
        cand_vs, cand_ve = _vod_span(cand)
        if any(
            _overlap_ratio(cand_vs, cand_ve, prev_vs, prev_ve) > max_overlap_ratio
            for prev_vs, prev_ve in selected_spans
        ):
            continue
        selected_spans.append((cand_vs, cand_ve))
        selected.append(cand.model_copy(update={"clip_id": f"clip_{len(selected) + 1:03d}"}))
        if len(selected) >= max_clips:
            break

    return selected


class HighlightFinder:
    """Selects top viral clip segments snapped to exact transcript word boundaries."""

    def __init__(
        self,
        config: AppConfig,
        *,
        client_factory: Callable[[str], Any] | None = None,
        llm_client: LlmClient | None = None,
    ) -> None:
        self.config = config
        self._client_factory = client_factory
        self._llm_client = llm_client

    def _get_llm_client(self) -> LlmClient:
        if self._llm_client is not None:
            return self._llm_client
        return LlmClient(self.config, client_factory=self._client_factory)

    def build_prompt(
        self,
        transcript: TranscriptDocument,
        *,
        max_clips: int = 5,
        min_duration_sec: float = 30.0,
        max_duration_sec: float = 58.0,
        rms_envelope: AudioRmsEnvelope | None = None,
        window_block: str | None = None,
        window_bounds: tuple[float, float] | None = None,
        contact_sheet_captions: Sequence[str] | None = None,
        taste_profile: CreatorTasteProfile | None = None,
    ) -> str:
        """Format the audio-annotated transcript window (and optional contact sheet index) into a prompt."""
        if window_block is not None:
            transcript_block = window_block
        else:
            windows = build_transcript_prompt_windows(
                transcript,
                window_sec=1e9,
                overlap_sec=0.0,
                rms_envelope=rms_envelope,
            )
            transcript_block = "\n".join(w.transcript_block for w in windows)

        window_header = (
            f"WINDOW_RANGE: [{window_bounds[0]:.2f}s - {window_bounds[1]:.2f}s]\n"
            if window_bounds is not None
            else ""
        )
        taste_header = ""
        if (
            taste_profile is not None
            and taste_profile.confidence > 0.0
            and self.config.creator_taste.inject_into_llm_prompt
        ):
            taste_header = "\n" + format_taste_prompt_guidance(taste_profile)
        visual_header = ""
        if contact_sheet_captions:
            caps = "\n".join(
                f"- Sheet {idx + 1}: {wrap_untrusted_data('untrusted_caption', cap, max_chars=240)}"
                for idx, cap in enumerate(contact_sheet_captions)
            )
            visual_header = f"\nKEYFRAME CONTACT SHEETS (2x2 visual context):\n{caps}\n"

        wrapped_transcript = wrap_untrusted_data("untrusted_transcript", transcript_block)
        return (
            "You are a viral short-form video editor adapting long-form VOD/livestream transcripts "
            "into vertical 9:16 shorts (YouTube Shorts, TikTok, Reels).\n"
            f"Select up to {max_clips} self-contained viral segments and return valid JSON with root key \"clips\" "
            "(each item: start_sec, end_sec, title, virality_score, rationale, suggested_crop_mode).\n"
            "Strict requirements:\n"
            f"- Each clip MUST be between {min_duration_sec:.0f} and {max_duration_sec:.0f} seconds long.\n"
            "- Open on a compelling hook or high-energy reaction and end cleanly on a complete thought/payoff.\n"
            "- Avoid overlapping clips and assign a realistic virality_score (0-100) and short title.\n"
            "- Recommend suggested_crop_mode ('split_facecam_gameplay', 'vertical_9_16', or 'fullscreen').\n\n"
            f"{window_header}{taste_header}{visual_header}"
            "TRANSCRIPT:\n"
            f"{wrapped_transcript}"
        )

    def _invoke_gemini(
        self,
        prompt: str,
        *,
        model: str | None = None,
        api_key: str = "",
        image_parts: Sequence[bytes] | None = None,
        llm_client: LlmClient | None = None,
    ) -> GeminiHighlightResponse:
        """Call unified `LlmClient` structured JSON output (`GeminiHighlightResponse`)."""
        client = llm_client or self._get_llm_client()
        return client.generate_json(
            prompt,
            GeminiHighlightResponse,
            system_instruction=build_hardened_system_instruction(
                "You are a viral short-form video editor returning strict JSON highlight selections."
            ),
            images=image_parts,
            model_override=model,
            temperature=0.3,
        )

    def find_highlights(
        self,
        manifest: JobManifest,
        *,
        transcript: TranscriptDocument | None = None,
        max_clips: int | None = None,
        min_duration_sec: float | None = None,
        max_duration_sec: float | None = None,
        model: str | None = None,
        allow_heuristic_fallback: bool | None = None,
        rms_envelope: AudioRmsEnvelope | None = None,
        section_heatmap_score: float | None = None,
        heatmap_points: Sequence[HeatmapPoint] | None = None,
        section_offset_sec: float = 0.0,
        taste_profile: CreatorTasteProfile | None = None,
    ) -> list[ClipSpec]:
        """Select top word-snapped highlights with RMS hook scoring and populate `manifest.clips`."""
        h_cfg = self.config.highlights
        t_cfg = self.config.creator_taste
        resolved_max_clips = max_clips if max_clips is not None else h_cfg.max_clips
        resolved_min_dur = min_duration_sec if min_duration_sec is not None else h_cfg.min_duration_sec
        resolved_max_dur = max_duration_sec if max_duration_sec is not None else h_cfg.max_duration_sec
        resolved_fallback = (
            allow_heuristic_fallback
            if allow_heuristic_fallback is not None
            else h_cfg.gemini_fallback_to_heuristic
        )

        active_taste = (
            taste_profile
            if taste_profile is not None
            else (CreatorTasteEngine(self.config).load_active_profile() if t_cfg.enabled else None)
        )
        max_taste_adj = t_cfg.max_score_adjustment
        pref_crop = (
            active_taste.preferred_crop_mode
            if (active_taste is not None and active_taste.confidence >= 0.35)
            else None
        )

        if transcript is None:
            if manifest.transcript_path is None or not manifest.transcript_path.is_file():
                raise FileNotFoundError(
                    f"Transcript JSON required for highlight selection: '{manifest.transcript_path}'"
                )
            transcript = TranscriptDocument.load(manifest.transcript_path)

        words = transcript.words or [w for seg in transcript.segments for w in seg.words]
        if not words:
            manifest.clips = []
            return []

        resolved_rms = rms_envelope
        if resolved_rms is None and (h_cfg.enable_audio_rms_scoring or h_cfg.enable_dead_air_jump_cuts):
            for audio_src in (
                manifest.source_path,
                manifest.audio_source_path,
                manifest.vocals_path,
                transcript.audio_path,
            ):
                if audio_src is not None and audio_src.is_file():
                    resolved_rms = extract_audio_rms_envelope(audio_src, hop_sec=h_cfg.rms_hop_sec)
                    if resolved_rms is not None:
                        break

        global_med_db = resolved_rms.global_median_db() if resolved_rms is not None else None
        media_duration_sec = resolved_rms.duration_sec if resolved_rms is not None else None

        def _run_heuristics() -> list[GeminiHighlightCandidate]:
            return generate_heuristic_candidates(
                transcript,
                min_duration_sec=resolved_min_dur,
                max_duration_sec=resolved_max_dur,
                max_clips=resolved_max_clips,
                target_duration_sec=h_cfg.target_duration_sec,
                snap_window_sec=h_cfg.snap_window_sec,
                pause_boundary_sec=h_cfg.pause_boundary_sec,
                max_overlap_ratio=h_cfg.max_overlap_ratio,
                hook_window_sec=h_cfg.hook_window_sec,
                dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                rms_envelope=resolved_rms,
                section_heatmap_score=section_heatmap_score,
                heatmap_points=heatmap_points,
                section_offset_sec=section_offset_sec,
                taste_profile=active_taste,
                max_taste_adjustment=max_taste_adj,
            )

        llm_client = self._get_llm_client()
        model_chain = llm_client.resolve_model_chain(model)
        selected_model = model_chain[0] if model_chain else self.config.llm.model
        api_key = llm_client.resolve_api_key()

        candidates: list[GeminiHighlightCandidate]
        used_heuristic = False
        vlm_cfg = self.config.vision.vlm_keyframes
        if not llm_client.is_available():
            if not resolved_fallback:
                raise LlmUnavailableError(
                    f"Environment variable '{llm_client.llm_config.api_key_env}' or LLM endpoint must be "
                    "configured for LLM highlight selection."
                )
            logger.warning(
                "[Stage 3] %s not set; falling back to local heuristic highlight scoring.",
                llm_client.llm_config.api_key_env,
            )
            candidates = _run_heuristics()
            used_heuristic = True
        else:
            try:
                windows = build_transcript_prompt_windows(
                    transcript,
                    window_sec=900.0,
                    overlap_sec=60.0,
                    rms_envelope=resolved_rms,
                )
                if not windows:
                    windows = [
                        TranscriptWindow(
                            window_index=0,
                            start_sec=words[0].start,
                            end_sec=words[-1].end,
                            transcript_block="",
                        )
                    ]

                contact_sheets: list[tuple[float, float, str, bytes]] = []
                if vlm_cfg.enabled and manifest.source_path.is_file():
                    try:
                        seed_candidates = generate_heuristic_candidates(
                            transcript,
                            min_duration_sec=resolved_min_dur,
                            max_duration_sec=resolved_max_dur,
                            max_clips=vlm_cfg.max_contact_sheets,
                            target_duration_sec=h_cfg.target_duration_sec,
                            snap_window_sec=h_cfg.snap_window_sec,
                            pause_boundary_sec=h_cfg.pause_boundary_sec,
                            max_overlap_ratio=h_cfg.max_overlap_ratio,
                            hook_window_sec=h_cfg.hook_window_sec,
                            dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                            dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                            rms_envelope=resolved_rms,
                            taste_profile=active_taste,
                            max_taste_adjustment=max_taste_adj,
                        )
                        contact_sheets = extract_vlm_contact_sheets(
                            manifest.source_path,
                            seed_candidates,
                            frames_per_candidate=vlm_cfg.frames_per_candidate,
                            max_contact_sheets=vlm_cfg.max_contact_sheets,
                            jpeg_quality=vlm_cfg.jpeg_quality,
                        )
                    except Exception as exc:
                        logger.warning("[Stage 3] VLM contact sheet extraction skipped: %s", exc)
                        contact_sheets = []

                raw_llm_candidates: list[GeminiHighlightCandidate] = []
                for win in windows:
                    win_sheets = [
                        (cap, jpg)
                        for s_s, s_e, cap, jpg in contact_sheets
                        if s_e > win.start_sec and s_s < win.end_sec
                    ]
                    prompt = self.build_prompt(
                        transcript,
                        max_clips=resolved_max_clips,
                        min_duration_sec=resolved_min_dur,
                        max_duration_sec=resolved_max_dur,
                        rms_envelope=resolved_rms,
                        window_block=win.transcript_block,
                        window_bounds=(win.start_sec, win.end_sec),
                        contact_sheet_captions=[cap for cap, _ in win_sheets] if win_sheets else None,
                        taste_profile=active_taste,
                    )
                    gemini_resp = self._invoke_gemini(
                        prompt,
                        model=model,
                        api_key=api_key,
                        image_parts=[jpg for _, jpg in win_sheets] if win_sheets else None,
                        llm_client=llm_client,
                    )
                    raw_llm_candidates.extend(gemini_resp.clips)
                if llm_client.last_used_model:
                    selected_model = llm_client.last_used_model

                raw_llm_candidates.sort(key=lambda c: c.virality_score, reverse=True)
                dedup_llm: list[GeminiHighlightCandidate] = []
                transcript_start = words[0].start
                transcript_end = words[-1].end
                for cand in raw_llm_candidates:
                    if cand.end_sec <= cand.start_sec:
                        continue
                    if cand.start_sec > transcript_end or cand.end_sec <= transcript_start:
                        continue
                    if any(
                        _overlap_ratio(cand.start_sec, cand.end_sec, prev.start_sec, prev.end_sec)
                        > h_cfg.max_overlap_ratio
                        for prev in dedup_llm
                    ):
                        continue
                    dedup_llm.append(cand)
                candidates = dedup_llm
            except Exception as exc:
                if not resolved_fallback:
                    raise
                logger.warning(
                    "[Stage 3] Gemini highlight call failed (%s); falling back to local heuristics.",
                    exc,
                )
                candidates = _run_heuristics()
                used_heuristic = True

        processed: list[
            tuple[
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                GeminiHighlightCandidate,
                list[WordTimestamp],
                CropMode,
                dict[str, float],
                float | None,
            ]
        ] = []
        taste_active = active_taste is not None and active_taste.confidence > 0.0

        def _process_cands(cands: Sequence[GeminiHighlightCandidate], is_heur: bool) -> None:
            for cand in cands:
                if is_heur:
                    s_idx = _nearest_word_index(words, cand.start_sec)
                    e_idx = max(s_idx, _nearest_word_end_index(words, cand.end_sec))
                    while e_idx + 1 < len(words) and words[e_idx + 1].end <= cand.end_sec + 1e-3:
                        e_idx += 1
                    s_sec, e_sec = words[s_idx].start, words[e_idx].end
                    seg_words = list(words[s_idx : e_idx + 1])
                    resolved_crop = infer_crop_mode(
                        seg_words,
                        suggested_mode=cand.suggested_crop_mode,
                        preferred_crop_mode=pref_crop,
                    )
                    features = compute_candidate_feature_scores(
                        seg_words,
                        s_sec,
                        e_sec,
                        min_duration_sec=resolved_min_dur,
                        max_duration_sec=resolved_max_dur,
                        rms_envelope=resolved_rms,
                        hook_window_sec=h_cfg.hook_window_sec,
                        dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                        dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                        all_words=words,
                        start_idx=s_idx,
                        global_median_db=global_med_db,
                        section_heatmap_score=section_heatmap_score,
                        heatmap_points=heatmap_points,
                        section_offset_sec=section_offset_sec,
                    )
                    if features:
                        adjusted_heur, taste_delta = _apply_creator_taste_adjustment(
                            features,
                            seg_words,
                            taste_profile=active_taste,
                            max_taste_adjustment=max_taste_adj,
                            title_or_hook=cand.title,
                            crop_mode=resolved_crop,
                        )
                        blended_score = round(adjusted_heur, 2)
                    else:
                        taste_delta = 0.0
                        blended_score = round(cand.virality_score, 2)
                else:
                    snapped = snap_to_word_boundaries(
                        words,
                        cand.start_sec,
                        cand.end_sec,
                        min_duration_sec=resolved_min_dur,
                        max_duration_sec=resolved_max_dur,
                        snap_window_sec=h_cfg.snap_window_sec,
                        pause_boundary_sec=h_cfg.pause_boundary_sec,
                    )
                    if snapped is None:
                        continue
                    s_sec, e_sec, seg_words = snapped
                    s_idx = _nearest_word_index(words, seg_words[0].start)
                    e_idx = min(len(words) - 1, max(s_idx, _nearest_word_end_index(words, seg_words[-1].end)))
                    resolved_crop = infer_crop_mode(
                        seg_words,
                        suggested_mode=cand.suggested_crop_mode,
                        preferred_crop_mode=pref_crop,
                    )
                    features = compute_candidate_feature_scores(
                        seg_words,
                        s_sec,
                        e_sec,
                        min_duration_sec=resolved_min_dur,
                        max_duration_sec=resolved_max_dur,
                        rms_envelope=resolved_rms,
                        hook_window_sec=h_cfg.hook_window_sec,
                        dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                        dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                        all_words=words,
                        start_idx=s_idx,
                        global_median_db=global_med_db,
                        section_heatmap_score=section_heatmap_score,
                        heatmap_points=heatmap_points,
                        section_offset_sec=section_offset_sec,
                    )
                    adjusted_heur, taste_delta = _apply_creator_taste_adjustment(
                        features,
                        seg_words,
                        taste_profile=active_taste,
                        max_taste_adjustment=max_taste_adj,
                        title_or_hook=cand.title,
                        crop_mode=resolved_crop,
                    )
                    hm_boost_llm, _ = _resolve_heatmap_boost(
                        s_sec,
                        e_sec,
                        section_heatmap_score=section_heatmap_score,
                        heatmap_points=heatmap_points,
                        section_offset_sec=section_offset_sec,
                    )
                    blended_score = round(
                        min(100.0, 0.70 * cand.virality_score + 0.30 * adjusted_heur + 0.70 * hm_boost_llm),
                        2,
                    )

                padded_start, padded_end, applied_pre, applied_post = apply_pre_post_roll(
                    words,
                    s_idx,
                    e_idx,
                    pre_roll_sec=h_cfg.pre_roll_sec,
                    post_roll_sec=h_cfg.post_roll_sec,
                    post_roll_max_tail_sec=h_cfg.post_roll_max_tail_sec,
                    boundary_word_clearance_sec=h_cfg.boundary_word_clearance_sec,
                    max_duration_sec=resolved_max_dur,
                    media_duration_sec=media_duration_sec,
                    rms_envelope=resolved_rms,
                )
                hook_val = score_hook_window(
                    seg_words,
                    padded_start,
                    padded_end,
                    all_words=words,
                    start_idx=s_idx,
                    hook_window_sec=h_cfg.hook_window_sec,
                    pause_boundary_sec=h_cfg.pause_boundary_sec,
                    dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                    dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                    rms_envelope=resolved_rms,
                    global_median_db=global_med_db,
                )
                dead_air_ratio, _, _ = analyze_dead_air(
                    seg_words,
                    padded_start,
                    padded_end,
                    dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                    dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                    hook_window_sec=h_cfg.hook_window_sec,
                    rms_envelope=resolved_rms,
                )
                processed.append(
                    (
                        blended_score,
                        padded_start,
                        padded_end,
                        applied_pre,
                        applied_post,
                        hook_val,
                        dead_air_ratio,
                        cand,
                        seg_words,
                        resolved_crop,
                        features,
                        (taste_delta if taste_active else None),
                    )
                )

        _process_cands(candidates, used_heuristic)
        if not processed and not used_heuristic and resolved_fallback:
            logger.warning(
                "[Stage 3] LLM returned 0 valid/snapped highlight candidates; falling back to local heuristics."
            )
            used_heuristic = True
            _process_cands(_run_heuristics(), True)

        processed.sort(key=lambda item: item[0], reverse=True)

        selected_clips: list[ClipSpec] = []
        for (
            score,
            padded_start,
            padded_end,
            applied_pre,
            applied_post,
            hook_val,
            dead_air_ratio,
            cand,
            seg_words,
            resolved_crop,
            features,
            clip_taste_delta,
        ) in processed:
            if any(
                _overlap_ratio(padded_start, padded_end, prev.start_sec, prev.end_sec)
                > h_cfg.max_overlap_ratio
                for prev in selected_clips
            ):
                continue
            clip_speakers = sorted({w.speaker for w in seg_words if w.speaker})
            edit_segments: list[EditSegment] = []
            if h_cfg.enable_dead_air_jump_cuts:
                edit_segments = compute_dead_air_edit_segments(
                    seg_words,
                    padded_start,
                    padded_end,
                    dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                    dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                    jump_cut_keep_pad_sec=h_cfg.jump_cut_keep_pad_sec,
                    rms_envelope=resolved_rms,
                )
            _, resolved_hm = _resolve_heatmap_boost(
                padded_start,
                padded_end,
                section_heatmap_score=section_heatmap_score,
                heatmap_points=heatmap_points,
                section_offset_sec=section_offset_sec,
            )
            selected_clips.append(
                ClipSpec(
                    clip_id=f"clip_{len(selected_clips) + 1:03d}",
                    start_sec=padded_start,
                    end_sec=padded_end,
                    title=cand.title,
                    virality_score=score,
                    rationale=cand.rationale,
                    speakers=clip_speakers,
                    crop_mode=resolved_crop,
                    pre_roll_sec=applied_pre,
                    post_roll_sec=applied_post,
                    hook_score=hook_val,
                    dead_air_ratio=dead_air_ratio,
                    edit_segments=edit_segments,
                    heatmap_score=resolved_hm,
                    scoring_features=features,
                    taste_adjustment=clip_taste_delta,
                )
            )
            if len(selected_clips) >= resolved_max_clips:
                break

        manifest.clips = selected_clips
        logger.info(
            "[Stage 3] Selected %d highlight clip(s) (model='%s', heuristic=%s, taste_active=%s)",
            len(selected_clips),
            selected_model,
            used_heuristic,
            taste_active,
        )
        return selected_clips


def apply_publish_pre_filter(
    clips: Sequence[ClipSpec],
    publish_config: PublishConfig,
) -> list[ClipSpec]:
    """Tag clips with preliminary publish tier/skip verdict and optionally filter out skipped clips."""
    for clip in clips:
        raw_score = getattr(clip, "score", None)
        if raw_score is None:
            raw_score = clip.virality_score
        if raw_score is None:
            raw_score = clip.hook_score
        score = round(max(0.0, min(100.0, float(raw_score if raw_score is not None else 0.0))), 2)

        dead_air_ratio = clip.dead_air_ratio
        dead_air_ok = (dead_air_ratio is None) or (
            dead_air_ratio <= publish_config.max_dead_air_ratio
        )
        violations: list[str] = []
        if score < publish_config.min_publish_score:
            violations.append(
                f"Score {score:.1f} below min_publish_score ({publish_config.min_publish_score:.1f})"
            )
        if not dead_air_ok and dead_air_ratio is not None:
            violations.append(
                f"Dead air ratio {dead_air_ratio:.2f} exceeds max_dead_air_ratio "
                f"({publish_config.max_dead_air_ratio:.2f})"
            )

        if not violations and dead_air_ok and score >= publish_config.tier_a_score:
            tier: PublishTier = "A"
        elif not violations and dead_air_ok and score >= publish_config.min_publish_score:
            tier = "B"
        else:
            tier = "skip"

        clip.publish_tier = tier
        clip.publish_ready = tier in ("A", "B")
        if tier == "skip":
            clip.publish_check = PublishCheckReport(
                passed=False,
                tier="skip",
                score=score,
                dead_air_ratio=dead_air_ratio,
                violations=violations,
                checked_duration_sec=clip.effective_duration_sec,
            )

    if publish_config.enabled and publish_config.skip_render_below_min_score:
        return [c for c in clips if c.publish_tier != "skip"]
    return list(clips)


def should_skip_clip_render(clip: ClipSpec, publish_config: PublishConfig) -> bool:
    """Return True when `skip_render_below_min_score` is enabled and `clip` is tagged `'skip'`."""
    return bool(
        publish_config.enabled
        and publish_config.skip_render_below_min_score
        and clip.publish_tier == "skip"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 3 highlight selection."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 3 highlight finder")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--manifest", type=Path, required=True, help="JobManifest JSON with transcript_path")
    parser.add_argument("--max-clips", type=int, default=None, help="Maximum highlights to select")
    parser.add_argument("--min-duration", type=float, default=None, help="Minimum clip duration in seconds")
    parser.add_argument("--max-duration", type=float, default=None, help="Maximum clip duration in seconds")
    parser.add_argument("--model", type=str, help="Override Gemini model name")
    parser.add_argument(
        "--heuristic-fallback",
        action="store_true",
        default=None,
        help="Allow heuristic scoring if google-genai or API key is unavailable",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone Stage 3 highlight selection."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from orchestrator import load_config

    config = load_config(args.config)
    manifest = JobManifest.load(args.manifest)
    clips = HighlightFinder(config).find_highlights(
        manifest,
        max_clips=args.max_clips,
        min_duration_sec=args.min_duration,
        max_duration_sec=args.max_duration,
        model=args.model,
        allow_heuristic_fallback=args.heuristic_fallback,
    )
    manifest.save(args.manifest)
    logger.info("Saved %d highlight clip(s) to '%s'", len(clips), args.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
