"""RFC-005 Stage 3 curation modes (One-Part Story, Keyword Supercuts & Thematic Compilations)."""

from __future__ import annotations

import json
import logging
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from pydantic import BaseModel, Field

from schemas import (
    AppConfig,
    ClipSpec,
    CompilationSegment,
    CompilationSpec,
    EditSegment,
    JobManifest,
    SourceAsset,
    StoryCondenseMode,
    TranscriptDocument,
    WordTimestamp,
)
from vision.highlight_finder import (
    AudioRmsEnvelope,
    _is_strong_start,
    _nearest_word_end_index,
    _nearest_word_index,
    analyze_dead_air,
    apply_pre_post_roll,
    compute_dead_air_edit_segments,
    extract_audio_rms_envelope,
    generate_heuristic_candidates,
    infer_crop_mode,
    score_candidate_window,
    score_hook_window,
    snap_to_word_boundaries,
)
from vision.llm_client import (
    LlmClient,
    build_hardened_system_instruction,
    serialize_compact_transcript,
    wrap_untrusted_data,
)

logger = logging.getLogger("omniclips.vision.curation_modes")

_RANGE_SPLIT_RE = re.compile(r"\s*(?:[-–—]|\bto\b)\s*", flags=re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9_]+", flags=re.IGNORECASE)


class StorySpanCandidate(BaseModel):
    """Single kept narrative beat returned by LLM narrative condensation."""

    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    role: str = ""


class StoryCondenseResponse(BaseModel):
    """Structured LLM response for `llm_narrative` story condensation."""

    title: str = ""
    hook_text: str | None = None
    rationale: str = ""
    segments: list[StorySpanCandidate] = Field(default_factory=list)


class StoryTopicLocateResponse(BaseModel):
    """Structured LLM response locating one continuous narrative arc matching a topic prompt."""

    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    title: str = ""
    hook_text: str | None = None
    rationale: str = ""
    relevance_score: float = Field(default=80.0, ge=0.0, le=100.0)


def parse_timestamp_sec(raw: str) -> float:
    """Parse ``HH:MM:SS(.ms)``, ``MM:SS(.ms)``, or raw float seconds into seconds >= 0."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Timestamp string cannot be empty.")

    if ":" not in text:
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"Invalid timestamp '{raw}'.") from exc
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"Timestamp must be finite and >= 0, got '{raw}'.")
        return round(value, 3)

    parts = [p.strip() for p in text.split(":")]
    if len(parts) not in (2, 3) or any(not p for p in parts):
        raise ValueError(f"Invalid colon timestamp '{raw}'; expected MM:SS or HH:MM:SS.")

    try:
        nums = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"Invalid numeric component in timestamp '{raw}'.") from exc

    if any(not math.isfinite(n) or n < 0.0 for n in nums):
        raise ValueError(f"Timestamp components must be finite and >= 0, got '{raw}'.")

    if len(nums) == 2:
        minutes, seconds = nums
        if not minutes.is_integer():
            raise ValueError(f"Minutes must be an integer in '{raw}'.")
        if seconds >= 60.0:
            raise ValueError(f"Seconds must be < 60 in '{raw}'.")
        total = minutes * 60.0 + seconds
    else:
        hours, minutes, seconds = nums
        if not hours.is_integer() or not minutes.is_integer():
            raise ValueError(f"Hours and minutes must be integers in '{raw}'.")
        if minutes >= 60.0 or seconds >= 60.0:
            raise ValueError(f"Minutes and seconds must be < 60 in '{raw}'.")
        total = hours * 3600.0 + minutes * 60.0 + seconds

    return round(total, 3)


def parse_time_range(range_spec: str) -> tuple[float, float]:
    """Parse ``start-end`` supporting ``HH:MM:SS``, ``MM:SS``, or float seconds."""
    text = (range_spec or "").strip()
    if not text:
        raise ValueError("Time range cannot be empty.")

    parts = _RANGE_SPLIT_RE.split(text)
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(
            f"Invalid time range '{range_spec}'; expected '<start>-<end>' (e.g. '01:12:00-01:15:30')."
        )

    start_sec = parse_timestamp_sec(parts[0])
    end_sec = parse_timestamp_sec(parts[1])
    if end_sec <= start_sec:
        raise ValueError(
            f"Time range end ({end_sec}s) must be greater than start ({start_sec}s) in '{range_spec}'."
        )
    return start_sec, end_sec


def snap_story_edit_segments(
    raw_spans: Sequence[tuple[float, float] | StorySpanCandidate],
    words: Sequence[WordTimestamp],
    clip_start: float,
    clip_end: float,
    *,
    boundary_word_clearance_sec: float = 0.08,
) -> list[EditSegment]:
    """Snap narrative keep-spans strictly to whole-word boundaries with clearance protection."""
    if not raw_spans or not words or clip_end <= clip_start:
        return []

    clip_words = [
        w for w in words if w.end > (clip_start - 1e-6) and w.start < (clip_end + 1e-6)
    ]
    if not clip_words:
        return []

    clearance = max(0.0, float(boundary_word_clearance_sec))
    normalized: list[tuple[float, float]] = []
    for item in raw_spans:
        if isinstance(item, StorySpanCandidate):
            rs, re_val = float(item.start_sec), float(item.end_sec)
        else:
            rs, re_val = float(item[0]), float(item[1])
        rs = max(float(clip_start), rs)
        re_val = min(float(clip_end), re_val)
        if re_val > rs + 1e-3:
            normalized.append((rs, re_val))

    if not normalized:
        return []

    normalized.sort(key=lambda pair: (pair[0], pair[1]))
    snapped_indices: list[tuple[int, int]] = []
    for rs, re_val in normalized:
        matched = [
            idx
            for idx, w in enumerate(clip_words)
            if rs <= (0.5 * (w.start + w.end)) <= re_val
        ]
        if not matched:
            matched = [
                idx
                for idx, w in enumerate(clip_words)
                if w.end > rs + 1e-3 and w.start < re_val - 1e-3
            ]
        if not matched:
            continue
        snapped_indices.append((matched[0], matched[-1]))

    if not snapped_indices:
        return []

    snapped_indices.sort(key=lambda pair: (pair[0], pair[1]))
    merged_indices: list[tuple[int, int]] = [snapped_indices[0]]
    for first_i, last_i in snapped_indices[1:]:
        prev_first, prev_last = merged_indices[-1]
        if first_i <= prev_last + 1:
            merged_indices[-1] = (prev_first, max(prev_last, last_i))
        else:
            merged_indices.append((first_i, last_i))

    segments: list[EditSegment] = []
    for first_i, last_i in merged_indices:
        w_start = max(float(clip_start), float(clip_words[first_i].start))
        w_end = min(float(clip_end), float(clip_words[last_i].end))

        if first_i > 0:
            prev_end = float(clip_words[first_i - 1].end)
            min_clear = max(float(clip_start), prev_end + clearance)
            if w_start > min_clear:
                w_start = max(min_clear, w_start - min(0.06, w_start - min_clear))
            else:
                w_start = max(float(clip_start), prev_end, float(clip_words[first_i].start))
        else:
            w_start = max(float(clip_start), w_start - min(0.06, w_start - float(clip_start)))

        if last_i + 1 < len(clip_words):
            next_start = float(clip_words[last_i + 1].start)
            max_clear = min(float(clip_end), next_start - clearance)
            if w_end < max_clear:
                w_end = min(max_clear, w_end + min(0.06, max_clear - w_end))
            else:
                w_end = min(float(clip_end), next_start, float(clip_words[last_i].end))
        else:
            w_end = min(float(clip_end), w_end + min(0.06, float(clip_end) - w_end))

        ks = round(max(float(clip_start), w_start), 3)
        ke = round(min(float(clip_end), w_end), 3)
        if segments and ks <= segments[-1].end_sec + 1e-3:
            if ke > segments[-1].end_sec:
                segments[-1] = EditSegment(start_sec=segments[-1].start_sec, end_sec=ke)
            continue
        if ke > ks + 1e-3:
            segments.append(EditSegment(start_sec=ks, end_sec=ke))

    return segments


def _fallback_locate_topic_window(
    transcript: TranscriptDocument,
    words: Sequence[WordTimestamp],
    topic_prompt: str,
    *,
    min_duration_sec: float,
    max_duration_sec: float,
    target_duration_sec: float | None,
    rms_envelope: AudioRmsEnvelope | None,
) -> tuple[float, float, str]:
    """Deterministic $0 local keyword/heuristic fallback for `--topic-prompt` when LLM is unavailable."""
    query_tokens = {
        tok.lower()
        for tok in _TOKEN_RE.findall(topic_prompt or "")
        if len(tok) >= 3
    }
    span_len = target_duration_sec or min(max_duration_sec, max(min_duration_sec, 45.0))
    total_start = words[0].start
    total_end = words[-1].end
    if total_end - total_start <= min_duration_sec:
        return total_start, total_end, (topic_prompt[:64].strip() or "One-Part Story")

    if query_tokens:
        best_score = -1.0
        best_span: tuple[float, float] | None = None
        step = max(5.0, span_len * 0.25)
        cursor = total_start
        while cursor + min_duration_sec <= total_end + 1e-6:
            win_e = min(total_end, cursor + span_len)
            win_words = [w for w in words if w.end > cursor and w.start < win_e]
            if win_words:
                hits = sum(
                    1
                    for w in win_words
                    if any(tok in _TOKEN_RE.findall(w.word.lower()) for tok in query_tokens)
                )
                if hits > 0:
                    local_s = score_candidate_window(
                        win_words,
                        win_words[0].start,
                        win_words[-1].end,
                        min_duration_sec=min_duration_sec,
                        max_duration_sec=max(max_duration_sec, span_len + 5.0),
                        rms_envelope=rms_envelope,
                    )
                    combined = hits * 25.0 + local_s
                    if combined > best_score:
                        best_score = combined
                        best_span = (cursor, win_e)
            if win_e >= total_end - 1e-6:
                break
            cursor += step
        if best_span is not None:
            return best_span[0], best_span[1], (topic_prompt[:64].strip() or "One-Part Story")

    cands = generate_heuristic_candidates(
        transcript,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        max_clips=1,
        target_duration_sec=span_len,
        rms_envelope=rms_envelope,
    )
    if cands:
        return cands[0].start_sec, cands[0].end_sec, cands[0].title

    return total_start, min(total_end, total_start + max_duration_sec), (topic_prompt[:64].strip() or "One-Part Story")


def _locate_story_by_topic(
    transcript: TranscriptDocument,
    words: Sequence[WordTimestamp],
    topic_prompt: str,
    config: AppConfig,
    llm_client: LlmClient,
    *,
    rms_envelope: AudioRmsEnvelope | None,
) -> tuple[float, float, str, str | None, str]:
    story_cfg = config.story
    target_desc = (
        f"Prefer approximately {story_cfg.target_duration_sec:.0f} seconds."
        if story_cfg.target_duration_sec
        else f"Target {story_cfg.min_duration_sec:.0f}-{story_cfg.max_duration_sec:.0f} seconds."
    )

    if llm_client.is_available():
        compact = serialize_compact_transcript(transcript, rms_envelope=rms_envelope)
        wrapped_topic = wrap_untrusted_data("untrusted_topic", topic_prompt, max_chars=500)
        wrapped_compact = wrap_untrusted_data("untrusted_transcript", compact)
        prompt = (
            "Locate the SINGLE best continuous narrative story arc matching this topic request.\n"
            f"TOPIC_PROMPT:\n{wrapped_topic}\n"
            "Requirements:\n"
            f"- {target_desc}\n"
            "- Preserve complete setup -> development -> payoff in one continuous range.\n"
            "- Transcript timestamps are formatted as [MM:SS.s-MM:SS.s]. Return `start_sec` and `end_sec` "
            "as numeric SECONDS.\n"
            "- Return a concise punchy `title` (<= 70 chars) and optional `hook_text` (<= 44 chars).\n\n"
            "COMPACT_TRANSCRIPT:\n"
            f"{wrapped_compact}"
        )
        try:
            resp = llm_client.generate_json(
                prompt,
                StoryTopicLocateResponse,
                system_instruction=build_hardened_system_instruction(
                    "You are a short-form narrative story editor returning strict JSON."
                ),
            )
            if resp.end_sec > resp.start_sec + 1.0:
                return (
                    float(resp.start_sec),
                    float(resp.end_sec),
                    resp.title.strip() or topic_prompt[:64].strip(),
                    resp.hook_text.strip() if resp.hook_text and resp.hook_text.strip() else None,
                    resp.rationale.strip() or f"Topic-matched story arc for '{topic_prompt}'.",
                )
        except Exception as exc:
            logger.warning(
                "[Story] LLM topic location failed (%s); falling back to local topic matching.",
                exc,
            )

    fb_s, fb_e, fb_title = _fallback_locate_topic_window(
        transcript,
        words,
        topic_prompt,
        min_duration_sec=story_cfg.min_duration_sec,
        max_duration_sec=story_cfg.max_duration_sec,
        target_duration_sec=story_cfg.target_duration_sec,
        rms_envelope=rms_envelope,
    )
    return fb_s, fb_e, fb_title, None, f"Local topic fallback match for '{topic_prompt}'."


def _condense_story_via_llm(
    seg_words: Sequence[WordTimestamp],
    transcript: TranscriptDocument,
    clip_start: float,
    clip_end: float,
    *,
    config: AppConfig,
    llm_client: LlmClient,
    topic_prompt: str | None,
    rms_envelope: AudioRmsEnvelope | None,
) -> tuple[list[EditSegment], str | None, str | None, str | None] | None:
    if not llm_client.is_available() or not seg_words:
        return None

    sub_doc = TranscriptDocument(
        backend=transcript.backend,
        audio_path=transcript.audio_path,
        language=transcript.language,
        diarized=transcript.diarized,
        speakers=sorted({w.speaker for w in seg_words if w.speaker}),
        segments=[],
        words=list(seg_words),
    )
    compact = serialize_compact_transcript(sub_doc, rms_envelope=rms_envelope)
    target_dur = config.story.target_duration_sec or min(config.story.max_duration_sec, clip_end - clip_start)
    topic_line = (
        f"TOPIC_FOCUS:\n{wrap_untrusted_data('untrusted_topic', topic_prompt, max_chars=500)}\n"
        if topic_prompt
        else ""
    )
    wrapped_compact = wrap_untrusted_data("untrusted_transcript", compact)
    prompt = (
        "Condense this story segment into ordered keep-spans (`segments`) that form a tight vertical short.\n"
        f"{topic_line}"
        f"BOUNDS: [{clip_start:.2f}s - {clip_end:.2f}s]\n"
        f"TARGET_TOTAL_KEPT_SECONDS: ~{target_dur:.0f}s (min {config.story.min_duration_sec:.0f}s, "
        f"max {config.story.max_duration_sec:.0f}s)\n"
        "Requirements:\n"
        "- Preserve narrative structure: hook/setup -> core beat -> punchline/payoff.\n"
        "- Cut repetitive filler, tangents, and dead air.\n"
        "- Transcript timestamps are formatted as [MM:SS.s-MM:SS.s]; return `start_sec` and `end_sec` in numeric SECONDS "
        f"within [{clip_start:.2f}, {clip_end:.2f}].\n\n"
        "COMPACT_TRANSCRIPT:\n"
        f"{wrapped_compact}"
    )
    try:
        resp = llm_client.generate_json(
            prompt,
            StoryCondenseResponse,
            system_instruction=build_hardened_system_instruction(
                "You are a short-form narrative story editor returning strict JSON."
            ),
        )
    except Exception as exc:
        logger.warning(
            "[Story] LLM narrative condensation failed (%s); falling back to local_dead_air.",
            exc,
        )
        return None

    snapped = snap_story_edit_segments(
        resp.segments,
        seg_words,
        clip_start,
        clip_end,
        boundary_word_clearance_sec=config.highlights.boundary_word_clearance_sec,
    )
    if not snapped:
        logger.warning(
            "[Story] LLM narrative condensation returned no valid word-aligned spans; "
            "falling back to local_dead_air."
        )
        return None

    return (
        snapped,
        resp.title.strip() or None,
        resp.hook_text.strip() if resp.hook_text and resp.hook_text.strip() else None,
        resp.rationale.strip() or None,
    )


def build_one_part_story_clip(
    manifest: JobManifest,
    transcript: TranscriptDocument,
    config: AppConfig,
    range_spec: str | None = None,
    topic_prompt: str | None = None,
    llm_client: LlmClient | None = None,
    *,
    rms_envelope: AudioRmsEnvelope | None = None,
    section_offset_sec: float = 0.0,
    condense_mode: StoryCondenseMode | None = None,
) -> ClipSpec:
    """Build a single cohesive `one_part_story` `ClipSpec` from `--range` or `--topic-prompt`."""
    words = transcript.words or [w for seg in transcript.segments for w in seg.words]
    if not words:
        raise ValueError("Transcript contains no word timestamps for one_part_story mode.")

    story_cfg = config.story
    h_cfg = config.highlights
    active_condense: StoryCondenseMode = condense_mode or story_cfg.condense_mode
    active_llm = llm_client or LlmClient(config)

    resolved_rms = rms_envelope
    if resolved_rms is None and (
        h_cfg.enable_audio_rms_scoring
        or active_condense == "local_dead_air"
        or h_cfg.enable_dead_air_jump_cuts
    ):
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

    story_title: str | None = None
    story_hook: str | None = None
    story_rationale: str = f"One-part story clip ({active_condense})."

    if range_spec and range_spec.strip():
        vod_s, vod_e = parse_time_range(range_spec)
        local_s = max(0.0, vod_s - float(section_offset_sec))
        local_e = max(local_s + 0.5, vod_e - float(section_offset_sec))
        if local_e < words[0].start - 5.0 or local_s > words[-1].end + 5.0:
            raise ValueError(
                f"Requested range [{local_s:.2f}s, {local_e:.2f}s] lies outside transcript "
                f"[{words[0].start:.2f}s, {words[-1].end:.2f}s]."
            )
        raw_start = min(max(words[0].start, local_s), words[-1].start)
        raw_end = max(raw_start + 0.5, min(words[-1].end, local_e))
        story_rationale = f"Direct one-part story range {range_spec.strip()} ({active_condense})."
    elif topic_prompt and topic_prompt.strip():
        raw_start, raw_end, story_title, story_hook, story_rationale = _locate_story_by_topic(
            transcript,
            words,
            topic_prompt.strip(),
            config,
            active_llm,
            rms_envelope=resolved_rms,
        )
    else:
        cands = generate_heuristic_candidates(
            transcript,
            min_duration_sec=story_cfg.min_duration_sec,
            max_duration_sec=story_cfg.max_duration_sec,
            max_clips=1,
            target_duration_sec=story_cfg.target_duration_sec or min(story_cfg.max_duration_sec, 60.0),
            snap_window_sec=h_cfg.snap_window_sec,
            pause_boundary_sec=h_cfg.pause_boundary_sec,
            rms_envelope=resolved_rms,
        )
        if cands:
            raw_start, raw_end = cands[0].start_sec, cands[0].end_sec
            story_title = cands[0].title
            story_rationale = cands[0].rationale
        else:
            raw_start = words[0].start
            raw_end = min(words[-1].end, raw_start + story_cfg.max_duration_sec)

    requested_span = max(0.5, raw_end - raw_start)
    if active_condense == "none":
        outer_max_dur = story_cfg.max_duration_sec
    else:
        outer_max_dur = max(story_cfg.max_duration_sec, requested_span + 2.0 * h_cfg.snap_window_sec)

    snapped = snap_to_word_boundaries(
        words,
        raw_start,
        raw_end,
        min_duration_sec=story_cfg.min_duration_sec,
        max_duration_sec=outer_max_dur,
        snap_window_sec=h_cfg.snap_window_sec,
        pause_boundary_sec=h_cfg.pause_boundary_sec,
    )
    if snapped is not None:
        _, _, seg_words = snapped
        s_idx = _nearest_word_index(words, seg_words[0].start)
        e_idx = min(len(words) - 1, max(s_idx, _nearest_word_end_index(words, seg_words[-1].end)))
    else:
        s_idx = _nearest_word_index(words, raw_start)
        e_idx = max(s_idx, _nearest_word_end_index(words, raw_end))
        seg_words = list(words[s_idx : e_idx + 1])

    padded_start, padded_end, applied_pre, applied_post = apply_pre_post_roll(
        words,
        s_idx,
        e_idx,
        pre_roll_sec=h_cfg.pre_roll_sec,
        post_roll_sec=h_cfg.post_roll_sec,
        post_roll_max_tail_sec=h_cfg.post_roll_max_tail_sec,
        boundary_word_clearance_sec=h_cfg.boundary_word_clearance_sec,
        max_duration_sec=outer_max_dur,
        media_duration_sec=media_duration_sec,
        rms_envelope=resolved_rms,
    )
    seg_words = [
        w for w in words if w.end > padded_start - 1e-6 and w.start < padded_end + 1e-6
    ] or list(words[s_idx : e_idx + 1])

    edit_segments: list[EditSegment] = []
    if active_condense == "local_dead_air":
        edit_segments = compute_dead_air_edit_segments(
            seg_words,
            padded_start,
            padded_end,
            dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
            dead_air_db_below_median=h_cfg.dead_air_db_below_median,
            jump_cut_keep_pad_sec=h_cfg.jump_cut_keep_pad_sec,
            rms_envelope=resolved_rms,
        )
    elif active_condense == "llm_narrative":
        llm_res = _condense_story_via_llm(
            seg_words,
            transcript,
            padded_start,
            padded_end,
            config=config,
            llm_client=active_llm,
            topic_prompt=topic_prompt,
            rms_envelope=resolved_rms,
        )
        if llm_res is not None:
            edit_segments, llm_title, llm_hook, llm_rationale = llm_res
            if llm_title:
                story_title = llm_title
            if llm_hook:
                story_hook = llm_hook
            if llm_rationale:
                story_rationale = llm_rationale
        else:
            edit_segments = compute_dead_air_edit_segments(
                seg_words,
                padded_start,
                padded_end,
                dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                jump_cut_keep_pad_sec=h_cfg.jump_cut_keep_pad_sec,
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
    story_score = score_candidate_window(
        seg_words,
        padded_start,
        padded_end,
        min_duration_sec=min(story_cfg.min_duration_sec, max(0.1, padded_end - padded_start)),
        max_duration_sec=max(outer_max_dur, padded_end - padded_start + 1.0),
        rms_envelope=resolved_rms,
        hook_window_sec=h_cfg.hook_window_sec,
        dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
        dead_air_db_below_median=h_cfg.dead_air_db_below_median,
        all_words=words,
        start_idx=s_idx,
        global_median_db=global_med_db,
        section_offset_sec=section_offset_sec,
    )

    if not story_title:
        preview = " ".join(w.word for w in seg_words[:8]).strip()
        story_title = (preview[:64] + "...") if len(preview) > 64 else (preview or "One-Part Story")

    speakers = sorted({w.speaker for w in seg_words if w.speaker})
    return ClipSpec(
        clip_id="clip_001",
        start_sec=padded_start,
        end_sec=padded_end,
        title=story_title,
        virality_score=story_score,
        rationale=story_rationale,
        speakers=speakers,
        crop_mode=infer_crop_mode(seg_words),
        pre_roll_sec=applied_pre,
        post_roll_sec=applied_post,
        hook_score=hook_val,
        dead_air_ratio=dead_air_ratio,
        edit_segments=edit_segments,
        section_offset_sec=round(float(section_offset_sec), 4),
        vod_start_sec=round(float(section_offset_sec) + padded_start, 3),
        vod_end_sec=round(float(section_offset_sec) + padded_end, 3),
        hook_text=story_hook,
        clip_mode="one_part_story",
    )


_EDGE_PUNCT_RE = re.compile(r"^[^\w]+|[^\w]+$", flags=re.UNICODE)


@dataclass(frozen=True, slots=True)
class SupercutLexicon:
    """Loaded keyword and regex patterns for $0 local supercut matching."""

    name: str
    language: str
    patterns: list[str]
    regex: list[str]
    compiled_regex: tuple[re.Pattern[str], ...]


def _clean_lexicon_token(raw_word: str) -> str:
    return _EDGE_PUNCT_RE.sub("", raw_word.strip().lower())


def _resolve_lexicon_file(
    lexicon_path_or_name: str | Path,
    *,
    lexicon_dir: Path | None = None,
) -> Path:
    raw = str(lexicon_path_or_name).strip()
    candidate = Path(raw)
    if candidate.is_file():
        return candidate

    search_dirs: list[Path] = []
    if lexicon_dir is not None:
        search_dirs.append(Path(lexicon_dir))
    search_dirs.append(Path("./lexicons"))
    search_dirs.append(Path(__file__).resolve().parent.parent / "lexicons")

    for base_dir in search_dirs:
        for rel in (raw, f"{raw}.json"):
            probe = base_dir / rel
            if probe.is_file():
                return probe

    raise FileNotFoundError(
        f"Supercut lexicon '{lexicon_path_or_name}' not found (checked direct path and {search_dirs[0]})."
    )


def load_supercut_lexicon(
    lexicon_path_or_name: str | Path | None = None,
    keywords: str | Sequence[str] | None = None,
    *,
    lexicon_dir: Path | None = None,
) -> SupercutLexicon:
    """Merge JSON preset patterns/regex with inline comma-separated or list keywords."""
    name = "custom"
    language = "auto"
    raw_patterns: list[str] = []
    raw_regex: list[str] = []

    if lexicon_path_or_name is not None and str(lexicon_path_or_name).strip():
        lex_path = _resolve_lexicon_file(lexicon_path_or_name, lexicon_dir=lexicon_dir)
        payload = json.loads(lex_path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError(f"Lexicon file '{lex_path}' must contain a JSON object.")
        name = str(payload.get("name") or lex_path.stem).strip() or lex_path.stem
        language = str(payload.get("language") or "auto").strip() or "auto"
        for item in payload.get("patterns") or []:
            tok = " ".join(str(item).strip().split())
            if tok:
                raw_patterns.append(tok)
        for item in payload.get("regex") or []:
            rx = str(item).strip()
            if rx:
                raw_regex.append(rx)

    inline_items: list[str] = []
    if isinstance(keywords, str):
        inline_items = [part.strip() for part in keywords.split(",") if part.strip()]
    elif keywords is not None:
        for entry in keywords:
            s_entry = str(entry).strip()
            if s_entry:
                inline_items.append(s_entry)

    for item in inline_items:
        if item.lower().startswith("re:"):
            rx_body = item[3:].strip()
            if rx_body:
                raw_regex.append(rx_body)
        elif len(item) >= 3 and item.startswith("/") and item.endswith("/"):
            rx_body = item[1:-1].strip()
            if rx_body:
                raw_regex.append(rx_body)
        else:
            norm = " ".join(item.split())
            if norm:
                raw_patterns.append(norm)

    dedup_patterns: list[str] = []
    seen_pat_lower: set[str] = set()
    for pat in raw_patterns:
        key = pat.lower()
        if key not in seen_pat_lower:
            seen_pat_lower.add(key)
            dedup_patterns.append(pat)

    dedup_regex: list[str] = []
    seen_rx: set[str] = set()
    compiled_list: list[re.Pattern[str]] = []
    for rx in raw_regex:
        if rx not in seen_rx:
            seen_rx.add(rx)
            dedup_regex.append(rx)
            try:
                compiled_list.append(re.compile(rx, flags=re.IGNORECASE | re.UNICODE))
            except re.error as exc:
                raise ValueError(f"Invalid supercut regex pattern {rx!r}: {exc}") from exc

    return SupercutLexicon(
        name=name,
        language=language,
        patterns=dedup_patterns,
        regex=dedup_regex,
        compiled_regex=tuple(compiled_list),
    )


def _match_lexicon_hits(
    words: Sequence[WordTimestamp],
    lexicon: SupercutLexicon,
) -> list[tuple[int, int, str]]:
    """Return sorted non-overlapping `(start_idx, end_idx, matched_label)` word-span hits."""
    # Vocab overrides can merge several words into one entry ("GTA 6"); match on its parts.
    owners = [i for i, w in enumerate(words) for _ in w.word.split()]
    words = [w.model_copy(update={"word": tok}) for w in words for tok in w.word.split()]
    if not words:
        return []

    norm_tokens = [_clean_lexicon_token(w.word) for w in words]

    phrases_by_len: dict[int, dict[tuple[str, ...], str]] = {}
    for pat in lexicon.patterns:
        toks = tuple(t for part in pat.split() if (t := _clean_lexicon_token(part)))
        if not toks:
            continue
        phrases_by_len.setdefault(len(toks), {}).setdefault(toks, pat)

    hits: list[tuple[int, int, str]] = []
    if phrases_by_len:
        lengths_desc = sorted(phrases_by_len.keys(), reverse=True)
        idx = 0
        total = len(words)
        while idx < total:
            if not norm_tokens[idx]:
                idx += 1
                continue
            matched_len = 0
            matched_label = ""
            for k in lengths_desc:
                if idx + k > total:
                    continue
                if k > 1 and any(
                    (words[j + 1].start - words[j].end) > 1.0
                    for j in range(idx, idx + k - 1)
                ):
                    continue
                cand_tuple = tuple(norm_tokens[idx : idx + k])
                if any(not t for t in cand_tuple):
                    continue
                label = phrases_by_len[k].get(cand_tuple)
                if label is not None:
                    matched_len = k
                    matched_label = label
                    break
            if matched_len > 0:
                hits.append((idx, idx + matched_len - 1, matched_label))
                idx += matched_len
            else:
                idx += 1

    if lexicon.compiled_regex:
        utt_groups: list[list[int]] = []
        cur_grp: list[int] = []
        for idx, tok in enumerate(norm_tokens):
            if not tok:
                continue
            if cur_grp and (words[idx].start - words[cur_grp[-1]].end) > 1.0:
                utt_groups.append(cur_grp)
                cur_grp = [idx]
            else:
                cur_grp.append(idx)
        if cur_grp:
            utt_groups.append(cur_grp)

        for grp in utt_groups:
            joined_parts: list[str] = []
            word_spans: list[tuple[int, int, int]] = []
            cursor = 0
            for w_idx in grp:
                tok = norm_tokens[w_idx]
                w_start = cursor
                joined_parts.append(tok)
                cursor += len(tok)
                w_end = cursor
                word_spans.append((w_start, w_end, w_idx))
                joined_parts.append(" ")
                cursor += 1
            text_buf = "".join(joined_parts).rstrip()
            if not text_buf:
                continue

            for compiled in lexicon.compiled_regex:
                for m in compiled.finditer(text_buf):
                    m_s, m_e = m.start(), m.end()
                    covering = [
                        w_idx for ws, we, w_idx in word_spans if ws < m_e and we > m_s
                    ]
                    if not covering:
                        continue
                    s_w, e_w = covering[0], covering[-1]
                    if any(not (e_w < hs or s_w > he) for hs, he, _ in hits):
                        continue
                    hits.append((s_w, e_w, m.group(0)))

    hits.sort(key=lambda item: (item[0], item[1]))
    merged_hits: list[tuple[int, int, str]] = []
    for start, end, label in hits:
        # Two hits inside the same merged entry count once.
        if not merged_hits or owners[start] > merged_hits[-1][1]:
            merged_hits.append((owners[start], owners[end], label))
    return merged_hits


def _snap_window_clear_of_words(
    win_s: float,
    win_e: float,
    hit_s: float,
    hit_e: float,
    words: Sequence[WordTimestamp],
    *,
    min_dur: float,
    max_dur: float,
    clearance: float,
    media_duration_sec: float | None,
) -> tuple[float, float]:
    """Adjust padded hit window bounds to avoid slicing through neighboring words."""
    lo_bound = 0.0
    hi_bound = float(media_duration_sec) if media_duration_sec is not None else float("inf")

    for w in words:
        if w.end <= hit_s + 1e-6 and w.start < win_s < (w.end + clearance):
            before_w = max(lo_bound, w.start - clearance)
            after_w = min(hit_s, w.end + clearance)
            if (win_e - before_w) <= max_dur:
                win_s = before_w
            elif (win_e - after_w) >= min_dur:
                win_s = after_w
            else:
                win_s = min(hit_s, w.end)
            break

    for w in words:
        if w.start >= hit_e - 1e-6 and (w.start - clearance) < win_e < w.end:
            after_w = min(hi_bound, w.end + clearance)
            before_w = max(hit_e, w.start - clearance)
            if (after_w - win_s) <= max_dur:
                win_e = after_w
            elif (before_w - win_s) >= min_dur:
                win_e = before_w
            else:
                win_e = max(hit_e, w.start)
            break

    win_s = max(lo_bound, min(hit_s, win_s))
    win_e = min(hi_bound, max(hit_e, win_e))
    if win_e - win_s < min_dur:
        need = min_dur - (win_e - win_s)
        add_right = min(need, max(0.0, hi_bound - win_e))
        win_e += add_right
        need -= add_right
        if need > 0.0:
            win_s = max(lo_bound, win_s - need)
    return round(win_s, 3), round(max(win_s + 0.05, win_e), 3)


def _merge_censor_spans(
    spans: Sequence[EditSegment],
    *,
    min_sec: float,
    max_sec: float,
) -> list[EditSegment]:
    clamped: list[tuple[float, float]] = []
    for sp in spans:
        cs = round(max(min_sec, float(sp.start_sec)), 3)
        ce = round(min(max_sec, float(sp.end_sec)), 3)
        if ce > cs + 1e-3:
            clamped.append((cs, ce))
    if not clamped:
        return []
    clamped.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [clamped[0]]
    for cs, ce in clamped[1:]:
        if cs <= merged[-1][1] + 0.05:
            merged[-1] = (merged[-1][0], max(merged[-1][1], ce))
        else:
            merged.append((cs, ce))
    return [EditSegment(start_sec=s, end_sec=e) for s, e in merged]


def find_supercut_segments(
    manifest: JobManifest,
    transcript: TranscriptDocument,
    config: AppConfig,
    keywords: str | Sequence[str] | None = None,
    lexicon: str | Path | None = None,
    rms_envelope: AudioRmsEnvelope | None = None,
    *,
    section_offset_sec: float = 0.0,
) -> CompilationSpec:
    """Scan transcript for keyword/lexicon hits at $0 and emit an ordered `CompilationSpec`."""
    sc_cfg = config.supercut
    h_cfg = config.highlights
    lex = load_supercut_lexicon(lexicon, keywords, lexicon_dir=sc_cfg.lexicon_dir)
    if not lex.patterns and not lex.regex:
        raise ValueError(
            "Supercut mode requires at least one keyword (`--keywords`) or lexicon (`--lexicon`)."
        )

    words = transcript.words or [w for seg in transcript.segments for w in seg.words]
    if not words:
        return CompilationSpec(
            compilation_id=f"{manifest.job_id}_supercut",
            mode="supercut_keywords",
            title=f"{lex.name.replace('_', ' ').title()} Supercut",
            keywords=list(lex.patterns or lex.regex),
            segments=[],
            total_duration_sec=0.0,
        )

    resolved_rms = rms_envelope
    if resolved_rms is None and (
        h_cfg.enable_audio_rms_scoring or sc_cfg.min_rms_db_above_median is not None
    ):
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
    media_duration_sec = (
        resolved_rms.duration_sec
        if resolved_rms is not None
        else (manifest.vod_duration_sec if manifest.vod_duration_sec else None)
    )

    raw_hits = _match_lexicon_hits(words, lex)
    if not raw_hits:
        return CompilationSpec(
            compilation_id=f"{manifest.job_id}_supercut",
            mode="supercut_keywords",
            title=f"{lex.name.replace('_', ' ').title()} Supercut",
            keywords=list(lex.patterns or lex.regex),
            segments=[],
            total_duration_sec=0.0,
        )

    raw_windows: list[dict] = []
    clearance = h_cfg.boundary_word_clearance_sec
    for s_idx, e_idx, label in raw_hits:
        hit_s = float(words[s_idx].start)
        hit_e = max(hit_s + 0.05, float(words[e_idx].end))
        censor_span = EditSegment(start_sec=round(hit_s, 3), end_sec=round(hit_e, 3))

        win_s = max(0.0, hit_s - sc_cfg.pre_pad_sec)
        win_e = hit_e + sc_cfg.post_pad_sec
        if media_duration_sec is not None:
            win_e = min(float(media_duration_sec), win_e)

        dur = win_e - win_s
        if dur > sc_cfg.max_hit_duration_sec:
            hit_len = hit_e - hit_s
            if hit_len >= sc_cfg.max_hit_duration_sec:
                win_s, win_e = hit_s, hit_e
            else:
                avail = sc_cfg.max_hit_duration_sec - hit_len
                total_pad = sc_cfg.pre_pad_sec + sc_cfg.post_pad_sec
                pre_share = (sc_cfg.pre_pad_sec / total_pad) * avail if total_pad > 0 else 0.5 * avail
                win_s = max(0.0, hit_s - pre_share)
                win_e = min(
                    float(media_duration_sec) if media_duration_sec is not None else float("inf"),
                    win_s + sc_cfg.max_hit_duration_sec,
                )
        elif dur < sc_cfg.min_hit_duration_sec:
            need = sc_cfg.min_hit_duration_sec - dur
            hi_bound = float(media_duration_sec) if media_duration_sec is not None else float("inf")
            add_r = min(need, max(0.0, hi_bound - win_e))
            win_e += add_r
            need -= add_r
            if need > 0.0:
                win_s = max(0.0, win_s - need)

        win_s, win_e = _snap_window_clear_of_words(
            win_s,
            win_e,
            hit_s,
            hit_e,
            words,
            min_dur=sc_cfg.min_hit_duration_sec,
            max_dur=sc_cfg.max_hit_duration_sec,
            clearance=clearance,
            media_duration_sec=media_duration_sec,
        )
        raw_windows.append(
            {
                "start_sec": win_s,
                "end_sec": win_e,
                "first_hit_start": hit_s,
                "last_hit_end": hit_e,
                "keywords": [label],
                "hit_count": 1,
                "censor_spans": [censor_span],
            }
        )

    raw_windows.sort(key=lambda item: (item["start_sec"], item["end_sec"]))
    merged_windows: list[dict] = [raw_windows[0]]
    for cur in raw_windows[1:]:
        prev = merged_windows[-1]
        cand_end = max(prev["end_sec"], cur["end_sec"])
        merged_dur = cand_end - prev["start_sec"]
        if cur["start_sec"] <= prev["end_sec"] + sc_cfg.merge_gap_sec + 1e-6 and (
            merged_dur <= sc_cfg.max_hit_duration_sec + 1e-6
        ):
            prev["end_sec"] = round(cand_end, 3)
            prev["last_hit_end"] = max(prev["last_hit_end"], cur["last_hit_end"])
            prev["hit_count"] += cur["hit_count"]
            for kw in cur["keywords"]:
                if kw not in prev["keywords"]:
                    prev["keywords"].append(kw)
            prev["censor_spans"].extend(cur["censor_spans"])
        else:
            if cur["start_sec"] < prev["end_sec"] - 1e-3:
                split_t = round(0.5 * (prev["last_hit_end"] + cur["first_hit_start"]), 3)
                split_t = max(prev["last_hit_end"], min(cur["first_hit_start"], split_t))
                if split_t > prev["start_sec"] + 0.1 and cur["end_sec"] > split_t + 0.1:
                    prev["end_sec"] = min(prev["end_sec"], split_t)
                    cur["start_sec"] = max(cur["start_sec"], split_t)
            merged_windows.append(cur)

    scored_windows: list[dict] = []
    for item in merged_windows:
        s_sec = round(float(item["start_sec"]), 3)
        e_sec = round(float(item["end_sec"]), 3)
        if e_sec <= s_sec + 0.05:
            continue
        seg_words = [w for w in words if w.end > s_sec and w.start < e_sec]
        excl_hits = sum(1 for w in seg_words if "!" in w.word or "?" in w.word)
        hit_cnt = int(item["hit_count"])

        if resolved_rms is not None:
            seg_peak = resolved_rms.peak_db(s_sec, e_sec)
            if (
                sc_cfg.min_rms_db_above_median is not None
                and global_med_db is not None
                and seg_peak is not None
                and (seg_peak - global_med_db) < sc_cfg.min_rms_db_above_median
            ):
                continue
            energy_key = float(seg_peak) if seg_peak is not None else -40.0
            lift = (seg_peak - global_med_db) if (seg_peak is not None and global_med_db is not None) else 0.0
            rel_score = round(
                max(0.0, min(100.0, 55.0 + lift * 2.5 + (hit_cnt - 1) * 8.0 + excl_hits * 2.0)),
                2,
            )
        else:
            energy_key = hit_cnt * 10.0 + excl_hits * 2.0
            rel_score = round(max(0.0, min(100.0, 60.0 + hit_cnt * 10.0 + excl_hits * 3.0)), 2)

        censors = _merge_censor_spans(item["censor_spans"], min_sec=s_sec, max_sec=e_sec)
        scored_windows.append(
            {
                "start_sec": s_sec,
                "end_sec": e_sec,
                "dur_sec": e_sec - s_sec,
                "keywords": item["keywords"],
                "hit_count": hit_cnt,
                "censor_spans": censors,
                "energy_key": energy_key,
                "relevance_score": rel_score,
            }
        )

    if not scored_windows:
        return CompilationSpec(
            compilation_id=f"{manifest.job_id}_supercut",
            mode="supercut_keywords",
            title=f"{lex.name.replace('_', ' ').title()} Supercut",
            keywords=list(lex.patterns or lex.regex),
            segments=[],
            total_duration_sec=0.0,
        )

    sort_order = sc_cfg.sort_order
    if sort_order == "chronological":
        ordered_candidates = sorted(scored_windows, key=lambda x: (x["start_sec"], x["end_sec"]))
    else:
        ordered_candidates = sorted(
            scored_windows,
            key=lambda x: (x["energy_key"], x["hit_count"], -x["start_sec"]),
            reverse=True,
        )

    selected: list[dict] = []
    running_dur = 0.0
    for cand in ordered_candidates:
        if len(selected) >= sc_cfg.max_hits:
            break
        if selected and (running_dur + cand["dur_sec"]) > sc_cfg.max_total_duration_sec + 1e-6:
            continue
        if not selected and cand["dur_sec"] > sc_cfg.max_total_duration_sec + 1e-6:
            continue
        selected.append(cand)
        running_dur += cand["dur_sec"]

    if sort_order == "build_up":
        selected.sort(key=lambda x: (x["energy_key"], x["hit_count"], x["start_sec"]))

    creator_credit = f"@{manifest.creator_name}" if manifest.creator_name else None
    src_path = manifest.source_path if manifest.source_path.is_file() else None
    vocals_p = manifest.vocals_path if (manifest.vocals_path and manifest.vocals_path.is_file()) else None
    accomp_p = (
        manifest.accompaniment_path
        if (manifest.accompaniment_path and manifest.accompaniment_path.is_file())
        else None
    )
    tr_p = manifest.transcript_path if (manifest.transcript_path and manifest.transcript_path.is_file()) else None

    segments: list[CompilationSegment] = []
    used_keywords: list[str] = []
    for idx, item in enumerate(selected, start=1):
        for kw in item["keywords"]:
            if kw not in used_keywords:
                used_keywords.append(kw)
        segments.append(
            CompilationSegment(
                segment_id=f"seg_{idx:03d}",
                start_sec=round(float(item["start_sec"]) + float(section_offset_sec), 3),
                end_sec=round(float(item["end_sec"]) + float(section_offset_sec), 3),
                clip_source_path=src_path,
                vocals_path=vocals_p,
                accompaniment_path=accomp_p,
                transcript_path=tr_p,
                matched_keywords=list(item["keywords"]),
                hit_count=int(item["hit_count"]),
                creator_credit=creator_credit,
                relevance_score=item["relevance_score"],
                censor_spans=[
                    EditSegment(
                        start_sec=round(sp.start_sec + float(section_offset_sec), 3),
                        end_sec=round(sp.end_sec + float(section_offset_sec), 3),
                    )
                    for sp in item["censor_spans"]
                ],
            )
        )

    total_dur = round(sum(seg.end_sec - seg.start_sec for seg in segments), 3)
    lex_label = lex.name.replace("_", " ").strip().title() or "Keyword"
    title = f"{lex_label} Supercut ({len(segments)} Clips)"
    hook_text = f"{lex_label} Compilation"
    return CompilationSpec(
        compilation_id=f"{manifest.job_id}_supercut",
        mode="supercut_keywords",
        title=title,
        hook_text=hook_text,
        keywords=used_keywords or list(lex.patterns or lex.regex),
        segments=segments,
        total_duration_sec=total_dur,
    )


_THEMATIC_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "you",
        "your",
        "our",
        "they",
        "their",
        "about",
        "into",
        "what",
        "when",
        "where",
        "how",
        "why",
        "who",
        "will",
        "can",
        "just",
        "like",
        "really",
        "very",
        "video",
        "clip",
        "clips",
        "compilation",
        "yang",
        "dan",
        "ini",
        "itu",
        "dari",
        "untuk",
        "dengan",
        "pada",
        "ada",
        "bisa",
        "juga",
        "akan",
        "atau",
        "yang",
        "soal",
        "tentang",
        "kompilasi",
        "banget",
        "nih",
        "sih",
        "dong",
        "deh",
        "nya",
        "kita",
        "kami",
        "mereka",
        "kalau",
        "karena",
        "jadi",
        "di",
        "ke",
    }
)
_CHAPTER_PREFIX_RE = re.compile(r"^[^:#]{1,24}#\d+\s*:?\s*", flags=re.IGNORECASE)


class ThematicSegmentCandidate(BaseModel):
    """Single topic-matched segment selected by LLM or TF-IDF fallback."""

    source_id: str = Field(min_length=1)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    chapter_label: str = Field(default="")
    relevance_score: float = Field(default=80.0, ge=0.0, le=100.0)
    rationale: str = Field(default="")


class ThematicCompilationResponse(BaseModel):
    """Strict Pydantic JSON envelope for `thematic_compilation` retrieval."""

    title: str = Field(default="")
    hook_text: str | None = None
    segments: list[ThematicSegmentCandidate] = Field(default_factory=list)


def _format_creator_credit(creator_name: str | None) -> str | None:
    if not creator_name:
        return None
    cleaned = creator_name.strip()
    if cleaned.lower().startswith("cr:"):
        cleaned = cleaned[3:].strip()
    cleaned = cleaned.lstrip("@").strip()
    return f"@{cleaned}" if cleaned else None


def _extract_content_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        if raw in _THEMATIC_STOP_WORDS:
            continue
        if len(raw) >= 2 or raw.isdigit():
            tokens.append(raw)
    return tokens


def _token_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return (len(a & b) / float(len(union))) if union else 0.0


def _resolve_thematic_source_id(
    raw_source_id: str,
    known_ids: Sequence[str],
) -> str | None:
    cleaned = (raw_source_id or "").strip().strip("[]").strip()
    if "|" in cleaned:
        cleaned = cleaned.split("|", 1)[0].strip()
    if cleaned in known_ids:
        return cleaned
    lowered = cleaned.lower()
    for kid in known_ids:
        if kid.lower() == lowered:
            return kid
    if len(known_ids) == 1:
        return known_ids[0]
    return None


def _snap_thematic_window(
    words: Sequence[WordTimestamp],
    raw_start: float,
    raw_end: float,
    *,
    source_dur: float,
    min_segment_sec: float,
    max_segment_sec: float,
    snap_window_sec: float,
    pause_boundary_sec: float,
    pre_roll_sec: float,
    post_roll_sec: float,
    post_roll_max_tail_sec: float,
    boundary_word_clearance_sec: float,
    rms_envelope: AudioRmsEnvelope | None,
) -> tuple[float, float, list[WordTimestamp]] | None:
    if not words or source_dur < min_segment_sec - 1e-3:
        return None
    if (words[-1].end - words[0].start) < min_segment_sec - 1e-3:
        return None

    if raw_end <= raw_start or raw_start > source_dur or raw_end <= 0.0:
        return None
    clamped_s = max(0.0, min(raw_start, source_dur))
    clamped_e = max(clamped_s + 0.2, min(raw_end, source_dur))

    snapped = snap_to_word_boundaries(
        words,
        clamped_s,
        clamped_e,
        min_duration_sec=min_segment_sec,
        max_duration_sec=max_segment_sec,
        snap_window_sec=snap_window_sec,
        pause_boundary_sec=pause_boundary_sec,
    )
    if snapped is not None:
        _, _, seg_words = snapped
        s_idx = _nearest_word_index(words, seg_words[0].start)
        e_idx = min(len(words) - 1, max(s_idx, _nearest_word_end_index(words, seg_words[-1].end)))
    else:
        s_idx = _nearest_word_index(words, clamped_s)
        e_idx = max(s_idx, _nearest_word_end_index(words, clamped_e))
        while e_idx + 1 < len(words) and (words[e_idx].end - words[s_idx].start) < min_segment_sec:
            if (words[e_idx + 1].end - words[s_idx].start) > max_segment_sec:
                break
            e_idx += 1
        while s_idx > 0 and (words[e_idx].end - words[s_idx].start) < min_segment_sec:
            if (words[e_idx].end - words[s_idx - 1].start) > max_segment_sec:
                break
            s_idx -= 1
        while e_idx > s_idx and (words[e_idx].end - words[s_idx].start) > max_segment_sec:
            e_idx -= 1

    padded_s, padded_e, _, _ = apply_pre_post_roll(
        words,
        s_idx,
        e_idx,
        pre_roll_sec=pre_roll_sec,
        post_roll_sec=post_roll_sec,
        post_roll_max_tail_sec=post_roll_max_tail_sec,
        boundary_word_clearance_sec=boundary_word_clearance_sec,
        max_duration_sec=max_segment_sec,
        media_duration_sec=source_dur,
        rms_envelope=rms_envelope,
    )
    final_s = round(max(0.0, padded_s), 3)
    final_e = round(min(source_dur, padded_e), 3)
    dur = final_e - final_s
    if dur < min_segment_sec - 1e-3 or dur > max_segment_sec + 1e-3 or final_e <= final_s:
        return None
    final_words = [
        w for w in words if w.end > final_s - 1e-6 and w.start < final_e + 1e-6
    ] or list(words[s_idx : e_idx + 1])
    return final_s, final_e, final_words


def _fallback_thematic_candidates(
    source_entries: Sequence[tuple[str, SourceAsset, TranscriptDocument, list[WordTimestamp], float]],
    topic_prompt: str,
    config: AppConfig,
    rms_map: Mapping[str, AudioRmsEnvelope],
) -> list[ThematicSegmentCandidate]:
    """Deterministic $0 TF-IDF / token-overlap retrieval across sources when LLM is unavailable."""
    th_cfg = config.thematic
    query_tokens = _extract_content_tokens(topic_prompt)
    query_set = set(query_tokens)
    query_bigrams = {
        (query_tokens[i], query_tokens[i + 1]) for i in range(len(query_tokens) - 1)
    }

    target_win = min(
        th_cfg.max_segment_sec,
        max(th_cfg.min_segment_sec, 0.5 * (th_cfg.min_segment_sec + th_cfg.max_segment_sec)),
    )
    stride = max(2.5, th_cfg.min_segment_sec * 0.45)

    raw_windows: list[dict[str, object]] = []
    for sid, _asset, _doc, words, source_dur in source_entries:
        if not words or source_dur < th_cfg.min_segment_sec - 1e-3:
            continue
        first_t = max(0.0, float(words[0].start))
        last_t = min(source_dur, float(words[-1].end))
        if last_t - first_t < th_cfg.min_segment_sec - 1e-3:
            continue

        starts: list[tuple[float, bool]] = []
        cursor = first_t
        while cursor + th_cfg.min_segment_sec <= last_t + 1e-6:
            starts.append((cursor, False))
            if cursor + target_win >= last_t - 1e-6:
                break
            cursor += stride
        tail_start = max(first_t, last_t - target_win)
        if not starts or (tail_start - starts[-1][0]) > 1.0:
            starts.append((tail_start, False))
        for w_idx, w in enumerate(words):
            if (last_t - float(w.start)) >= th_cfg.min_segment_sec - 1e-3 and _is_strong_start(
                words,
                w_idx,
                pause_boundary_sec=config.highlights.pause_boundary_sec,
            ):
                starts.append((float(w.start), True))

        rms_env = rms_map.get(sid)
        global_med = rms_env.global_median_db() if rms_env is not None else None
        for ws, is_aligned in starts:
            we = min(last_t, ws + target_win)
            if (we - ws) < th_cfg.min_segment_sec - 1e-3:
                ws = max(first_t, we - th_cfg.min_segment_sec)
            win_words = [w for w in words if w.end > ws and w.start < we]
            if not win_words:
                continue
            eff_ws = float(win_words[0].start) if (we - float(win_words[0].start)) >= th_cfg.min_segment_sec - 1e-3 else ws
            eff_we = min(last_t, max(we, eff_ws + th_cfg.min_segment_sec))
            win_words = [w for w in words if w.end > eff_ws and w.start < eff_we]
            if not win_words:
                continue
            win_text = " ".join(w.word for w in win_words)
            doc_tokens = _extract_content_tokens(win_text)
            if not doc_tokens:
                continue
            rms_bonus = 0.0
            if rms_env is not None and global_med is not None:
                pk = rms_env.peak_db(eff_ws, eff_we)
                if pk is not None:
                    rms_bonus = max(0.0, min(6.0, (pk - global_med) * 0.4))
            raw_windows.append(
                {
                    "source_id": sid,
                    "start_sec": round(eff_ws, 3),
                    "end_sec": round(eff_we, 3),
                    "doc_tokens": doc_tokens,
                    "win_words": win_words,
                    "rms_bonus": rms_bonus,
                    "aligned_bonus": 1.5 if (is_aligned or abs(eff_ws - float(win_words[0].start)) < 1e-3) else 0.0,
                }
            )

    if not raw_windows:
        return []

    n_docs = len(raw_windows)
    df: Counter[str] = Counter()
    for item in raw_windows:
        toks = item["doc_tokens"]
        assert isinstance(toks, list)
        for tok in set(toks):
            df[tok] += 1

    scored: list[tuple[float, float, int, dict[str, object]]] = []
    avg_len = max(12.0, sum(len(item["doc_tokens"]) for item in raw_windows) / float(max(1, n_docs)))
    for item in raw_windows:
        toks = item["doc_tokens"]
        assert isinstance(toks, list)
        tf = Counter(toks)
        denom = max(avg_len, float(len(toks)))
        tfidf_sum = 0.0
        matched_q: set[str] = set()
        for q_tok in query_set:
            freq = tf.get(q_tok, 0)
            if freq > 0:
                matched_q.add(q_tok)
                idf = math.log((1.0 + n_docs) / (1.0 + df.get(q_tok, 0))) + 1.0
                tfidf_sum += ((1.0 + math.log(freq)) / denom) * idf

        coverage = (len(matched_q) / float(len(query_set))) if query_set else 0.0
        doc_bigrams = {(toks[i], toks[i + 1]) for i in range(len(toks) - 1)}
        bigram_hits = len(query_bigrams & doc_bigrams)
        rms_bonus = float(item["rms_bonus"])
        aligned_bonus = 4.0 if float(item.get("aligned_bonus", 0.0)) > 0.0 else 0.0

        if matched_q:
            raw_score = (
                38.0
                + coverage * 35.0
                + tfidf_sum * 36.0
                + bigram_hits * 5.0
                + rms_bonus * 0.5
                + aligned_bonus
            )
            rel_score = min(99.5, raw_score)
            has_match = 1
        else:
            raw_score = 12.0 + min(12.0, len(set(toks)) * 0.6) + rms_bonus + aligned_bonus * 0.5
            rel_score = min(30.0, raw_score)
            has_match = 0

        scored.append((raw_score, round(rel_score, 2), has_match, item))

    scored.sort(key=lambda x: (x[2], x[0]), reverse=True)

    buckets: dict[str, list[tuple[float, float, int, dict[str, object]]]] = {}
    for row in scored:
        sid = str(row[3]["source_id"])
        buckets.setdefault(sid, []).append(row)

    ordered: list[tuple[float, float, int, dict[str, object]]] = []
    bucket_keys = sorted(buckets.keys(), key=lambda k: (buckets[k][0][2], buckets[k][0][0]), reverse=True)
    while any(buckets[k] for k in bucket_keys):
        for k in bucket_keys:
            if buckets[k]:
                ordered.append(buckets[k].pop(0))

    topic_words = [w for w in topic_prompt.strip().split() if w][:3]
    topic_short = " ".join(topic_words) if topic_words else "Topic"
    candidates: list[ThematicSegmentCandidate] = []
    for _, rel_score, has_match, item in ordered:
        win_words = item["win_words"]
        assert isinstance(win_words, list)
        snippet_tokens = [w.word.strip(".,!?;:\"'") for w in win_words[:4] if w.word.strip()]
        snippet = " ".join(snippet_tokens)[:28].strip() or topic_short
        chapter_label = snippet
        rationale = (
            f"TF-IDF keyword overlap match ({rel_score:.1f}/100) for '{topic_prompt}'."
            if has_match
            else f"Fallback thematic window ({rel_score:.1f}/100) for '{topic_prompt}'."
        )
        candidates.append(
            ThematicSegmentCandidate(
                source_id=str(item["source_id"]),
                start_sec=float(item["start_sec"]),
                end_sec=float(item["end_sec"]),
                chapter_label=chapter_label,
                relevance_score=rel_score,
                rationale=rationale,
            )
        )
    return candidates


def find_thematic_segments(
    manifest: JobManifest,
    source_transcripts: Mapping[str, TranscriptDocument] | TranscriptDocument,
    topic_prompt: str,
    config: AppConfig,
    llm_client: LlmClient | None = None,
    *,
    rms_envelopes: Mapping[str, AudioRmsEnvelope] | None = None,
) -> CompilationSpec:
    """Retrieve topic-guided thematic segments across 1..N sources via LLM or offline TF-IDF fallback."""
    cleaned_topic = (topic_prompt or "").strip()
    if not cleaned_topic:
        raise ValueError("Thematic compilation mode requires a non-empty `topic_prompt`.")

    th_cfg = config.thematic
    h_cfg = config.highlights
    active_llm = llm_client or LlmClient(config)

    if isinstance(source_transcripts, TranscriptDocument):
        default_sid = manifest.extra_sources[0].source_id if manifest.extra_sources else "src_01"
        raw_transcripts: dict[str, TranscriptDocument] = {default_sid: source_transcripts}
    else:
        raw_transcripts = dict(source_transcripts)

    asset_by_id: dict[str, SourceAsset] = {a.source_id: a for a in manifest.extra_sources}
    is_single_source = not manifest.extra_sources
    rms_map: dict[str, AudioRmsEnvelope] = dict(rms_envelopes) if rms_envelopes else {}

    source_entries: list[tuple[str, SourceAsset, TranscriptDocument, list[WordTimestamp], float]] = []
    source_lookup: dict[str, tuple[SourceAsset, TranscriptDocument, list[WordTimestamp], float]] = {}

    for sid, doc in raw_transcripts.items():
        words = doc.words or [w for seg in doc.segments for w in seg.words]
        if not words:
            continue

        asset = asset_by_id.get(sid)
        if asset is None:
            asset = SourceAsset(
                source_id=sid,
                url=manifest.source_url,
                local_path=manifest.source_path if (is_single_source and manifest.source_path.is_file()) else None,
                title=manifest.source_path.stem if manifest.source_path else manifest.job_id,
                creator_name=manifest.creator_name if is_single_source else None,
                duration_sec=manifest.vod_duration_sec if is_single_source else None,
                audio_source_path=manifest.audio_source_path if is_single_source else None,
                transcript_path=manifest.transcript_path if is_single_source else None,
            )

        rms_env = rms_map.get(sid)
        if rms_env is None and h_cfg.enable_audio_rms_scoring:
            audio_candidates: list[Path | None] = [
                asset.local_path,
                asset.audio_source_path,
                doc.audio_path,
            ]
            if is_single_source:
                audio_candidates.extend([manifest.source_path, manifest.audio_source_path, manifest.vocals_path])
            for audio_p in audio_candidates:
                if audio_p is not None and audio_p.is_file():
                    rms_env = extract_audio_rms_envelope(audio_p, hop_sec=h_cfg.rms_hop_sec)
                    if rms_env is not None:
                        rms_map[sid] = rms_env
                        break

        if asset.duration_sec is not None and asset.duration_sec > 0.0:
            source_dur = float(asset.duration_sec)
        elif rms_env is not None and rms_env.duration_sec > 0.0:
            source_dur = float(rms_env.duration_sec)
        else:
            source_dur = float(words[-1].end)

        source_entries.append((sid, asset, doc, list(words), source_dur))
        source_lookup[sid] = (asset, doc, list(words), source_dur)

    default_title = f"{cleaned_topic[:56]} Compilation"
    default_hook = cleaned_topic[:44]
    if not source_entries:
        return CompilationSpec(
            compilation_id=f"{manifest.job_id}_thematic",
            mode="thematic_compilation",
            title=default_title,
            hook_text=default_hook,
            topic_prompt=cleaned_topic,
            segments=[],
            total_duration_sec=0.0,
        )

    known_ids = [sid for sid, *_ in source_entries]
    llm_title: str | None = None
    llm_hook: str | None = None
    candidate_list: list[ThematicSegmentCandidate] = []
    used_llm = False

    if active_llm.is_available():
        source_blocks: list[str] = []
        for sid, asset, doc, _, source_dur in source_entries:
            creator_disp = (
                asset.creator_name
                or (manifest.creator_name if is_single_source else None)
                or asset.title
                or sid
            )
            tag = f"{sid} | {creator_disp}"
            compact = serialize_compact_transcript(
                doc,
                rms_envelope=rms_map.get(sid),
                source_tag=tag,
            )
            wrapped_meta = wrap_untrusted_data(
                "untrusted_source_metadata",
                f"creator={creator_disp}, title={asset.title or sid}, duration={source_dur:.1f}s",
                max_chars=300,
            )
            wrapped_compact = wrap_untrusted_data("untrusted_transcript", compact)
            source_blocks.append(
                f"### SOURCE {sid}\n{wrapped_meta}\n{wrapped_compact}"
            )

        dedupe_line = (
            "- Deduplicate overlapping arguments/points across sources so each selected segment adds a distinct angle.\n"
            if th_cfg.dedupe_semantic_points
            else ""
        )
        wrapped_topic = wrap_untrusted_data("untrusted_topic", cleaned_topic, max_chars=500)
        prompt = (
            "Select an ordered narrative playlist of thematic video segments matching this compilation topic.\n"
            f"TOPIC_PROMPT:\n{wrapped_topic}\n"
            "Constraints:\n"
            f"- Each segment duration MUST be between {th_cfg.min_segment_sec:.1f}s and {th_cfg.max_segment_sec:.1f}s.\n"
            f"- Return at most {th_cfg.max_segments} segments with total duration <= {th_cfg.max_total_duration_sec:.1f}s.\n"
            f"{dedupe_line}"
            "- Return numeric SECONDS for `start_sec` and `end_sec`, exact `source_id` (e.g. `src_01`), "
            "concise `chapter_label` (e.g. `Teori #1: POV Interior`), `relevance_score` (0-100), and `rationale`.\n"
            "- Order segments to build a cohesive essay/compilation flow.\n\n"
            "COMPACT_TRANSCRIPTS:\n"
            + "\n\n".join(source_blocks)
        )
        try:
            resp = active_llm.generate_json(
                prompt,
                ThematicCompilationResponse,
                system_instruction=build_hardened_system_instruction(
                    "You are a senior documentary/short-form compilation editor returning strict JSON."
                ),
            )
            if resp.title and resp.title.strip():
                llm_title = resp.title.strip()
            if resp.hook_text and resp.hook_text.strip():
                llm_hook = resp.hook_text.strip()
            candidate_list = list(resp.segments)
            used_llm = bool(candidate_list)
        except Exception as exc:
            logger.warning(
                "[Thematic] LLM topic retrieval failed (%s); falling back to TF-IDF token overlap.",
                exc,
            )

    def _sanitize_candidates(
        raw_cands: Sequence[ThematicSegmentCandidate],
    ) -> list[CompilationSegment]:
        accepted: list[CompilationSegment] = []
        accepted_text_tokens: list[set[str]] = []
        accepted_label_tokens: list[set[str]] = []
        accepted_intervals_by_src: dict[str, list[tuple[float, float]]] = {}
        running_dur = 0.0

        for cand in raw_cands:
            if len(accepted) >= th_cfg.max_segments:
                break
            sid = _resolve_thematic_source_id(cand.source_id, known_ids)
            if sid is None or sid not in source_lookup:
                continue
            asset, _doc, words, source_dur = source_lookup[sid]
            if float(cand.start_sec) >= source_dur - 0.5:
                continue

            snapped = _snap_thematic_window(
                words,
                float(cand.start_sec),
                float(cand.end_sec),
                source_dur=source_dur,
                min_segment_sec=th_cfg.min_segment_sec,
                max_segment_sec=th_cfg.max_segment_sec,
                snap_window_sec=h_cfg.snap_window_sec,
                pause_boundary_sec=h_cfg.pause_boundary_sec,
                pre_roll_sec=h_cfg.pre_roll_sec,
                post_roll_sec=h_cfg.post_roll_sec,
                post_roll_max_tail_sec=h_cfg.post_roll_max_tail_sec,
                boundary_word_clearance_sec=h_cfg.boundary_word_clearance_sec,
                rms_envelope=rms_map.get(sid),
            )
            if snapped is None:
                continue
            s_sec, e_sec, seg_words = snapped
            seg_dur = round(e_sec - s_sec, 3)

            if accepted and (running_dur + seg_dur) > th_cfg.max_total_duration_sec + 1e-6:
                continue
            if not accepted and seg_dur > th_cfg.max_total_duration_sec + 1e-6:
                continue

            overlaps_same_source = False
            for prev_s, prev_e in accepted_intervals_by_src.get(sid, []):
                ov = max(0.0, min(e_sec, prev_e) - max(s_sec, prev_s))
                min_len = max(0.1, min(seg_dur, prev_e - prev_s))
                if (ov / min_len) > 0.35:
                    overlaps_same_source = True
                    break
            if overlaps_same_source:
                continue

            seg_text = " ".join(w.word for w in seg_words)
            text_toks = set(_extract_content_tokens(seg_text))
            raw_label = cand.chapter_label.strip()
            label_core = _CHAPTER_PREFIX_RE.sub("", raw_label).strip()
            label_toks = set(_extract_content_tokens(label_core))

            if th_cfg.dedupe_semantic_points:
                is_dup = False
                for prev_txt_toks, prev_lbl_toks in zip(accepted_text_tokens, accepted_label_tokens):
                    if len(text_toks) >= 4 and len(prev_txt_toks) >= 4:
                        if _token_jaccard(text_toks, prev_txt_toks) >= 0.65:
                            is_dup = True
                            break
                    if len(label_toks) >= 3 and len(prev_lbl_toks) >= 3:
                        if _token_jaccard(label_toks, prev_lbl_toks) >= 0.75:
                            is_dup = True
                            break
                if is_dup:
                    continue

            idx = len(accepted) + 1
            if not raw_label:
                preview = " ".join(w.word.strip(".,!?;:\"'") for w in seg_words[:4] if w.word.strip())
                raw_label = f"Part #{idx}: {preview[:28].strip() or cleaned_topic[:24]}"
            elif not used_llm and "#" not in raw_label:
                raw_label = f"Part #{idx}: {raw_label}"

            raw_creator = asset.creator_name or (manifest.creator_name if is_single_source else None)
            creator_credit = _format_creator_credit(raw_creator)

            clip_src: Path | None = None
            if asset.local_path is not None:
                clip_src = asset.local_path
            elif is_single_source and manifest.source_path.is_file():
                clip_src = manifest.source_path

            same_root_src = clip_src is not None and clip_src == manifest.source_path
            vocals_p = (
                manifest.vocals_path
                if (is_single_source and same_root_src and manifest.vocals_path and manifest.vocals_path.is_file())
                else None
            )
            accomp_p = (
                manifest.accompaniment_path
                if (
                    is_single_source
                    and same_root_src
                    and manifest.accompaniment_path
                    and manifest.accompaniment_path.is_file()
                )
                else None
            )
            tr_p = asset.transcript_path or (manifest.transcript_path if is_single_source else None)

            accepted.append(
                CompilationSegment(
                    segment_id=f"seg_{idx:03d}",
                    source_id=sid,
                    start_sec=s_sec,
                    end_sec=e_sec,
                    clip_source_path=clip_src,
                    vocals_path=vocals_p,
                    accompaniment_path=accomp_p,
                    transcript_path=tr_p,
                    chapter_label=raw_label,
                    creator_credit=creator_credit,
                    relevance_score=round(max(0.0, min(100.0, float(cand.relevance_score))), 2),
                    rationale=cand.rationale.strip() if cand.rationale and cand.rationale.strip() else None,
                )
            )
            accepted_text_tokens.append(text_toks)
            accepted_label_tokens.append(label_toks)
            accepted_intervals_by_src.setdefault(sid, []).append((s_sec, e_sec))
            running_dur += seg_dur

        return accepted

    segments = _sanitize_candidates(candidate_list) if candidate_list else []
    if not segments:
        if used_llm:
            logger.warning(
                "[Thematic] LLM returned 0 valid segments after snapping/bounds checks; "
                "falling back to TF-IDF token overlap."
            )
            used_llm = False
            llm_title = None
            llm_hook = None
        fb_cands = _fallback_thematic_candidates(source_entries, cleaned_topic, config, rms_map)
        segments = _sanitize_candidates(fb_cands)

    total_dur = round(sum(seg.end_sec - seg.start_sec for seg in segments), 3)
    return CompilationSpec(
        compilation_id=f"{manifest.job_id}_thematic",
        mode="thematic_compilation",
        title=llm_title or default_title,
        hook_text=llm_hook or default_hook,
        topic_prompt=cleaned_topic,
        segments=segments,
        total_duration_sec=total_dur,
    )

