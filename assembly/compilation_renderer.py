"""Native FFmpeg + pysubs2 compilation renderer for supercut & thematic reels (RFC-005)."""

from __future__ import annotations

import argparse
import logging
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from assembly.captions import (
    AssemblySubprocessError,
    CaptionRenderer,
    TimelineSubSpan,
    _build_ass_filter,
    _escape_ass_word,
    _group_relative_words_into_chunks,
    _quantize_cs_ms,
    _resolve_clip_layout,
    compute_chapter_badge_layout,
    compute_counter_badge_layout,
    compute_creator_credit_layout,
    format_active_word_ass_text,
    format_creator_credit_text,
    format_hook_title_ass_text,
    get_speaker_colors,
    normalize_transcript_words,
    parse_hex_rgb,
    wrap_hook_title_lines,
)
from schemas import (
    AppConfig,
    AudioPolishConfig,
    ClipAudioStats,
    ClipSpec,
    ClipTracking,
    CompilationSegment,
    CompilationSpec,
    CropBox,
    CropMode,
    FrameTracking,
    JobManifest,
    SplitScreenLayout,
    TrackingDocument,
    TranscriptDocument,
    WordTimestamp,
)

logger = logging.getLogger("omniclips.assembly.compilation_renderer")

_DEFAULT_MAX_SINGLE_COMMAND_SEGMENTS = 12
_DEFAULT_MAX_COMMAND_CHARS = 7000


@dataclass(frozen=True, slots=True)
class CompilationTimelineEntry:
    """Resolved source media, framing geometry, and compilation timeline offsets for one segment."""

    index: int
    segment: CompilationSegment
    video_path: Path
    vocals_path: Path | None
    accompaniment_path: Path | None
    out_start_sec: float
    out_end_sec: float
    left_pad_sec: float
    right_pad_sec: float
    use_xfade_after: bool
    censor_spans_out: tuple[tuple[float, float], ...]
    hit_start_index: int
    hit_end_index: int
    crop_mode: CropMode
    facecam_ratio: float
    split_layout: SplitScreenLayout | None
    primary_crop: CropBox | None
    facecam_only_crop: CropBox | None
    frames: tuple[FrameTracking, ...]


def _merge_intervals(spans: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    valid = [(round(float(s), 3), round(float(e), 3)) for s, e in spans if e > s + 1e-3]
    if not valid:
        return []
    valid.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [valid[0]]
    for s, e in valid[1:]:
        if s <= merged[-1][1] + 0.02:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def build_censor_bleep_filter(
    input_pad: str,
    censor_spans_out: Sequence[tuple[float, float]],
    total_duration_sec: float,
    *,
    sample_rate: int = 48000,
    bleep_freq_hz: int = 1000,
    bleep_gain_db: float = -16.0,
    out_pad: str = "[ableeped]",
    tag: str = "",
) -> tuple[str, str]:
    """Build FFmpeg filtergraph expression replacing `censor_spans_out` with a gated sine bleep."""
    merged = _merge_intervals(censor_spans_out)
    if not merged or total_duration_sec <= 0.0:
        return "", input_pad

    enable_expr = "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in merged)
    muted_pad = f"[amuted{tag}]"
    bleep_pad = f"[bleep{tag}]"
    chain = (
        f"{input_pad}volume=0:enable='{enable_expr}'{muted_pad};"
        f"sine=frequency={int(bleep_freq_hz)}:sample_rate={int(sample_rate)}:"
        f"duration={total_duration_sec:.3f},"
        f"aformat=sample_fmts=fltp:sample_rates={int(sample_rate)}:channel_layouts=stereo,"
        f"volume={float(bleep_gain_db):.1f}dB,"
        f"volume=0:enable='not({enable_expr})'{bleep_pad};"
        f"{muted_pad}{bleep_pad}amix=inputs=2:duration=first:normalize=0:dropout_transition=0{out_pad}"
    )
    return chain, out_pad


def build_per_segment_loudnorm_filter(
    stats: dict[str, Any],
    audio_cfg: AudioPolishConfig,
) -> str:
    """Build linear two-pass EBU R128 per-segment normalization filtergraph expression."""
    in_i = float(stats["input_i"])
    in_tp = float(stats["input_tp"])
    in_lra = float(stats["input_lra"])
    in_thresh = float(stats["input_thresh"])
    offset = float(stats["target_offset"])
    return (
        "loudnorm="
        f"I={audio_cfg.target_lufs:.1f}:TP={audio_cfg.true_peak_dbtp:.1f}:"
        f"LRA={audio_cfg.loudness_range_lu:.1f}:"
        f"measured_I={in_i:.2f}:"
        f"measured_TP={in_tp:.2f}:"
        f"measured_LRA={in_lra:.2f}:"
        f"measured_thresh={in_thresh:.2f}:"
        f"offset={offset:.2f}:linear=true,"
        f"aresample={audio_cfg.sample_rate}"
    )


def _resolve_segment_stems(
    seg: CompilationSegment,
    manifest: JobManifest,
    active_video: Path,
    *,
    require_existing: bool = True,
) -> tuple[Path | None, Path | None]:
    same_root_source = (
        seg.clip_source_path is None
        or seg.clip_source_path == manifest.source_path
    )
    raw_vocals = (
        seg.vocals_path
        if seg.vocals_path is not None
        else (manifest.vocals_path if same_root_source else None)
    )
    raw_accomp = (
        seg.accompaniment_path
        if seg.accompaniment_path is not None
        else (manifest.accompaniment_path if same_root_source else None)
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


def _resolve_segment_geometry(
    seg: CompilationSegment,
    clip_tracking: ClipTracking | None,
    tracking_doc: TrackingDocument | None,
    *,
    default_facecam_ratio: float,
    crop_mode_override: CropMode | None,
) -> tuple[
    CropMode,
    float,
    SplitScreenLayout | None,
    CropBox | None,
    CropBox | None,
    tuple[FrameTracking, ...],
]:
    if crop_mode_override == "blurred_bg":
        return "blurred_bg", default_facecam_ratio, None, None, None, ()

    proxy_clip = ClipSpec(
        clip_id=seg.segment_id,
        start_sec=seg.start_sec,
        end_sec=seg.end_sec,
        title=seg.chapter_label or seg.segment_id,
        crop_mode=crop_mode_override or (clip_tracking.crop_mode if clip_tracking else "vertical_9_16"),
    )

    if clip_tracking is not None:
        eff_tracking = clip_tracking
        if crop_mode_override is not None and clip_tracking.crop_mode != crop_mode_override:
            eff_tracking = clip_tracking.model_copy(
                update={"crop_mode": crop_mode_override, "layout_segments": []}
            )
        mode, split_l, prim_c, fc_only_c, ratio = _resolve_clip_layout(
            proxy_clip,
            eff_tracking,
            default_facecam_ratio=default_facecam_ratio,
        )
        if crop_mode_override is not None:
            mode = crop_mode_override
        return (
            mode,
            float(ratio),
            split_l,
            prim_c,
            fc_only_c,
            tuple(eff_tracking.frames),
        )

    if tracking_doc is not None and tracking_doc.clips:
        src_matches = segment.clip_source_path is None or segment.clip_source_path == tracking_doc.source_path
        if src_matches:
            for peer in tracking_doc.clips:
                if peer.frames:
                    mode, split_l, prim_c, fc_only_c, ratio = _resolve_clip_layout(
                        proxy_clip,
                        peer,
                        default_facecam_ratio=default_facecam_ratio,
                    )
                    if crop_mode_override is not None:
                        mode = crop_mode_override
                    return mode, float(ratio), split_l, prim_c, fc_only_c, ()

    fallback_mode: CropMode = crop_mode_override or "vertical_9_16"
    return fallback_mode, default_facecam_ratio, None, None, None, ()


class CompilationRenderer:
    """Native Python + FFmpeg + pysubs2 renderer for RFC-005 compilation reels (zero Node/editly)."""

    def __init__(
        self,
        config: AppConfig,
        *,
        pysubs2_module: Any = None,
        max_single_command_segments: int = _DEFAULT_MAX_SINGLE_COMMAND_SEGMENTS,
        max_command_chars: int = _DEFAULT_MAX_COMMAND_CHARS,
    ) -> None:
        self.config = config
        self._caption_renderer = CaptionRenderer(config, pysubs2_module=pysubs2_module)
        self._max_single_command_segments = max(1, int(max_single_command_segments))
        self._max_command_chars = max(1000, int(max_command_chars))

    def _resolve_crossfade_sec(self, compilation: CompilationSpec) -> float:
        if compilation.mode == "thematic_compilation":
            return max(0.0, float(self.config.thematic.crossfade_ms) / 1000.0)
        ms = int(self.config.assembly.audio.jump_cut_crossfade_ms)
        if ms <= 0:
            return 0.0
        return max(0.015, min(0.025, ms / 1000.0))

    def build_timeline(
        self,
        manifest: JobManifest,
        compilation: CompilationSpec,
        tracking_doc: TrackingDocument | None = None,
        *,
        crop_mode_override: CropMode | None = None,
        require_existing_stems: bool = True,
    ) -> list[CompilationTimelineEntry]:
        """Compute compilation-relative offsets, audio crossfade pads, and geometry per segment."""
        if not compilation.segments:
            return []

        tracking_map = {c.clip_id: c for c in tracking_doc.clips} if tracking_doc else {}
        default_fc_ratio = self.config.vision.calibration.facecam_ratio
        xf_sec = self._resolve_crossfade_sec(compilation)

        durs = [max(0.05, float(seg.end_sec) - float(seg.start_sec)) for seg in compilation.segments]
        n = len(compilation.segments)
        left_pads = [0.0] * n
        right_pads = [0.0] * n
        use_xf_after = [False] * n
        out_cursor = 0.0
        entries: list[CompilationTimelineEntry] = []

        for idx in range(n - 1):
            if xf_sec > 0.0 and durs[idx] > 2.0 * xf_sec and durs[idx + 1] > 2.0 * xf_sec:
                next_start = float(compilation.segments[idx + 1].start_sec)
                half = 0.5 * xf_sec
                l_pad = min(half, max(0.0, next_start))
                r_pad = xf_sec - l_pad
                use_xf_after[idx] = True
                right_pads[idx] = round(r_pad, 4)
                left_pads[idx + 1] = round(l_pad, 4)

        hit_cursor = 1
        for idx, seg in enumerate(compilation.segments):
            seg_dur = durs[idx]
            out_s = round(out_cursor, 4)
            out_e = round(out_s + seg_dur, 4)
            out_cursor = out_e

            active_video = seg.clip_source_path if seg.clip_source_path is not None else manifest.source_path
            vocals_p, accomp_p = _resolve_segment_stems(
                seg,
                manifest,
                active_video,
                require_existing=require_existing_stems,
            )

            censor_out: list[tuple[float, float]] = []
            for sp in seg.censor_spans:
                cs = max(float(seg.start_sec), float(sp.start_sec))
                ce = min(float(seg.end_sec), float(sp.end_sec))
                if ce > cs + 1e-3:
                    censor_out.append(
                        (
                            round(out_s + (cs - float(seg.start_sec)), 3),
                            round(out_s + (ce - float(seg.start_sec)), 3),
                        )
                    )

            seg_hits = max(1, int(seg.hit_count))
            hit_start = hit_cursor
            hit_end = hit_cursor + seg_hits - 1
            hit_cursor = hit_end + 1

            c_mode, fc_ratio, split_l, prim_c, fc_only_c, frames = _resolve_segment_geometry(
                seg,
                tracking_map.get(seg.segment_id),
                tracking_doc,
                default_facecam_ratio=default_fc_ratio,
                crop_mode_override=crop_mode_override,
            )

            entries.append(
                CompilationTimelineEntry(
                    index=idx,
                    segment=seg,
                    video_path=active_video,
                    vocals_path=vocals_p,
                    accompaniment_path=accomp_p,
                    out_start_sec=out_s,
                    out_end_sec=out_e,
                    left_pad_sec=left_pads[idx],
                    right_pad_sec=right_pads[idx],
                    use_xfade_after=use_xf_after[idx],
                    censor_spans_out=tuple(censor_out),
                    hit_start_index=hit_start,
                    hit_end_index=hit_end,
                    crop_mode=c_mode,
                    facecam_ratio=fc_ratio,
                    split_layout=split_l,
                    primary_crop=prim_c,
                    facecam_only_crop=fc_only_c,
                    frames=frames,
                )
            )

        return entries

    def _load_segment_words(
        self,
        seg: CompilationSegment,
        fallback_words: Sequence[WordTimestamp],
        transcript_cache: dict[Path, list[WordTimestamp]],
        overrides_path: str | Path | None,
    ) -> list[WordTimestamp]:
        pool: Sequence[WordTimestamp] = fallback_words
        if seg.transcript_path is not None and seg.transcript_path.is_file():
            cached = transcript_cache.get(seg.transcript_path)
            if cached is None:
                try:
                    doc = TranscriptDocument.load(seg.transcript_path)
                    raw_words = doc.words or [w for s in doc.segments for w in s.words]
                    if overrides_path and raw_words:
                        norm = normalize_transcript_words(
                            [w.model_dump() for w in raw_words],
                            str(overrides_path),
                        )
                        raw_words = [WordTimestamp.model_validate(item) for item in norm]
                    cached = list(raw_words)
                except Exception as exc:
                    logger.warning(
                        "[Stage 4] Failed loading segment transcript '%s': %s",
                        seg.transcript_path,
                        exc,
                    )
                    cached = []
                transcript_cache[seg.transcript_path] = cached
            if cached:
                pool = cached
        return list(pool)

    def generate_compilation_subtitles(
        self,
        manifest: JobManifest,
        compilation: CompilationSpec,
        transcript: TranscriptDocument | None,
        output_ass: Path,
        *,
        tracking_doc: TrackingDocument | None = None,
        timeline: Sequence[CompilationTimelineEntry] | None = None,
        hook_text: str | None = None,
        crop_mode_override: CropMode | None = None,
        overrides_path: str | Path | None = None,
    ) -> Path:
        """Generate unified `.ass` with Layer=0 captions, Layer=1 HookTitle, and Layer=2 CounterBadge."""
        pysubs2 = self._caption_renderer._load_pysubs2()
        cap_cfg = self.config.assembly.captions
        sc_cfg = self.config.supercut
        entries = list(
            timeline
            if timeline is not None
            else self.build_timeline(
                manifest,
                compilation,
                tracking_doc,
                crop_mode_override=crop_mode_override,
                require_existing_stems=False,
            )
        )

        subs = pysubs2.SSAFile()
        subs.info["PlayResX"] = "1080"
        subs.info["PlayResY"] = "1920"
        subs.info["WrapStyle"] = "0"

        effective_overrides = (
            self.config.audio.vocab_overrides_path if overrides_path is None else overrides_path
        )
        fallback_words: list[WordTimestamp] = []
        if transcript is not None:
            raw_fb = transcript.words or [w for s in transcript.segments for w in s.words]
            if effective_overrides and raw_fb:
                norm_fb = normalize_transcript_words(
                    [w.model_dump() for w in raw_fb],
                    str(effective_overrides),
                )
                raw_fb = [WordTimestamp.model_validate(item) for item in norm_fb]
            fallback_words = list(raw_fb)

        transcript_cache: dict[Path, list[WordTimestamp]] = {}
        remapped_words: list[WordTimestamp] = []
        group_keys: list[tuple[int, CropMode, float, tuple[int, int, int, int]]] = []

        for entry in entries:
            seg = entry.segment
            seg_words = self._load_segment_words(
                seg, fallback_words, transcript_cache, effective_overrides
            )
            align, marginv, marginl, marginr = self._caption_renderer._compute_safe_zone_layout(
                pysubs2,
                crop_mode=entry.crop_mode,
                facecam_ratio=entry.facecam_ratio,
            )
            layout_tuple = (int(align), int(marginv), int(marginl), int(marginr))
            seg_dur = entry.out_end_sec - entry.out_start_sec
            for word in seg_words:
                if word.end <= seg.start_sec + 1e-4 or word.start >= seg.end_sec - 1e-4:
                    continue
                rel_s = max(0.0, float(word.start) - float(seg.start_sec))
                rel_e = max(rel_s, min(seg_dur, float(word.end) - float(seg.start_sec)))
                out_s = round(entry.out_start_sec + rel_s, 3)
                out_e = round(max(out_s, min(entry.out_end_sec, entry.out_start_sec + rel_e)), 3)
                remapped_words.append(word.model_copy(update={"start": out_s, "end": out_e}))
                group_keys.append((entry.index, entry.crop_mode, entry.facecam_ratio, layout_tuple))

        grouped_chunks = _group_relative_words_into_chunks(
            remapped_words,
            group_keys=group_keys,
            max_words_per_chunk=cap_cfg.max_words_per_chunk,
            max_chars_per_chunk=cap_cfg.max_chars_per_chunk,
            pause_split_sec=cap_cfg.pause_split_sec,
            balance_orphans=cap_cfg.balance_orphans,
        )

        total_out_sec = entries[-1].out_end_sec if entries else compilation.total_duration_sec
        clip_end_ms = max(10, _quantize_cs_ms(total_out_sec))
        min_word_ms = max(10, _quantize_cs_ms(cap_cfg.min_word_display_sec))

        distinct_layouts = {g_key[3] for _, g_key in grouped_chunks}
        multi_style = len(distinct_layouts) > 1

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
                    fontname=self._caption_renderer.font_name,
                    fontsize=self._caption_renderer.font_size,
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
        resolved_hook: str | None = None
        if hook_cfg.enabled:
            if hook_text and hook_text.strip():
                resolved_hook = hook_text.strip()
            elif compilation.hook_text and compilation.hook_text.strip():
                resolved_hook = compilation.hook_text.strip()
            elif compilation.title and compilation.title.strip():
                resolved_hook = compilation.title.strip()

        hook_mv_for_counter: int | None = None
        hook_box_h_for_counter = 0
        if resolved_hook:
            wrapped_lines = wrap_hook_title_lines(
                resolved_hook,
                max_chars_per_line=hook_cfg.max_chars_per_line,
                max_lines=hook_cfg.max_lines,
            )
            if wrapped_lines:
                opening_mode = entries[0].crop_mode if entries else "vertical_9_16"
                opening_fc_ratio = (
                    entries[0].facecam_ratio
                    if entries
                    else self.config.vision.calibration.facecam_ratio
                )
                hook_align, hook_mv, hook_ml, hook_mr = (
                    self._caption_renderer._compute_hook_title_layout(
                        pysubs2,
                        crop_mode=opening_mode,
                        facecam_ratio=opening_fc_ratio,
                        num_lines=len(wrapped_lines),
                    )
                )
                hook_mv_for_counter = int(hook_mv)
                hook_box_h_for_counter = self._caption_renderer._estimate_hook_box_height(
                    len(wrapped_lines),
                    hook_cfg.font_size,
                    hook_cfg.box_style,
                )
                hook_font = hook_cfg.font_name or self._caption_renderer.font_name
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
                hook_dur_sec = min(float(hook_cfg.duration_sec), 2.8)
                hook_end_ms = max(10, min(_quantize_cs_ms(hook_dur_sec), clip_end_ms))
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

        if compilation.mode == "supercut_keywords" and sc_cfg.show_counter and entries:
            counter_font_size = 54.0
            c_align, c_mv, c_ml, c_mr = compute_counter_badge_layout(
                pysubs2,
                cap_cfg=cap_cfg,
                hook_marginv=hook_mv_for_counter,
                hook_box_height=hook_box_h_for_counter,
                counter_font_size=counter_font_size,
            )
            subs.styles["CounterBadge"] = pysubs2.SSAStyle(
                fontname=self._caption_renderer.font_name,
                fontsize=counter_font_size,
                primarycolor=pysubs2.Color(255, 230, 0, 0),
                outlinecolor=pysubs2.Color(15, 15, 20, 32),
                backcolor=pysubs2.Color(0, 0, 0, 96),
                bold=True,
                borderstyle=3,
                outline=12.0,
                shadow=0.0,
                alignment=c_align,
                marginl=c_ml,
                marginr=c_mr,
                marginv=c_mv,
            )

            total_hits = entries[-1].hit_end_index
            raw_counter_events: list[tuple[int, int, str]] = []
            for entry in entries:
                seg_s_ms = _quantize_cs_ms(entry.out_start_sec)
                seg_e_ms = min(clip_end_ms, _quantize_cs_ms(entry.out_end_sec))
                if seg_e_ms <= seg_s_ms:
                    continue
                n_hits_in_seg = (entry.hit_end_index - entry.hit_start_index) + 1
                if n_hits_in_seg > 1 and len(entry.censor_spans_out) >= n_hits_in_seg:
                    sub_starts = [seg_s_ms] + [
                        max(seg_s_ms + 10, _quantize_cs_ms(sp[0]))
                        for sp in entry.censor_spans_out[1:n_hits_in_seg]
                    ]
                    sub_starts.append(seg_e_ms)
                    for offset in range(n_hits_in_seg):
                        st_ms = sub_starts[offset]
                        en_ms = sub_starts[offset + 1]
                        if en_ms <= st_ms:
                            continue
                        hit_num = entry.hit_start_index + offset
                        fmt = str(sc_cfg.counter_format or "#{index}")
                        label = fmt.replace("{index}", str(hit_num)).replace("{total}", str(total_hits))
                        raw_counter_events.append((st_ms, en_ms, _escape_ass_word(label)))
                else:
                    hit_num = entry.hit_start_index
                    fmt = str(sc_cfg.counter_format or "#{index}")
                    label = fmt.replace("{index}", str(hit_num)).replace("{total}", str(total_hits))
                    raw_counter_events.append((seg_s_ms, seg_e_ms, _escape_ass_word(label)))

            raw_counter_events.sort(key=lambda item: (item[0], item[1]))
            clamped_counters: list[tuple[int, int, str]] = []
            for st_ms, en_ms, lbl in raw_counter_events:
                if clamped_counters:
                    p_s, p_e, p_lbl = clamped_counters[-1]
                    if st_ms <= p_s:
                        st_ms = p_s + 10
                    if p_e > st_ms:
                        clamped_counters[-1] = (p_s, st_ms, p_lbl)
                    en_ms = max(st_ms + 10, en_ms)
                if en_ms > st_ms:
                    clamped_counters.append((st_ms, en_ms, lbl))

            for st_ms, en_ms, lbl in clamped_counters:
                subs.append(
                    pysubs2.SSAEvent(
                        start=st_ms,
                        end=en_ms,
                        text=lbl,
                        style="CounterBadge",
                        layer=2,
                    )
                )

        if compilation.mode == "thematic_compilation" and entries:
            th_cfg = self.config.thematic
            asset_creator_by_id = {
                a.source_id: a.creator_name
                for a in manifest.extra_sources
                if a.creator_name and a.creator_name.strip()
            }

            if th_cfg.show_chapter_badges:
                ch_font_size = 42.0
                ch_align, ch_mv, ch_ml, ch_mr = compute_chapter_badge_layout(
                    pysubs2,
                    cap_cfg=cap_cfg,
                    hook_marginv=hook_mv_for_counter,
                    hook_box_height=hook_box_h_for_counter,
                    chapter_font_size=ch_font_size,
                )
                subs.styles["ChapterBadge"] = pysubs2.SSAStyle(
                    fontname=self._caption_renderer.font_name,
                    fontsize=ch_font_size,
                    primarycolor=pysubs2.Color(255, 255, 255, 0),
                    outlinecolor=pysubs2.Color(15, 20, 35, 32),
                    backcolor=pysubs2.Color(0, 0, 0, 96),
                    bold=True,
                    borderstyle=3,
                    outline=10.0,
                    shadow=0.0,
                    alignment=ch_align,
                    marginl=ch_ml,
                    marginr=ch_mr,
                    marginv=ch_mv,
                )
                raw_chapters: list[tuple[int, int, str]] = []
                for entry in entries:
                    raw_lbl = (entry.segment.chapter_label or "").strip()
                    if not raw_lbl:
                        continue
                    lines = wrap_hook_title_lines(raw_lbl, max_chars_per_line=28, max_lines=2)
                    if not lines:
                        continue
                    ch_text = r"\N".join(_escape_ass_word(line) for line in lines)
                    seg_s_ms = _quantize_cs_ms(entry.out_start_sec)
                    seg_e_ms = min(clip_end_ms, _quantize_cs_ms(entry.out_end_sec))
                    if seg_e_ms > seg_s_ms:
                        raw_chapters.append((seg_s_ms, seg_e_ms, ch_text))

                raw_chapters.sort(key=lambda item: (item[0], item[1]))
                clamped_chapters: list[tuple[int, int, str]] = []
                for st_ms, en_ms, txt in raw_chapters:
                    if clamped_chapters:
                        p_s, p_e, p_txt = clamped_chapters[-1]
                        if st_ms <= p_s:
                            st_ms = p_s + 10
                        if p_e > st_ms:
                            clamped_chapters[-1] = (p_s, st_ms, p_txt)
                        en_ms = max(st_ms + 10, en_ms)
                    if en_ms > st_ms:
                        clamped_chapters.append((st_ms, en_ms, txt))
                for st_ms, en_ms, txt in clamped_chapters:
                    subs.append(
                        pysubs2.SSAEvent(
                            start=st_ms,
                            end=en_ms,
                            text=txt,
                            style="ChapterBadge",
                            layer=2,
                        )
                    )

            if th_cfg.show_creator_credit:
                resolved_credits: list[tuple[CompilationTimelineEntry, str]] = []
                unique_creator_keys: set[str] = set()
                for entry in entries:
                    raw_c = entry.segment.creator_credit
                    if not raw_c and entry.segment.source_id:
                        raw_c = asset_creator_by_id.get(entry.segment.source_id)
                    formatted_c = format_creator_credit_text(raw_c)
                    if formatted_c:
                        unique_creator_keys.add(formatted_c.lower())
                        resolved_credits.append((entry, formatted_c))

                if len(unique_creator_keys) >= 2:
                    cr_font_size = 30.0
                    cr_align, cr_mv, cr_ml, cr_mr = compute_creator_credit_layout(
                        pysubs2,
                        cap_cfg=cap_cfg,
                        credit_font_size=cr_font_size,
                    )
                    subs.styles["CreatorCredit"] = pysubs2.SSAStyle(
                        fontname=self._caption_renderer.font_name,
                        fontsize=cr_font_size,
                        primarycolor=pysubs2.Color(235, 235, 235, 32),
                        outlinecolor=pysubs2.Color(0, 0, 0, 40),
                        backcolor=pysubs2.Color(0, 0, 0, 140),
                        bold=False,
                        borderstyle=3,
                        outline=6.0,
                        shadow=0.0,
                        alignment=cr_align,
                        marginl=cr_ml,
                        marginr=cr_mr,
                        marginv=cr_mv,
                    )
                    raw_credits: list[tuple[int, int, str]] = []
                    for entry, credit_text in resolved_credits:
                        seg_s_ms = _quantize_cs_ms(entry.out_start_sec)
                        seg_e_ms = min(clip_end_ms, _quantize_cs_ms(entry.out_end_sec))
                        if seg_e_ms > seg_s_ms:
                            raw_credits.append((seg_s_ms, seg_e_ms, _escape_ass_word(credit_text)))
                    raw_credits.sort(key=lambda item: (item[0], item[1]))
                    clamped_credits: list[tuple[int, int, str]] = []
                    for st_ms, en_ms, txt in raw_credits:
                        if clamped_credits:
                            p_s, p_e, p_txt = clamped_credits[-1]
                            if st_ms <= p_s:
                                st_ms = p_s + 10
                            if p_e > st_ms:
                                clamped_credits[-1] = (p_s, st_ms, p_txt)
                            en_ms = max(st_ms + 10, en_ms)
                        if en_ms > st_ms:
                            clamped_credits.append((st_ms, en_ms, txt))
                    for st_ms, en_ms, txt in clamped_credits:
                        subs.append(
                            pysubs2.SSAEvent(
                                start=st_ms,
                                end=en_ms,
                                text=txt,
                                style="CreatorCredit",
                                layer=2,
                            )
                        )

        output_ass.parent.mkdir(parents=True, exist_ok=True)
        subs.save(str(output_ass), encoding="utf-8")
        compilation.subtitle_path = output_ass
        logger.info(
            "[Stage 4] Generated compilation .ass (%d caption events, %d segments) -> '%s'",
            len(clamped_events),
            len(entries),
            output_ass,
        )
        return output_ass

    def _is_per_segment_loudnorm_enabled(self, compilation: CompilationSpec) -> bool:
        return (
            compilation.mode == "thematic_compilation"
            and self.config.thematic.per_segment_loudnorm
            and self.config.assembly.audio.loudnorm_mode != "off"
        )

    def _build_segment_loudnorm_probe_command(
        self,
        entry: CompilationTimelineEntry,
        *,
        media_meta: Any = None,
        ffmpeg_bin: str | None = None,
    ) -> list[str]:
        """Build single-segment EBU R128 pass-1 loudness probe command for cross-creator leveling."""
        slicing_cfg = self.config.assembly.slicing
        audio_cfg = self.config.assembly.audio
        seg = entry.segment
        sr = audio_cfg.sample_rate
        acc_gain = audio_cfg.accompaniment_gain_db
        async_part = ",aresample=async=1:first_pts=0" if slicing_cfg.audio_async_sync else ""

        s_pad = max(0.0, float(seg.start_sec) - entry.left_pad_sec)
        e_pad = max(s_pad + 0.05, float(seg.end_sec) + entry.right_pad_sec)
        wav_offset = (
            (media_meta.audio_start_time_sec - media_meta.start_time_sec)
            if (media_meta is not None and media_meta.audio_start_time_sec is not None)
            else 0.0
        )

        use_remix = (
            audio_cfg.stem_mix_mode == "remixed_stems"
            and entry.vocals_path is not None
            and entry.accompaniment_path is not None
        )
        use_vocals_only = (
            audio_cfg.stem_mix_mode in ("remixed_stems", "vocals_only")
            and entry.vocals_path is not None
            and not use_remix
        )

        input_args: list[str] = []
        if use_remix and entry.vocals_path and entry.accompaniment_path:
            ws = max(0.0, s_pad - wav_offset)
            we = max(ws + 0.05, e_pad - wav_offset)
            coarse = max(0.0, ws - slicing_cfg.coarse_preseek_sec)
            if coarse > 0.0:
                input_args.extend(["-ss", f"{coarse:.3f}"])
            input_args.extend(["-i", str(entry.vocals_path)])
            if coarse > 0.0:
                input_args.extend(["-ss", f"{coarse:.3f}"])
            input_args.extend(["-i", str(entry.accompaniment_path)])
            a_chain = (
                f"[0:a]atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,volume=0dB[voc];"
                f"[1:a]atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,volume={acc_gain:.2f}dB[acc];"
                f"[voc][acc]amix=inputs=2:duration=shortest:normalize=0:dropout_transition=0{async_part}"
            )
        elif use_vocals_only and entry.vocals_path:
            ws = max(0.0, s_pad - wav_offset)
            we = max(ws + 0.05, e_pad - wav_offset)
            coarse = max(0.0, ws - slicing_cfg.coarse_preseek_sec)
            if coarse > 0.0:
                input_args.extend(["-ss", f"{coarse:.3f}"])
            input_args.extend(["-i", str(entry.vocals_path)])
            a_chain = (
                f"[0:a]atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo{async_part}"
            )
        else:
            coarse = max(0.0, s_pad - slicing_cfg.coarse_preseek_sec)
            if coarse > 0.0:
                input_args.extend(["-ss", f"{coarse:.3f}"])
            input_args.extend(["-i", str(entry.video_path)])
            a_chain = (
                f"[0:a]atrim=start={s_pad:.3f}:end={e_pad:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo{async_part}"
            )

        cond_filters: list[str] = []
        if audio_cfg.enable_highpass:
            cond_filters.append(f"highpass=f={audio_cfg.highpass_hz}")
        if audio_cfg.enable_voice_compressor:
            cond_filters.append("acompressor=threshold=-20dB:ratio=3:attack=5:release=50:makeup=1")
        cond_filters.append(
            f"loudnorm=I={audio_cfg.target_lufs:.1f}:TP={audio_cfg.true_peak_dbtp:.1f}:"
            f"LRA={audio_cfg.loudness_range_lu:.1f}:print_format=json"
        )
        fc = f"{a_chain},{','.join(cond_filters)}"
        return [
            ffmpeg_bin or self.config.binaries.ffmpeg,
            "-hide_banner",
            "-nostats",
            "-copyts",
            "-start_at_zero",
            *input_args,
            "-vn",
            "-filter_complex",
            fc,
            "-f",
            "null",
            "-",
        ]

    def _build_single_command_inputs_and_audio(
        self,
        entries: Sequence[CompilationTimelineEntry],
        compilation: CompilationSpec,
        *,
        media_meta_by_path: dict[Path, Any] | None = None,
        segment_loudnorm_stats: dict[int, dict[str, float]] | None = None,
    ) -> tuple[list[str], dict[Path, int], str, str, float]:
        """Build deduplicated video/WAV inputs (with coarse `-ss`) and pre-loudnorm audio chain."""
        slicing_cfg = self.config.assembly.slicing
        audio_cfg = self.config.assembly.audio
        sr = audio_cfg.sample_rate
        acc_gain = audio_cfg.accompaniment_gain_db
        async_part = ",aresample=async=1:first_pts=0" if slicing_cfg.audio_async_sync else ""

        video_min_start: dict[Path, float] = {}
        vocals_min_start: dict[Path, float] = {}
        accomp_min_start: dict[Path, float] = {}
        video_order: list[Path] = []
        vocals_order: list[Path] = []
        accomp_order: list[Path] = []

        for entry in entries:
            seg = entry.segment
            v_s = max(0.0, float(seg.start_sec))
            if entry.video_path not in video_min_start:
                video_min_start[entry.video_path] = v_s
                video_order.append(entry.video_path)
            else:
                video_min_start[entry.video_path] = min(video_min_start[entry.video_path], v_s)

            a_s = max(0.0, float(seg.start_sec) - entry.left_pad_sec)
            use_remix = (
                audio_cfg.stem_mix_mode == "remixed_stems"
                and entry.vocals_path is not None
                and entry.accompaniment_path is not None
            )
            use_vocals_only = (
                audio_cfg.stem_mix_mode in ("remixed_stems", "vocals_only")
                and entry.vocals_path is not None
                and not use_remix
            )
            if (use_remix or use_vocals_only) and entry.vocals_path is not None:
                if entry.vocals_path not in vocals_min_start:
                    vocals_min_start[entry.vocals_path] = a_s
                    vocals_order.append(entry.vocals_path)
                else:
                    vocals_min_start[entry.vocals_path] = min(
                        vocals_min_start[entry.vocals_path], a_s
                    )
            if use_remix and entry.accompaniment_path is not None:
                if entry.accompaniment_path not in accomp_min_start:
                    accomp_min_start[entry.accompaniment_path] = a_s
                    accomp_order.append(entry.accompaniment_path)
                else:
                    accomp_min_start[entry.accompaniment_path] = min(
                        accomp_min_start[entry.accompaniment_path], a_s
                    )

        input_args: list[str] = []
        video_input_idx: dict[Path, int] = {}
        vocals_input_idx: dict[Path, int] = {}
        accomp_input_idx: dict[Path, int] = {}
        next_idx = 0

        for v_path in video_order:
            coarse = max(0.0, video_min_start[v_path] - slicing_cfg.coarse_preseek_sec)
            if coarse > 0.0:
                input_args.extend(["-ss", f"{coarse:.3f}"])
            input_args.extend(["-i", str(v_path)])
            video_input_idx[v_path] = next_idx
            next_idx += 1

        for voc_path in vocals_order:
            coarse = max(0.0, vocals_min_start[voc_path] - slicing_cfg.coarse_preseek_sec)
            if coarse > 0.0:
                input_args.extend(["-ss", f"{coarse:.3f}"])
            input_args.extend(["-i", str(voc_path)])
            vocals_input_idx[voc_path] = next_idx
            next_idx += 1

        for acc_path in accomp_order:
            coarse = max(0.0, accomp_min_start[acc_path] - slicing_cfg.coarse_preseek_sec)
            if coarse > 0.0:
                input_args.extend(["-ss", f"{coarse:.3f}"])
            input_args.extend(["-i", str(acc_path)])
            accomp_input_idx[acc_path] = next_idx
            next_idx += 1

        audio_input_refs: dict[tuple[int, str], list[int]] = {}
        entry_audio_mode: list[str] = []
        meta_map = media_meta_by_path or {}
        for idx, entry in enumerate(entries):
            meta = meta_map.get(entry.video_path)
            has_src_audio = (meta is None) or (meta.audio_codec is not None)
            use_remix = (
                audio_cfg.stem_mix_mode == "remixed_stems"
                and entry.vocals_path is not None
                and entry.accompaniment_path is not None
            )
            use_vocals_only = (
                audio_cfg.stem_mix_mode in ("remixed_stems", "vocals_only")
                and entry.vocals_path is not None
                and not use_remix
            )
            if use_remix and entry.vocals_path and entry.accompaniment_path:
                entry_audio_mode.append("remix")
                audio_input_refs.setdefault((vocals_input_idx[entry.vocals_path], "voc"), []).append(idx)
                audio_input_refs.setdefault(
                    (accomp_input_idx[entry.accompaniment_path], "acc"), []
                ).append(idx)
            elif use_vocals_only and entry.vocals_path:
                entry_audio_mode.append("vocals")
                audio_input_refs.setdefault((vocals_input_idx[entry.vocals_path], "voc"), []).append(idx)
            elif has_src_audio:
                entry_audio_mode.append("source")
                audio_input_refs.setdefault((video_input_idx[entry.video_path], "src"), []).append(idx)
            else:
                entry_audio_mode.append("silent")

        audio_parts: list[str] = []
        pad_for_entry_role: dict[tuple[int, str], str] = {}
        for (in_idx, role), seg_indices in audio_input_refs.items():
            if len(seg_indices) == 1:
                pad_for_entry_role[(seg_indices[0], role)] = f"[{in_idx}:a]"
            else:
                outs = [f"[ain_{role}_{in_idx}_{k}]" for k in range(len(seg_indices))]
                audio_parts.append(f"[{in_idx}:a]asplit={len(seg_indices)}" + "".join(outs))
                for seg_i, out_p in zip(seg_indices, outs):
                    pad_for_entry_role[(seg_i, role)] = out_p

        meta_map = media_meta_by_path or {}
        per_seg_active = bool(segment_loudnorm_stats)
        for idx, entry in enumerate(entries):
            seg = entry.segment
            mode = entry_audio_mode[idx]
            s_pad = max(0.0, float(seg.start_sec) - entry.left_pad_sec)
            e_pad = max(s_pad + 0.05, float(seg.end_sec) + entry.right_pad_sec)
            meta = meta_map.get(entry.video_path)
            wav_offset = (
                (meta.audio_start_time_sec - meta.start_time_sec)
                if (meta is not None and meta.audio_start_time_sec is not None)
                else 0.0
            )
            seg_out_pad = f"[aseg_raw{idx}]" if per_seg_active else f"[aseg{idx}]"
            if mode == "remix":
                ws = max(0.0, s_pad - wav_offset)
                we = max(ws + 0.05, e_pad - wav_offset)
                voc_in = pad_for_entry_role[(idx, "voc")]
                acc_in = pad_for_entry_role[(idx, "acc")]
                audio_parts.append(
                    f"{voc_in}atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS,"
                    f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,volume=0dB[voc{idx}]"
                )
                audio_parts.append(
                    f"{acc_in}atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS,"
                    f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,"
                    f"volume={acc_gain:.2f}dB[acc{idx}]"
                )
                audio_parts.append(
                    f"[voc{idx}][acc{idx}]amix=inputs=2:duration=shortest:normalize=0:dropout_transition=0"
                    f"{async_part}{seg_out_pad}"
                )
            elif mode == "vocals":
                ws = max(0.0, s_pad - wav_offset)
                we = max(ws + 0.05, e_pad - wav_offset)
                voc_in = pad_for_entry_role[(idx, "voc")]
                audio_parts.append(
                    f"{voc_in}atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS,"
                    f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo"
                    f"{async_part}{seg_out_pad}"
                )
            elif mode == "silent":
                silent_dur = max(0.05, e_pad - s_pad)
                audio_parts.append(
                    f"anullsrc=r={sr}:cl=stereo:d={silent_dur:.3f},asetpts=PTS-STARTPTS{seg_out_pad}"
                )
            else:
                src_in = pad_for_entry_role[(idx, "src")]
                audio_parts.append(
                    f"{src_in}atrim=start={s_pad:.3f}:end={e_pad:.3f},asetpts=PTS-STARTPTS,"
                    f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo"
                    f"{async_part}{seg_out_pad}"
                )

            if per_seg_active:
                seg_mods: list[str] = []
                if audio_cfg.enable_highpass:
                    seg_mods.append(f"highpass=f={audio_cfg.highpass_hz}")
                if audio_cfg.enable_voice_compressor:
                    seg_mods.append("acompressor=threshold=-20dB:ratio=3:attack=5:release=50:makeup=1")
                seg_stats = segment_loudnorm_stats.get(idx) if segment_loudnorm_stats else None
                if seg_stats is not None:
                    seg_mods.append(build_per_segment_loudnorm_filter(seg_stats, audio_cfg))
                elif audio_cfg.loudnorm_mode != "off":
                    seg_mods.append(
                        f"loudnorm=I={audio_cfg.target_lufs:.1f}:TP={audio_cfg.true_peak_dbtp:.1f}:"
                        f"LRA={audio_cfg.loudness_range_lu:.1f},aresample={sr}"
                    )
                audio_parts.append(f"{seg_out_pad}{','.join(seg_mods)}[aseg{idx}]")

        n = len(entries)
        xf_sec = self._resolve_crossfade_sec(compilation)
        cur_pad = "[aseg0]"
        if n > 1:
            for k in range(1, n):
                out_pad = "[ajoin]" if k == n - 1 else f"[axf{k}]"
                if entries[k - 1].use_xfade_after and xf_sec > 0.0:
                    audio_parts.append(
                        f"{cur_pad}[aseg{k}]acrossfade=d={xf_sec:.3f}:c1=qsin:c2=qsin{out_pad}"
                    )
                else:
                    audio_parts.append(f"{cur_pad}[aseg{k}]concat=n=2:v=0:a=1{out_pad}")
                cur_pad = out_pad

        if not per_seg_active:
            pre_filters: list[str] = []
            if audio_cfg.enable_highpass:
                pre_filters.append(f"highpass=f={audio_cfg.highpass_hz}")
            if audio_cfg.enable_voice_compressor:
                pre_filters.append("acompressor=threshold=-20dB:ratio=3:attack=5:release=50:makeup=1")
            if pre_filters:
                audio_parts.append(f"{cur_pad}{','.join(pre_filters)}[acond]")
                cur_pad = "[acond]"

        total_out_sec = entries[-1].out_end_sec
        if compilation.mode == "supercut_keywords" and self.config.supercut.censor_bleep:
            all_censor = [sp for entry in entries for sp in entry.censor_spans_out]
            bleep_chain, bleep_pad = build_censor_bleep_filter(
                cur_pad,
                all_censor,
                total_out_sec,
                sample_rate=sr,
                bleep_freq_hz=self.config.supercut.bleep_freq_hz,
                bleep_gain_db=self.config.supercut.bleep_gain_db,
                out_pad="[apre]",
            )
            if bleep_chain:
                audio_parts.append(bleep_chain)
                cur_pad = bleep_pad

        return input_args, video_input_idx, ";".join(audio_parts), cur_pad, total_out_sec

    def _build_post_loudnorm_audio_tail(
        self,
        pre_pad: str,
        total_out_sec: float,
        *,
        loudnorm_stats: dict[str, float] | None,
        enforce_true_peak_limiter: bool = False,
        skip_master_loudnorm: bool = False,
        out_pad: str = "[aout]",
    ) -> str:
        audio_cfg = self.config.assembly.audio
        post_filters: list[str] = []
        if audio_cfg.loudnorm_mode == "two_pass" and loudnorm_stats is not None and not skip_master_loudnorm:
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
        elif audio_cfg.loudnorm_mode == "single_pass" and not skip_master_loudnorm:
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
        if loudnorm_stats is not None or enforce_true_peak_limiter:
            tp_limit_linear = max(
                0.0625, min(1.0, 10.0 ** ((audio_cfg.true_peak_dbtp - 0.5) / 20.0))
            )
            post_filters.append(
                f"alimiter=limit={tp_limit_linear:.4f}:level=0:attack=3:release=50"
            )
        return f"{pre_pad}{','.join(post_filters)}{out_pad}"

    def _build_single_command_loudnorm_pass1(
        self,
        entries: Sequence[CompilationTimelineEntry],
        compilation: CompilationSpec,
        *,
        media_meta_by_path: dict[Path, Any] | None = None,
        ffmpeg_bin: str | None = None,
    ) -> list[str]:
        audio_cfg = self.config.assembly.audio
        input_args, _, pre_chain, pre_pad, _ = self._build_single_command_inputs_and_audio(
            entries,
            compilation,
            media_meta_by_path=media_meta_by_path,
        )
        fc = (
            f"{pre_chain};{pre_pad}loudnorm="
            f"I={audio_cfg.target_lufs:.1f}:TP={audio_cfg.true_peak_dbtp:.1f}:"
            f"LRA={audio_cfg.loudness_range_lu:.1f}:print_format=json"
        )
        return [
            ffmpeg_bin or self.config.binaries.ffmpeg,
            "-hide_banner",
            "-nostats",
            "-copyts",
            "-start_at_zero",
            *input_args,
            "-vn",
            "-filter_complex",
            fc,
            "-f",
            "null",
            "-",
        ]

    def _build_single_command_render(
        self,
        entries: Sequence[CompilationTimelineEntry],
        compilation: CompilationSpec,
        subtitles_ass: Path,
        output_mp4: Path,
        *,
        source_fps: float | None = None,
        source_width: int | None = None,
        media_meta_by_path: dict[Path, Any] | None = None,
        loudnorm_stats: dict[str, float] | None = None,
        segment_loudnorm_stats: dict[int, dict[str, float]] | None = None,
        enforce_true_peak_limiter: bool = False,
        skip_master_loudnorm: bool = False,
        output_width: int = 1080,
        output_height: int = 1920,
        crf: int = 18,
        preset: str = "medium",
        ffmpeg_bin: str | None = None,
        dry_run: bool = False,
    ) -> list[str]:
        from assembly.branding import (
            append_branding_filters,
            count_ffmpeg_inputs,
            resolve_effective_branding,
        )

        slicing_cfg = self.config.assembly.slicing
        cap_cfg = self.config.assembly.captions
        audio_cfg = self.config.assembly.audio

        input_args, video_input_idx, pre_audio_chain, pre_audio_pad, total_out_sec = (
            self._build_single_command_inputs_and_audio(
                entries,
                compilation,
                media_meta_by_path=media_meta_by_path,
                segment_loudnorm_stats=segment_loudnorm_stats,
            )
        )

        vid_refs: dict[int, list[int]] = {}
        for entry in entries:
            v_in = video_input_idx[entry.video_path]
            vid_refs.setdefault(v_in, []).append(entry.index)

        v_parts: list[str] = []
        v_pad_for_entry: dict[int, str] = {}
        for v_in, seg_indices in vid_refs.items():
            if len(seg_indices) == 1:
                v_pad_for_entry[seg_indices[0]] = f"[{v_in}:v]"
            else:
                outs = [f"[vin_{v_in}_{k}]" for k in range(len(seg_indices))]
                v_parts.append(f"[{v_in}:v]split={len(seg_indices)}" + "".join(outs))
                for seg_i, out_p in zip(seg_indices, outs):
                    v_pad_for_entry[seg_i] = out_p

        target_fps = slicing_cfg.target_fps or source_fps or 30.0
        fps_part = f",fps={target_fps:g}" if slicing_cfg.enforce_cfr and target_fps > 0.0 else ""
        ass_filter = _build_ass_filter(subtitles_ass, cap_cfg.fonts_dir)
        meta_map = media_meta_by_path or {}

        wm_cfg, outro_cfg = resolve_effective_branding(self.config, compilation=compilation)
        brand_inputs, brand_filters, brand_vpad, brand_apad = append_branding_filters(
            "[vmain]",
            "[amain]",
            next_input_idx=count_ffmpeg_inputs(input_args),
            watermark=wm_cfg,
            outro=outro_cfg,
            assets_dir=self.config.assembly.branding.assets_dir,
            output_width=output_width,
            output_height=output_height,
            target_fps=target_fps,
            sample_rate=audio_cfg.sample_rate,
            dry_run=dry_run,
            ffprobe_bin=self.config.binaries.ffprobe,
        )
        branding_active = bool(brand_filters)
        if branding_active:
            all_input_args = [*input_args, *brand_inputs]
            v_base_pad = "[vmain]"
            a_base_pad = "[amain]"
            map_vpad = brand_vpad
            map_apad = brand_apad or "[amain]"
        else:
            all_input_args = input_args
            v_base_pad = "[vout]"
            a_base_pad = "[aout]"
            map_vpad = "[vout]"
            map_apad = "[aout]"

        n = len(entries)
        for entry in entries:
            seg = entry.segment
            v_in_pad = v_pad_for_entry[entry.index]
            v_chain = f"{v_in_pad}trim=start={seg.start_sec:.3f}:end={seg.end_sec:.3f},setpts=PTS-STARTPTS{fps_part}"
            sub = TimelineSubSpan(
                source_start_sec=seg.start_sec,
                source_end_sec=seg.end_sec,
                out_start_sec=entry.out_start_sec,
                out_end_sec=entry.out_end_sec,
                edit_index=entry.index,
                is_jump_cut_before=entry.index > 0,
                crop_mode=entry.crop_mode,
                facecam_ratio=entry.facecam_ratio,
                split_layout=entry.split_layout,
                primary_crop=entry.primary_crop,
                facecam_only_crop=entry.facecam_only_crop,
            )
            seg_meta = meta_map.get(entry.video_path)
            seg_w = seg_meta.width if seg_meta is not None else (source_width or 1920)
            tail = f",{ass_filter}{v_base_pad}" if n == 1 else f"[vseg{entry.index}]"
            v_parts.append(
                CaptionRenderer._build_subsegment_video_filter(
                    v_chain,
                    sub,
                    seg_idx=None if n == 1 else entry.index,
                    frames=entry.frames,
                    src_w=seg_w,
                    output_width=output_width,
                    output_height=output_height,
                    tail=tail,
                    blurred_bg_sigma=cap_cfg.blurred_bg_sigma,
                )
            )

        if n > 1:
            concat_in = "".join(f"[vseg{i}]" for i in range(n))
            v_parts.append(f"{concat_in}concat=n={n}:v=1:a=0,{ass_filter}{v_base_pad}")

        video_fc = ";".join(v_parts)
        audio_tail = self._build_post_loudnorm_audio_tail(
            pre_audio_pad,
            total_out_sec,
            loudnorm_stats=loudnorm_stats,
            enforce_true_peak_limiter=enforce_true_peak_limiter,
            skip_master_loudnorm=skip_master_loudnorm,
            out_pad=a_base_pad,
        )
        audio_fc = f"{pre_audio_chain};{audio_tail}"
        combined_fc = (
            f"{video_fc};{audio_fc};{';'.join(brand_filters)}"
            if branding_active
            else f"{video_fc};{audio_fc}"
        )

        return [
            ffmpeg_bin or self.config.binaries.ffmpeg,
            "-y",
            "-copyts",
            "-start_at_zero",
            *all_input_args,
            "-filter_complex",
            combined_fc,
            "-map",
            map_vpad,
            "-map",
            map_apad,
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            str(audio_cfg.sample_rate),
            "-ac",
            str(audio_cfg.channels),
            "-b:a",
            audio_cfg.bitrate,
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]

    def _build_chunk_segment_command(
        self,
        entry: CompilationTimelineEntry,
        chunk_path: Path,
        *,
        source_fps: float,
        source_width: int | None,
        media_meta: Any = None,
        segment_loudnorm_stats: dict[str, float] | None = None,
        output_width: int = 1080,
        output_height: int = 1920,
        ffmpeg_bin: str | None = None,
    ) -> list[str]:
        """Build isolated intermediate chunk render command for >12 segment compilations."""
        slicing_cfg = self.config.assembly.slicing
        cap_cfg = self.config.assembly.captions
        audio_cfg = self.config.assembly.audio
        seg = entry.segment
        seg_dur = max(0.05, float(seg.end_sec) - float(seg.start_sec))
        sr = audio_cfg.sample_rate
        acc_gain = audio_cfg.accompaniment_gain_db
        async_part = ",aresample=async=1:first_pts=0" if slicing_cfg.audio_async_sync else ""

        coarse_ss = max(0.0, float(seg.start_sec) - slicing_cfg.coarse_preseek_sec)
        cmd: list[str] = [
            ffmpeg_bin or self.config.binaries.ffmpeg,
            "-y",
            "-copyts",
            "-start_at_zero",
        ]
        if coarse_ss > 0.0:
            cmd.extend(["-ss", f"{coarse_ss:.3f}"])
        cmd.extend(["-i", str(entry.video_path)])

        use_remix = (
            audio_cfg.stem_mix_mode == "remixed_stems"
            and entry.vocals_path is not None
            and entry.accompaniment_path is not None
        )
        use_vocals_only = (
            audio_cfg.stem_mix_mode in ("remixed_stems", "vocals_only")
            and entry.vocals_path is not None
            and not use_remix
        )
        wav_offset = (
            (media_meta.audio_start_time_sec - media_meta.start_time_sec)
            if (media_meta is not None and media_meta.audio_start_time_sec is not None)
            else 0.0
        )
        ws = max(0.0, float(seg.start_sec) - wav_offset)
        we = max(ws + 0.05, float(seg.end_sec) - wav_offset)
        wav_preseek = max(0.0, ws - slicing_cfg.coarse_preseek_sec)

        if use_remix and entry.vocals_path and entry.accompaniment_path:
            if wav_preseek > 0.0:
                cmd.extend(["-ss", f"{wav_preseek:.3f}"])
            cmd.extend(["-i", str(entry.vocals_path)])
            if wav_preseek > 0.0:
                cmd.extend(["-ss", f"{wav_preseek:.3f}"])
            cmd.extend(["-i", str(entry.accompaniment_path)])
            a_chain = (
                f"[1:a]atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,volume=0dB[voc];"
                f"[2:a]atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,volume={acc_gain:.2f}dB[acc];"
                f"[voc][acc]amix=inputs=2:duration=shortest:normalize=0:dropout_transition=0{async_part}"
            )
        elif use_vocals_only and entry.vocals_path:
            if wav_preseek > 0.0:
                cmd.extend(["-ss", f"{wav_preseek:.3f}"])
            cmd.extend(["-i", str(entry.vocals_path)])
            a_chain = (
                f"[1:a]atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo{async_part}"
            )
        else:
            has_src_audio = (media_meta is None) or (media_meta.audio_codec is not None)
            if has_src_audio:
                a_chain = (
                    f"[0:a]atrim=start={seg.start_sec:.3f}:end={seg.end_sec:.3f},asetpts=PTS-STARTPTS,"
                    f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo{async_part}"
                )
            else:
                a_chain = f"anullsrc=r={sr}:cl=stereo:d={max(0.05, seg_dur):.3f},asetpts=PTS-STARTPTS"

        a_mods: list[str] = []
        if audio_cfg.enable_highpass:
            a_mods.append(f"highpass=f={audio_cfg.highpass_hz}")
        if audio_cfg.enable_voice_compressor:
            a_mods.append("acompressor=threshold=-20dB:ratio=3:attack=5:release=50:makeup=1")
        if segment_loudnorm_stats is not None:
            a_mods.append(build_per_segment_loudnorm_filter(segment_loudnorm_stats, audio_cfg))
        elif audio_cfg.loudnorm_mode != "off":
            a_mods.append(
                f"loudnorm=I={audio_cfg.target_lufs:.1f}:TP={audio_cfg.true_peak_dbtp:.1f}:"
                f"LRA={audio_cfg.loudness_range_lu:.1f},aresample={sr}"
            )
        else:
            a_mods.append(f"aresample={sr}")
        a_mods.append("afade=t=in:st=0:d=0.015:curve=qsin")
        if seg_dur > 0.04:
            a_mods.append(f"afade=t=out:st={max(0.0, seg_dur - 0.015):.3f}:d=0.015:curve=qsin")
        audio_fc = f"{a_chain},{','.join(a_mods)}[aout]"

        fps_part = f",fps={source_fps:g}" if slicing_cfg.enforce_cfr and source_fps > 0.0 else ""
        v_chain = f"[0:v]trim=start={seg.start_sec:.3f}:end={seg.end_sec:.3f},setpts=PTS-STARTPTS{fps_part}"
        sub = TimelineSubSpan(
            source_start_sec=seg.start_sec,
            source_end_sec=seg.end_sec,
            out_start_sec=0.0,
            out_end_sec=seg_dur,
            edit_index=entry.index,
            is_jump_cut_before=False,
            crop_mode=entry.crop_mode,
            facecam_ratio=entry.facecam_ratio,
            split_layout=entry.split_layout,
            primary_crop=entry.primary_crop,
            facecam_only_crop=entry.facecam_only_crop,
        )
        seg_w = media_meta.width if media_meta is not None else (source_width or 1920)
        video_fc = CaptionRenderer._build_subsegment_video_filter(
            v_chain,
            sub,
            seg_idx=None,
            frames=entry.frames,
            src_w=seg_w,
            output_width=output_width,
            output_height=output_height,
            tail="[vout]",
            blurred_bg_sigma=cap_cfg.blurred_bg_sigma,
        )

        cmd.extend(
            [
                "-filter_complex",
                f"{video_fc};{audio_fc}",
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-t",
                f"{seg_dur:.4f}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "14",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "pcm_s16le",
                "-ar",
                str(sr),
                "-ac",
                str(audio_cfg.channels),
                str(chunk_path),
            ]
        )
        return cmd

    def _build_concat_final_pass1(
        self,
        concat_list_path: Path,
        entries: Sequence[CompilationTimelineEntry],
        compilation: CompilationSpec,
        *,
        ffmpeg_bin: str | None = None,
    ) -> list[str]:
        audio_cfg = self.config.assembly.audio
        total_out_sec = entries[-1].out_end_sec if entries else compilation.total_duration_sec
        cur_pad = "[0:a]"
        pre_parts: list[str] = []
        if compilation.mode == "supercut_keywords" and self.config.supercut.censor_bleep:
            all_censor = [sp for entry in entries for sp in entry.censor_spans_out]
            bleep_chain, bleep_pad = build_censor_bleep_filter(
                cur_pad,
                all_censor,
                total_out_sec,
                sample_rate=audio_cfg.sample_rate,
                bleep_freq_hz=self.config.supercut.bleep_freq_hz,
                bleep_gain_db=self.config.supercut.bleep_gain_db,
                out_pad="[apre]",
            )
            if bleep_chain:
                pre_parts.append(bleep_chain)
                cur_pad = bleep_pad

        loud_part = (
            f"{cur_pad}loudnorm=I={audio_cfg.target_lufs:.1f}:TP={audio_cfg.true_peak_dbtp:.1f}:"
            f"LRA={audio_cfg.loudness_range_lu:.1f}:print_format=json"
        )
        fc = ";".join([*pre_parts, loud_part]) if pre_parts else loud_part
        return [
            ffmpeg_bin or self.config.binaries.ffmpeg,
            "-hide_banner",
            "-nostats",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
            "-vn",
            "-filter_complex",
            fc,
            "-f",
            "null",
            "-",
        ]

    def _build_concat_final_render(
        self,
        concat_list_path: Path,
        entries: Sequence[CompilationTimelineEntry],
        compilation: CompilationSpec,
        subtitles_ass: Path,
        output_mp4: Path,
        *,
        loudnorm_stats: dict[str, float] | None = None,
        enforce_true_peak_limiter: bool = False,
        skip_master_loudnorm: bool = False,
        target_fps: float = 30.0,
        output_width: int = 1080,
        output_height: int = 1920,
        crf: int = 18,
        preset: str = "medium",
        ffmpeg_bin: str | None = None,
        dry_run: bool = False,
    ) -> list[str]:
        from assembly.branding import append_branding_filters, resolve_effective_branding

        cap_cfg = self.config.assembly.captions
        audio_cfg = self.config.assembly.audio
        total_out_sec = entries[-1].out_end_sec if entries else compilation.total_duration_sec
        ass_filter = _build_ass_filter(subtitles_ass, cap_cfg.fonts_dir)

        wm_cfg, outro_cfg = resolve_effective_branding(self.config, compilation=compilation)
        brand_inputs, brand_filters, brand_vpad, brand_apad = append_branding_filters(
            "[vmain]",
            "[amain]",
            next_input_idx=1,
            watermark=wm_cfg,
            outro=outro_cfg,
            assets_dir=self.config.assembly.branding.assets_dir,
            output_width=output_width,
            output_height=output_height,
            target_fps=target_fps,
            sample_rate=audio_cfg.sample_rate,
            dry_run=dry_run,
            ffprobe_bin=self.config.binaries.ffprobe,
        )
        branding_active = bool(brand_filters)
        v_base_pad = "[vmain]" if branding_active else "[vout]"
        a_base_pad = "[amain]" if branding_active else "[aout]"
        map_vpad = brand_vpad if branding_active else "[vout]"
        map_apad = (brand_apad or "[amain]") if branding_active else "[aout]"

        fc_parts = [f"[0:v]{ass_filter}{v_base_pad}"]
        cur_pad = "[0:a]"
        if compilation.mode == "supercut_keywords" and self.config.supercut.censor_bleep:
            all_censor = [sp for entry in entries for sp in entry.censor_spans_out]
            bleep_chain, bleep_pad = build_censor_bleep_filter(
                cur_pad,
                all_censor,
                total_out_sec,
                sample_rate=audio_cfg.sample_rate,
                bleep_freq_hz=self.config.supercut.bleep_freq_hz,
                bleep_gain_db=self.config.supercut.bleep_gain_db,
                out_pad="[apre]",
            )
            if bleep_chain:
                fc_parts.append(bleep_chain)
                cur_pad = bleep_pad

        fc_parts.append(
            self._build_post_loudnorm_audio_tail(
                cur_pad,
                total_out_sec,
                loudnorm_stats=loudnorm_stats,
                enforce_true_peak_limiter=enforce_true_peak_limiter,
                skip_master_loudnorm=skip_master_loudnorm,
                out_pad=a_base_pad,
            )
        )
        if branding_active:
            fc_parts.extend(brand_filters)
        return [
            ffmpeg_bin or self.config.binaries.ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
            *brand_inputs,
            "-filter_complex",
            ";".join(fc_parts),
            "-map",
            map_vpad,
            "-map",
            map_apad,
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            str(audio_cfg.sample_rate),
            "-ac",
            str(audio_cfg.channels),
            "-b:a",
            audio_cfg.bitrate,
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]

    @staticmethod
    def _estimate_cmd_len(cmd: Sequence[str]) -> int:
        return sum(len(tok) + 3 for tok in cmd)

    def _should_use_chunked_render(
        self,
        entries: Sequence[CompilationTimelineEntry],
        probe_cmd: Sequence[str],
    ) -> bool:
        return (
            len(entries) > self._max_single_command_segments
            or self._estimate_cmd_len(probe_cmd) > self._max_command_chars
        )

    @staticmethod
    def _write_concat_list(chunk_paths: Sequence[Path], concat_list_path: Path) -> Path:
        concat_list_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for p in chunk_paths:
            escaped = p.resolve().as_posix().replace("'", r"'\''")
            lines.append(f"file '{escaped}'")
        concat_list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return concat_list_path

    def _run_loudnorm_pass1(self, cmd: list[str], label: str) -> dict[str, float] | None:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            logger.warning("[Stage 4] Compilation loudnorm pass-1 skipped for '%s' (exit=%d)", label, proc.returncode)
            return None
        return CaptionRenderer._parse_loudnorm_json(proc.stderr)

    @staticmethod
    def _run_ffmpeg(cmd: list[str], label: str) -> None:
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
                f"FFmpeg compilation failed (exit={proc.returncode}) for '{label}': {proc.stderr.strip()}",
                returncode=proc.returncode,
                stderr=proc.stderr,
                command=cmd,
            )

    def render_compilation(
        self,
        manifest: JobManifest,
        compilation: CompilationSpec,
        tracking_doc: TrackingDocument | None = None,
        config: AppConfig | None = None,
        *,
        transcript: TranscriptDocument | None = None,
        output_mp4: Path | None = None,
        output_ass: Path | None = None,
        hook_text: str | None = None,
        crop_mode_override: CropMode | None = None,
        dry_run: bool = False,
    ) -> Path | None:
        """Render all `CompilationSegment` entries to a 1080x1920 `-14 LUFS` MP4 via FFmpeg."""
        if config is not None and config is not self.config:
            self.config = config
            self._caption_renderer = CaptionRenderer(
                config,
                pysubs2_module=self._caption_renderer._pysubs2,
            )

        if not compilation.segments:
            logger.info("[Stage 4] Skipping compilation render for '%s': 0 segments.", compilation.compilation_id)
            return None

        job_work = self.config.paths.work_dir / manifest.job_id
        job_exports = self.config.paths.exports_dir / manifest.job_id
        resolved_ass = output_ass or compilation.subtitle_path or (
            job_work / "captions" / f"{compilation.compilation_id}.ass"
        )
        resolved_mp4 = output_mp4 or compilation.output_path or (
            job_exports / f"{compilation.compilation_id}.mp4"
        )

        timeline = self.build_timeline(
            manifest,
            compilation,
            tracking_doc,
            crop_mode_override=crop_mode_override,
            require_existing_stems=not dry_run,
        )
        total_out_sec = timeline[-1].out_end_sec
        compilation.total_duration_sec = round(total_out_sec, 3)

        media_meta_by_path: dict[Path, Any] = {}
        source_fps: float | None = tracking_doc.fps if tracking_doc is not None else None
        source_width: int | None = tracking_doc.frame_width if tracking_doc is not None else None
        if not dry_run:
            try:
                from assembly.slicer import VideoSlicer

                slicer = VideoSlicer(self.config)
                for entry in timeline:
                    if entry.video_path in media_meta_by_path or not entry.video_path.is_file():
                        continue
                    try:
                        meta = slicer.inspect_media(entry.video_path)
                        media_meta_by_path[entry.video_path] = meta
                        if source_fps is None:
                            source_fps = meta.fps
                        if source_width is None:
                            source_width = meta.width
                    except Exception as exc:
                        logger.debug("[Stage 4] Media inspection skipped for '%s': %s", entry.video_path, exc)
            except ImportError:
                pass

        if (not dry_run) or (transcript is not None):
            self.generate_compilation_subtitles(
                manifest,
                compilation,
                transcript,
                resolved_ass,
                tracking_doc=tracking_doc,
                timeline=timeline,
                hook_text=hook_text,
                crop_mode_override=crop_mode_override,
            )
        else:
            compilation.subtitle_path = resolved_ass

        ffmpeg_bin = self.config.binaries.ffmpeg if dry_run else self._caption_renderer._resolve_ffmpeg()
        audio_cfg = self.config.assembly.audio
        resolved_fps = self.config.assembly.slicing.target_fps or source_fps or 30.0
        per_seg_enabled = self._is_per_segment_loudnorm_enabled(compilation)
        dummy_seg_stats = (
            {
                entry.index: {
                    "input_i": -16.0,
                    "input_tp": -2.0,
                    "input_lra": 5.0,
                    "input_thresh": -26.0,
                    "target_offset": 2.0,
                }
                for entry in timeline
            }
            if per_seg_enabled
            else None
        )

        probe_cmd = self._build_single_command_render(
            timeline,
            compilation,
            resolved_ass,
            resolved_mp4,
            source_fps=resolved_fps,
            source_width=source_width,
            media_meta_by_path=media_meta_by_path,
            loudnorm_stats=None,
            segment_loudnorm_stats=dummy_seg_stats,
            enforce_true_peak_limiter=per_seg_enabled,
            skip_master_loudnorm=per_seg_enabled,
            ffmpeg_bin=ffmpeg_bin,
            dry_run=True,
        )
        use_chunked = self._should_use_chunked_render(timeline, probe_cmd)

        from assembly.branding import resolve_effective_branding

        wm_cfg, outro_cfg = resolve_effective_branding(self.config, compilation=compilation)
        if wm_cfg.enabled:
            compilation.watermark = wm_cfg
        if outro_cfg.enabled:
            compilation.outro = outro_cfg

        if dry_run:
            compilation.output_path = resolved_mp4
            manifest.exports["compilation"] = resolved_mp4
            logger.info(
                "[Stage 4] Dry-run CompilationRenderer (%d segs, chunked=%s) -> '%s'",
                len(timeline),
                use_chunked,
                resolved_mp4,
            )
            return resolved_mp4

        resolved_mp4.parent.mkdir(parents=True, exist_ok=True)
        loudnorm_stats: dict[str, float] | None = None
        segment_loudnorm_stats: dict[int, dict[str, float]] = {}

        if per_seg_enabled:
            probed_gains: list[float] = []
            for entry in timeline:
                seg_probe_cmd = self._build_segment_loudnorm_probe_command(
                    entry,
                    media_meta=media_meta_by_path.get(entry.video_path),
                    ffmpeg_bin=ffmpeg_bin,
                )
                seg_stats = self._run_loudnorm_pass1(
                    seg_probe_cmd,
                    f"{compilation.compilation_id}:{entry.segment.segment_id}",
                )
                if seg_stats is not None:
                    segment_loudnorm_stats[entry.index] = seg_stats
                    seg_gain = max(
                        -24.0,
                        min(
                            24.0,
                            min(
                                audio_cfg.target_lufs - seg_stats["input_i"],
                                audio_cfg.true_peak_dbtp - seg_stats["input_tp"],
                            ),
                        ),
                    )
                    probed_gains.append(seg_gain)
                    entry.segment.audio_stats = ClipAudioStats(
                        input_lufs=round(seg_stats["input_i"], 2),
                        input_true_peak_dbtp=round(seg_stats["input_tp"], 2),
                        input_lra_lu=round(seg_stats["input_lra"], 2),
                        applied_gain_db=round(seg_gain, 2),
                    )
            if segment_loudnorm_stats:
                n_ok = float(len(segment_loudnorm_stats))
                compilation.audio_stats = ClipAudioStats(
                    input_lufs=round(
                        sum(st["input_i"] for st in segment_loudnorm_stats.values()) / n_ok, 2
                    ),
                    input_true_peak_dbtp=round(
                        max(st["input_tp"] for st in segment_loudnorm_stats.values()), 2
                    ),
                    input_lra_lu=round(
                        sum(st["input_lra"] for st in segment_loudnorm_stats.values()) / n_ok, 2
                    ),
                    applied_gain_db=round(sum(probed_gains) / n_ok, 2),
                )

        has_per_seg_stats = bool(segment_loudnorm_stats)

        if use_chunked:
            chunks_dir = job_work / "comp_chunks"
            chunks_dir.mkdir(parents=True, exist_ok=True)
            chunk_paths: list[Path] = []
            for entry in timeline:
                chunk_path = chunks_dir / f"seg_{entry.index:03d}.mkv"
                chunk_cmd = self._build_chunk_segment_command(
                    entry,
                    chunk_path,
                    source_fps=resolved_fps,
                    source_width=source_width,
                    media_meta=media_meta_by_path.get(entry.video_path),
                    segment_loudnorm_stats=segment_loudnorm_stats.get(entry.index),
                    ffmpeg_bin=ffmpeg_bin,
                )
                logger.info(
                    "[Stage 4] Rendering compilation chunk %d/%d -> '%s'",
                    entry.index + 1,
                    len(timeline),
                    chunk_path,
                )
                self._run_ffmpeg(chunk_cmd, f"{compilation.compilation_id}:{entry.segment.segment_id}")
                chunk_paths.append(chunk_path)

            concat_list_path = self._write_concat_list(chunk_paths, chunks_dir / "concat_list.txt")
            if (not has_per_seg_stats) and audio_cfg.loudnorm_mode == "two_pass":
                p1_cmd = self._build_concat_final_pass1(
                    concat_list_path,
                    timeline,
                    compilation,
                    ffmpeg_bin=ffmpeg_bin,
                )
                loudnorm_stats = self._run_loudnorm_pass1(p1_cmd, compilation.compilation_id)
            final_cmd = self._build_concat_final_render(
                concat_list_path,
                timeline,
                compilation,
                resolved_ass,
                resolved_mp4,
                loudnorm_stats=loudnorm_stats,
                enforce_true_peak_limiter=has_per_seg_stats,
                skip_master_loudnorm=has_per_seg_stats,
                target_fps=resolved_fps,
                ffmpeg_bin=ffmpeg_bin,
                dry_run=dry_run,
            )
        else:
            if (not has_per_seg_stats) and audio_cfg.loudnorm_mode == "two_pass":
                p1_cmd = self._build_single_command_loudnorm_pass1(
                    timeline,
                    compilation,
                    media_meta_by_path=media_meta_by_path,
                    ffmpeg_bin=ffmpeg_bin,
                )
                loudnorm_stats = self._run_loudnorm_pass1(p1_cmd, compilation.compilation_id)
            final_cmd = self._build_single_command_render(
                timeline,
                compilation,
                resolved_ass,
                resolved_mp4,
                source_fps=resolved_fps,
                source_width=source_width,
                media_meta_by_path=media_meta_by_path,
                loudnorm_stats=loudnorm_stats,
                segment_loudnorm_stats=segment_loudnorm_stats or None,
                enforce_true_peak_limiter=has_per_seg_stats,
                skip_master_loudnorm=has_per_seg_stats,
                ffmpeg_bin=ffmpeg_bin,
                dry_run=dry_run,
            )

        if loudnorm_stats is not None:
            applied_gain = min(
                audio_cfg.target_lufs - loudnorm_stats["input_i"],
                audio_cfg.true_peak_dbtp - loudnorm_stats["input_tp"],
            )
            compilation.audio_stats = ClipAudioStats(
                input_lufs=round(loudnorm_stats["input_i"], 2),
                input_true_peak_dbtp=round(loudnorm_stats["input_tp"], 2),
                input_lra_lu=round(loudnorm_stats["input_lra"], 2),
                applied_gain_db=round(applied_gain, 2),
            )

        logger.info(
            "[Stage 4] Rendering native compilation '%s' (%d segments, chunked=%s) -> '%s'",
            compilation.compilation_id,
            len(timeline),
            use_chunked,
            resolved_mp4,
        )
        self._run_ffmpeg(final_cmd, compilation.compilation_id)
        compilation.output_path = resolved_mp4
        manifest.exports["compilation"] = resolved_mp4
        return resolved_mp4


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for standalone Stage 4 native compilation rendering."""
    parser = argparse.ArgumentParser(description="OmniClips Studio native FFmpeg compilation renderer")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--manifest", type=Path, required=True, help="JobManifest JSON with compilation")
    parser.add_argument("--hook", type=str, default=None, help="Override opening hook title")
    parser.add_argument("--dry-run", action="store_true", help="Plan render without executing FFmpeg")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for rendering `manifest.compilation` natively via FFmpeg."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from orchestrator import load_config

    config = load_config(args.config)
    manifest = JobManifest.load(args.manifest)
    if manifest.compilation is None:
        raise ValueError(f"JobManifest '{manifest.job_id}' contains no `compilation` spec.")

    transcript = (
        TranscriptDocument.load(manifest.transcript_path)
        if manifest.transcript_path is not None and manifest.transcript_path.is_file()
        else None
    )
    tracking = (
        TrackingDocument.load(manifest.tracking_data_path)
        if manifest.tracking_data_path is not None and manifest.tracking_data_path.is_file()
        else None
    )
    CompilationRenderer(config).render_compilation(
        manifest,
        manifest.compilation,
        tracking,
        config,
        transcript=transcript,
        hook_text=args.hook,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        manifest.save(args.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
