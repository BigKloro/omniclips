"""Stage 5 NLE timeline exporters: Kdenlive, Shotcut, DaVinci Resolve (FCPXML), OTIO, and Premiere XML."""

import argparse
import json
import logging
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import Any, Sequence
from urllib.parse import quote

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from assembly.captions import build_compacted_timeline_map
from schemas import (
    AppConfig,
    ClipSpec,
    ClipTracking,
    CropBox,
    CropMode,
    JobManifest,
    SplitScreenLayout,
    TrackingDocument,
)

logger = logging.getLogger("omniclips.post.exporters")


def seconds_to_frames(sec: float, fps: float = 30.0) -> int:
    """Convert seconds to a non-negative integer frame index at `fps`."""
    return max(0, int(round(max(0.0, sec) * fps)))


def seconds_to_mlt_timecode(sec: float) -> str:
    """Format seconds as an MLT/Shotcut `HH:MM:SS.mmm` timestamp."""
    total_ms = max(0, int(round(max(0.0, sec) * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def _posix_resource(path: Path, *, use_absolute_paths: bool = False) -> str:
    """Return raw POSIX path (resolved when `use_absolute_paths=True`; never FFmpeg-escaped)."""
    target = path.resolve() if use_absolute_paths else path
    return target.as_posix()


def _add_prop(parent: ET.Element, name: str, value: str) -> ET.Element:
    prop = ET.SubElement(parent, "property", {"name": name})
    prop.text = value
    return prop


def _fps_fraction(fps: float) -> tuple[int, int]:
    for num, den in ((24000, 1001), (30000, 1001), (60000, 1001), (120000, 1001)):
        if abs(fps - (num / den)) < 0.01:
            return num, den
    frac = Fraction(fps).limit_denominator(1001)
    return frac.numerator, frac.denominator


def _build_profile_element(
    parent: ET.Element,
    *,
    width: int,
    height: int,
    fps: float,
) -> ET.Element:
    num, den = _fps_fraction(fps)
    return ET.SubElement(
        parent,
        "profile",
        {
            "description": f"OmniClips {width}x{height} {fps:g}fps",
            "width": str(width),
            "height": str(height),
            "progressive": "1",
            "sample_aspect_num": "1",
            "sample_aspect_den": "1",
            "display_aspect_num": "9",
            "display_aspect_den": "16",
            "frame_rate_num": str(num),
            "frame_rate_den": str(den),
            "colorspace": "709",
        },
    )


@dataclass(frozen=True, slots=True)
class TimelineSpan:
    """Aligned source-relative sub-entry and compacted timeline position for MLT NLE exports."""

    clip: ClipSpec
    sub_index: int
    src_in_f: int
    src_out_f: int
    tl_start_s: float
    tl_end_s: float
    tl_in_f: int
    tl_out_f: int
    source_start_sec: float
    source_end_sec: float
    crop_mode: CropMode
    facecam_ratio: float
    split_layout: SplitScreenLayout | None
    primary_crop: CropBox | None
    facecam_only_crop: CropBox | None
    is_clip_start: bool


def _timeline_spans(
    manifest: JobManifest,
    fps: float,
    *,
    tracking: TrackingDocument | None = None,
    default_facecam_ratio: float = 0.35,
    jump_cut_crossfade_ms: int = 15,
) -> list[TimelineSpan]:
    """Compute frame-locked source & compacted timeline sub-entries along Edit/Layout boundaries."""
    tracking_map = {c.clip_id: c for c in tracking.clips} if tracking is not None else {}
    spans: list[TimelineSpan] = []
    tl_frame = 0
    for clip in manifest.clips:
        sub_spans = build_compacted_timeline_map(
            clip,
            tracking_map.get(clip.clip_id),
            default_facecam_ratio=default_facecam_ratio,
            jump_cut_crossfade_ms=jump_cut_crossfade_ms,
        )
        for sub_idx, sub in enumerate(sub_spans):
            src_in_f = seconds_to_frames(sub.source_start_sec, fps)
            src_out_f = max(src_in_f, seconds_to_frames(sub.source_end_sec, fps) - 1)
            dur_frames = max(1, (src_out_f - src_in_f) + 1)
            tl_in_f = tl_frame
            tl_out_f = tl_in_f + dur_frames - 1
            tl_start_s = tl_in_f / fps
            tl_end_s = (tl_out_f + 1) / fps
            spans.append(
                TimelineSpan(
                    clip=clip,
                    sub_index=sub_idx,
                    src_in_f=src_in_f,
                    src_out_f=src_out_f,
                    tl_start_s=tl_start_s,
                    tl_end_s=tl_end_s,
                    tl_in_f=tl_in_f,
                    tl_out_f=tl_out_f,
                    source_start_sec=sub.source_start_sec,
                    source_end_sec=sub.source_end_sec,
                    crop_mode=sub.crop_mode,
                    facecam_ratio=sub.facecam_ratio,
                    split_layout=sub.split_layout,
                    primary_crop=sub.primary_crop,
                    facecam_only_crop=sub.facecam_only_crop,
                    is_clip_start=(sub_idx == 0),
                )
            )
            tl_frame = tl_out_f + 1
    return spans


def _clip_timeline_bounds(
    spans: Sequence[TimelineSpan],
) -> list[tuple[ClipSpec, float, float, int, int]]:
    """Aggregate compacted `(clip, tl_start_s, tl_end_s, tl_in_f, tl_out_f)` per clip."""
    grouped: dict[str, list[TimelineSpan]] = {}
    order: list[str] = []
    for sp in spans:
        cid = sp.clip.clip_id
        if cid not in grouped:
            grouped[cid] = []
            order.append(cid)
        grouped[cid].append(sp)
    return [
        (
            grouped[cid][0].clip,
            grouped[cid][0].tl_start_s,
            grouped[cid][-1].tl_end_s,
            grouped[cid][0].tl_in_f,
            grouped[cid][-1].tl_out_f,
        )
        for cid in order
    ]


def _quantize_cs_ms(sec: float) -> int:
    return max(0, int(round(max(0.0, sec) * 100.0)) * 10)


def build_timeline_subtitles(
    manifest: JobManifest,
    output_ass: Path,
    *,
    fps: float = 30.0,
    tracking: TrackingDocument | None = None,
    default_facecam_ratio: float = 0.35,
    jump_cut_crossfade_ms: int = 15,
    pysubs2_module: Any = None,
) -> Path | None:
    """Shift per-clip `.ass` files onto the continuous compacted NLE timeline `{job_id}_timeline.ass`."""
    if not any(c.subtitles_path is not None and c.subtitles_path.is_file() for c in manifest.clips):
        return None

    if pysubs2_module is not None:
        pysubs2 = pysubs2_module
    else:
        try:
            import pysubs2 as _pysubs2

            pysubs2 = _pysubs2
        except ImportError:
            logger.warning("[Stage 5] pysubs2 unavailable; skipping timeline .ass generation.")
            return None

    spans = _timeline_spans(
        manifest,
        fps,
        tracking=tracking,
        default_facecam_ratio=default_facecam_ratio,
        jump_cut_crossfade_ms=jump_cut_crossfade_ms,
    )
    clip_bounds = _clip_timeline_bounds(spans)
    merged = pysubs2.SSAFile()
    merged.info["PlayResX"] = "1080"
    merged.info["PlayResY"] = "1920"
    merged.info["WrapStyle"] = "0"

    raw_events: list[tuple[int, int, int, str, str]] = []
    for clip, tl_start_s, tl_end_s, _, _ in clip_bounds:
        if clip.subtitles_path is None or not clip.subtitles_path.is_file():
            continue
        sub_doc = pysubs2.load(str(clip.subtitles_path), encoding="utf-8")
        offset_ms = _quantize_cs_ms(tl_start_s)
        max_clip_end_ms = max(offset_ms + 10, _quantize_cs_ms(tl_end_s))

        style_remap: dict[str, str] = {}
        for orig_name, style_obj in sub_doc.styles.items():
            namespaced = f"{clip.clip_id}_{orig_name}"
            merged.styles[namespaced] = style_obj.copy() if hasattr(style_obj, "copy") else style_obj
            style_remap[orig_name] = namespaced

        for ev in sub_doc.events:
            ev_s = offset_ms + _quantize_cs_ms(ev.start / 1000.0)
            ev_e = min(max_clip_end_ms, offset_ms + _quantize_cs_ms(ev.end / 1000.0))
            if ev_e <= ev_s:
                ev_e = ev_s + 10
            target_style = style_remap.get(ev.style, ev.style)
            raw_events.append((int(getattr(ev, "layer", 0)), ev_s, ev_e, ev.text, target_style))

    if not raw_events:
        return None

    events_by_layer: dict[int, list[tuple[int, int, str, str]]] = {}
    for layer_idx, ev_s, ev_e, text, style_name in raw_events:
        events_by_layer.setdefault(layer_idx, []).append((ev_s, ev_e, text, style_name))

    for layer_idx in sorted(events_by_layer):
        layer_events = events_by_layer[layer_idx]
        layer_events.sort(key=lambda item: (item[0], item[1]))
        clamped: list[tuple[int, int, str, str]] = []
        for s_ms, e_ms, text, style_name in layer_events:
            if clamped:
                ps, pe, pt, pst = clamped[-1]
                if s_ms <= ps:
                    s_ms = ps + 10
                if pe > s_ms:
                    clamped[-1] = (ps, s_ms, pt, pst)
                e_ms = max(s_ms + 10, e_ms)
            clamped.append((s_ms, e_ms, text, style_name))

        for s_ms, e_ms, text, style_name in clamped:
            merged.append(pysubs2.SSAEvent(layer=layer_idx, start=s_ms, end=e_ms, text=text, style=style_name))

    output_ass.parent.mkdir(parents=True, exist_ok=True)
    merged.save(str(output_ass), encoding="utf-8")
    return output_ass


def _resolve_clip_geometry(
    clip: ClipSpec,
    clip_tracking: ClipTracking | None,
) -> tuple[SplitScreenLayout | None, CropBox | None]:
    """Return representative `(split_layout, primary_crop)` for a clip."""
    if clip_tracking is None:
        return None, None
    if clip_tracking.layout_segments:
        seg = clip_tracking.layout_segments[0]
        if seg.split_layout is not None or seg.primary_crop is not None:
            return seg.split_layout, seg.primary_crop
    if clip_tracking.frames:
        splits = [f.split_layout for f in clip_tracking.frames if f.split_layout is not None]
        split_layout = splits[len(splits) // 2] if splits else None
        pcs = [f.primary_crop for f in clip_tracking.frames]
        mid = len(pcs) // 2
        w = pcs[mid].width
        h = pcs[mid].height
        max_right = max(b.x + b.width for b in pcs)
        max_bottom = max(b.y + b.height for b in pcs)
        x = max(0, min(int(round(median(b.x for b in pcs))), max(0, max_right - w)))
        y = max(0, min(int(round(median(b.y for b in pcs))), max(0, max_bottom - h)))
        primary_crop = CropBox(x=x, y=y, width=w, height=h)
        return split_layout, primary_crop
    return None, None


def _attach_mlt_crop_filter(
    entry: ET.Element,
    crop: CropBox,
    src_w: int,
    src_h: int,
    *,
    filter_id: str,
) -> None:
    """Attach native MLT `crop` filter (`use_profile=0`) matching exact pixel `CropBox`."""
    flt = ET.SubElement(entry, "filter", {"id": filter_id})
    _add_prop(flt, "mlt_service", "crop")
    _add_prop(flt, "use_profile", "0")
    _add_prop(flt, "center", "0")
    _add_prop(flt, "left", str(max(0, crop.x)))
    _add_prop(flt, "top", str(max(0, crop.y)))
    _add_prop(flt, "right", str(max(0, src_w - (crop.x + crop.width))))
    _add_prop(flt, "bottom", str(max(0, src_h - (crop.y + crop.height))))


def _attach_mlt_rect_transform(
    entry: ET.Element,
    *,
    service: str,
    rect_str: str,
    filter_id: str,
) -> None:
    """Attach MLT `qtblend` or `affine` rect placement for split-screen panes."""
    flt = ET.SubElement(entry, "filter", {"id": filter_id})
    _add_prop(flt, "mlt_service", service)
    if service == "affine":
        _add_prop(flt, "transition.rect", rect_str)
        _add_prop(flt, "transition.fill", "1")
        _add_prop(flt, "transition.distort", "0")
    else:
        _add_prop(flt, "rect", rect_str)
        _add_prop(flt, "compositing", "0")


def _attach_mlt_volume_filter(
    entry: ET.Element,
    gain_db: float,
    *,
    filter_id: str,
) -> None:
    flt = ET.SubElement(entry, "filter", {"id": filter_id})
    _add_prop(flt, "mlt_service", "volume")
    _add_prop(flt, "level", f"{gain_db:.2f}dB")


def _attach_v1_span_geometry(
    entry: ET.Element,
    span: TimelineSpan,
    *,
    service: str,
    width: int,
    height: int,
    src_w: int,
    src_h: int,
    filter_prefix: str,
    idx: int,
) -> None:
    """Attach native MLT V1 crop (+ split-screen bottom rect transform) for `span`."""
    if span.crop_mode == "split_facecam_gameplay" and span.split_layout is not None:
        top_h = int(round(height * span.split_layout.facecam_ratio))
        top_h -= top_h % 2
        bot_h = height - top_h
        _attach_mlt_crop_filter(
            entry,
            span.split_layout.gameplay_crop,
            src_w,
            src_h,
            filter_id=f"{filter_prefix}crop_v1_{idx}",
        )
        _attach_mlt_rect_transform(
            entry,
            service=service,
            rect_str=f"0 {top_h} {width} {bot_h} 1",
            filter_id=f"{filter_prefix}rect_v1_{idx}",
        )
    elif span.crop_mode == "vertical_9_16" and span.primary_crop is not None:
        _attach_mlt_crop_filter(
            entry,
            span.primary_crop,
            src_w,
            src_h,
            filter_id=f"{filter_prefix}crop_v1_{idx}",
        )
    elif span.crop_mode == "facecam_punchin":
        punch_crop = (
            span.primary_crop
            or span.facecam_only_crop
            or (span.split_layout.facecam_crop if span.split_layout is not None else None)
        )
        if punch_crop is not None:
            _attach_mlt_crop_filter(
                entry,
                punch_crop,
                src_w,
                src_h,
                filter_id=f"{filter_prefix}crop_v1_{idx}",
            )


def _attach_v2_span_geometry(
    entry: ET.Element,
    span: TimelineSpan,
    *,
    service: str,
    width: int,
    height: int,
    src_w: int,
    src_h: int,
    filter_prefix: str,
    idx: int,
) -> None:
    """Attach native MLT V2 facecam crop + top rect transform for split-screen `span`."""
    if span.split_layout is None:
        return
    top_h = int(round(height * span.split_layout.facecam_ratio))
    top_h -= top_h % 2
    _attach_mlt_crop_filter(
        entry,
        span.split_layout.facecam_crop,
        src_w,
        src_h,
        filter_id=f"{filter_prefix}crop_v2_{idx}",
    )
    _attach_mlt_rect_transform(
        entry,
        service=service,
        rect_str=f"0 0 {width} {top_h} 1",
        filter_id=f"{filter_prefix}rect_v2_{idx}",
    )


@dataclass(frozen=True, slots=True)
class _ProducerSpec:
    """Deduplicated MLT `<producer>` specification."""

    producer_id: str
    resource: str
    max_end_sec: float
    caption: str


@dataclass(frozen=True, slots=True)
class _ClipProducerRefs:
    """Per-clip MLT producer ID mapping for V1, V2, A1, and A2 tracks."""

    video_id: str
    facecam_id: str | None
    vocals_id: str
    accomp_id: str | None


@dataclass(frozen=True, slots=True)
class _NleProducerRegistry:
    """Ordered deduplicated producer lists and per-clip producer lookup."""

    is_multi_source: bool
    has_facecam_track: bool
    has_accompaniment: bool
    video_producers: list[_ProducerSpec]
    facecam_producers: list[_ProducerSpec]
    vocals_producers: list[_ProducerSpec]
    accomp_producers: list[_ProducerSpec]
    by_clip_id: dict[str, _ClipProducerRefs]


def _build_nle_producers(
    manifest: JobManifest,
    *,
    spans: Sequence[TimelineSpan],
    use_absolute_paths: bool,
    shotcut_ids: bool = False,
) -> _NleProducerRegistry:
    """Build single-pass shared producers or deduplicated per-clip Two-Pass MLT producers."""
    has_facecam_track = any(sp.crop_mode == "split_facecam_gameplay" for sp in spans) or any(
        c.crop_mode == "split_facecam_gameplay" for c in manifest.clips
    )
    has_accompaniment = (manifest.accompaniment_path is not None) or any(
        c.clip_accompaniment_path is not None for c in manifest.clips
    )
    is_multi_source = any(
        (c.clip_source_path is not None and c.clip_source_path != manifest.source_path)
        or (c.clip_vocals_path is not None and c.clip_vocals_path != manifest.vocals_path)
        or (
            c.clip_accompaniment_path is not None
            and c.clip_accompaniment_path != manifest.accompaniment_path
        )
        for c in manifest.clips
    )

    if not is_multi_source:
        max_end = max((c.end_sec for c in manifest.clips), default=30.0)
        source_res = _posix_resource(manifest.source_path, use_absolute_paths=use_absolute_paths)
        vocals_res = _posix_resource(
            manifest.vocals_path or manifest.source_path,
            use_absolute_paths=use_absolute_paths,
        )
        vid_pid = "producer0" if shotcut_ids else "producer_source_video"
        fc_pid = ("producer1" if shotcut_ids else "producer_source_facecam") if has_facecam_track else None
        voc_pid = "producer2" if shotcut_ids else "producer_audio_vocals"
        acc_pid = (
            ("producer3" if shotcut_ids else "producer_audio_accompaniment")
            if (has_accompaniment and manifest.accompaniment_path is not None)
            else None
        )

        video_producers = [
            _ProducerSpec(
                producer_id=vid_pid,
                resource=source_res,
                max_end_sec=max_end,
                caption="Source Gameplay" if shotcut_ids else "Source Gameplay Video",
            )
        ]
        facecam_producers = (
            [
                _ProducerSpec(
                    producer_id=fc_pid,
                    resource=source_res,
                    max_end_sec=max_end,
                    caption="Source Facecam" if shotcut_ids else "Source Facecam Overlay",
                )
            ]
            if fc_pid is not None
            else []
        )
        vocals_producers = [
            _ProducerSpec(
                producer_id=voc_pid,
                resource=vocals_res,
                max_end_sec=max_end,
                caption="Vocals Stem",
            )
        ]
        accomp_producers = (
            [
                _ProducerSpec(
                    producer_id=acc_pid,
                    resource=_posix_resource(
                        manifest.accompaniment_path,
                        use_absolute_paths=use_absolute_paths,
                    ),
                    max_end_sec=max_end,
                    caption="Accompaniment Stem",
                )
            ]
            if (acc_pid is not None and manifest.accompaniment_path is not None)
            else []
        )
        shared_refs = _ClipProducerRefs(
            video_id=vid_pid,
            facecam_id=fc_pid,
            vocals_id=voc_pid,
            accomp_id=acc_pid,
        )
        return _NleProducerRegistry(
            is_multi_source=False,
            has_facecam_track=has_facecam_track,
            has_accompaniment=bool(accomp_producers),
            video_producers=video_producers,
            facecam_producers=facecam_producers,
            vocals_producers=vocals_producers,
            accomp_producers=accomp_producers,
            by_clip_id={c.clip_id: shared_refs for c in manifest.clips},
        )

    split_clip_ids = {
        sp.clip.clip_id for sp in spans if sp.crop_mode == "split_facecam_gameplay"
    } | {c.clip_id for c in manifest.clips if c.crop_mode == "split_facecam_gameplay"}

    video_map: dict[str, tuple[str, str, float]] = {}
    facecam_map: dict[str, tuple[str, str, float]] = {}
    vocals_map: dict[str, tuple[str, str, float]] = {}
    accomp_map: dict[str, tuple[str, str, float]] = {}
    video_order: list[str] = []
    facecam_order: list[str] = []
    vocals_order: list[str] = []
    accomp_order: list[str] = []
    by_clip_id: dict[str, _ClipProducerRefs] = {}

    for clip in manifest.clips:
        v_path = clip.clip_source_path if clip.clip_source_path is not None else manifest.source_path
        v_res = _posix_resource(v_path, use_absolute_paths=use_absolute_paths)
        if v_res not in video_map:
            pid = f"producer_video_{len(video_order)}"
            video_map[v_res] = (pid, f"Source Gameplay ({v_path.name})", clip.end_sec)
            video_order.append(v_res)
        else:
            pid, cap, prev_end = video_map[v_res]
            video_map[v_res] = (pid, cap, max(prev_end, clip.end_sec))
        v_pid = video_map[v_res][0]

        fc_pid: str | None = None
        if has_facecam_track and clip.clip_id in split_clip_ids:
            if v_res not in facecam_map:
                pid = f"producer_facecam_{len(facecam_order)}"
                facecam_map[v_res] = (pid, f"Source Facecam ({v_path.name})", clip.end_sec)
                facecam_order.append(v_res)
            else:
                pid, cap, prev_end = facecam_map[v_res]
                facecam_map[v_res] = (pid, cap, max(prev_end, clip.end_sec))
            fc_pid = facecam_map[v_res][0]

        voc_path = (
            clip.clip_vocals_path
            if clip.clip_vocals_path is not None
            else (manifest.vocals_path or v_path)
        )
        voc_res = _posix_resource(voc_path, use_absolute_paths=use_absolute_paths)
        if voc_res not in vocals_map:
            pid = f"producer_vocals_{len(vocals_order)}"
            vocals_map[voc_res] = (pid, f"Vocals Stem ({voc_path.name})", clip.end_sec)
            vocals_order.append(voc_res)
        else:
            pid, cap, prev_end = vocals_map[voc_res]
            vocals_map[voc_res] = (pid, cap, max(prev_end, clip.end_sec))
        voc_pid = vocals_map[voc_res][0]

        acc_path = (
            clip.clip_accompaniment_path
            if clip.clip_accompaniment_path is not None
            else manifest.accompaniment_path
        )
        acc_pid: str | None = None
        if acc_path is not None:
            acc_res = _posix_resource(acc_path, use_absolute_paths=use_absolute_paths)
            if acc_res not in accomp_map:
                pid = f"producer_accomp_{len(accomp_order)}"
                accomp_map[acc_res] = (pid, f"Accompaniment Stem ({acc_path.name})", clip.end_sec)
                accomp_order.append(acc_res)
            else:
                pid, cap, prev_end = accomp_map[acc_res]
                accomp_map[acc_res] = (pid, cap, max(prev_end, clip.end_sec))
            acc_pid = accomp_map[acc_res][0]

        by_clip_id[clip.clip_id] = _ClipProducerRefs(
            video_id=v_pid,
            facecam_id=fc_pid,
            vocals_id=voc_pid,
            accomp_id=acc_pid,
        )

    return _NleProducerRegistry(
        is_multi_source=True,
        has_facecam_track=has_facecam_track,
        has_accompaniment=bool(accomp_order),
        video_producers=[
            _ProducerSpec(video_map[r][0], r, video_map[r][2], video_map[r][1]) for r in video_order
        ],
        facecam_producers=[
            _ProducerSpec(facecam_map[r][0], r, facecam_map[r][2], facecam_map[r][1])
            for r in facecam_order
        ],
        vocals_producers=[
            _ProducerSpec(vocals_map[r][0], r, vocals_map[r][2], vocals_map[r][1]) for r in vocals_order
        ],
        accomp_producers=[
            _ProducerSpec(accomp_map[r][0], r, accomp_map[r][2], accomp_map[r][1]) for r in accomp_order
        ],
        by_clip_id=by_clip_id,
    )


def _compilation_as_export_manifest(
    manifest: JobManifest,
    *,
    tracking: TrackingDocument | None = None,
) -> tuple[JobManifest, Path | None]:
    """Convert `manifest.compilation` segments into a proxy `JobManifest` for NLE XML export."""
    comp = manifest.compilation
    if comp is None or not comp.segments:
        return manifest, None

    tracking_map = {c.clip_id: c for c in tracking.clips} if tracking is not None else {}
    proxy_clips: list[ClipSpec] = []
    used_ids: set[str] = set()
    for idx, seg in enumerate(comp.segments, start=1):
        cid = seg.segment_id
        if cid in used_ids:
            cid = f"{seg.segment_id}_{idx}"
        used_ids.add(cid)

        clip_track = tracking_map.get(seg.segment_id)
        c_mode: CropMode = clip_track.crop_mode if clip_track is not None else "vertical_9_16"
        seg_src = seg.clip_source_path if seg.clip_source_path is not None else manifest.source_path
        same_root_src = seg_src == manifest.source_path
        seg_voc = (
            seg.vocals_path
            if seg.vocals_path is not None
            else (manifest.vocals_path if same_root_src else None)
        )
        seg_acc = (
            seg.accompaniment_path
            if seg.accompaniment_path is not None
            else (manifest.accompaniment_path if same_root_src else None)
        )

        if seg.chapter_label and seg.chapter_label.strip():
            seg_title = seg.chapter_label.strip()
        elif seg.matched_keywords:
            seg_title = f"{seg.segment_id}: {', '.join(seg.matched_keywords[:3])}"
        else:
            seg_title = seg.segment_id

        seg_audio_stats = seg.audio_stats if seg.audio_stats is not None else comp.audio_stats
        proxy_clips.append(
            ClipSpec(
                clip_id=cid,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                title=seg_title,
                crop_mode=c_mode,
                subtitles_path=comp.subtitle_path,
                audio_stats=seg_audio_stats,
                clip_source_path=seg_src,
                clip_vocals_path=seg_voc,
                clip_accompaniment_path=seg_acc,
                clip_mode=comp.mode,
                source_id=seg.source_id,
                chapter_label=seg.chapter_label,
                creator_credit=seg.creator_credit,
                matched_keywords=list(seg.matched_keywords),
                censor_spans=list(seg.censor_spans),
            )
        )

    proxy_manifest = JobManifest(
        job_id=manifest.job_id,
        source_path=proxy_clips[0].clip_source_path or manifest.source_path,
        vocals_path=None,
        accompaniment_path=None,
        clips=proxy_clips,
        clip_mode=comp.mode,
        extra_sources=list(manifest.extra_sources),
        compilation=comp,
    )
    return proxy_manifest, comp.subtitle_path


def build_kdenlive_xml(
    manifest: JobManifest,
    *,
    tracking: TrackingDocument | None = None,
    fps: float | None = None,
    width: int = 1080,
    height: int = 1920,
    timeline_ass_path: Path | None = None,
    use_absolute_paths: bool = True,
    apply_tracking_geometry: bool = True,
    apply_audio_filters: bool = True,
    accompaniment_gain_db: float = -9.0,
    default_facecam_ratio: float = 0.35,
    jump_cut_crossfade_ms: int = 15,
) -> str:
    """Generate a valid `.kdenlive` (MLT XML) project with synced sub-entries, crops, audio, and `.ass`."""
    resolved_fps = (
        float(fps)
        if (fps is not None and fps > 0.0)
        else (float(tracking.fps) if (tracking is not None and tracking.fps > 0.0) else 30.0)
    )
    src_w = tracking.frame_width if tracking is not None else 1920
    src_h = tracking.frame_height if tracking is not None else 1080

    export_manifest, comp_ass = _compilation_as_export_manifest(manifest, tracking=tracking)
    effective_ass = timeline_ass_path if timeline_ass_path is not None else comp_ass

    spans = _timeline_spans(
        export_manifest,
        resolved_fps,
        tracking=tracking,
        default_facecam_ratio=default_facecam_ratio,
        jump_cut_crossfade_ms=jump_cut_crossfade_ms,
    )
    clip_bounds = _clip_timeline_bounds(spans)
    total_tl_frames = max(1, (spans[-1].tl_out_f + 1) if spans else 1)
    total_tl_out_f = total_tl_frames - 1

    registry = _build_nle_producers(
        export_manifest,
        spans=spans,
        use_absolute_paths=use_absolute_paths,
        shotcut_ids=False,
    )
    timeline_ass_res = (
        _posix_resource(effective_ass, use_absolute_paths=use_absolute_paths)
        if effective_ass is not None
        else None
    )

    root = ET.Element(
        "mlt",
        {
            "LC_NUMERIC": "C",
            "producer": "main_bin",
            "version": "7.22.0",
            "root": "" if use_absolute_paths else ".",
        },
    )
    _build_profile_element(root, width=width, height=height, fps=resolved_fps)

    black = ET.SubElement(root, "producer", {"id": "black_track", "in": "0", "out": str(total_tl_out_f)})
    _add_prop(black, "resource", "0")
    _add_prop(black, "mlt_service", "color")

    all_media_producers = [
        *registry.video_producers,
        *registry.facecam_producers,
        *registry.vocals_producers,
        *registry.accomp_producers,
    ]
    for spec in all_media_producers:
        prod_out_f = max(1, seconds_to_frames(spec.max_end_sec, resolved_fps))
        prod = ET.SubElement(
            root,
            "producer",
            {"id": spec.producer_id, "in": "0", "out": str(prod_out_f)},
        )
        _add_prop(prod, "resource", spec.resource)
        _add_prop(prod, "mlt_service", "avformat")
        _add_prop(prod, "kdenlive:clipname", spec.caption)

    main_bin = ET.SubElement(root, "playlist", {"id": "main_bin"})
    _add_prop(main_bin, "kdenlive:docproperties.version", "1.1")
    _add_prop(main_bin, "kdenlive:docproperties.profile", f"vertical_{width}x{height}")
    _add_prop(main_bin, "kdenlive:docproperties.documentid", manifest.job_id)

    guides = [
        {"pos": tl_in_f, "comment": clip.title, "type": 0}
        for (clip, _, _, tl_in_f, _) in clip_bounds
    ]
    _add_prop(main_bin, "kdenlive:docproperties.guides", json.dumps(guides))

    if timeline_ass_res is not None:
        subtitles_list = [{"file": timeline_ass_res, "name": f"{manifest.job_id}_timeline"}]
    else:
        subtitles_list = [
            {
                "file": _posix_resource(clip.subtitles_path, use_absolute_paths=use_absolute_paths),
                "name": clip.clip_id,
            }
            for clip in export_manifest.clips
            if clip.subtitles_path is not None
        ]
    _add_prop(main_bin, "kdenlive:docproperties.subtitlesList", json.dumps(subtitles_list))

    for spec in all_media_producers:
        prod_out_f = max(1, seconds_to_frames(spec.max_end_sec, resolved_fps))
        ET.SubElement(main_bin, "entry", {"producer": spec.producer_id, "in": "0", "out": str(prod_out_f)})

    track_ids: list[tuple[str, str]] = []

    pl_v1 = ET.SubElement(root, "playlist", {"id": "playlist_video_gameplay"})
    _add_prop(pl_v1, "kdenlive:track_name", "V1 Gameplay")
    for idx, sp in enumerate(spans):
        refs = registry.by_clip_id[sp.clip.clip_id]
        ent = ET.SubElement(
            pl_v1,
            "entry",
            {"producer": refs.video_id, "in": str(sp.src_in_f), "out": str(sp.src_out_f)},
        )
        _add_prop(ent, "kdenlive:clipname", sp.clip.title)
        if apply_tracking_geometry:
            _attach_v1_span_geometry(
                ent,
                sp,
                service="qtblend",
                width=width,
                height=height,
                src_w=src_w,
                src_h=src_h,
                filter_prefix="",
                idx=idx,
            )
    track_ids.append(("playlist_video_gameplay", "audio"))

    if registry.has_facecam_track:
        pl_v2 = ET.SubElement(root, "playlist", {"id": "playlist_video_facecam"})
        _add_prop(pl_v2, "kdenlive:track_name", "V2 Facecam")
        for idx, sp in enumerate(spans):
            refs = registry.by_clip_id[sp.clip.clip_id]
            if sp.crop_mode == "split_facecam_gameplay" and refs.facecam_id is not None:
                ent = ET.SubElement(
                    pl_v2,
                    "entry",
                    {"producer": refs.facecam_id, "in": str(sp.src_in_f), "out": str(sp.src_out_f)},
                )
                _add_prop(ent, "kdenlive:clipname", f"{sp.clip.title} (Facecam)")
                if apply_tracking_geometry:
                    _attach_v2_span_geometry(
                        ent,
                        sp,
                        service="qtblend",
                        width=width,
                        height=height,
                        src_w=src_w,
                        src_h=src_h,
                        filter_prefix="",
                        idx=idx,
                    )
            else:
                ET.SubElement(pl_v2, "blank", {"length": str((sp.src_out_f - sp.src_in_f) + 1)})
        track_ids.append(("playlist_video_facecam", "audio"))

    pl_a1 = ET.SubElement(root, "playlist", {"id": "playlist_audio_vocals"})
    _add_prop(pl_a1, "kdenlive:audio_track", "1")
    _add_prop(pl_a1, "kdenlive:track_name", "A1 Vocals")
    for idx, sp in enumerate(spans):
        refs = registry.by_clip_id[sp.clip.clip_id]
        ent = ET.SubElement(
            pl_a1,
            "entry",
            {"producer": refs.vocals_id, "in": str(sp.src_in_f), "out": str(sp.src_out_f)},
        )
        if apply_audio_filters and sp.clip.audio_stats is not None and sp.clip.audio_stats.applied_gain_db is not None:
            _attach_mlt_volume_filter(ent, sp.clip.audio_stats.applied_gain_db, filter_id=f"vol_a1_{idx}")
    track_ids.append(("playlist_audio_vocals", "video"))

    if registry.has_accompaniment:
        pl_a2 = ET.SubElement(root, "playlist", {"id": "playlist_audio_accompaniment"})
        _add_prop(pl_a2, "kdenlive:audio_track", "1")
        _add_prop(pl_a2, "kdenlive:track_name", "A2 Accompaniment")
        for idx, sp in enumerate(spans):
            refs = registry.by_clip_id[sp.clip.clip_id]
            if refs.accomp_id is None:
                ET.SubElement(pl_a2, "blank", {"length": str((sp.src_out_f - sp.src_in_f) + 1)})
                continue
            ent = ET.SubElement(
                pl_a2,
                "entry",
                {"producer": refs.accomp_id, "in": str(sp.src_in_f), "out": str(sp.src_out_f)},
            )
            if apply_audio_filters:
                extra_gain = (
                    sp.clip.audio_stats.applied_gain_db
                    if (sp.clip.audio_stats is not None and sp.clip.audio_stats.applied_gain_db is not None)
                    else 0.0
                )
                _attach_mlt_volume_filter(
                    ent,
                    accompaniment_gain_db + extra_gain,
                    filter_id=f"vol_a2_{idx}",
                )
        track_ids.append(("playlist_audio_accompaniment", "video"))

    tractor = ET.SubElement(root, "tractor", {"id": "maintractor", "in": "0", "out": str(total_tl_out_f)})
    _add_prop(tractor, "kdenlive:projectTractor", "1")

    multitrack = ET.SubElement(tractor, "multitrack")
    ET.SubElement(multitrack, "track", {"producer": "black_track"})
    for idx, (tid, hide_mode) in enumerate(track_ids, start=1):
        ET.SubElement(multitrack, "track", {"producer": tid, "hide": hide_mode})
        if hide_mode == "video":
            tr_mix = ET.SubElement(tractor, "transition", {"id": f"transition_mix_{idx}"})
            _add_prop(tr_mix, "a_track", "0")
            _add_prop(tr_mix, "b_track", str(idx))
            _add_prop(tr_mix, "mlt_service", "mix")
            _add_prop(tr_mix, "always_active", "1")
            _add_prop(tr_mix, "sum", "1")
        elif tid == "playlist_video_facecam":
            tr_blend = ET.SubElement(tractor, "transition", {"id": f"transition_qtblend_{idx}"})
            _add_prop(tr_blend, "a_track", "1")
            _add_prop(tr_blend, "b_track", str(idx))
            _add_prop(tr_blend, "mlt_service", "qtblend")
            _add_prop(tr_blend, "compositing", "0")

    if timeline_ass_res is not None:
        flt = ET.SubElement(
            tractor,
            "filter",
            {"id": "filter_subtitle_timeline", "in": "0", "out": str(total_tl_out_f)},
        )
        _add_prop(flt, "mlt_service", "avfilter.subtitles")
        _add_prop(flt, "av.filename", timeline_ass_res)
    else:
        for sub_idx, (clip, _, _, tl_in_f, tl_out_f) in enumerate(clip_bounds):
            if clip.subtitles_path is None:
                continue
            flt = ET.SubElement(
                tractor,
                "filter",
                {"id": f"filter_subtitle_{sub_idx}", "in": str(tl_in_f), "out": str(tl_out_f)},
            )
            _add_prop(flt, "mlt_service", "avfilter.subtitles")
            _add_prop(
                flt,
                "av.filename",
                _posix_resource(clip.subtitles_path, use_absolute_paths=use_absolute_paths),
            )

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode")


def build_shotcut_xml(
    manifest: JobManifest,
    *,
    tracking: TrackingDocument | None = None,
    fps: float | None = None,
    width: int = 1080,
    height: int = 1920,
    timeline_ass_path: Path | None = None,
    use_absolute_paths: bool = True,
    apply_tracking_geometry: bool = True,
    apply_audio_filters: bool = True,
    accompaniment_gain_db: float = -9.0,
    default_facecam_ratio: float = 0.35,
    jump_cut_crossfade_ms: int = 15,
) -> str:
    """Generate a Shotcut-compatible `.mlt` XML project with -1 frame `out` fix, sub-entries, and timeline `.ass`."""
    resolved_fps = (
        float(fps)
        if (fps is not None and fps > 0.0)
        else (float(tracking.fps) if (tracking is not None and tracking.fps > 0.0) else 30.0)
    )
    src_w = tracking.frame_width if tracking is not None else 1920
    src_h = tracking.frame_height if tracking is not None else 1080

    export_manifest, comp_ass = _compilation_as_export_manifest(manifest, tracking=tracking)
    effective_ass = timeline_ass_path if timeline_ass_path is not None else comp_ass

    spans = _timeline_spans(
        export_manifest,
        resolved_fps,
        tracking=tracking,
        default_facecam_ratio=default_facecam_ratio,
        jump_cut_crossfade_ms=jump_cut_crossfade_ms,
    )
    clip_bounds = _clip_timeline_bounds(spans)
    total_tl_frames = max(1, (spans[-1].tl_out_f + 1) if spans else 1)
    total_tl_out_tc = seconds_to_mlt_timecode(max(0, total_tl_frames - 1) / resolved_fps)

    registry = _build_nle_producers(
        export_manifest,
        spans=spans,
        use_absolute_paths=use_absolute_paths,
        shotcut_ids=True,
    )
    timeline_ass_res = (
        _posix_resource(effective_ass, use_absolute_paths=use_absolute_paths)
        if effective_ass is not None
        else None
    )

    root = ET.Element(
        "mlt",
        {
            "LC_NUMERIC": "C",
            "version": "7.22.0",
            "title": f"OmniClips Studio - {manifest.job_id}",
            "producer": "main_bin",
            "root": "" if use_absolute_paths else ".",
        },
    )
    _build_profile_element(root, width=width, height=height, fps=resolved_fps)

    bg = ET.SubElement(root, "producer", {"id": "black", "in": "00:00:00.000", "out": total_tl_out_tc})
    _add_prop(bg, "mlt_service", "color")
    _add_prop(bg, "resource", "#000000")

    all_media_producers = [
        *registry.video_producers,
        *registry.facecam_producers,
        *registry.vocals_producers,
        *registry.accomp_producers,
    ]
    for spec in all_media_producers:
        prod = ET.SubElement(
            root,
            "producer",
            {
                "id": spec.producer_id,
                "in": "00:00:00.000",
                "out": seconds_to_mlt_timecode(spec.max_end_sec),
            },
        )
        _add_prop(prod, "mlt_service", "avformat")
        _add_prop(prod, "resource", spec.resource)
        _add_prop(prod, "shotcut:caption", spec.caption)

    main_bin = ET.SubElement(root, "playlist", {"id": "main_bin"})
    markers = [
        {
            "text": clip.title,
            "start": seconds_to_mlt_timecode(tl_start_s),
            "end": seconds_to_mlt_timecode(tl_end_s),
            "color": "#00d4ff",
        }
        for (clip, tl_start_s, tl_end_s, _, _) in clip_bounds
    ]
    _add_prop(main_bin, "shotcut:markers", json.dumps(markers))
    for spec in registry.video_producers:
        ET.SubElement(
            main_bin,
            "entry",
            {
                "producer": spec.producer_id,
                "in": "00:00:00.000",
                "out": seconds_to_mlt_timecode(spec.max_end_sec),
            },
        )

    tracks_meta: list[tuple[str, str]] = []

    pl_v1 = ET.SubElement(root, "playlist", {"id": "playlist0"})
    _add_prop(pl_v1, "shotcut:video", "1")
    _add_prop(pl_v1, "shotcut:name", "V1 Gameplay")
    for idx, sp in enumerate(spans):
        refs = registry.by_clip_id[sp.clip.clip_id]
        ent = ET.SubElement(
            pl_v1,
            "entry",
            {
                "producer": refs.video_id,
                "in": seconds_to_mlt_timecode(sp.src_in_f / resolved_fps),
                "out": seconds_to_mlt_timecode(sp.src_out_f / resolved_fps),
            },
        )
        _add_prop(ent, "shotcut:caption", sp.clip.title)
        if apply_tracking_geometry:
            _attach_v1_span_geometry(
                ent,
                sp,
                service="affine",
                width=width,
                height=height,
                src_w=src_w,
                src_h=src_h,
                filter_prefix="sc_",
                idx=idx,
            )
    tracks_meta.append(("playlist0", "audio"))

    if registry.has_facecam_track:
        pl_v2 = ET.SubElement(root, "playlist", {"id": "playlist1"})
        _add_prop(pl_v2, "shotcut:video", "1")
        _add_prop(pl_v2, "shotcut:name", "V2 Facecam")
        for idx, sp in enumerate(spans):
            refs = registry.by_clip_id[sp.clip.clip_id]
            if sp.crop_mode == "split_facecam_gameplay" and refs.facecam_id is not None:
                ent = ET.SubElement(
                    pl_v2,
                    "entry",
                    {
                        "producer": refs.facecam_id,
                        "in": seconds_to_mlt_timecode(sp.src_in_f / resolved_fps),
                        "out": seconds_to_mlt_timecode(sp.src_out_f / resolved_fps),
                    },
                )
                if apply_tracking_geometry:
                    _attach_v2_span_geometry(
                        ent,
                        sp,
                        service="affine",
                        width=width,
                        height=height,
                        src_w=src_w,
                        src_h=src_h,
                        filter_prefix="sc_",
                        idx=idx,
                    )
            else:
                dur_tc = seconds_to_mlt_timecode(((sp.src_out_f - sp.src_in_f) + 1) / resolved_fps)
                ET.SubElement(pl_v2, "blank", {"length": dur_tc})
        tracks_meta.append(("playlist1", "audio"))

    pl_a1 = ET.SubElement(root, "playlist", {"id": "playlist2"})
    _add_prop(pl_a1, "shotcut:audio", "1")
    _add_prop(pl_a1, "shotcut:name", "A1 Vocals")
    for idx, sp in enumerate(spans):
        refs = registry.by_clip_id[sp.clip.clip_id]
        ent = ET.SubElement(
            pl_a1,
            "entry",
            {
                "producer": refs.vocals_id,
                "in": seconds_to_mlt_timecode(sp.src_in_f / resolved_fps),
                "out": seconds_to_mlt_timecode(sp.src_out_f / resolved_fps),
            },
        )
        if apply_audio_filters and sp.clip.audio_stats is not None and sp.clip.audio_stats.applied_gain_db is not None:
            _attach_mlt_volume_filter(ent, sp.clip.audio_stats.applied_gain_db, filter_id=f"sc_vol_a1_{idx}")
    tracks_meta.append(("playlist2", "video"))

    if registry.has_accompaniment:
        pl_a2 = ET.SubElement(root, "playlist", {"id": "playlist3"})
        _add_prop(pl_a2, "shotcut:audio", "1")
        _add_prop(pl_a2, "shotcut:name", "A2 Accompaniment")
        for idx, sp in enumerate(spans):
            refs = registry.by_clip_id[sp.clip.clip_id]
            if refs.accomp_id is None:
                dur_tc = seconds_to_mlt_timecode(((sp.src_out_f - sp.src_in_f) + 1) / resolved_fps)
                ET.SubElement(pl_a2, "blank", {"length": dur_tc})
                continue
            ent = ET.SubElement(
                pl_a2,
                "entry",
                {
                    "producer": refs.accomp_id,
                    "in": seconds_to_mlt_timecode(sp.src_in_f / resolved_fps),
                    "out": seconds_to_mlt_timecode(sp.src_out_f / resolved_fps),
                },
            )
            if apply_audio_filters:
                extra_gain = (
                    sp.clip.audio_stats.applied_gain_db
                    if (sp.clip.audio_stats is not None and sp.clip.audio_stats.applied_gain_db is not None)
                    else 0.0
                )
                _attach_mlt_volume_filter(
                    ent,
                    accompaniment_gain_db + extra_gain,
                    filter_id=f"sc_vol_a2_{idx}",
                )
        tracks_meta.append(("playlist3", "video"))

    tractor = ET.SubElement(
        root,
        "tractor",
        {"id": "tractor0", "in": "00:00:00.000", "out": total_tl_out_tc},
    )
    _add_prop(tractor, "shotcut", "1")
    _add_prop(tractor, "shotcut:projectAudioChannels", "2")

    multitrack = ET.SubElement(tractor, "multitrack")
    ET.SubElement(multitrack, "track", {"producer": "black"})
    for idx, (tid, hide_mode) in enumerate(tracks_meta, start=1):
        ET.SubElement(multitrack, "track", {"producer": tid, "hide": hide_mode})
        if hide_mode == "video":
            tr_mix = ET.SubElement(tractor, "transition", {"id": f"transition_mix_{idx}"})
            _add_prop(tr_mix, "a_track", "0")
            _add_prop(tr_mix, "b_track", str(idx))
            _add_prop(tr_mix, "mlt_service", "mix")
        elif tid == "playlist1":
            tr_blend = ET.SubElement(tractor, "transition", {"id": f"transition_blend_{idx}"})
            _add_prop(tr_blend, "a_track", "1")
            _add_prop(tr_blend, "b_track", str(idx))
            _add_prop(tr_blend, "mlt_service", "frei0r.cairoblend")

    if timeline_ass_res is not None:
        flt = ET.SubElement(
            tractor,
            "filter",
            {
                "id": "filter_subtitles_timeline",
                "in": "00:00:00.000",
                "out": total_tl_out_tc,
            },
        )
        _add_prop(flt, "mlt_service", "avfilter.subtitles")
        _add_prop(flt, "av.filename", timeline_ass_res)
    else:
        for sub_idx, (clip, _, _, tl_in_f, tl_out_f) in enumerate(clip_bounds):
            if clip.subtitles_path is None:
                continue
            flt = ET.SubElement(
                tractor,
                "filter",
                {
                    "id": f"filter_subtitles_{sub_idx}",
                    "in": seconds_to_mlt_timecode(tl_in_f / resolved_fps),
                    "out": seconds_to_mlt_timecode(tl_out_f / resolved_fps),
                },
            )
            _add_prop(flt, "mlt_service", "avfilter.subtitles")
            _add_prop(
                flt,
                "av.filename",
                _posix_resource(clip.subtitles_path, use_absolute_paths=use_absolute_paths),
            )

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode")


_ASS_OVERRIDE_TAG_RE = re.compile(r"\{[^}]*\}")
_ASS_HARD_BREAK_RE = re.compile(r"\\[Nn]")


def _file_uri(path: Path | str, *, use_absolute_paths: bool = True) -> str:
    """Return an RFC-3986 `file://` URI (or URL-encoded relative `file:` URI) for NLE interchange."""
    p = Path(path)
    if use_absolute_paths:
        return p.resolve().as_uri()
    posix_rel = p.as_posix().lstrip("./")
    return "file:./" + quote(posix_rel, safe="/-_.~")


def _frames_to_fcpxml_time(frames: int, fps_num: int, fps_den: int) -> str:
    """Format an integer frame count as an exact FCPXML rational time string (`0s`, `2s`, `1001/30000s`)."""
    if frames <= 0 or fps_num <= 0 or fps_den <= 0:
        return "0s"
    frac = Fraction(int(frames) * int(fps_den), int(fps_num))
    return f"{frac.numerator}s" if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}s"


def _compute_normalized_crop(crop: CropBox, src_w: int, src_h: int) -> dict[str, float]:
    """Convert pixel `CropBox` coordinates into clamped percentage trims `[0.0, 100.0]`."""
    safe_w = max(1, int(src_w))
    safe_h = max(1, int(src_h))
    left = max(0.0, min(100.0, (float(crop.x) / safe_w) * 100.0))
    top = max(0.0, min(100.0, (float(crop.y) / safe_h) * 100.0))
    right = max(0.0, min(100.0, ((safe_w - (crop.x + crop.width)) / safe_w) * 100.0))
    bottom = max(0.0, min(100.0, ((safe_h - (crop.y + crop.height)) / safe_h) * 100.0))
    return {
        "left": round(left, 4),
        "top": round(top, 4),
        "right": round(right, 4),
        "bottom": round(bottom, 4),
    }


def _strip_ass_text(raw_text: str) -> str:
    """Strip ASS override blocks and normalize line breaks for plain-text subtitle sidecars."""
    cleaned = _ASS_OVERRIDE_TAG_RE.sub("", raw_text or "")
    cleaned = _ASS_HARD_BREAK_RE.sub("\n", cleaned)
    cleaned = cleaned.replace(r"\h", " ")
    lines = [" ".join(line.split()) for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line)


def _format_srt_timestamp(ms: int) -> str:
    """Format milliseconds as SubRip `HH:MM:SS,mmm`."""
    total_ms = max(0, int(ms))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _extract_plain_subtitle_cues(
    ass_path: Path | None,
    *,
    pysubs2_module: Any = None,
) -> list[tuple[int, int, str]]:
    """Extract monotonic, deduplicated `(start_ms, end_ms, text)` cues from an `.ass` file."""
    if ass_path is None or not ass_path.is_file():
        return []

    if pysubs2_module is not None:
        pysubs2 = pysubs2_module
    else:
        try:
            import pysubs2 as _pysubs2

            pysubs2 = _pysubs2
        except ImportError:
            logger.warning("[Stage 5] pysubs2 unavailable; skipping plain subtitle cue extraction.")
            return []

    try:
        sub_doc = pysubs2.load(str(ass_path), encoding="utf-8")
    except Exception as exc:
        logger.warning("[Stage 5] Failed reading subtitles '%s': %s", ass_path, exc)
        return []

    raw_cues: list[tuple[int, int, str]] = []
    for ev in sub_doc.events:
        if getattr(ev, "is_comment", False):
            continue
        if int(getattr(ev, "layer", 0)) != 0:
            continue
        style_name = str(getattr(ev, "style", "") or "")
        if "HookTitle" in style_name or "Counter" in style_name:
            continue
        plain = _strip_ass_text(str(getattr(ev, "text", "") or ""))
        if not plain:
            continue
        s_ms = max(0, int(ev.start))
        e_ms = max(s_ms + 10, int(ev.end))
        raw_cues.append((s_ms, e_ms, plain))

    if not raw_cues:
        return []

    raw_cues.sort(key=lambda item: (item[0], item[1]))
    merged: list[tuple[int, int, str]] = []
    for s_ms, e_ms, text in raw_cues:
        if merged:
            prev_s, prev_e, prev_text = merged[-1]
            if text.lower() == prev_text.lower() and s_ms <= prev_e + 120:
                merged[-1] = (prev_s, max(prev_e, e_ms), prev_text)
                continue
            if s_ms < prev_e:
                if s_ms <= prev_s:
                    s_ms = prev_s + 10
                else:
                    merged[-1] = (prev_s, s_ms, prev_text)
            e_ms = max(s_ms + 10, e_ms)
        merged.append((s_ms, e_ms, text))
    return merged


def build_timeline_srt(
    manifest: JobManifest,
    output_srt: Path,
    *,
    timeline_ass_path: Path | None = None,
    fps: float = 30.0,
    tracking: TrackingDocument | None = None,
    default_facecam_ratio: float = 0.35,
    jump_cut_crossfade_ms: int = 15,
    pysubs2_module: Any = None,
) -> Path | None:
    """Convert `{job_id}_timeline.ass` (or per-clip `.ass` files) into a clean SubRip `.srt` sidecar."""
    source_ass = timeline_ass_path
    temp_ass: Path | None = None
    if source_ass is None or not source_ass.is_file():
        candidate_temp = output_srt.with_suffix(".ass")
        built = build_timeline_subtitles(
            manifest,
            candidate_temp,
            fps=fps,
            tracking=tracking,
            default_facecam_ratio=default_facecam_ratio,
            jump_cut_crossfade_ms=jump_cut_crossfade_ms,
            pysubs2_module=pysubs2_module,
        )
        if built is None:
            return None
        source_ass = built
        temp_ass = built

    cues = _extract_plain_subtitle_cues(source_ass, pysubs2_module=pysubs2_module)
    if not cues:
        return None

    blocks: list[str] = []
    for idx, (s_ms, e_ms, text) in enumerate(cues, start=1):
        blocks.append(f"{idx}\n{_format_srt_timestamp(s_ms)} --> {_format_srt_timestamp(e_ms)}\n{text}")

    output_srt.parent.mkdir(parents=True, exist_ok=True)
    output_srt.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    if temp_ass is not None and timeline_ass_path is not None and temp_ass != timeline_ass_path:
        temp_ass.unlink(missing_ok=True)
    return output_srt


def _resolve_timeline_context(
    manifest: JobManifest,
    *,
    tracking: TrackingDocument | None,
    fps: float | None,
    timeline_ass_path: Path | None,
    default_facecam_ratio: float,
    jump_cut_crossfade_ms: int,
    use_absolute_paths: bool,
    shotcut_ids: bool = False,
) -> tuple[
    float,
    int,
    int,
    int,
    int,
    JobManifest,
    Path | None,
    list[TimelineSpan],
    list[tuple[ClipSpec, float, float, int, int]],
    int,
    _NleProducerRegistry,
]:
    """Shared context builder keeping all 5 NLE timeline exporters frame-locked."""
    resolved_fps = (
        float(fps)
        if (fps is not None and fps > 0.0)
        else (float(tracking.fps) if (tracking is not None and tracking.fps > 0.0) else 30.0)
    )
    fps_num, fps_den = _fps_fraction(resolved_fps)
    src_w = tracking.frame_width if tracking is not None else 1920
    src_h = tracking.frame_height if tracking is not None else 1080
    export_manifest, comp_ass = _compilation_as_export_manifest(manifest, tracking=tracking)
    effective_ass = timeline_ass_path if timeline_ass_path is not None else comp_ass
    spans = _timeline_spans(
        export_manifest,
        resolved_fps,
        tracking=tracking,
        default_facecam_ratio=default_facecam_ratio,
        jump_cut_crossfade_ms=jump_cut_crossfade_ms,
    )
    clip_bounds = _clip_timeline_bounds(spans)
    total_tl_frames = max(1, (spans[-1].tl_out_f + 1) if spans else 1)
    registry = _build_nle_producers(
        export_manifest,
        spans=spans,
        use_absolute_paths=use_absolute_paths,
        shotcut_ids=shotcut_ids,
    )
    return (
        resolved_fps,
        fps_num,
        fps_den,
        src_w,
        src_h,
        export_manifest,
        effective_ass,
        spans,
        clip_bounds,
        total_tl_frames,
        registry,
    )


def _attach_fcpxml_geometry(
    parent: ET.Element,
    crop: CropBox,
    *,
    src_w: int,
    src_h: int,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    pos_x: float = 0.0,
    pos_y: float = 0.0,
) -> None:
    """Attach FCPXML `<adjust-crop>` trim percentages and `<adjust-transform>` placement."""
    norm = _compute_normalized_crop(crop, src_w, src_h)
    adj_crop = ET.SubElement(parent, "adjust-crop", {"mode": "trim"})
    ET.SubElement(
        adj_crop,
        "trim-rect",
        {
            "left": f"{norm['left']:.4f}",
            "top": f"{norm['top']:.4f}",
            "right": f"{norm['right']:.4f}",
            "bottom": f"{norm['bottom']:.4f}",
        },
    )
    ET.SubElement(
        parent,
        "adjust-transform",
        {
            "position": f"{pos_x:.2f} {pos_y:.2f}",
            "scale": f"{scale_x:.4f} {scale_y:.4f}",
        },
    )


def _parse_srt_cues(srt_path: Path | None) -> list[tuple[int, int, str]]:
    """Parse a UTF-8 `.srt` sidecar back into `(start_ms, end_ms, text)` cues."""
    if srt_path is None or not srt_path.is_file():
        return []
    text = srt_path.read_text(encoding="utf-8-sig")
    tc_re = re.compile(
        r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})"
    )

    def _to_ms(h: str, m: str, s: str, ms: str) -> int:
        return (((int(h) * 60) + int(m)) * 60 + int(s)) * 1000 + int(ms)

    cues: list[tuple[int, int, str]] = []
    for block in re.split(r"\r?\n\r?\n+", text.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        tc_idx = 1 if tc_re.match(lines[1]) else (0 if tc_re.match(lines[0]) else -1)
        if tc_idx < 0:
            continue
        match = tc_re.match(lines[tc_idx])
        assert match is not None
        s_ms = _to_ms(*match.groups()[:4])
        e_ms = _to_ms(*match.groups()[4:])
        body = "\n".join(lines[tc_idx + 1 :]).strip()
        if body and e_ms > s_ms:
            cues.append((s_ms, e_ms, body))
    return cues


def _resolve_export_cues(
    timeline_ass_path: Path | None,
    timeline_srt_path: Path | None,
) -> list[tuple[int, int, str]]:
    if timeline_ass_path is not None and timeline_ass_path.is_file():
        return _extract_plain_subtitle_cues(timeline_ass_path)
    return _parse_srt_cues(timeline_srt_path)


def build_fcpxml(
    manifest: JobManifest,
    *,
    tracking: TrackingDocument | None = None,
    fps: float | None = None,
    width: int = 1080,
    height: int = 1920,
    timeline_ass_path: Path | None = None,
    timeline_srt_path: Path | None = None,
    use_absolute_paths: bool = True,
    apply_tracking_geometry: bool = True,
    apply_audio_filters: bool = True,
    accompaniment_gain_db: float = -9.0,
    default_facecam_ratio: float = 0.35,
    jump_cut_crossfade_ms: int = 15,
) -> str:
    """Generate a DaVinci Resolve / Final Cut Pro FCPXML 1.10 project string."""
    (
        resolved_fps,
        fps_num,
        fps_den,
        src_w,
        src_h,
        _export_manifest,
        effective_ass,
        spans,
        _clip_bounds,
        total_tl_frames,
        registry,
    ) = _resolve_timeline_context(
        manifest,
        tracking=tracking,
        fps=fps,
        timeline_ass_path=timeline_ass_path,
        default_facecam_ratio=default_facecam_ratio,
        jump_cut_crossfade_ms=jump_cut_crossfade_ms,
        use_absolute_paths=use_absolute_paths,
        shotcut_ids=False,
    )
    frame_dur_str = _frames_to_fcpxml_time(1, fps_num, fps_den)
    total_dur_str = _frames_to_fcpxml_time(total_tl_frames, fps_num, fps_den)

    root = ET.Element("fcpxml", {"version": "1.10"})
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": f"FFVideoFormat{width}x{height}p{resolved_fps:g}",
            "frameDuration": frame_dur_str,
            "width": str(width),
            "height": str(height),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )

    next_res_id = 2
    resource_id_by_uri: dict[str, str] = {}
    producer_uri_by_id: dict[str, str] = {}

    def _register_asset(spec: _ProducerSpec, *, has_video: bool, has_audio: bool) -> str:
        nonlocal next_res_id
        uri = _file_uri(spec.resource, use_absolute_paths=use_absolute_paths)
        producer_uri_by_id[spec.producer_id] = uri
        if uri in resource_id_by_uri:
            return resource_id_by_uri[uri]
        rid = f"r{next_res_id}"
        next_res_id += 1
        resource_id_by_uri[uri] = rid
        dur_f = max(1, seconds_to_frames(spec.max_end_sec, resolved_fps))
        attrs: dict[str, str] = {
            "id": rid,
            "name": spec.caption,
            "start": "0s",
            "duration": _frames_to_fcpxml_time(dur_f, fps_num, fps_den),
            "hasVideo": "1" if has_video else "0",
            "hasAudio": "1" if has_audio else "0",
        }
        if has_video:
            attrs["format"] = "r1"
        if has_audio:
            attrs["audioSources"] = "1"
            attrs["audioChannels"] = "2"
            attrs["audioRate"] = "48000"
        asset = ET.SubElement(resources, "asset", attrs)
        ET.SubElement(asset, "media-rep", {"kind": "original-media", "src": uri})
        return rid

    for spec in registry.video_producers:
        _register_asset(spec, has_video=True, has_audio=True)
    for spec in registry.facecam_producers:
        _register_asset(spec, has_video=True, has_audio=False)
    for spec in registry.vocals_producers:
        _register_asset(spec, has_video=False, has_audio=True)
    for spec in registry.accomp_producers:
        _register_asset(spec, has_video=False, has_audio=True)

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", {"name": "OmniClips Studio"})
    project = ET.SubElement(event, "project", {"name": manifest.job_id})
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": "r1",
            "duration": total_dur_str,
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": "48k",
        },
    )
    spine = ET.SubElement(sequence, "spine")

    meta_el = ET.SubElement(project, "metadata")
    ET.SubElement(meta_el, "md", {"key": "com.omniclips.job_id", "value": manifest.job_id})
    if effective_ass is not None:
        ET.SubElement(
            meta_el,
            "md",
            {
                "key": "com.omniclips.subtitles.ass",
                "value": _posix_resource(effective_ass, use_absolute_paths=use_absolute_paths),
            },
        )
    if timeline_srt_path is not None:
        ET.SubElement(
            meta_el,
            "md",
            {
                "key": "com.omniclips.subtitles.srt",
                "value": _posix_resource(timeline_srt_path, use_absolute_paths=use_absolute_paths),
            },
        )

    cues = _resolve_export_cues(effective_ass, timeline_srt_path)
    caption_idx = 1

    if not spans:
        ET.SubElement(spine, "gap", {"name": "Empty", "offset": "0s", "duration": "1s"})
    else:
        for sp in spans:
            refs = registry.by_clip_id[sp.clip.clip_id]
            dur_f = max(1, (sp.src_out_f - sp.src_in_f) + 1)
            tl_offset_str = _frames_to_fcpxml_time(sp.tl_in_f, fps_num, fps_den)
            src_start_str = _frames_to_fcpxml_time(sp.src_in_f, fps_num, fps_den)
            dur_str = _frames_to_fcpxml_time(dur_f, fps_num, fps_den)

            vid_rid = resource_id_by_uri[producer_uri_by_id[refs.video_id]]
            v1_el = ET.SubElement(
                spine,
                "asset-clip",
                {
                    "ref": vid_rid,
                    "offset": tl_offset_str,
                    "name": sp.clip.title,
                    "start": src_start_str,
                    "duration": dur_str,
                    "format": "r1",
                    "tcFormat": "NDF",
                    "enabled": "1",
                },
            )

            if apply_tracking_geometry:
                if sp.crop_mode == "split_facecam_gameplay" and sp.split_layout is not None:
                    bot_ratio = 1.0 - float(sp.split_layout.facecam_ratio)
                    _attach_fcpxml_geometry(
                        v1_el,
                        sp.split_layout.gameplay_crop,
                        src_w=src_w,
                        src_h=src_h,
                        scale_x=1.0,
                        scale_y=bot_ratio,
                        pos_x=0.0,
                        pos_y=-round(float(sp.split_layout.facecam_ratio) * 50.0, 2),
                    )
                elif sp.crop_mode == "vertical_9_16" and sp.primary_crop is not None:
                    _attach_fcpxml_geometry(v1_el, sp.primary_crop, src_w=src_w, src_h=src_h)
                elif sp.crop_mode == "facecam_punchin":
                    punch_crop = (
                        sp.primary_crop
                        or sp.facecam_only_crop
                        or (sp.split_layout.facecam_crop if sp.split_layout is not None else None)
                    )
                    if punch_crop is not None:
                        _attach_fcpxml_geometry(v1_el, punch_crop, src_w=src_w, src_h=src_h)

            if sp.crop_mode == "split_facecam_gameplay" and refs.facecam_id is not None:
                fc_rid = resource_id_by_uri[producer_uri_by_id[refs.facecam_id]]
                fc_el = ET.SubElement(
                    v1_el,
                    "asset-clip",
                    {
                        "ref": fc_rid,
                        "lane": "1",
                        "offset": src_start_str,
                        "name": f"{sp.clip.title} (Facecam)",
                        "start": src_start_str,
                        "duration": dur_str,
                        "format": "r1",
                        "tcFormat": "NDF",
                        "enabled": "1",
                    },
                )
                if apply_tracking_geometry and sp.split_layout is not None:
                    fc_ratio = float(sp.split_layout.facecam_ratio)
                    _attach_fcpxml_geometry(
                        fc_el,
                        sp.split_layout.facecam_crop,
                        src_w=src_w,
                        src_h=src_h,
                        scale_x=1.0,
                        scale_y=fc_ratio,
                        pos_x=0.0,
                        pos_y=round((1.0 - fc_ratio) * 50.0, 2),
                    )

            voc_rid = resource_id_by_uri[producer_uri_by_id[refs.vocals_id]]
            voc_el = ET.SubElement(
                v1_el,
                "asset-clip",
                {
                    "ref": voc_rid,
                    "lane": "-1",
                    "offset": src_start_str,
                    "name": f"A1 Vocals - {sp.clip.title}",
                    "start": src_start_str,
                    "duration": dur_str,
                    "audioRole": "dialogue",
                },
            )
            if (
                apply_audio_filters
                and sp.clip.audio_stats is not None
                and sp.clip.audio_stats.applied_gain_db is not None
            ):
                ET.SubElement(
                    voc_el,
                    "adjust-volume",
                    {"amount": f"{sp.clip.audio_stats.applied_gain_db:+.2f}dB"},
                )

            if refs.accomp_id is not None:
                acc_rid = resource_id_by_uri[producer_uri_by_id[refs.accomp_id]]
                acc_el = ET.SubElement(
                    v1_el,
                    "asset-clip",
                    {
                        "ref": acc_rid,
                        "lane": "-2",
                        "offset": src_start_str,
                        "name": f"A2 Accompaniment - {sp.clip.title}",
                        "start": src_start_str,
                        "duration": dur_str,
                        "audioRole": "effects",
                    },
                )
                if apply_audio_filters:
                    extra_gain = (
                        sp.clip.audio_stats.applied_gain_db
                        if (
                            sp.clip.audio_stats is not None
                            and sp.clip.audio_stats.applied_gain_db is not None
                        )
                        else 0.0
                    )
                    ET.SubElement(
                        acc_el,
                        "adjust-volume",
                        {"amount": f"{accompaniment_gain_db + extra_gain:+.2f}dB"},
                    )

            if sp.is_clip_start:
                ET.SubElement(
                    v1_el,
                    "marker",
                    {
                        "start": src_start_str,
                        "duration": frame_dur_str,
                        "value": sp.clip.title,
                        "note": f"clip_id={sp.clip.clip_id} crop_mode={sp.crop_mode}",
                    },
                )

            if cues:
                span_tl_s_ms = int(round(sp.tl_start_s * 1000.0))
                span_tl_e_ms = int(round(sp.tl_end_s * 1000.0))
                span_end_f = sp.src_in_f + dur_f
                last_cap_end_f = sp.src_in_f
                for cue_s_ms, cue_e_ms, cue_text in cues:
                    if cue_e_ms <= span_tl_s_ms or cue_s_ms >= span_tl_e_ms:
                        continue
                    ov_s_ms = max(span_tl_s_ms, cue_s_ms)
                    ov_e_ms = min(span_tl_e_ms, cue_e_ms)
                    rel_s_f = sp.src_in_f + max(0, seconds_to_frames(ov_s_ms / 1000.0, resolved_fps) - sp.tl_in_f)
                    rel_e_f = sp.src_in_f + max(1, seconds_to_frames(ov_e_ms / 1000.0, resolved_fps) - sp.tl_in_f)
                    rel_s_f = max(last_cap_end_f, min(rel_s_f, span_end_f - 1))
                    rel_e_f = max(rel_s_f + 1, min(rel_e_f, span_end_f))
                    if rel_s_f >= span_end_f:
                        break
                    style_id = f"ts_cap_{caption_idx}"
                    cap_el = ET.SubElement(
                        v1_el,
                        "caption",
                        {
                            "lane": "2",
                            "name": f"Caption {caption_idx}",
                            "offset": _frames_to_fcpxml_time(rel_s_f, fps_num, fps_den),
                            "start": "0s",
                            "duration": _frames_to_fcpxml_time(rel_e_f - rel_s_f, fps_num, fps_den),
                            "role": "iTT?captionFormat=ITT.en",
                        },
                    )
                    text_el = ET.SubElement(cap_el, "text")
                    ts_el = ET.SubElement(text_el, "text-style", {"ref": style_id})
                    ts_el.text = cue_text
                    ts_def = ET.SubElement(cap_el, "text-style-def", {"id": style_id})
                    ET.SubElement(
                        ts_def,
                        "text-style",
                        {
                            "font": "Arial",
                            "fontSize": "48",
                            "fontColor": "1 1 1 1",
                            "alignment": "center",
                        },
                    )
                    last_cap_end_f = rel_e_f
                    caption_idx += 1

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE fcpxml>\n' + ET.tostring(
        root, encoding="unicode"
    )


def _otio_time(value_frames: int | float, rate: float) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "RationalTime.1",
        "rate": float(rate),
        "value": float(value_frames),
    }


def _otio_range(start_frames: int | float, duration_frames: int | float, rate: float) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "duration": _otio_time(duration_frames, rate),
        "start_time": _otio_time(start_frames, rate),
    }


def _otio_marker(
    name: str,
    start_frames: int,
    rate: float,
    *,
    color: str = "CYAN",
    comment: str = "",
) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "Marker.2",
        "color": color,
        "comment": comment,
        "marked_range": _otio_range(start_frames, 1, rate),
        "metadata": {},
        "name": name,
    }


def _otio_effect(effect_name: str, metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "Effect.1",
        "effect_name": effect_name,
        "metadata": metadata,
        "name": effect_name,
    }


def build_otio_json(
    manifest: JobManifest,
    *,
    tracking: TrackingDocument | None = None,
    fps: float | None = None,
    width: int = 1080,
    height: int = 1920,
    timeline_ass_path: Path | None = None,
    timeline_srt_path: Path | None = None,
    use_absolute_paths: bool = True,
    apply_tracking_geometry: bool = True,
    apply_audio_filters: bool = True,
    accompaniment_gain_db: float = -9.0,
    default_facecam_ratio: float = 0.35,
    jump_cut_crossfade_ms: int = 15,
) -> str:
    """Generate a valid OpenTimelineIO `Timeline.1` JSON document with frame-locked tracks."""
    (
        resolved_fps,
        _fps_num,
        _fps_den,
        src_w,
        src_h,
        _export_manifest,
        effective_ass,
        spans,
        clip_bounds,
        total_tl_frames,
        registry,
    ) = _resolve_timeline_context(
        manifest,
        tracking=tracking,
        fps=fps,
        timeline_ass_path=timeline_ass_path,
        default_facecam_ratio=default_facecam_ratio,
        jump_cut_crossfade_ms=jump_cut_crossfade_ms,
        use_absolute_paths=use_absolute_paths,
        shotcut_ids=False,
    )

    spec_by_id: dict[str, _ProducerSpec] = {
        spec.producer_id: spec
        for spec in (
            *registry.video_producers,
            *registry.facecam_producers,
            *registry.vocals_producers,
            *registry.accomp_producers,
        )
    }

    def _make_ref(producer_id: str) -> dict[str, Any]:
        spec = spec_by_id[producer_id]
        avail_f = max(1, seconds_to_frames(spec.max_end_sec, resolved_fps))
        return {
            "OTIO_SCHEMA": "ExternalReference.1",
            "available_range": _otio_range(0, avail_f, resolved_fps),
            "metadata": {},
            "name": spec.caption,
            "target_url": _file_uri(spec.resource, use_absolute_paths=use_absolute_paths),
        }

    def _make_gap(dur_f: int, name: str = "Gap") -> dict[str, Any]:
        return {
            "OTIO_SCHEMA": "Gap.1",
            "effects": [],
            "markers": [],
            "metadata": {},
            "name": name,
            "source_range": _otio_range(0, max(1, dur_f), resolved_fps),
        }

    v1_items: list[dict[str, Any]] = []
    v2_items: list[dict[str, Any]] = []
    a1_items: list[dict[str, Any]] = []
    a2_items: list[dict[str, Any]] = []

    for sp in spans:
        refs = registry.by_clip_id[sp.clip.clip_id]
        dur_f = max(1, (sp.src_out_f - sp.src_in_f) + 1)
        src_range = _otio_range(sp.src_in_f, dur_f, resolved_fps)

        v1_effects: list[dict[str, Any]] = []
        if apply_tracking_geometry:
            if sp.crop_mode == "split_facecam_gameplay" and sp.split_layout is not None:
                top_h = int(round(height * sp.split_layout.facecam_ratio))
                top_h -= top_h % 2
                bot_h = height - top_h
                v1_effects.append(
                    _otio_effect(
                        "Crop",
                        {
                            "pixel_crop": sp.split_layout.gameplay_crop.model_dump(),
                            "normalized": _compute_normalized_crop(
                                sp.split_layout.gameplay_crop, src_w, src_h
                            ),
                        },
                    )
                )
                v1_effects.append(
                    _otio_effect(
                        "Transform",
                        {"rect": {"x": 0, "y": top_h, "width": width, "height": bot_h}},
                    )
                )
            elif sp.crop_mode == "vertical_9_16" and sp.primary_crop is not None:
                v1_effects.append(
                    _otio_effect(
                        "Crop",
                        {
                            "pixel_crop": sp.primary_crop.model_dump(),
                            "normalized": _compute_normalized_crop(sp.primary_crop, src_w, src_h),
                        },
                    )
                )
            elif sp.crop_mode == "facecam_punchin":
                punch_crop = (
                    sp.primary_crop
                    or sp.facecam_only_crop
                    or (sp.split_layout.facecam_crop if sp.split_layout is not None else None)
                )
                if punch_crop is not None:
                    v1_effects.append(
                        _otio_effect(
                            "Crop",
                            {
                                "pixel_crop": punch_crop.model_dump(),
                                "normalized": _compute_normalized_crop(punch_crop, src_w, src_h),
                            },
                        )
                    )

        v1_markers = (
            [
                _otio_marker(
                    sp.clip.title,
                    sp.src_in_f,
                    resolved_fps,
                    comment=f"clip_id={sp.clip.clip_id} crop_mode={sp.crop_mode}",
                )
            ]
            if sp.is_clip_start
            else []
        )
        v1_items.append(
            {
                "OTIO_SCHEMA": "Clip.1",
                "effects": v1_effects,
                "markers": v1_markers,
                "media_reference": _make_ref(refs.video_id),
                "metadata": {
                    "omniclips": {"clip_id": sp.clip.clip_id, "crop_mode": sp.crop_mode}
                },
                "name": sp.clip.title,
                "source_range": src_range,
            }
        )

        if registry.has_facecam_track:
            if sp.crop_mode == "split_facecam_gameplay" and refs.facecam_id is not None:
                v2_effects: list[dict[str, Any]] = []
                if apply_tracking_geometry and sp.split_layout is not None:
                    top_h = int(round(height * sp.split_layout.facecam_ratio))
                    top_h -= top_h % 2
                    v2_effects.append(
                        _otio_effect(
                            "Crop",
                            {
                                "pixel_crop": sp.split_layout.facecam_crop.model_dump(),
                                "normalized": _compute_normalized_crop(
                                    sp.split_layout.facecam_crop, src_w, src_h
                                ),
                            },
                        )
                    )
                    v2_effects.append(
                        _otio_effect(
                            "Transform",
                            {"rect": {"x": 0, "y": 0, "width": width, "height": top_h}},
                        )
                    )
                v2_items.append(
                    {
                        "OTIO_SCHEMA": "Clip.1",
                        "effects": v2_effects,
                        "markers": [],
                        "media_reference": _make_ref(refs.facecam_id),
                        "metadata": {"omniclips": {"clip_id": sp.clip.clip_id}},
                        "name": f"{sp.clip.title} (Facecam)",
                        "source_range": src_range,
                    }
                )
            else:
                v2_items.append(_make_gap(dur_f, name="No Facecam"))

        a1_effects: list[dict[str, Any]] = []
        if (
            apply_audio_filters
            and sp.clip.audio_stats is not None
            and sp.clip.audio_stats.applied_gain_db is not None
        ):
            a1_effects.append(
                _otio_effect("Volume", {"gain_db": round(float(sp.clip.audio_stats.applied_gain_db), 2)})
            )
        a1_items.append(
            {
                "OTIO_SCHEMA": "Clip.1",
                "effects": a1_effects,
                "markers": [],
                "media_reference": _make_ref(refs.vocals_id),
                "metadata": {"omniclips": {"clip_id": sp.clip.clip_id, "stem": "vocals"}},
                "name": f"{sp.clip.title} (Vocals)",
                "source_range": src_range,
            }
        )

        if registry.has_accompaniment:
            if refs.accomp_id is None:
                a2_items.append(_make_gap(dur_f, name="No Accompaniment"))
            else:
                a2_effects: list[dict[str, Any]] = []
                if apply_audio_filters:
                    extra_gain = (
                        sp.clip.audio_stats.applied_gain_db
                        if (
                            sp.clip.audio_stats is not None
                            and sp.clip.audio_stats.applied_gain_db is not None
                        )
                        else 0.0
                    )
                    a2_effects.append(
                        _otio_effect(
                            "Volume",
                            {"gain_db": round(float(accompaniment_gain_db + extra_gain), 2)},
                        )
                    )
                a2_items.append(
                    {
                        "OTIO_SCHEMA": "Clip.1",
                        "effects": a2_effects,
                        "markers": [],
                        "media_reference": _make_ref(refs.accomp_id),
                        "metadata": {
                            "omniclips": {"clip_id": sp.clip.clip_id, "stem": "accompaniment"}
                        },
                        "name": f"{sp.clip.title} (Accompaniment)",
                        "source_range": src_range,
                    }
                )

    tracks: list[dict[str, Any]] = [
        {
            "OTIO_SCHEMA": "Track.1",
            "children": v1_items,
            "effects": [],
            "kind": "Video",
            "markers": [],
            "metadata": {},
            "name": "V1 Gameplay",
            "source_range": None,
        }
    ]
    if registry.has_facecam_track:
        tracks.append(
            {
                "OTIO_SCHEMA": "Track.1",
                "children": v2_items,
                "effects": [],
                "kind": "Video",
                "markers": [],
                "metadata": {},
                "name": "V2 Facecam",
                "source_range": None,
            }
        )
    tracks.append(
        {
            "OTIO_SCHEMA": "Track.1",
            "children": a1_items,
            "effects": [],
            "kind": "Audio",
            "markers": [],
            "metadata": {},
            "name": "A1 Vocals",
            "source_range": None,
        }
    )
    if registry.has_accompaniment:
        tracks.append(
            {
                "OTIO_SCHEMA": "Track.1",
                "children": a2_items,
                "effects": [],
                "kind": "Audio",
                "markers": [],
                "metadata": {},
                "name": "A2 Accompaniment",
                "source_range": None,
            }
        )

    cues = _resolve_export_cues(effective_ass, timeline_srt_path)
    stack_markers = [
        _otio_marker(
            clip.title,
            tl_in_f,
            resolved_fps,
            comment=f"clip_id={clip.clip_id} crop_mode={clip.crop_mode}",
        )
        for (clip, _, _, tl_in_f, _) in clip_bounds
    ]
    doc = {
        "OTIO_SCHEMA": "Timeline.1",
        "global_start_time": _otio_time(0, resolved_fps),
        "metadata": {
            "omniclips": {
                "job_id": manifest.job_id,
                "width": width,
                "height": height,
                "fps": resolved_fps,
                "total_frames": total_tl_frames,
                "timeline_ass": (
                    _posix_resource(effective_ass, use_absolute_paths=use_absolute_paths)
                    if effective_ass is not None
                    else None
                ),
                "timeline_srt": (
                    _posix_resource(timeline_srt_path, use_absolute_paths=use_absolute_paths)
                    if timeline_srt_path is not None
                    else None
                ),
                "subtitle_cues": [
                    {"start_ms": s_ms, "end_ms": e_ms, "text": txt}
                    for s_ms, e_ms, txt in cues
                ],
            }
        },
        "name": f"OmniClips Studio - {manifest.job_id}",
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "children": tracks,
            "effects": [],
            "markers": stack_markers,
            "metadata": {},
            "name": "tracks",
            "source_range": None,
        },
    }
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def _add_premiere_rate(parent: ET.Element, timebase: int, ntsc: bool) -> ET.Element:
    rate = ET.SubElement(parent, "rate")
    ET.SubElement(rate, "timebase").text = str(timebase)
    ET.SubElement(rate, "ntsc").text = "TRUE" if ntsc else "FALSE"
    return rate


def _add_premiere_crop_filter(parent: ET.Element, crop: CropBox, src_w: int, src_h: int) -> None:
    norm = _compute_normalized_crop(crop, src_w, src_h)
    flt = ET.SubElement(parent, "filter")
    eff = ET.SubElement(flt, "effect")
    ET.SubElement(eff, "name").text = "Crop"
    ET.SubElement(eff, "effectid").text = "crop"
    ET.SubElement(eff, "effecttype").text = "motion"
    ET.SubElement(eff, "mediatype").text = "video"
    for key in ("left", "top", "right", "bottom"):
        param = ET.SubElement(eff, "parameter")
        ET.SubElement(param, "parameterid").text = key
        ET.SubElement(param, "name").text = key.capitalize()
        ET.SubElement(param, "value").text = f"{norm[key]:.2f}"


def _add_premiere_motion_filter(
    parent: ET.Element,
    *,
    scale_pct: float = 100.0,
    center_x: float = 0.0,
    center_y: float = 0.0,
) -> None:
    flt = ET.SubElement(parent, "filter")
    eff = ET.SubElement(flt, "effect")
    ET.SubElement(eff, "name").text = "Basic Motion"
    ET.SubElement(eff, "effectid").text = "basic"
    ET.SubElement(eff, "effecttype").text = "motion"
    ET.SubElement(eff, "mediatype").text = "video"
    p_scale = ET.SubElement(eff, "parameter")
    ET.SubElement(p_scale, "parameterid").text = "scale"
    ET.SubElement(p_scale, "name").text = "Scale"
    ET.SubElement(p_scale, "value").text = f"{scale_pct:.2f}"
    p_center = ET.SubElement(eff, "parameter")
    ET.SubElement(p_center, "parameterid").text = "center"
    ET.SubElement(p_center, "name").text = "Center"
    val = ET.SubElement(p_center, "value")
    ET.SubElement(val, "horiz").text = f"{center_x:.4f}"
    ET.SubElement(val, "vert").text = f"{center_y:.4f}"


def _add_premiere_volume_filter(parent: ET.Element, gain_db: float) -> None:
    linear_level = 10.0 ** (float(gain_db) / 20.0)
    flt = ET.SubElement(parent, "filter")
    eff = ET.SubElement(flt, "effect")
    ET.SubElement(eff, "name").text = "Audio Levels"
    ET.SubElement(eff, "effectid").text = "audiolevels"
    ET.SubElement(eff, "effecttype").text = "audiolevels"
    ET.SubElement(eff, "mediatype").text = "audio"
    param = ET.SubElement(eff, "parameter")
    ET.SubElement(param, "parameterid").text = "level"
    ET.SubElement(param, "name").text = "Level"
    ET.SubElement(param, "value").text = f"{linear_level:.6f}"


def build_premiere_xml(
    manifest: JobManifest,
    *,
    tracking: TrackingDocument | None = None,
    fps: float | None = None,
    width: int = 1080,
    height: int = 1920,
    timeline_ass_path: Path | None = None,
    timeline_srt_path: Path | None = None,
    use_absolute_paths: bool = True,
    apply_tracking_geometry: bool = True,
    apply_audio_filters: bool = True,
    accompaniment_gain_db: float = -9.0,
    default_facecam_ratio: float = 0.35,
    jump_cut_crossfade_ms: int = 15,
) -> str:
    """Generate an Adobe Premiere Pro / FCP7 `xmeml` v4 XML project with deduplicated `<file>` refs."""
    (
        resolved_fps,
        _fps_num,
        _fps_den,
        src_w,
        src_h,
        _export_manifest,
        _effective_ass,
        spans,
        clip_bounds,
        total_tl_frames,
        registry,
    ) = _resolve_timeline_context(
        manifest,
        tracking=tracking,
        fps=fps,
        timeline_ass_path=timeline_ass_path,
        default_facecam_ratio=default_facecam_ratio,
        jump_cut_crossfade_ms=jump_cut_crossfade_ms,
        use_absolute_paths=use_absolute_paths,
        shotcut_ids=False,
    )
    timebase = max(1, int(round(resolved_fps)))
    ntsc = abs(resolved_fps - (timebase * 1000.0 / 1001.0)) < 0.01

    spec_by_id: dict[str, _ProducerSpec] = {
        spec.producer_id: spec
        for spec in (
            *registry.video_producers,
            *registry.facecam_producers,
            *registry.vocals_producers,
            *registry.accomp_producers,
        )
    }
    file_id_by_uri: dict[str, str] = {}
    defined_file_ids: set[str] = set()
    next_file_num = 1

    def _attach_file_ref(
        clipitem: ET.Element,
        producer_id: str,
        *,
        has_video: bool,
        has_audio: bool,
    ) -> None:
        nonlocal next_file_num
        spec = spec_by_id[producer_id]
        uri = _file_uri(spec.resource, use_absolute_paths=use_absolute_paths)
        if uri not in file_id_by_uri:
            file_id_by_uri[uri] = f"file-{next_file_num}"
            next_file_num += 1
        fid = file_id_by_uri[uri]
        if fid in defined_file_ids:
            ET.SubElement(clipitem, "file", {"id": fid})
            return
        defined_file_ids.add(fid)
        file_el = ET.SubElement(clipitem, "file", {"id": fid})
        ET.SubElement(file_el, "name").text = Path(spec.resource).name or spec.caption
        ET.SubElement(file_el, "pathurl").text = uri
        _add_premiere_rate(file_el, timebase, ntsc)
        ET.SubElement(file_el, "duration").text = str(
            max(1, seconds_to_frames(spec.max_end_sec, resolved_fps))
        )
        f_media = ET.SubElement(file_el, "media")
        if has_video:
            fv = ET.SubElement(f_media, "video")
            fvs = ET.SubElement(fv, "samplecharacteristics")
            _add_premiere_rate(fvs, timebase, ntsc)
            ET.SubElement(fvs, "width").text = str(src_w)
            ET.SubElement(fvs, "height").text = str(src_h)
        if has_audio:
            fa = ET.SubElement(f_media, "audio")
            fas = ET.SubElement(fa, "samplecharacteristics")
            ET.SubElement(fas, "depth").text = "16"
            ET.SubElement(fas, "samplerate").text = "48000"
            ET.SubElement(fa, "channelcount").text = "2"

    root = ET.Element("xmeml", {"version": "4"})
    seq = ET.SubElement(root, "sequence", {"id": f"seq_{manifest.job_id}"})
    ET.SubElement(seq, "name").text = f"OmniClips Studio - {manifest.job_id}"
    ET.SubElement(seq, "duration").text = str(total_tl_frames)
    _add_premiere_rate(seq, timebase, ntsc)

    tc = ET.SubElement(seq, "timecode")
    _add_premiere_rate(tc, timebase, ntsc)
    ET.SubElement(tc, "string").text = "00:00:00:00"
    ET.SubElement(tc, "frame").text = "0"
    ET.SubElement(tc, "displayformat").text = "NDF"

    media = ET.SubElement(seq, "media")
    video = ET.SubElement(media, "video")
    v_format = ET.SubElement(video, "format")
    v_sc = ET.SubElement(v_format, "samplecharacteristics")
    _add_premiere_rate(v_sc, timebase, ntsc)
    ET.SubElement(v_sc, "width").text = str(width)
    ET.SubElement(v_sc, "height").text = str(height)
    ET.SubElement(v_sc, "anamorphic").text = "FALSE"
    ET.SubElement(v_sc, "pixelaspectratio").text = "square"
    ET.SubElement(v_sc, "fielddominance").text = "none"

    v1_track = ET.SubElement(video, "track")
    for idx, sp in enumerate(spans, start=1):
        refs = registry.by_clip_id[sp.clip.clip_id]
        ci = ET.SubElement(v1_track, "clipitem", {"id": f"clipitem-v1-{idx}"})
        ET.SubElement(ci, "name").text = sp.clip.title
        ET.SubElement(ci, "duration").text = str(max(1, (sp.src_out_f - sp.src_in_f) + 1))
        _add_premiere_rate(ci, timebase, ntsc)
        ET.SubElement(ci, "start").text = str(sp.tl_in_f)
        ET.SubElement(ci, "end").text = str(sp.tl_out_f + 1)
        ET.SubElement(ci, "in").text = str(sp.src_in_f)
        ET.SubElement(ci, "out").text = str(sp.src_out_f + 1)
        _attach_file_ref(ci, refs.video_id, has_video=True, has_audio=True)
        if apply_tracking_geometry:
            if sp.crop_mode == "split_facecam_gameplay" and sp.split_layout is not None:
                bot_ratio = 1.0 - float(sp.split_layout.facecam_ratio)
                _add_premiere_crop_filter(ci, sp.split_layout.gameplay_crop, src_w, src_h)
                _add_premiere_motion_filter(
                    ci,
                    scale_pct=bot_ratio * 100.0,
                    center_y=round(float(sp.split_layout.facecam_ratio) * 0.5, 4),
                )
            elif sp.crop_mode == "vertical_9_16" and sp.primary_crop is not None:
                _add_premiere_crop_filter(ci, sp.primary_crop, src_w, src_h)
            elif sp.crop_mode == "facecam_punchin":
                punch_crop = (
                    sp.primary_crop
                    or sp.facecam_only_crop
                    or (sp.split_layout.facecam_crop if sp.split_layout is not None else None)
                )
                if punch_crop is not None:
                    _add_premiere_crop_filter(ci, punch_crop, src_w, src_h)

    if registry.has_facecam_track:
        v2_track = ET.SubElement(video, "track")
        for idx, sp in enumerate(spans, start=1):
            if sp.crop_mode != "split_facecam_gameplay":
                continue
            refs = registry.by_clip_id[sp.clip.clip_id]
            if refs.facecam_id is None:
                continue
            ci = ET.SubElement(v2_track, "clipitem", {"id": f"clipitem-v2-{idx}"})
            ET.SubElement(ci, "name").text = f"{sp.clip.title} (Facecam)"
            ET.SubElement(ci, "duration").text = str(max(1, (sp.src_out_f - sp.src_in_f) + 1))
            _add_premiere_rate(ci, timebase, ntsc)
            ET.SubElement(ci, "start").text = str(sp.tl_in_f)
            ET.SubElement(ci, "end").text = str(sp.tl_out_f + 1)
            ET.SubElement(ci, "in").text = str(sp.src_in_f)
            ET.SubElement(ci, "out").text = str(sp.src_out_f + 1)
            _attach_file_ref(ci, refs.facecam_id, has_video=True, has_audio=False)
            if apply_tracking_geometry and sp.split_layout is not None:
                fc_ratio = float(sp.split_layout.facecam_ratio)
                _add_premiere_crop_filter(ci, sp.split_layout.facecam_crop, src_w, src_h)
                _add_premiere_motion_filter(
                    ci,
                    scale_pct=fc_ratio * 100.0,
                    center_y=-round((1.0 - fc_ratio) * 0.5, 4),
                )

    audio = ET.SubElement(media, "audio")
    a_format = ET.SubElement(audio, "format")
    a_sc = ET.SubElement(a_format, "samplecharacteristics")
    ET.SubElement(a_sc, "depth").text = "16"
    ET.SubElement(a_sc, "samplerate").text = "48000"

    a1_track = ET.SubElement(audio, "track")
    for idx, sp in enumerate(spans, start=1):
        refs = registry.by_clip_id[sp.clip.clip_id]
        ci = ET.SubElement(a1_track, "clipitem", {"id": f"clipitem-a1-{idx}"})
        ET.SubElement(ci, "name").text = f"{sp.clip.title} (Vocals)"
        ET.SubElement(ci, "duration").text = str(max(1, (sp.src_out_f - sp.src_in_f) + 1))
        _add_premiere_rate(ci, timebase, ntsc)
        ET.SubElement(ci, "start").text = str(sp.tl_in_f)
        ET.SubElement(ci, "end").text = str(sp.tl_out_f + 1)
        ET.SubElement(ci, "in").text = str(sp.src_in_f)
        ET.SubElement(ci, "out").text = str(sp.src_out_f + 1)
        _attach_file_ref(ci, refs.vocals_id, has_video=False, has_audio=True)
        if (
            apply_audio_filters
            and sp.clip.audio_stats is not None
            and sp.clip.audio_stats.applied_gain_db is not None
        ):
            _add_premiere_volume_filter(ci, sp.clip.audio_stats.applied_gain_db)

    if registry.has_accompaniment:
        a2_track = ET.SubElement(audio, "track")
        for idx, sp in enumerate(spans, start=1):
            refs = registry.by_clip_id[sp.clip.clip_id]
            if refs.accomp_id is None:
                continue
            ci = ET.SubElement(a2_track, "clipitem", {"id": f"clipitem-a2-{idx}"})
            ET.SubElement(ci, "name").text = f"{sp.clip.title} (Accompaniment)"
            ET.SubElement(ci, "duration").text = str(max(1, (sp.src_out_f - sp.src_in_f) + 1))
            _add_premiere_rate(ci, timebase, ntsc)
            ET.SubElement(ci, "start").text = str(sp.tl_in_f)
            ET.SubElement(ci, "end").text = str(sp.tl_out_f + 1)
            ET.SubElement(ci, "in").text = str(sp.src_in_f)
            ET.SubElement(ci, "out").text = str(sp.src_out_f + 1)
            _attach_file_ref(ci, refs.accomp_id, has_video=False, has_audio=True)
            if apply_audio_filters:
                extra_gain = (
                    sp.clip.audio_stats.applied_gain_db
                    if (
                        sp.clip.audio_stats is not None
                        and sp.clip.audio_stats.applied_gain_db is not None
                    )
                    else 0.0
                )
                _add_premiere_volume_filter(ci, accompaniment_gain_db + extra_gain)

    for clip, _, _, tl_in_f, tl_out_f in clip_bounds:
        marker = ET.SubElement(seq, "marker")
        ET.SubElement(marker, "name").text = clip.title
        ET.SubElement(marker, "comment").text = f"clip_id={clip.clip_id} crop_mode={clip.crop_mode}"
        ET.SubElement(marker, "in").text = str(tl_in_f)
        ET.SubElement(marker, "out").text = str(tl_out_f + 1)

    if timeline_srt_path is not None:
        ET.SubElement(seq, "comments").text = (
            f"Subtitles SRT: {_posix_resource(timeline_srt_path, use_absolute_paths=use_absolute_paths)}"
        )

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE xmeml>\n' + ET.tostring(
        root, encoding="unicode"
    )


class ProjectExporter:
    """Exports Kdenlive, Shotcut, DaVinci Resolve (FCPXML), OpenTimelineIO, and Premiere XML projects."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def _prepare_timeline_subtitles(
        self,
        manifest: JobManifest,
        *,
        target_dir: Path,
        fps: float,
        tracking: TrackingDocument | None = None,
    ) -> Path | None:
        nle_cfg = self.config.assembly.nle_export
        if not nle_cfg.emit_timeline_subtitles:
            return None
        if manifest.compilation is not None and manifest.compilation.segments:
            return manifest.compilation.subtitle_path
        timeline_ass = target_dir / f"{manifest.job_id}_timeline.ass"
        return build_timeline_subtitles(
            manifest,
            timeline_ass,
            fps=fps,
            tracking=tracking,
            default_facecam_ratio=self.config.vision.calibration.facecam_ratio,
            jump_cut_crossfade_ms=self.config.assembly.audio.jump_cut_crossfade_ms,
        )

    def _prepare_timeline_srt(
        self,
        manifest: JobManifest,
        *,
        target_dir: Path,
        fps: float,
        tracking: TrackingDocument | None = None,
        timeline_ass_path: Path | None = None,
    ) -> Path | None:
        nle_cfg = self.config.assembly.nle_export
        if not nle_cfg.emit_timeline_srt:
            return None
        timeline_srt = target_dir / f"{manifest.job_id}_timeline.srt"
        return build_timeline_srt(
            manifest,
            timeline_srt,
            timeline_ass_path=timeline_ass_path,
            fps=fps,
            tracking=tracking,
            default_facecam_ratio=self.config.vision.calibration.facecam_ratio,
            jump_cut_crossfade_ms=self.config.assembly.audio.jump_cut_crossfade_ms,
        )

    def export_kdenlive(
        self,
        manifest: JobManifest,
        *,
        output_path: Path | None = None,
        tracking: TrackingDocument | None = None,
        fps: float | None = None,
        timeline_ass_path: Path | None = None,
    ) -> Path:
        """Write a Kdenlive `.kdenlive` MLT XML file and register it in `manifest.exports`."""
        target = output_path or (
            self.config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}.kdenlive"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_fps = fps or (tracking.fps if tracking else 30.0)
        tl_ass = timeline_ass_path or self._prepare_timeline_subtitles(
            manifest,
            target_dir=target.parent,
            fps=resolved_fps,
            tracking=tracking,
        )
        nle_cfg = self.config.assembly.nle_export
        xml_text = build_kdenlive_xml(
            manifest,
            tracking=tracking,
            fps=resolved_fps,
            timeline_ass_path=tl_ass,
            use_absolute_paths=nle_cfg.use_absolute_paths,
            apply_tracking_geometry=nle_cfg.apply_tracking_geometry,
            apply_audio_filters=nle_cfg.apply_audio_filters,
            accompaniment_gain_db=self.config.assembly.audio.accompaniment_gain_db,
            default_facecam_ratio=self.config.vision.calibration.facecam_ratio,
            jump_cut_crossfade_ms=self.config.assembly.audio.jump_cut_crossfade_ms,
        )
        target.write_text(xml_text, encoding="utf-8")
        manifest.exports["kdenlive"] = target
        logger.info("[Stage 5] Exported Kdenlive project -> '%s'", target)
        return target

    def export_shotcut(
        self,
        manifest: JobManifest,
        *,
        output_path: Path | None = None,
        tracking: TrackingDocument | None = None,
        fps: float | None = None,
        timeline_ass_path: Path | None = None,
    ) -> Path:
        """Write a Shotcut `.mlt` MLT XML file and register it in `manifest.exports`."""
        target = output_path or (
            self.config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}.mlt"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_fps = fps or (tracking.fps if tracking else 30.0)
        tl_ass = timeline_ass_path or self._prepare_timeline_subtitles(
            manifest,
            target_dir=target.parent,
            fps=resolved_fps,
            tracking=tracking,
        )
        nle_cfg = self.config.assembly.nle_export
        xml_text = build_shotcut_xml(
            manifest,
            tracking=tracking,
            fps=resolved_fps,
            timeline_ass_path=tl_ass,
            use_absolute_paths=nle_cfg.use_absolute_paths,
            apply_tracking_geometry=nle_cfg.apply_tracking_geometry,
            apply_audio_filters=nle_cfg.apply_audio_filters,
            accompaniment_gain_db=self.config.assembly.audio.accompaniment_gain_db,
            default_facecam_ratio=self.config.vision.calibration.facecam_ratio,
            jump_cut_crossfade_ms=self.config.assembly.audio.jump_cut_crossfade_ms,
        )
        target.write_text(xml_text, encoding="utf-8")
        manifest.exports["shotcut"] = target
        logger.info("[Stage 5] Exported Shotcut project -> '%s'", target)
        return target

    def export_fcpxml(
        self,
        manifest: JobManifest,
        *,
        output_path: Path | None = None,
        tracking: TrackingDocument | None = None,
        fps: float | None = None,
        timeline_ass_path: Path | None = None,
        timeline_srt_path: Path | None = None,
    ) -> Path:
        """Write a DaVinci Resolve / FCP `.fcpxml` (v1.10) file and register it in `manifest.exports`."""
        target = output_path or (
            self.config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}.fcpxml"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_fps = fps or (tracking.fps if tracking else 30.0)
        tl_ass = timeline_ass_path or self._prepare_timeline_subtitles(
            manifest,
            target_dir=target.parent,
            fps=resolved_fps,
            tracking=tracking,
        )
        tl_srt = timeline_srt_path or self._prepare_timeline_srt(
            manifest,
            target_dir=target.parent,
            fps=resolved_fps,
            tracking=tracking,
            timeline_ass_path=tl_ass,
        )
        nle_cfg = self.config.assembly.nle_export
        xml_text = build_fcpxml(
            manifest,
            tracking=tracking,
            fps=resolved_fps,
            timeline_ass_path=tl_ass,
            timeline_srt_path=tl_srt,
            use_absolute_paths=nle_cfg.use_absolute_paths,
            apply_tracking_geometry=nle_cfg.apply_tracking_geometry,
            apply_audio_filters=nle_cfg.apply_audio_filters,
            accompaniment_gain_db=self.config.assembly.audio.accompaniment_gain_db,
            default_facecam_ratio=self.config.vision.calibration.facecam_ratio,
            jump_cut_crossfade_ms=self.config.assembly.audio.jump_cut_crossfade_ms,
        )
        target.write_text(xml_text, encoding="utf-8")
        manifest.exports["fcpxml"] = target
        logger.info("[Stage 5] Exported FCPXML project -> '%s'", target)
        return target

    def export_otio(
        self,
        manifest: JobManifest,
        *,
        output_path: Path | None = None,
        tracking: TrackingDocument | None = None,
        fps: float | None = None,
        timeline_ass_path: Path | None = None,
        timeline_srt_path: Path | None = None,
    ) -> Path:
        """Write an OpenTimelineIO `.otio` JSON timeline and register it in `manifest.exports`."""
        target = output_path or (
            self.config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}.otio"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_fps = fps or (tracking.fps if tracking else 30.0)
        tl_ass = timeline_ass_path or self._prepare_timeline_subtitles(
            manifest,
            target_dir=target.parent,
            fps=resolved_fps,
            tracking=tracking,
        )
        tl_srt = timeline_srt_path or self._prepare_timeline_srt(
            manifest,
            target_dir=target.parent,
            fps=resolved_fps,
            tracking=tracking,
            timeline_ass_path=tl_ass,
        )
        nle_cfg = self.config.assembly.nle_export
        otio_text = build_otio_json(
            manifest,
            tracking=tracking,
            fps=resolved_fps,
            timeline_ass_path=tl_ass,
            timeline_srt_path=tl_srt,
            use_absolute_paths=nle_cfg.use_absolute_paths,
            apply_tracking_geometry=nle_cfg.apply_tracking_geometry,
            apply_audio_filters=nle_cfg.apply_audio_filters,
            accompaniment_gain_db=self.config.assembly.audio.accompaniment_gain_db,
            default_facecam_ratio=self.config.vision.calibration.facecam_ratio,
            jump_cut_crossfade_ms=self.config.assembly.audio.jump_cut_crossfade_ms,
        )
        target.write_text(otio_text, encoding="utf-8")
        manifest.exports["otio"] = target
        logger.info("[Stage 5] Exported OpenTimelineIO project -> '%s'", target)
        return target

    def export_premiere_xml(
        self,
        manifest: JobManifest,
        *,
        output_path: Path | None = None,
        tracking: TrackingDocument | None = None,
        fps: float | None = None,
        timeline_ass_path: Path | None = None,
        timeline_srt_path: Path | None = None,
    ) -> Path:
        """Write a Premiere Pro / FCP7 `xmeml` v4 `.xml` file and register it in `manifest.exports`."""
        target = output_path or (
            self.config.paths.exports_dir / manifest.job_id / f"{manifest.job_id}_premiere.xml"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_fps = fps or (tracking.fps if tracking else 30.0)
        tl_ass = timeline_ass_path or self._prepare_timeline_subtitles(
            manifest,
            target_dir=target.parent,
            fps=resolved_fps,
            tracking=tracking,
        )
        tl_srt = timeline_srt_path or self._prepare_timeline_srt(
            manifest,
            target_dir=target.parent,
            fps=resolved_fps,
            tracking=tracking,
            timeline_ass_path=tl_ass,
        )
        nle_cfg = self.config.assembly.nle_export
        xml_text = build_premiere_xml(
            manifest,
            tracking=tracking,
            fps=resolved_fps,
            timeline_ass_path=tl_ass,
            timeline_srt_path=tl_srt,
            use_absolute_paths=nle_cfg.use_absolute_paths,
            apply_tracking_geometry=nle_cfg.apply_tracking_geometry,
            apply_audio_filters=nle_cfg.apply_audio_filters,
            accompaniment_gain_db=self.config.assembly.audio.accompaniment_gain_db,
            default_facecam_ratio=self.config.vision.calibration.facecam_ratio,
            jump_cut_crossfade_ms=self.config.assembly.audio.jump_cut_crossfade_ms,
        )
        target.write_text(xml_text, encoding="utf-8")
        manifest.exports["premiere_xml"] = target
        logger.info("[Stage 5] Exported Premiere Pro XML project -> '%s'", target)
        return target

    def export_all(
        self,
        manifest: JobManifest,
        *,
        tracking: TrackingDocument | None = None,
    ) -> dict[str, Path]:
        """Export all enabled desktop NLE project formats from `config.yaml`."""
        resolved_tracking = tracking
        if (
            resolved_tracking is None
            and manifest.tracking_data_path is not None
            and manifest.tracking_data_path.is_file()
        ):
            resolved_tracking = TrackingDocument.load(manifest.tracking_data_path)

        resolved_fps = resolved_tracking.fps if resolved_tracking is not None else 30.0
        exports_dir = self.config.paths.exports_dir / manifest.job_id
        tl_ass = self._prepare_timeline_subtitles(
            manifest,
            target_dir=exports_dir,
            fps=resolved_fps,
            tracking=resolved_tracking,
        )
        tl_srt = self._prepare_timeline_srt(
            manifest,
            target_dir=exports_dir,
            fps=resolved_fps,
            tracking=resolved_tracking,
            timeline_ass_path=tl_ass,
        )

        exported: dict[str, Path] = {}
        formats = self.config.integrations.export_formats
        if formats.kdenlive:
            exported["kdenlive"] = self.export_kdenlive(
                manifest,
                tracking=resolved_tracking,
                timeline_ass_path=tl_ass,
            )
        if formats.shotcut:
            exported["shotcut"] = self.export_shotcut(
                manifest,
                tracking=resolved_tracking,
                timeline_ass_path=tl_ass,
            )
        if formats.fcpxml:
            exported["fcpxml"] = self.export_fcpxml(
                manifest,
                tracking=resolved_tracking,
                timeline_ass_path=tl_ass,
                timeline_srt_path=tl_srt,
            )
        if formats.otio:
            exported["otio"] = self.export_otio(
                manifest,
                tracking=resolved_tracking,
                timeline_ass_path=tl_ass,
                timeline_srt_path=tl_srt,
            )
        if formats.premiere_xml:
            exported["premiere_xml"] = self.export_premiere_xml(
                manifest,
                tracking=resolved_tracking,
                timeline_ass_path=tl_ass,
                timeline_srt_path=tl_srt,
            )
        return exported


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 5 NLE timeline export."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 5 NLE project exporter")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--manifest", type=Path, required=True, help="JobManifest JSON file")
    parser.add_argument(
        "--format",
        choices=("all", "both", "kdenlive", "shotcut", "fcpxml", "otio", "premiere_xml"),
        default="all",
        help="Target NLE timeline project format (default: all)",
    )
    parser.add_argument("--fps", type=float, help="Override timeline FPS")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone Stage 5 NLE project export."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from orchestrator import load_config

    config = load_config(args.config)
    manifest = JobManifest.load(args.manifest)
    tracking = (
        TrackingDocument.load(manifest.tracking_data_path)
        if manifest.tracking_data_path and manifest.tracking_data_path.is_file()
        else None
    )
    exporter = ProjectExporter(config)

    if args.format in ("all", "both", "kdenlive"):
        exporter.export_kdenlive(manifest, tracking=tracking, fps=args.fps)
    if args.format in ("all", "both", "shotcut"):
        exporter.export_shotcut(manifest, tracking=tracking, fps=args.fps)
    if args.format in ("all", "fcpxml"):
        exporter.export_fcpxml(manifest, tracking=tracking, fps=args.fps)
    if args.format in ("all", "otio"):
        exporter.export_otio(manifest, tracking=tracking, fps=args.fps)
    if args.format in ("all", "premiere_xml"):
        exporter.export_premiere_xml(manifest, tracking=tracking, fps=args.fps)

    manifest.save(args.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
