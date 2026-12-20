"""Stage 5 MLT XML project exporters for Kdenlive (`.kdenlive`) and Shotcut (`.mlt`)."""

import argparse
import json
import logging
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import Any, Sequence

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


class ProjectExporter:
    """Exports valid Kdenlive (`.kdenlive`) and Shotcut (`.mlt`) MLT XML projects."""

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
        return exported


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 5 MLT XML project export."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 5 NLE project exporter")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--manifest", type=Path, required=True, help="JobManifest JSON file")
    parser.add_argument(
        "--format",
        choices=("both", "kdenlive", "shotcut"),
        default="both",
        help="Target NLE XML project format",
    )
    parser.add_argument("--fps", type=float, help="Override timeline FPS")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone Stage 5 Kdenlive/Shotcut XML export."""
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

    if args.format in ("both", "kdenlive"):
        exporter.export_kdenlive(manifest, tracking=tracking, fps=args.fps)
    if args.format in ("both", "shotcut"):
        exporter.export_shotcut(manifest, tracking=tracking, fps=args.fps)

    manifest.save(args.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
