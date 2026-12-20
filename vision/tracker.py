"""Stage 3 OpenCV + Supervision + Norfair facecam/gameplay tracking and 9:16 crop smoothing."""

import argparse
import inspect
import logging
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from schemas import (
    AppConfig,
    ClipSpec,
    ClipTracking,
    CropBox,
    CropMode,
    DynamicLayoutConfig,
    FacecamCorner,
    FaceDetectorBackend,
    FrameTracking,
    FramingConfig,
    JobManifest,
    LayoutSegment,
    SplitScreenLayout,
    TrackedBox,
    TrackingDocument,
    TranscriptDocument,
    WebcamCalibration,
    WordTimestamp,
)

logger = logging.getLogger("omniclips.vision.tracker")

_CORNERS: tuple[FacecamCorner, ...] = ("top_left", "top_right", "bottom_left", "bottom_right")


def _make_even(value: int | float, *, minimum: int = 2) -> int:
    rounded = max(minimum, int(round(value)))
    return rounded - (rounded % 2) if rounded > minimum else minimum


def _safe_fps(raw_fps: Any, fallback: float = 30.0) -> float:
    try:
        val = float(raw_fps)
        if math.isfinite(val) and val > 0.0:
            return val
    except (TypeError, ValueError):
        pass
    return fallback


def _scale_calibration_to_frame(
    calibration: WebcamCalibration,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> WebcamCalibration:
    """Proportionally rescale a calibrated WebcamCalibration from `(src_w, src_h)` to `(dst_w, dst_h)`."""
    if (src_w == dst_w and src_h == dst_h) or src_w <= 0 or src_h <= 0:
        return calibration
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    updates: dict[str, Any] = {}
    if calibration.webcam_box is not None:
        wb = calibration.webcam_box
        nw = max(2, min(dst_w, _make_even(int(round(wb.width * sx)))))
        nh = max(2, min(dst_h, _make_even(int(round(wb.height * sy)))))
        nx = max(0, min(dst_w - nw, int(round(wb.x * sx))))
        ny = max(0, min(dst_h - nh, int(round(wb.y * sy))))
        updates["webcam_box"] = CropBox(x=nx, y=ny, width=nw, height=nh)
    if calibration.anchor_face_box is not None:
        af = calibration.anchor_face_box
        nx1 = round(max(0.0, min(float(dst_w), af.x1 * sx)), 2)
        ny1 = round(max(0.0, min(float(dst_h), af.y1 * sy)), 2)
        nx2 = round(max(nx1 + 1.0, min(float(dst_w), af.x2 * sx)), 2)
        ny2 = round(max(ny1 + 1.0, min(float(dst_h), af.y2 * sy)), 2)
        ney = round(max(ny1, min(ny2, af.eye_y * sy)), 2) if af.eye_y is not None else None
        updates["anchor_face_box"] = af.model_copy(
            update={"x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2, "eye_y": ney}
        )
    if calibration.median_face_height is not None:
        updates["median_face_height"] = round(max(1.0, calibration.median_face_height * sy), 2)
    return calibration.model_copy(update=updates) if updates else calibration


def _clip_box_to_bounds(
    x: int | float,
    y: int | float,
    w: int | float,
    h: int | float,
    bound_x1: int,
    bound_y1: int,
    bound_x2: int,
    bound_y2: int,
) -> CropBox:
    max_w = max(2, _make_even(bound_x2 - bound_x1))
    max_h = max(2, _make_even(bound_y2 - bound_y1))
    cw = min(max_w, _make_even(w))
    ch = min(max_h, _make_even(h))
    cx = max(bound_x1, min(int(round(x)), bound_x2 - cw))
    cy = max(bound_y1, min(int(round(y)), bound_y2 - ch))
    return CropBox(x=cx, y=cy, width=cw, height=ch)


def _aspect_locked_size(
    max_w: int,
    max_h: int,
    desired_h: float,
    target_aspect: float,
) -> tuple[int, int]:
    """Return even `(width, height)` inside `(max_w, max_h)` closely matching `target_aspect`."""
    safe_max_w = max(2, _make_even(max_w))
    safe_max_h = max(2, _make_even(max_h))
    best_h = max(2.0, min(float(safe_max_h), desired_h))
    best_w = best_h * target_aspect
    if best_w > safe_max_w:
        best_w = float(safe_max_w)
        best_h = best_w / target_aspect
    if best_h > safe_max_h:
        best_h = float(safe_max_h)
        best_w = best_h * target_aspect

    w = min(safe_max_w, _make_even(best_w))
    h = min(safe_max_h, _make_even(w / target_aspect))
    if h < 2 or w < 2:
        return safe_max_w, safe_max_h
    return w, h


def _normalize_raw_detection(
    det: Sequence[float],
) -> tuple[float, float, float, float, float, float]:
    """Normalize 5-tuple or 6-tuple detector output to `(x1, y1, x2, y2, conf, eye_y)`."""
    x1, y1, x2, y2, conf = float(det[0]), float(det[1]), float(det[2]), float(det[3]), float(det[4])
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    face_h = max(1.0, y2 - y1)
    if len(det) >= 6 and det[5] is not None:
        eye_y = max(y1, min(y2, float(det[5])))
    else:
        eye_y = y1 + 0.36 * face_h
    conf = max(0.0, min(1.0, conf))
    return x1, y1, x2, y2, conf, eye_y


def _corner_prior_rect(
    frame_width: int,
    frame_height: int,
    corner: FacecamCorner,
    *,
    corner_width_ratio: float = 0.30,
    corner_height_ratio: float = 0.35,
) -> tuple[int, int, int, int]:
    """Return `(x1, y1, x2, y2)` pixel bounds of a corner prior rectangle."""
    cw = max(2, int(round(frame_width * corner_width_ratio)))
    ch = max(2, int(round(frame_height * corner_height_ratio)))
    if corner == "top_left":
        return 0, 0, cw, ch
    if corner == "top_right":
        return max(0, frame_width - cw), 0, frame_width, ch
    if corner == "bottom_left":
        return 0, max(0, frame_height - ch), cw, frame_height
    return max(0, frame_width - cw), max(0, frame_height - ch), frame_width, frame_height


def _box_center_in_crop(x1: float, y1: float, x2: float, y2: float, roi: CropBox) -> bool:
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    return roi.x <= cx <= (roi.x + roi.width) and roi.y <= cy <= (roi.y + roi.height)


def build_corner_zone_polygons(
    frame_width: int,
    frame_height: int,
    *,
    corner_width_ratio: float = 0.30,
    corner_height_ratio: float = 0.35,
) -> dict[FacecamCorner, list[tuple[int, int]]]:
    """Build 4 corner zone polygons separating streamer facecams from central gameplay."""
    cw = max(1, int(round(frame_width * corner_width_ratio)))
    ch = max(1, int(round(frame_height * corner_height_ratio)))
    rx = max(0, frame_width - cw)
    by = max(0, frame_height - ch)
    return {
        "top_left": [(0, 0), (cw, 0), (cw, ch), (0, ch)],
        "top_right": [(rx, 0), (frame_width, 0), (frame_width, ch), (rx, ch)],
        "bottom_left": [(0, by), (cw, by), (cw, frame_height), (0, frame_height)],
        "bottom_right": [(rx, by), (frame_width, by), (frame_width, frame_height), (rx, frame_height)],
    }


def compute_vertical_crop_box(
    frame_width: int,
    frame_height: int,
    center_x: float,
    center_y: float | None = None,
    *,
    target_aspect: float = 9.0 / 16.0,
) -> CropBox:
    """Compute an even-pixel 9:16 `CropBox` clamped strictly inside frame boundaries."""
    if frame_width / frame_height > target_aspect:
        crop_h = _make_even(frame_height)
        crop_w = _make_even(int(round(crop_h * target_aspect)))
        crop_w = min(crop_w, _make_even(frame_width))
    else:
        crop_w = _make_even(frame_width)
        crop_h = _make_even(int(round(crop_w / target_aspect)))
        crop_h = min(crop_h, _make_even(frame_height))

    cy = center_y if center_y is not None else frame_height / 2.0
    x = int(round(center_x - crop_w / 2.0))
    y = int(round(cy - crop_h / 2.0))
    x = max(0, min(x, max(0, frame_width - crop_w)))
    y = max(0, min(y, max(0, frame_height - crop_h)))
    return CropBox(x=x, y=y, width=crop_w, height=crop_h)


def compute_split_screen_layout(
    frame_width: int,
    frame_height: int,
    face_box: TrackedBox,
    facecam_corner: FacecamCorner,
    *,
    facecam_ratio: float = 0.35,
    output_aspect: float = 9.0 / 16.0,
    webcam_box: CropBox | None = None,
    target_eye_y_ratio: float = 0.36,
    min_crown_margin_ratio: float = 0.04,
    target_face_height_ratio: float = 0.45,
    clamp_to_webcam_roi: bool = True,
    gameplay_center_x: float | None = None,
) -> SplitScreenLayout:
    """Compute Rule-of-Thirds ROI-locked top-webcam / bottom-gameplay crops for 9:16 canvas."""
    gameplay_ratio = round(1.0 - facecam_ratio, 4)
    facecam_aspect = output_aspect / facecam_ratio
    gameplay_aspect = output_aspect / gameplay_ratio

    roi = webcam_box if (clamp_to_webcam_roi and webcam_box is not None) else None
    roi_x1 = roi.x if roi is not None else 0
    roi_y1 = roi.y if roi is not None else 0
    roi_x2 = (roi.x + roi.width) if roi is not None else frame_width
    roi_y2 = (roi.y + roi.height) if roi is not None else frame_height
    roi_w = max(2, roi_x2 - roi_x1)
    roi_h = max(2, roi_y2 - roi_y1)

    face_h = max(2.0, face_box.y2 - face_box.y1)
    desired_h = face_h / max(0.15, target_face_height_ratio)
    fc_w, fc_h = _aspect_locked_size(roi_w, roi_h, desired_h, facecam_aspect)

    fc_cx = 0.5 * (face_box.x1 + face_box.x2)
    eye_y = face_box.eye_y if face_box.eye_y is not None else (face_box.y1 + 0.36 * face_h)
    fc_y_raw = eye_y - target_eye_y_ratio * fc_h
    max_crown_y = face_box.y1 - min_crown_margin_ratio * fc_h
    fc_y_raw = min(fc_y_raw, max_crown_y)
    fc_x_raw = fc_cx - fc_w / 2.0

    facecam_crop = _clip_box_to_bounds(
        fc_x_raw,
        fc_y_raw,
        fc_w,
        fc_h,
        roi_x1,
        roi_y1,
        roi_x2,
        roi_y2,
    )

    gp_h = _make_even(frame_height)
    gp_w = _make_even(int(round(gp_h * gameplay_aspect)))
    if gp_w > frame_width:
        gp_w = _make_even(frame_width)
        gp_h = min(_make_even(frame_height), _make_even(int(round(gp_w / gameplay_aspect))))

    gp_cx = gameplay_center_x if gameplay_center_x is not None else (frame_width / 2.0)
    gp_x = max(0, min(int(round(gp_cx - gp_w / 2.0)), max(0, frame_width - gp_w)))
    gp_y = max(0, min(int(round(frame_height / 2.0 - gp_h / 2.0)), max(0, frame_height - gp_h)))

    return SplitScreenLayout(
        facecam_crop=facecam_crop,
        gameplay_crop=CropBox(x=gp_x, y=gp_y, width=gp_w, height=gp_h),
        facecam_corner=facecam_corner,
        facecam_ratio=facecam_ratio,
        gameplay_ratio=gameplay_ratio,
    )


def compute_facecam_punchin_crop(
    frame_width: int,
    frame_height: int,
    face_box: TrackedBox,
    *,
    webcam_box: CropBox | None = None,
    output_aspect: float = 9.0 / 16.0,
    target_eye_y_ratio: float = 0.36,
    min_crown_margin_ratio: float = 0.04,
    target_face_height_ratio: float = 0.45,
    clamp_to_webcam_roi: bool = True,
) -> CropBox:
    """Compute an aspect-locked 9:16 Rule-of-Thirds punch-in crop around `face_box`."""
    roi = webcam_box if (clamp_to_webcam_roi and webcam_box is not None) else None
    roi_x1 = roi.x if roi is not None else 0
    roi_y1 = roi.y if roi is not None else 0
    roi_x2 = (roi.x + roi.width) if roi is not None else frame_width
    roi_y2 = (roi.y + roi.height) if roi is not None else frame_height
    roi_w = max(2, roi_x2 - roi_x1)
    roi_h = max(2, roi_y2 - roi_y1)

    face_h = max(2.0, face_box.y2 - face_box.y1)
    desired_h = face_h / max(0.15, target_face_height_ratio)
    cw, ch = _aspect_locked_size(roi_w, roi_h, desired_h, output_aspect)

    fc_cx = 0.5 * (face_box.x1 + face_box.x2)
    eye_y = face_box.eye_y if face_box.eye_y is not None else (face_box.y1 + 0.36 * face_h)
    raw_y = eye_y - target_eye_y_ratio * ch
    max_crown_y = face_box.y1 - min_crown_margin_ratio * ch
    raw_y = min(raw_y, max_crown_y)
    raw_x = fc_cx - cw / 2.0

    return _clip_box_to_bounds(
        raw_x,
        raw_y,
        cw,
        ch,
        roi_x1,
        roi_y1,
        roi_x2,
        roi_y2,
    )


def _median_tracked_face(
    boxes: Sequence[TrackedBox],
    *,
    preferred_corner: FacecamCorner | None,
) -> TrackedBox | None:
    """Return median face bounding box across `boxes`."""
    pool = [
        b
        for b in boxes
        if b.zone == "facecam" and (preferred_corner is None or b.corner is None or b.corner == preferred_corner)
    ]
    if not pool:
        return None
    x1s = sorted(b.x1 for b in pool)
    y1s = sorted(b.y1 for b in pool)
    x2s = sorted(b.x2 for b in pool)
    y2s = sorted(b.y2 for b in pool)
    eyes = sorted(
        b.eye_y if b.eye_y is not None else (b.y1 + 0.36 * max(1.0, b.y2 - b.y1))
        for b in pool
    )
    mid = len(pool) // 2
    return TrackedBox(
        x1=round(x1s[mid], 2),
        y1=round(y1s[mid], 2),
        x2=round(max(x1s[mid] + 2.0, x2s[mid]), 2),
        y2=round(max(y1s[mid] + 2.0, y2s[mid]), 2),
        zone="facecam",
        corner=preferred_corner,
        eye_y=round(eyes[mid], 2),
    )


def compute_dynamic_layout_segments(
    frames: Sequence[FrameTracking],
    clip_start_sec: float,
    clip_end_sec: float,
    *,
    frame_width: int,
    frame_height: int,
    has_corner_webcam: bool,
    facecam_corner: FacecamCorner | None,
    calibrated_webcam_box: CropBox | None,
    anchor_face_box: TrackedBox | None,
    base_crop_mode: CropMode,
    base_facecam_ratio: float,
    layout_config: DynamicLayoutConfig,
    framing_config: FramingConfig,
    words: Sequence[WordTimestamp] | None = None,
) -> list[LayoutSegment]:
    """Run anti-flicker dynamic layout state machine emitting contiguous source-relative segments."""
    if (
        not has_corner_webcam
        or facecam_corner is None
        or not frames
        or not layout_config.enabled
    ):
        splits = [f.split_layout for f in frames if f.split_layout is not None]
        med_split = (
            VisionTracker._median_split_layout(splits, facecam_corner, base_facecam_ratio)
            if (has_corner_webcam and facecam_corner is not None and splits)
            else None
        )
        med_primary = (
            VisionTracker._median_crop_box([f.primary_crop for f in frames])
            if frames
            else None
        )
        return [
            LayoutSegment(
                start_sec=clip_start_sec,
                end_sec=clip_end_sec,
                crop_mode=base_crop_mode,
                facecam_ratio=base_facecam_ratio if has_corner_webcam else None,
                split_layout=med_split,
                primary_crop=med_primary,
            )
        ]

    if calibrated_webcam_box is not None:
        webcam_source_height = int(calibrated_webcam_box.height)
    else:
        split_heights = sorted(
            f.split_layout.facecam_crop.height
            for f in frames
            if f.split_layout is not None
        )
        webcam_source_height = split_heights[len(split_heights) // 2] if split_heights else 0

    min_punchin_h = max(420, int(layout_config.min_punchin_source_height))
    allow_full_punchin = webcam_source_height >= min_punchin_h
    reaction_ratio = min(0.69, max(0.31, float(layout_config.low_res_reaction_facecam_ratio)))

    sorted_frames = sorted(frames, key=lambda fr: fr.timestamp_sec)
    fc_vals = sorted(float(f.facecam_motion) for f in sorted_frames if f.facecam_motion is not None)
    gp_vals = sorted(float(f.gameplay_motion) for f in sorted_frames if f.gameplay_motion is not None)
    _med_fc = fc_vals[len(fc_vals) // 2] if fc_vals else 0.0
    _med_gp = gp_vals[len(gp_vals) // 2] if gp_vals else 0.0
    has_words = bool(words)
    word_midpoints = [0.5 * (w.start + w.end) for w in words] if words else []

    enter_confirm = max(0.0, float(layout_config.enter_confirm_sec))
    min_dwell = max(0.1, float(layout_config.min_segment_duration_sec))
    cooldown = max(0.0, float(layout_config.switch_cooldown_sec))
    exit_confirm = min(0.6, enter_confirm * 0.5)

    state: Literal["base", "reaction"] = "base"
    seg_start = float(clip_start_sec)
    last_switch_ts = -1e9
    enter_cand_ts: float | None = None
    exit_cand_ts: float | None = None
    raw_intervals: list[tuple[float, float, Literal["base", "reaction"]]] = []

    for f in sorted_frames:
        ts = max(float(clip_start_sec), min(float(clip_end_sec), float(f.timestamp_sec)))
        if f.facecam_visible is False:
            wants_reaction = False
        else:
            fc = float(f.facecam_motion or 0.0)
            gp = float(f.gameplay_motion or 0.0)
            if has_words:
                local_count = sum(1 for m in word_midpoints if (ts - 1.0) <= m <= (ts + 1.0))
                local_wps = local_count / 2.0
                if local_wps >= 1.8:
                    wants_reaction = fc >= 5.0 and fc >= 1.25 * max(gp, 1.0)
                elif local_wps <= 0.0:
                    wants_reaction = fc >= 18.0 and fc >= 2.2 * max(gp, 1.0)
                else:
                    wants_reaction = fc >= 8.0 and fc >= 1.5 * max(gp, 1.0)
            else:
                wants_reaction = fc >= 8.0 and fc >= 1.5 * max(gp, 1.0)

        if state == "base":
            if wants_reaction:
                if enter_cand_ts is None:
                    enter_cand_ts = ts
                elapsed_confirm = ts - enter_cand_ts
                if (
                    elapsed_confirm + 1e-6 >= enter_confirm
                    and (ts - seg_start) + 1e-6 >= min_dwell
                    and (ts - last_switch_ts) + 1e-6 >= cooldown
                    and (float(clip_end_sec) - ts) + 1e-6 >= min_dwell
                ):
                    switch_ts = round(ts, 3)
                    if seg_start < switch_ts < float(clip_end_sec):
                        raw_intervals.append((seg_start, switch_ts, "base"))
                        state = "reaction"
                        seg_start = switch_ts
                        last_switch_ts = switch_ts
                        enter_cand_ts = None
                        exit_cand_ts = None
            else:
                enter_cand_ts = None
        else:
            if not wants_reaction:
                if f.scene_cut or f.facecam_visible is False:
                    exit_ok = True
                else:
                    if exit_cand_ts is None:
                        exit_cand_ts = ts
                    exit_ok = (ts - exit_cand_ts) + 1e-6 >= exit_confirm
                if (
                    exit_ok
                    and (ts - seg_start) + 1e-6 >= min_dwell
                    and (ts - last_switch_ts) + 1e-6 >= cooldown
                    and (float(clip_end_sec) - ts) + 1e-6 >= min_dwell
                ):
                    switch_ts = round(ts, 3)
                    if seg_start < switch_ts < float(clip_end_sec):
                        raw_intervals.append((seg_start, switch_ts, "reaction"))
                        state = "base"
                        seg_start = switch_ts
                        last_switch_ts = switch_ts
                        enter_cand_ts = None
                        exit_cand_ts = None
            else:
                exit_cand_ts = None

    if float(clip_end_sec) > seg_start:
        raw_intervals.append((seg_start, float(clip_end_sec), state))
    elif not raw_intervals:
        raw_intervals.append((float(clip_start_sec), float(clip_end_sec), "base"))

    merged_intervals: list[tuple[float, float, Literal["base", "reaction"]]] = []
    for s, e, st in raw_intervals:
        if e <= s:
            continue
        if merged_intervals and merged_intervals[-1][2] == st:
            prev_s, _, _ = merged_intervals[-1]
            merged_intervals[-1] = (prev_s, e, st)
        else:
            merged_intervals.append((s, e, st))

    if not merged_intervals:
        merged_intervals = [(float(clip_start_sec), float(clip_end_sec), "base")]
    else:
        merged_intervals[0] = (float(clip_start_sec), merged_intervals[0][1], merged_intervals[0][2])
        merged_intervals[-1] = (merged_intervals[-1][0], float(clip_end_sec), merged_intervals[-1][2])
        for idx in range(1, len(merged_intervals)):
            prev_end = merged_intervals[idx - 1][1]
            cur_s, cur_e, cur_st = merged_intervals[idx]
            if abs(cur_s - prev_end) > 1e-6:
                merged_intervals[idx] = (prev_end, cur_e, cur_st)

    fallback_face = anchor_face_box
    if fallback_face is None:
        if calibrated_webcam_box is not None:
            wb = calibrated_webcam_box
            fw = max(24.0, wb.width * 0.40)
            fh = max(24.0, wb.height * 0.45)
            fx1 = wb.x + (wb.width - fw) * 0.5
            fy1 = wb.y + (wb.height - fh) * 0.4
            fallback_face = TrackedBox(
                x1=round(fx1, 2),
                y1=round(fy1, 2),
                x2=round(fx1 + fw, 2),
                y2=round(fy1 + fh, 2),
                zone="facecam",
                corner=facecam_corner,
                eye_y=round(fy1 + 0.36 * fh, 2),
            )
        else:
            px1, py1, px2, py2 = _corner_prior_rect(frame_width, frame_height, facecam_corner)
            fw = max(24.0, (px2 - px1) * 0.38)
            fh = max(24.0, (py2 - py1) * 0.42)
            fx1 = 0.5 * (px1 + px2) - fw * 0.5
            fy1 = py1 + 0.44 * (py2 - py1) - fh * 0.5
            fallback_face = TrackedBox(
                x1=round(fx1, 2),
                y1=round(fy1, 2),
                x2=round(fx1 + fw, 2),
                y2=round(fy1 + fh, 2),
                zone="facecam",
                corner=facecam_corner,
                eye_y=round(fy1 + 0.36 * fh, 2),
            )

    segments: list[LayoutSegment] = []
    for s, e, st in merged_intervals:
        seg_frames = [
            f
            for f in sorted_frames
            if (s - 1e-6) <= f.timestamp_sec <= (e + 1e-6)
        ]
        if not seg_frames:
            mid_t = 0.5 * (s + e)
            seg_frames = [min(sorted_frames, key=lambda f: abs(f.timestamp_sec - mid_t))]

        seg_dets = [det for f in seg_frames for det in f.detections]
        rep_face_box = _median_tracked_face(seg_dets, preferred_corner=facecam_corner) or fallback_face
        seg_primaries = [f.primary_crop for f in seg_frames]
        med_primary = VisionTracker._median_crop_box(seg_primaries)
        seg_splits = [f.split_layout for f in seg_frames if f.split_layout is not None]
        if seg_splits:
            gp_cxs = sorted(
                sp.gameplay_crop.x + sp.gameplay_crop.width * 0.5
                for sp in seg_splits
            )
            rep_gp_cx = gp_cxs[len(gp_cxs) // 2]
        else:
            rep_gp_cx = frame_width / 2.0

        if st == "base":
            split_layout = (
                VisionTracker._median_split_layout(seg_splits, facecam_corner, base_facecam_ratio)
                if seg_splits
                else compute_split_screen_layout(
                    frame_width,
                    frame_height,
                    rep_face_box,
                    facecam_corner,
                    facecam_ratio=base_facecam_ratio,
                    webcam_box=calibrated_webcam_box,
                    target_eye_y_ratio=framing_config.target_eye_y_ratio,
                    min_crown_margin_ratio=framing_config.min_crown_margin_ratio,
                    target_face_height_ratio=framing_config.target_face_height_ratio,
                    clamp_to_webcam_roi=framing_config.clamp_to_webcam_roi,
                    gameplay_center_x=rep_gp_cx,
                )
            )
            segments.append(
                LayoutSegment(
                    start_sec=s,
                    end_sec=e,
                    crop_mode="split_facecam_gameplay",
                    facecam_ratio=base_facecam_ratio,
                    split_layout=split_layout,
                    primary_crop=med_primary,
                )
            )
        else:
            if allow_full_punchin:
                punchin_crop = compute_facecam_punchin_crop(
                    frame_width,
                    frame_height,
                    rep_face_box,
                    webcam_box=calibrated_webcam_box,
                    target_eye_y_ratio=framing_config.target_eye_y_ratio,
                    min_crown_margin_ratio=framing_config.min_crown_margin_ratio,
                    target_face_height_ratio=framing_config.target_face_height_ratio,
                    clamp_to_webcam_roi=framing_config.clamp_to_webcam_roi,
                )
                segments.append(
                    LayoutSegment(
                        start_sec=s,
                        end_sec=e,
                        crop_mode="facecam_punchin",
                        facecam_ratio=None,
                        split_layout=None,
                        primary_crop=punchin_crop,
                    )
                )
            else:
                reaction_split = compute_split_screen_layout(
                    frame_width,
                    frame_height,
                    rep_face_box,
                    facecam_corner,
                    facecam_ratio=reaction_ratio,
                    webcam_box=calibrated_webcam_box,
                    target_eye_y_ratio=framing_config.target_eye_y_ratio,
                    min_crown_margin_ratio=framing_config.min_crown_margin_ratio,
                    target_face_height_ratio=framing_config.target_face_height_ratio,
                    clamp_to_webcam_roi=framing_config.clamp_to_webcam_roi,
                    gameplay_center_x=rep_gp_cx,
                )
                segments.append(
                    LayoutSegment(
                        start_sec=s,
                        end_sec=e,
                        crop_mode="split_facecam_gameplay",
                        facecam_ratio=reaction_ratio,
                        split_layout=reaction_split,
                        primary_crop=med_primary,
                    )
                )

    return segments


def smooth_crop_centers(
    raw_centers: Sequence[float],
    *,
    ema_alpha: float = 0.18,
    deadband_px: float = 6.0,
) -> list[float]:
    """Smooth horizontal crop centers with deadband gating + exponential moving average."""
    if not raw_centers:
        return []
    smoothed: list[float] = [float(raw_centers[0])]
    for raw in raw_centers[1:]:
        prev = smoothed[-1]
        if abs(raw - prev) <= deadband_px:
            smoothed.append(prev)
        else:
            smoothed.append(ema_alpha * float(raw) + (1.0 - ema_alpha) * prev)
    return smoothed


class HysteresisCropSmoother:
    """2D Schmitt-trigger deadzone + zoom deadzone + slew-rate clamp with scene-cut reset."""

    def __init__(
        self,
        *,
        deadzone_enter_ratio: float = 0.035,
        deadzone_exit_ratio: float = 0.015,
        zoom_deadzone_ratio: float = 0.12,
        max_pan_px_per_sec: float = 180.0,
        bound_x1: int = 0,
        bound_y1: int = 0,
        bound_x2: int = 1920,
        bound_y2: int = 1080,
    ) -> None:
        self.deadzone_enter_ratio = deadzone_enter_ratio
        self.deadzone_exit_ratio = deadzone_exit_ratio
        self.zoom_deadzone_ratio = zoom_deadzone_ratio
        self.max_pan_px_per_sec = max_pan_px_per_sec
        self.bound_x1 = bound_x1
        self.bound_y1 = bound_y1
        self.bound_x2 = bound_x2
        self.bound_y2 = bound_y2
        self._active = False
        self._cur_cx: float | None = None
        self._cur_cy: float | None = None
        self._cur_w: float | None = None
        self._cur_h: float | None = None
        self._last_ts: float | None = None

    def update(
        self,
        raw_box: CropBox,
        timestamp_sec: float,
        *,
        scene_cut: bool = False,
    ) -> CropBox:
        """Return smoothed, aspect-consistent, boundary-clamped `CropBox` for current frame."""
        raw_cx = raw_box.x + raw_box.width / 2.0
        raw_cy = raw_box.y + raw_box.height / 2.0
        raw_w = float(raw_box.width)
        raw_h = float(raw_box.height)

        if scene_cut or self._cur_cx is None or self._cur_cy is None or self._cur_w is None or self._cur_h is None:
            self._cur_cx = raw_cx
            self._cur_cy = raw_cy
            self._cur_w = raw_w
            self._cur_h = raw_h
            self._active = False
            self._last_ts = timestamp_sec
            return _clip_box_to_bounds(
                self._cur_cx - self._cur_w / 2.0,
                self._cur_cy - self._cur_h / 2.0,
                self._cur_w,
                self._cur_h,
                self.bound_x1,
                self.bound_y1,
                self.bound_x2,
                self.bound_y2,
            )

        dt = max(1e-3, (timestamp_sec - self._last_ts) if self._last_ts is not None else 0.2)
        self._last_ts = timestamp_sec

        rel_dw = abs(raw_w - self._cur_w) / max(1.0, self._cur_w)
        rel_dh = abs(raw_h - self._cur_h) / max(1.0, self._cur_h)
        if max(rel_dw, rel_dh) > self.zoom_deadzone_ratio:
            alpha_z = 0.25
            self._cur_w = (1.0 - alpha_z) * self._cur_w + alpha_z * raw_w
            self._cur_h = (1.0 - alpha_z) * self._cur_h + alpha_z * raw_h

        dx = raw_cx - self._cur_cx
        dy = raw_cy - self._cur_cy
        norm_disp = math.hypot(dx / max(1.0, self._cur_w), dy / max(1.0, self._cur_h))

        if not self._active:
            if norm_disp >= self.deadzone_enter_ratio:
                self._active = True
        elif norm_disp <= self.deadzone_exit_ratio:
            self._active = False

        if self._active:
            max_step = self.max_pan_px_per_sec * dt
            dist = math.hypot(dx, dy)
            step = min(dist, max_step)
            if dist > 1e-6:
                gain = min(1.0, 0.35 + 0.65 * min(1.0, dt))
                move = step * gain
                self._cur_cx += (dx / dist) * move
                self._cur_cy += (dy / dist) * move

        return _clip_box_to_bounds(
            self._cur_cx - self._cur_w / 2.0,
            self._cur_cy - self._cur_h / 2.0,
            self._cur_w,
            self._cur_h,
            self.bound_x1,
            self.bound_y1,
            self.bound_x2,
            self.bound_y2,
        )


def smooth_crop_boxes(
    raw_boxes: Sequence[CropBox],
    timestamps_sec: Sequence[float],
    *,
    scene_cuts: Sequence[bool] | None = None,
    deadzone_enter_ratio: float = 0.035,
    deadzone_exit_ratio: float = 0.015,
    zoom_deadzone_ratio: float = 0.12,
    max_pan_px_per_sec: float = 180.0,
    bounds: tuple[int, int, int, int] = (0, 0, 1920, 1080),
) -> list[CropBox]:
    """Batch-smooth a sequence of `CropBox` objects using 2D hysteresis + slew clamping."""
    smoother = HysteresisCropSmoother(
        deadzone_enter_ratio=deadzone_enter_ratio,
        deadzone_exit_ratio=deadzone_exit_ratio,
        zoom_deadzone_ratio=zoom_deadzone_ratio,
        max_pan_px_per_sec=max_pan_px_per_sec,
        bound_x1=bounds[0],
        bound_y1=bounds[1],
        bound_x2=bounds[2],
        bound_y2=bounds[3],
    )
    cuts = list(scene_cuts) if scene_cuts is not None else [False] * len(raw_boxes)
    return [
        smoother.update(box, ts, scene_cut=cut)
        for box, ts, cut in zip(raw_boxes, timestamps_sec, cuts)
    ]


class VisionTracker:
    """Tracks faces/subjects via OpenCV + Supervision + Norfair to emit smooth 9:16 crop paths."""

    def __init__(
        self,
        config: AppConfig,
        *,
        detector_fn: Callable[[Any], list[Sequence[float]]] | None = None,
        cv2_module: Any = None,
        sv_module: Any = None,
        norfair_module: Any = None,
        np_module: Any = None,
        corner_width_ratio: float | None = None,
        corner_height_ratio: float | None = None,
        corner_webcam_min_presence: float | None = None,
        facecam_ratio: float | None = None,
    ) -> None:
        self.config = config
        cal_cfg = config.vision.calibration
        self._detector_fn = detector_fn
        self._cv2 = cv2_module
        self._sv = sv_module
        self._norfair = norfair_module
        self._np = np_module
        self.corner_width_ratio = (
            corner_width_ratio if corner_width_ratio is not None else cal_cfg.corner_width_ratio
        )
        self.corner_height_ratio = (
            corner_height_ratio if corner_height_ratio is not None else cal_cfg.corner_height_ratio
        )
        self.corner_webcam_min_presence = (
            corner_webcam_min_presence
            if corner_webcam_min_presence is not None
            else cal_cfg.min_presence
        )
        self.facecam_ratio = (
            facecam_ratio if facecam_ratio is not None else cal_cfg.facecam_ratio
        )

    def _load_cv_stack(self) -> tuple[Any, Any, Any, Any]:
        """Resolve `(cv2, supervision, norfair, numpy)` lazily or via injected doubles."""
        missing: list[str] = []
        cv2 = self._cv2
        sv = self._sv
        norfair = self._norfair
        np = self._np

        if cv2 is None:
            try:
                import cv2 as _cv2

                cv2 = _cv2
            except ImportError:
                missing.append("opencv-python")
        if sv is None:
            try:
                import supervision as _sv

                sv = _sv
            except ImportError:
                missing.append("supervision")
        if norfair is None:
            try:
                import norfair as _norfair

                norfair = _norfair
            except ImportError:
                missing.append("norfair")
        if np is None:
            try:
                import numpy as _np

                np = _np
            except ImportError:
                missing.append("numpy")

        if missing:
            raise ImportError(
                "Stage 3 vision tracking requires opencv-python, supervision, norfair, and numpy "
                f"(missing: {', '.join(missing)}). Install with: pip install opencv-python supervision norfair numpy"
            )
        return cv2, sv, norfair, np

    @staticmethod
    def _build_default_detector(
        cv2: Any,
        *,
        backend: FaceDetectorBackend = "auto",
        yunet_model_path: Path | None = None,
        min_confidence: float = 0.60,
        max_detect_width: int = 640,
        np_module: Any = None,
    ) -> Callable[[Any], list[tuple[float, float, float, float, float, float]]]:
        """Build YuNet (`FaceDetectorYN`) or Haar (`alt2` with `detectMultiScale3`) face detector."""
        use_yunet = False
        if backend == "yunet" or (
            backend == "auto"
            and yunet_model_path is not None
            and Path(yunet_model_path).is_file()
            and hasattr(cv2, "FaceDetectorYN")
        ):
            if yunet_model_path is not None and Path(yunet_model_path).is_file() and hasattr(cv2, "FaceDetectorYN"):
                use_yunet = True
            elif backend == "yunet":
                logger.warning(
                    "[Stage 3] Requested YuNet backend but '%s' is missing; falling back to Haar alt2.",
                    yunet_model_path,
                )

        if use_yunet and yunet_model_path is not None:
            try:
                yn_detector = cv2.FaceDetectorYN.create(
                    str(yunet_model_path),
                    "",
                    (320, 320),
                    score_threshold=float(min_confidence),
                    nms_threshold=0.3,
                    top_k=50,
                )
            except Exception as exc:
                logger.warning(
                    "[Stage 3] Failed initializing YuNet model '%s' (%s); falling back to Haar.",
                    yunet_model_path,
                    exc,
                )
                yn_detector = None

            if yn_detector is not None:
                def detect_yunet(frame: Any) -> list[tuple[float, float, float, float, float, float]]:
                    fh, fw = frame.shape[:2]
                    scale = 1.0
                    proc = frame
                    if max_detect_width > 0 and fw > max_detect_width:
                        scale = max_detect_width / float(fw)
                        proc = cv2.resize(
                            frame,
                            (max_detect_width, max(1, int(round(fh * scale)))),
                            interpolation=cv2.INTER_AREA,
                        )
                    ph, pw = proc.shape[:2]
                    yn_detector.setInputSize((pw, ph))
                    _, faces = yn_detector.detect(proc)
                    if faces is None or len(faces) == 0:
                        return []
                    inv = 1.0 / scale
                    results: list[tuple[float, float, float, float, float, float]] = []
                    for row in faces:
                        x1 = max(0.0, min(float(fw - 1), float(row[0] * inv)))
                        y1 = max(0.0, min(float(fh - 1), float(row[1] * inv)))
                        x2 = max(x1 + 1.0, min(float(fw), float((row[0] + row[2]) * inv)))
                        y2 = max(y1 + 1.0, min(float(fh), float((row[1] + row[3]) * inv)))
                        conf = float(row[14]) if len(row) >= 15 else 0.85
                        if conf < min_confidence:
                            continue
                        if len(row) >= 8:
                            eye_y = 0.5 * (float(row[5]) + float(row[7])) * inv
                        else:
                            eye_y = y1 + 0.36 * max(1.0, y2 - y1)
                        eye_y = max(y1, min(y2, eye_y))
                        results.append((x1, y1, x2, y2, min(1.0, max(0.0, conf)), eye_y))
                    return results

                return detect_yunet

        if not hasattr(cv2, "data") or not hasattr(cv2.data, "haarcascades"):
            return lambda _frame: []
        cascade_dir = Path(cv2.data.haarcascades)
        cascade_name = (
            "haarcascade_frontalface_default.xml"
            if backend == "haar_default"
            else "haarcascade_frontalface_alt2.xml"
        )
        cascade_path = cascade_dir / cascade_name
        if not cascade_path.is_file():
            cascade_path = cascade_dir / "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(str(cascade_path))
        if cascade.empty():
            logger.warning("[Stage 3] Failed loading Haar cascade '%s'; face detection disabled.", cascade_path)
            return lambda _frame: []

        def detect_haar(frame: Any) -> list[tuple[float, float, float, float, float, float]]:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]
            scale = 1.0
            if max_detect_width > 0 and w > max_detect_width:
                scale = max_detect_width / float(w)
                gray = cv2.resize(
                    gray,
                    (max_detect_width, max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            min_side = max(16, int(round(36 * scale)))
            inv = 1.0 / scale
            results: list[tuple[float, float, float, float, float, float]] = []

            if hasattr(cascade, "detectMultiScale3"):
                rects, _, level_weights = cascade.detectMultiScale3(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(min_side, min_side),
                    outputRejectLevels=True,
                )
                if len(rects) == 0:
                    return []
                weights_arr = (
                    np_module.asarray(level_weights).reshape(-1)
                    if np_module is not None
                    else list(level_weights)
                )
                for idx, (x, y, fw, fh) in enumerate(rects):
                    raw_w = float(weights_arr[idx]) if idx < len(weights_arr) else 1.5
                    conf = 1.0 / (1.0 + math.exp(-0.8 * (raw_w - 1.2)))
                    if conf < min_confidence:
                        continue
                    x1 = float(x * inv)
                    y1 = float(y * inv)
                    x2 = float((x + fw) * inv)
                    y2 = float((y + fh) * inv)
                    eye_y = y1 + 0.36 * (y2 - y1)
                    results.append((x1, y1, x2, y2, round(conf, 4), eye_y))
                return results

            faces = cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(min_side, min_side),
            )
            for (x, y, fw, fh) in faces:
                x1 = float(x * inv)
                y1 = float(y * inv)
                x2 = float((x + fw) * inv)
                y2 = float((y + fh) * inv)
                eye_y = y1 + 0.36 * (y2 - y1)
                results.append((x1, y1, x2, y2, 0.85, eye_y))
            return results

        return detect_haar

    @staticmethod
    def _build_profile_detector(
        cv2: Any,
        *,
        min_confidence: float = 0.60,
        np_module: Any = None,
    ) -> Callable[[Any, CropBox], list[tuple[float, float, float, float, float, float]]] | None:
        """Build ROI-only `haarcascade_profileface.xml` fallback detector for head turns."""
        if not hasattr(cv2, "data"):
            return None
        profile_path = Path(cv2.data.haarcascades) / "haarcascade_profileface.xml"
        if not profile_path.is_file():
            return None
        cascade = cv2.CascadeClassifier(str(profile_path))

        def detect_profile(
            frame: Any,
            roi: CropBox,
        ) -> list[tuple[float, float, float, float, float, float]]:
            fh, fw = frame.shape[:2]
            rx1 = max(0, min(fw - 1, roi.x))
            ry1 = max(0, min(fh - 1, roi.y))
            rx2 = max(rx1 + 2, min(fw, roi.x + roi.width))
            ry2 = max(ry1 + 2, min(fh, roi.y + roi.height))
            crop = frame[ry1:ry2, rx1:rx2]
            if crop.size == 0:
                return []
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            roi_w = rx2 - rx1
            roi_h = ry2 - ry1
            min_side = max(16, int(round(min(roi_w, roi_h) * 0.18)))

            candidates: list[tuple[float, float, float, float, float, float]] = []
            for flipped in (False, True):
                search_img = cv2.flip(gray, 1) if flipped else gray
                if hasattr(cascade, "detectMultiScale3"):
                    rects, _, weights = cascade.detectMultiScale3(
                        search_img,
                        scaleFactor=1.1,
                        minNeighbors=4,
                        minSize=(min_side, min_side),
                        outputRejectLevels=True,
                    )
                    weights_flat = (
                        np_module.asarray(weights).reshape(-1)
                        if (len(rects) > 0 and np_module is not None)
                        else []
                    )
                    for idx, (x, y, pw, ph) in enumerate(rects):
                        raw_w = float(weights_flat[idx]) if idx < len(weights_flat) else 1.5
                        conf = 1.0 / (1.0 + math.exp(-0.8 * (raw_w - 1.2)))
                        if conf < min_confidence:
                            continue
                        orig_x = (roi_w - (x + pw)) if flipped else x
                        x1 = float(rx1 + orig_x)
                        y1 = float(ry1 + y)
                        x2 = float(rx1 + orig_x + pw)
                        y2 = float(ry1 + y + ph)
                        candidates.append((x1, y1, x2, y2, round(conf, 4), y1 + 0.36 * ph))
                else:
                    rects = cascade.detectMultiScale(
                        search_img,
                        scaleFactor=1.1,
                        minNeighbors=4,
                        minSize=(min_side, min_side),
                    )
                    for (x, y, pw, ph) in rects:
                        orig_x = (roi_w - (x + pw)) if flipped else x
                        x1 = float(rx1 + orig_x)
                        y1 = float(ry1 + y)
                        x2 = float(rx1 + orig_x + pw)
                        y2 = float(ry1 + y + ph)
                        candidates.append((x1, y1, x2, y2, 0.78, y1 + 0.36 * ph))
            return candidates

        return detect_profile

    def _build_polygon_zones(
        self,
        sv: Any,
        np: Any,
        frame_width: int,
        frame_height: int,
    ) -> dict[FacecamCorner, Any]:
        """Instantiate `sv.PolygonZone` for all four corner webcam regions."""
        polygons = build_corner_zone_polygons(
            frame_width,
            frame_height,
            corner_width_ratio=self.corner_width_ratio,
            corner_height_ratio=self.corner_height_ratio,
        )
        sig_params = inspect.signature(sv.PolygonZone.__init__).parameters
        zones: dict[FacecamCorner, Any] = {}
        for corner, pts in polygons.items():
            kwargs: dict[str, Any] = {"polygon": np.array(pts, dtype=int)}
            if "triggering_anchors" in sig_params and hasattr(sv, "Position"):
                kwargs["triggering_anchors"] = [sv.Position.CENTER]
            if "frame_resolution_wh" in sig_params:
                kwargs["frame_resolution_wh"] = (frame_width, frame_height)
            zones[corner] = sv.PolygonZone(**kwargs)
        return zones

    @staticmethod
    def _classify_frame_detections(
        raw_boxes: Sequence[Sequence[float]],
        sv: Any,
        np: Any,
        zones: dict[FacecamCorner, Any],
        frame_width: int,
        *,
        webcam_box: CropBox | None = None,
        webcam_corner: FacecamCorner | None = None,
        median_face_height: float | None = None,
        min_confidence: float = 0.0,
    ) -> list[tuple[float, float, float, float, float, float, Literal["facecam", "gameplay"], FacecamCorner | None]]:
        """Normalize raw boxes, gate corner webcam detections by ROI & scale, and label zones."""
        norm_boxes = [
            _normalize_raw_detection(b)
            for b in raw_boxes
            if float(b[4]) >= min_confidence
        ]
        if not norm_boxes:
            return []

        if webcam_box is not None and webcam_corner is not None:
            classified: list[
                tuple[float, float, float, float, float, float, Literal["facecam", "gameplay"], FacecamCorner | None]
            ] = []
            min_h = 0.55 * median_face_height if median_face_height is not None else 0.0
            max_h = 1.75 * median_face_height if median_face_height is not None else float("inf")
            for x1, y1, x2, y2, conf, eye_y in norm_boxes:
                fh = y2 - y1
                in_roi = _box_center_in_crop(x1, y1, x2, y2, webcam_box)
                in_scale = min_h <= fh <= max_h
                if in_roi and in_scale:
                    classified.append((x1, y1, x2, y2, conf, eye_y, "facecam", webcam_corner))
                else:
                    classified.append((x1, y1, x2, y2, conf, eye_y, "gameplay", None))
            return classified

        xyxy = np.array([[b[0], b[1], b[2], b[3]] for b in norm_boxes], dtype=float)
        confs = np.array([b[4] for b in norm_boxes], dtype=float)
        sv_dets = sv.Detections(xyxy=xyxy, confidence=confs)

        corner_hits: dict[FacecamCorner, Sequence[bool]] = {
            corner: zone.trigger(detections=sv_dets)
            for corner, zone in zones.items()
        }

        classified_zones: list[
            tuple[float, float, float, float, float, float, Literal["facecam", "gameplay"], FacecamCorner | None]
        ] = []
        for idx, (x1, y1, x2, y2, conf, eye_y) in enumerate(norm_boxes):
            matched_corner: FacecamCorner | None = None
            box_width = max(0.0, x2 - x1)
            if box_width <= 0.35 * frame_width:
                for corner, mask in corner_hits.items():
                    if bool(mask[idx]):
                        matched_corner = corner
                        break
            zone_label: Literal["facecam", "gameplay"] = (
                "facecam" if matched_corner is not None else "gameplay"
            )
            classified_zones.append((x1, y1, x2, y2, conf, eye_y, zone_label, matched_corner))
        return classified_zones

    @staticmethod
    def _compute_tight_fallback_roi(
        anchor: TrackedBox,
        corner: FacecamCorner,
        frame_width: int,
        frame_height: int,
        *,
        corner_width_ratio: float,
        corner_height_ratio: float,
        facecam_aspect: float,
        target_face_height_ratio: float,
        target_eye_y_ratio: float,
    ) -> CropBox:
        """Build a tight padded ROI around `anchor` clamped strictly to that corner prior."""
        px1, py1, px2, py2 = _corner_prior_rect(
            frame_width,
            frame_height,
            corner,
            corner_width_ratio=corner_width_ratio,
            corner_height_ratio=corner_height_ratio,
        )
        face_w = max(2.0, anchor.x2 - anchor.x1)
        face_h = max(2.0, anchor.y2 - anchor.y1)
        desired_h = max(face_h * 1.15, (face_h / max(0.15, target_face_height_ratio)) * 1.15)
        desired_w = max(face_w * 1.15, desired_h * facecam_aspect)

        prior_w = max(2, px2 - px1)
        prior_h = max(2, py2 - py1)
        roi_w = min(prior_w, _make_even(max(face_w, desired_w)))
        roi_h = min(prior_h, _make_even(max(face_h, desired_h)))

        cx = 0.5 * (anchor.x1 + anchor.x2)
        eye_y = anchor.eye_y if anchor.eye_y is not None else (anchor.y1 + 0.36 * face_h)
        raw_x = cx - roi_w / 2.0
        raw_y = eye_y - target_eye_y_ratio * roi_h

        min_x = max(float(px1), anchor.x2 - roi_w)
        max_x = min(float(px2 - roi_w), anchor.x1)
        if min_x <= max_x:
            raw_x = max(min_x, min(raw_x, max_x))
        min_y = max(float(py1), anchor.y2 - roi_h)
        max_y = min(float(py2 - roi_h), anchor.y1)
        if min_y <= max_y:
            raw_y = max(min_y, min(raw_y, max_y))

        return _clip_box_to_bounds(raw_x, raw_y, roi_w, roi_h, px1, py1, px2, py2)

    @staticmethod
    def _estimate_sobel_webcam_box(
        sobel_x_acc: Any,
        sobel_y_acc: Any,
        *,
        sample_count: int,
        corner: FacecamCorner,
        anchor: TrackedBox,
        frame_width: int,
        frame_height: int,
        corner_width_ratio: float,
        corner_height_ratio: float,
        np: Any,
    ) -> tuple[CropBox | None, float]:
        """Detect rectangular webcam overlay border edges via temporally averaged Sobel SNR."""
        if sample_count <= 0 or sobel_x_acc is None or sobel_y_acc is None:
            return None, 0.0

        mean_sx = sobel_x_acc / float(sample_count)
        mean_sy = sobel_y_acc / float(sample_count)
        px1, py1, px2, py2 = _corner_prior_rect(
            frame_width,
            frame_height,
            corner,
            corner_width_ratio=corner_width_ratio,
            corner_height_ratio=corner_height_ratio,
        )

        region_sx = mean_sx[py1:py2, px1:px2]
        region_sy = mean_sy[py1:py2, px1:px2]
        if region_sx.size == 0 or region_sy.size == 0:
            return None, 0.0

        col_profile = region_sx.mean(axis=0)
        row_profile = region_sy.mean(axis=1)

        med_x = float(np.median(col_profile)) if len(col_profile) > 0 else 0.0
        med_y = float(np.median(row_profile)) if len(row_profile) > 0 else 0.0

        is_left = corner in ("top_left", "bottom_left")
        is_top = corner in ("top_left", "top_right")

        ax1_rel = max(0, int(math.floor(anchor.x1)) - px1)
        ax2_rel = min(len(col_profile) - 1, int(math.ceil(anchor.x2)) - px1)
        ay1_rel = max(0, int(math.floor(anchor.y1)) - py1)
        ay2_rel = min(len(row_profile) - 1, int(math.ceil(anchor.y2)) - py1)

        if is_left:
            x_slice = col_profile[ax2_rel:]
            if len(x_slice) == 0:
                return None, 0.0
            rel_idx = int(np.argmax(x_slice))
            inner_x = px1 + ax2_rel + rel_idx
            peak_x = float(x_slice[rel_idx])
            outer_x_slice = col_profile[: max(1, ax1_rel)]
            outer_peak_x = float(np.max(outer_x_slice)) if len(outer_x_slice) > 0 else 0.0
            outer_x = (
                px1 + int(np.argmax(outer_x_slice))
                if (outer_peak_x / max(0.5, med_x) >= 2.5 and outer_peak_x >= 6.0)
                else 0
            )
            box_x1, box_x2 = outer_x, inner_x + 1
        else:
            x_slice = col_profile[: max(1, ax1_rel + 1)]
            if len(x_slice) == 0:
                return None, 0.0
            rel_idx = int(np.argmax(x_slice))
            inner_x = px1 + rel_idx
            peak_x = float(x_slice[rel_idx])
            outer_x_slice = col_profile[min(len(col_profile) - 1, ax2_rel) :]
            outer_peak_x = float(np.max(outer_x_slice)) if len(outer_x_slice) > 0 else 0.0
            outer_x = (
                px1 + min(len(col_profile) - 1, ax2_rel) + int(np.argmax(outer_x_slice)) + 1
                if (outer_peak_x / max(0.5, med_x) >= 2.5 and outer_peak_x >= 6.0)
                else frame_width
            )
            box_x1, box_x2 = inner_x, outer_x

        if is_top:
            y_slice = row_profile[ay2_rel:]
            if len(y_slice) == 0:
                return None, 0.0
            rel_idy = int(np.argmax(y_slice))
            inner_y = py1 + ay2_rel + rel_idy
            peak_y = float(y_slice[rel_idy])
            outer_y_slice = row_profile[: max(1, ay1_rel)]
            outer_peak_y = float(np.max(outer_y_slice)) if len(outer_y_slice) > 0 else 0.0
            outer_y = (
                py1 + int(np.argmax(outer_y_slice))
                if (outer_peak_y / max(0.5, med_y) >= 2.5 and outer_peak_y >= 6.0)
                else 0
            )
            box_y1, box_y2 = outer_y, inner_y + 1
        else:
            y_slice = row_profile[: max(1, ay1_rel + 1)]
            if len(y_slice) == 0:
                return None, 0.0
            rel_idy = int(np.argmax(y_slice))
            inner_y = py1 + rel_idy
            peak_y = float(y_slice[rel_idy])
            outer_y_slice = row_profile[min(len(row_profile) - 1, ay2_rel) :]
            outer_peak_y = float(np.max(outer_y_slice)) if len(outer_y_slice) > 0 else 0.0
            outer_y = (
                py1 + min(len(row_profile) - 1, ay2_rel) + int(np.argmax(outer_y_slice)) + 1
                if (outer_peak_y / max(0.5, med_y) >= 2.5 and outer_peak_y >= 6.0)
                else frame_height
            )
            box_y1, box_y2 = inner_y, outer_y

        snr_x = (peak_x / max(1.0, med_x)) if peak_x >= 6.0 else 0.0
        snr_y = (peak_y / max(1.0, med_y)) if peak_y >= 6.0 else 0.0
        combined_snr = round(min(snr_x, snr_y), 3)

        if box_x2 <= anchor.x2 or box_x1 >= anchor.x1 or box_y2 <= anchor.y2 or box_y1 >= anchor.y1:
            box_x1 = min(box_x1, int(math.floor(anchor.x1)))
            box_y1 = min(box_y1, int(math.floor(anchor.y1)))
            box_x2 = max(box_x2, int(math.ceil(anchor.x2)))
            box_y2 = max(box_y2, int(math.ceil(anchor.y2)))

        roi_w = max(2, _make_even(box_x2 - box_x1))
        roi_h = max(2, _make_even(box_y2 - box_y1))
        roi_box = _clip_box_to_bounds(box_x1, box_y1, roi_w, roi_h, 0, 0, frame_width, frame_height)
        return roi_box, combined_snr

    @staticmethod
    def _sample_indices_for_video(total_frames: int, quota: int, np: Any) -> list[int]:
        """Return deduplicated monotonic frame indices across ``[0, total_frames - 1]``."""
        if total_frames <= 0 or quota <= 0:
            return []
        n_samples = min(total_frames, quota)
        if total_frames >= n_samples * 2:
            lo = int(round(0.02 * (total_frames - 1)))
            hi = int(round(0.98 * (total_frames - 1)))
            indices = [int(round(x)) for x in np.linspace(lo, max(lo, hi), n_samples)]
        else:
            indices = [int(round(x)) for x in np.linspace(0, max(0, total_frames - 1), n_samples)]

        unique_indices: list[int] = []
        seen_idx: set[int] = set()
        for idx in indices:
            if idx not in seen_idx:
                seen_idx.add(idx)
                unique_indices.append(idx)
        return unique_indices

    def _calibrate_webcam_from_frames(
        self,
        sampled_frames: Sequence[Any],
        *,
        frame_width: int,
        frame_height: int,
        cv2: Any,
        sv: Any,
        np: Any,
        detector: Callable[[Any], list[Sequence[float]]],
    ) -> WebcamCalibration:
        """Run RFC-002 Sobel border + centroid IQR + green-screen fallback over pre-sampled frames."""
        cal_cfg = self.config.vision.calibration
        if not cal_cfg.enabled:
            return WebcamCalibration(has_corner_webcam=False)
        if not sampled_frames:
            return WebcamCalibration(has_corner_webcam=False, sampled_frames=0)

        zones = self._build_polygon_zones(sv, np, frame_width, frame_height)
        corner_boxes: dict[FacecamCorner, list[tuple[float, float, float, float, float, float]]] = {
            c: [] for c in _CORNERS
        }
        sobel_x_acc: Any = None
        sobel_y_acc: Any = None
        sampled_count = 0

        for raw_frame in sampled_frames:
            if raw_frame is None:
                continue
            frame = raw_frame
            fh, fw = frame.shape[:2]
            if fw != frame_width or fh != frame_height:
                frame = cv2.resize(frame, (frame_width, frame_height), interpolation=cv2.INTER_AREA)
            sampled_count += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
            sy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
            if sobel_x_acc is None:
                sobel_x_acc = sx
                sobel_y_acc = sy
            else:
                sobel_x_acc = sobel_x_acc + sx
                sobel_y_acc = sobel_y_acc + sy

            raw_boxes = detector(frame)
            classified = self._classify_frame_detections(
                raw_boxes,
                sv,
                np,
                zones,
                frame_width,
                min_confidence=self.config.vision.min_face_confidence,
            )
            best_per_corner: dict[FacecamCorner, tuple[float, float, float, float, float, float]] = {}
            for x1, y1, x2, y2, conf, eye_y, zone_label, corner in classified:
                if zone_label != "facecam" or corner is None:
                    continue
                prev = best_per_corner.get(corner)
                if prev is None or conf > prev[4]:
                    best_per_corner[corner] = (x1, y1, x2, y2, conf, eye_y)
            for corner, box in best_per_corner.items():
                corner_boxes[corner].append(box)

        if sampled_count == 0:
            return WebcamCalibration(has_corner_webcam=False, sampled_frames=0)

        best_corner: FacecamCorner | None = None
        best_score = -1.0
        best_presence = 0.0
        best_iqr_ratio: float | None = None

        for corner in _CORNERS:
            hits = corner_boxes[corner]
            if not hits:
                continue
            presence = len(hits) / float(sampled_count)
            cxs = [0.5 * (b[0] + b[2]) for b in hits]
            cys = [0.5 * (b[1] + b[3]) for b in hits]
            iqr_x = float(np.percentile(cxs, 75) - np.percentile(cxs, 25)) if len(cxs) >= 2 else 0.0
            iqr_y = float(np.percentile(cys, 75) - np.percentile(cys, 25)) if len(cys) >= 2 else 0.0
            iqr_ratio = max(iqr_x, iqr_y) / float(frame_width)
            if presence >= self.corner_webcam_min_presence and iqr_ratio < cal_cfg.max_centroid_iqr_ratio:
                score = presence - iqr_ratio
                if score > best_score:
                    best_score = score
                    best_corner = corner
                    best_presence = presence
                    best_iqr_ratio = iqr_ratio

        if best_corner is None:
            return WebcamCalibration(
                has_corner_webcam=False,
                presence_ratio=0.0,
                sampled_frames=sampled_count,
            )

        hits = corner_boxes[best_corner]
        med_x1 = float(np.median([b[0] for b in hits]))
        med_y1 = float(np.median([b[1] for b in hits]))
        med_x2 = float(np.median([b[2] for b in hits]))
        med_y2 = float(np.median([b[3] for b in hits]))
        med_conf = float(np.median([b[4] for b in hits]))
        med_eye_y = float(np.median([b[5] for b in hits]))
        med_face_h = max(2.0, med_y2 - med_y1)

        clamped_x1 = round(max(0.0, min(float(frame_width - 2), med_x1)), 2)
        clamped_y1 = round(max(0.0, min(float(frame_height - 2), med_y1)), 2)
        clamped_x2 = round(min(float(frame_width), max(clamped_x1 + 2.0, med_x2)), 2)
        clamped_y2 = round(min(float(frame_height), max(clamped_y1 + 2.0, med_y2)), 2)
        clamped_eye_y = round(max(clamped_y1, min(clamped_y2, med_eye_y)), 2)

        anchor_face_box = TrackedBox(
            x1=clamped_x1,
            y1=clamped_y1,
            x2=clamped_x2,
            y2=clamped_y2,
            confidence=round(min(1.0, max(0.0, med_conf)), 4),
            zone="facecam",
            corner=best_corner,
            eye_y=clamped_eye_y,
        )

        sobel_box, combined_snr = self._estimate_sobel_webcam_box(
            sobel_x_acc,
            sobel_y_acc,
            sample_count=sampled_count,
            corner=best_corner,
            anchor=anchor_face_box,
            frame_width=frame_width,
            frame_height=frame_height,
            corner_width_ratio=self.corner_width_ratio,
            corner_height_ratio=self.corner_height_ratio,
            np=np,
        )

        framing_cfg = self.config.vision.framing
        facecam_aspect = (9.0 / 16.0) / self.facecam_ratio
        if sobel_box is not None and combined_snr >= cal_cfg.border_edge_snr:
            webcam_box = sobel_box
            fallback_roi_used = False
        else:
            webcam_box = self._compute_tight_fallback_roi(
                anchor_face_box,
                best_corner,
                frame_width,
                frame_height,
                corner_width_ratio=self.corner_width_ratio,
                corner_height_ratio=self.corner_height_ratio,
                facecam_aspect=facecam_aspect,
                target_face_height_ratio=framing_cfg.target_face_height_ratio,
                target_eye_y_ratio=framing_cfg.target_eye_y_ratio,
            )
            fallback_roi_used = True
            logger.info(
                "[Stage 3] Frameless/green-screen webcam fallback ROI active for corner=%s (snr=%.2f < %.2f)",
                best_corner,
                combined_snr,
                cal_cfg.border_edge_snr,
            )

        return WebcamCalibration(
            has_corner_webcam=True,
            corner=best_corner,
            webcam_box=webcam_box,
            anchor_face_box=anchor_face_box,
            presence_ratio=round(best_presence, 4),
            centroid_iqr_ratio=round(best_iqr_ratio, 4) if best_iqr_ratio is not None else None,
            border_edge_snr=combined_snr,
            fallback_roi_used=fallback_roi_used,
            median_face_height=round(med_face_h, 2),
            sampled_frames=sampled_count,
        )

    def calibrate_webcam(
        self,
        cap: Any,
        *,
        frame_width: int,
        frame_height: int,
        total_frames: int,
        cv2: Any,
        sv: Any,
        np: Any,
        detector: Callable[[Any], list[Sequence[float]]],
    ) -> WebcamCalibration:
        """Sample keyframe-seeked frames across VOD to lock `WebcamCalibration` & `webcam_box`."""
        cal_cfg = self.config.vision.calibration
        if not cal_cfg.enabled:
            return WebcamCalibration(has_corner_webcam=False)

        unique_indices = self._sample_indices_for_video(total_frames, cal_cfg.sample_frames, np)
        sampled_frames: list[Any] = []
        for idx in unique_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                sampled_frames.append(frame)

        return self._calibrate_webcam_from_frames(
            sampled_frames,
            frame_width=frame_width,
            frame_height=frame_height,
            cv2=cv2,
            sv=sv,
            np=np,
            detector=detector,
        )

    def calibrate_webcam_multi_source(
        self,
        video_paths: Sequence[Path],
        *,
        frame_width: int,
        frame_height: int,
        cv2: Any,
        sv: Any,
        np: Any,
        detector: Callable[[Any], list[Sequence[float]]],
    ) -> WebcamCalibration:
        """Distribute calibration samples evenly across unique Two-Pass section videos."""
        cal_cfg = self.config.vision.calibration
        if not cal_cfg.enabled:
            return WebcamCalibration(has_corner_webcam=False)
        if not video_paths:
            return WebcamCalibration(has_corner_webcam=False, sampled_frames=0)

        n_sources = len(video_paths)
        base_q, rem = divmod(cal_cfg.sample_frames, n_sources)
        quotas = [base_q + (1 if idx < rem else 0) for idx in range(n_sources)]

        sampled_frames: list[Any] = []
        for video_path, quota in zip(video_paths, quotas):
            if quota <= 0:
                continue
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                cap.release()
                continue
            try:
                v_total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
                for idx in self._sample_indices_for_video(v_total, quota, np):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        sampled_frames.append(frame)
            finally:
                cap.release()

        return self._calibrate_webcam_from_frames(
            sampled_frames,
            frame_width=frame_width,
            frame_height=frame_height,
            cv2=cv2,
            sv=sv,
            np=np,
            detector=detector,
        )

    @staticmethod
    def _compute_proxy_metrics(
        frame: Any,
        prev_proxy_gray: Any,
        prev_hsv_hist: Any,
        *,
        frame_width: int,
        frame_height: int,
        webcam_box: CropBox | None,
        scene_cut_threshold: float,
        cv2: Any,
        np: Any,
    ) -> tuple[bool, float, float, float | None, Any, Any]:
        """Single-pass 320x180 proxy scene-cut detection and masked gameplay saliency."""
        pw = 320
        ph = max(2, int(round(pw * frame_height / float(max(1, frame_width)))))
        proxy = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(proxy, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)

        scene_cut = False
        if prev_hsv_hist is not None:
            bhatt = float(cv2.compareHist(prev_hsv_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            scene_cut = bhatt > scene_cut_threshold

        proxy_gray = cv2.cvtColor(proxy, cv2.COLOR_BGR2GRAY)
        sx = pw / float(max(1, frame_width))
        sy = ph / float(max(1, frame_height))

        gp_mask = np.ones((ph, pw), dtype=np.float32)
        top_hud = max(1, int(round(0.08 * ph)))
        bot_hud = max(1, int(round(0.10 * ph)))
        gp_mask[:top_hud, :] = 0.0
        gp_mask[max(top_hud, ph - bot_hud) :, :] = 0.0

        fc_motion = 0.0
        wb_px1 = wb_py1 = wb_px2 = wb_py2 = 0
        if webcam_box is not None:
            wb_px1 = max(0, min(pw - 1, int(math.floor(webcam_box.x * sx))))
            wb_py1 = max(0, min(ph - 1, int(math.floor(webcam_box.y * sy))))
            wb_px2 = max(wb_px1 + 1, min(pw, int(math.ceil((webcam_box.x + webcam_box.width) * sx))))
            wb_py2 = max(wb_py1 + 1, min(ph, int(math.ceil((webcam_box.y + webcam_box.height) * sy))))
            gp_mask[wb_py1:wb_py2, wb_px1:wb_px2] = 0.0

        if prev_proxy_gray is not None:
            diff = cv2.absdiff(proxy_gray, prev_proxy_gray).astype(np.float32)
            norm_motion = diff / 255.0
            if webcam_box is not None:
                fc_slice = diff[wb_py1:wb_py2, wb_px1:wb_px2]
                if fc_slice.size > 0:
                    fc_motion = float(fc_slice.mean())
        else:
            norm_motion = np.zeros((ph, pw), dtype=np.float32)

        gp_masked_motion = norm_motion * gp_mask
        mask_sum = float(gp_mask.sum())
        gp_motion = (
            float((gp_masked_motion * 255.0).sum() / max(1.0, mask_sum))
            if prev_proxy_gray is not None
            else 0.0
        )

        sobelx = cv2.Sobel(proxy_gray, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(proxy_gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = np.sqrt(sobelx * sobelx + sobely * sobely)
        edge_max = float(edge_mag.max()) if edge_mag.size > 0 else 0.0
        norm_sobel = (edge_mag / edge_max) if edge_max > 1e-6 else np.zeros((ph, pw), dtype=np.float32)

        xs = np.linspace(0.0, float(frame_width), pw, dtype=np.float32)
        sigma = 0.35 * float(frame_width)
        center_prior = np.exp(-0.5 * ((xs - 0.5 * float(frame_width)) / max(1.0, sigma)) ** 2)[None, :]

        saliency = (0.7 * gp_masked_motion + 0.3 * norm_sobel) * gp_mask * center_prior
        total_sal = float(saliency.sum())
        if total_sal > 1e-6:
            col_weights = saliency.sum(axis=0)
            saliency_cx: float | None = float((col_weights * xs).sum() / total_sal)
        else:
            saliency_cx = None

        return scene_cut, round(gp_motion, 3), round(fc_motion, 3), saliency_cx, proxy_gray, hist

    @staticmethod
    def _select_sticky_box(
        candidates: Sequence[TrackedBox],
        active_track_id: int | None,
        *,
        preferred_corner: FacecamCorner | None = None,
    ) -> tuple[TrackedBox | None, int | None]:
        """Select sticky tracked box matching active track ID, else highest-score candidate."""
        pool = [
            b
            for b in candidates
            if preferred_corner is None or b.corner is None or b.corner == preferred_corner
        ]
        if not pool:
            pool = list(candidates)
        if not pool:
            return None, active_track_id
        if active_track_id is not None:
            for box in pool:
                if box.track_id == active_track_id:
                    return box, active_track_id
        chosen = max(
            pool,
            key=lambda b: (
                float(b.confidence or 0.0),
                (b.x2 - b.x1) * (b.y2 - b.y1),
            ),
        )
        return chosen, chosen.track_id

    @staticmethod
    def _median_split_layout(
        layouts: Sequence[SplitScreenLayout],
        facecam_corner: FacecamCorner,
        facecam_ratio: float,
        *,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> SplitScreenLayout | None:
        if not layouts:
            return None
        fc_box = VisionTracker._median_crop_box(
            [l.facecam_crop for l in layouts],
            frame_width=frame_width,
            frame_height=frame_height,
        )
        gp_box = VisionTracker._median_crop_box(
            [l.gameplay_crop for l in layouts],
            frame_width=frame_width,
            frame_height=frame_height,
        )
        if fc_box is None or gp_box is None:
            return None
        return SplitScreenLayout(
            facecam_crop=fc_box,
            gameplay_crop=gp_box,
            facecam_corner=facecam_corner,
            facecam_ratio=facecam_ratio,
            gameplay_ratio=round(1.0 - facecam_ratio, 4),
        )

    @staticmethod
    def _median_crop_box(
        boxes: Sequence[CropBox],
        *,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> CropBox | None:
        if not boxes:
            return None
        mid = len(boxes) // 2
        x = sorted(b.x for b in boxes)[mid]
        y = sorted(b.y for b in boxes)[mid]
        w = sorted(b.width for b in boxes)[mid]
        h = sorted(b.height for b in boxes)[mid]
        max_right = max(b.x + b.width for b in boxes)
        max_bottom = max(b.y + b.height for b in boxes)
        x = max(0, min(x, max(0, max_right - w)))
        y = max(0, min(y, max(0, max_bottom - h)))
        if frame_width is not None and frame_width > 0:
            w = min(w, _make_even(frame_width))
            x = max(0, min(x, max(0, frame_width - w)))
        if frame_height is not None and frame_height > 0:
            h = min(h, _make_even(frame_height))
            y = max(0, min(y, max(0, frame_height - h)))
        return CropBox(x=x, y=y, width=w, height=h)

    def _track_clip(
        self,
        cap: Any,
        clip_id: str,
        start_sec: float,
        end_sec: float,
        *,
        frame_width: int,
        frame_height: int,
        fps: float,
        sample_stride: int,
        cv2: Any,
        sv: Any,
        norfair: Any,
        np: Any,
        detector: Callable[[Any], list[Sequence[float]]],
        zones: dict[FacecamCorner, Any],
        calibration: WebcamCalibration | None = None,
        profile_detector: Callable[[Any, CropBox], list[tuple[float, float, float, float, float, float]]] | None = None,
        words: Sequence[WordTimestamp] | None = None,
    ) -> ClipTracking:
        """Read clip frames, run calibration-gated Norfair tracking, saliency & hysteresis."""
        v_cfg = self.config.vision
        f_cfg = v_cfg.framing
        l_cfg = v_cfg.layout

        start_frame = max(0, int(round(start_sec * fps)))
        end_frame = max(start_frame + 1, int(round(end_sec * fps)))
        expected_samples = max(1, (end_frame - start_frame + sample_stride - 1) // sample_stride)
        eff_fps = max(0.5, fps / float(max(1, sample_stride)))
        hit_counter_max = max(2, int(round(v_cfg.track_memory_sec * eff_fps)))
        init_delay = max(0, int(round(v_cfg.track_confirm_sec * eff_fps)))
        if expected_samples <= init_delay + 1:
            init_delay = max(0, expected_samples - 2)
        init_delay = min(init_delay, max(0, hit_counter_max - 1))

        tracker = norfair.Tracker(
            distance_function="iou",
            distance_threshold=0.7,
            hit_counter_max=hit_counter_max,
            initialization_delay=init_delay,
        )

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        logger.info(
            "[Stage 3] Tracking clip '%s' [%.2f-%.2fs] (%d frames, stride=%d, eff_fps=%.2f, mem=%d, delay=%d)",
            clip_id,
            start_sec,
            end_sec,
            end_frame - start_frame,
            sample_stride,
            eff_fps,
            hit_counter_max,
            init_delay,
        )

        cal_active = calibration is not None and calibration.has_corner_webcam and calibration.webcam_box is not None
        cal_box = calibration.webcam_box if cal_active and calibration is not None else None
        cal_corner = calibration.corner if cal_active and calibration is not None else None
        cal_med_h = calibration.median_face_height if cal_active and calibration is not None else None
        cal_is_fallback = bool(cal_active and calibration is not None and calibration.fallback_roi_used)
        gate_box = cal_box
        if cal_is_fallback and cal_box is not None:
            anchor_ref = calibration.anchor_face_box if calibration is not None else None
            ref_h = (
                max(2.0, anchor_ref.y2 - anchor_ref.y1)
                if anchor_ref is not None
                else float(cal_med_h or max(2.0, cal_box.height * 0.4))
            )
            pad = 0.75 * ref_h
            gx1 = float(cal_box.x)
            gy1 = float(cal_box.y)
            gx2 = float(cal_box.x + cal_box.width)
            gy2 = float(cal_box.y + cal_box.height)
            if anchor_ref is not None:
                gx1 = min(gx1, anchor_ref.x1 - pad)
                gy1 = min(gy1, anchor_ref.y1 - pad)
                gx2 = max(gx2, anchor_ref.x2 + pad)
                gy2 = max(gy2, anchor_ref.y2 + pad)
            else:
                gx1 -= pad
                gy1 -= pad
                gx2 += pad
                gy2 += pad
            gate_box = _clip_box_to_bounds(
                gx1,
                gy1,
                gx2 - gx1,
                gy2 - gy1,
                0,
                0,
                frame_width,
                frame_height,
            )
        effective_clamp_to_roi = bool(f_cfg.clamp_to_webcam_roi and not cal_is_fallback)

        frame_records: list[
            tuple[int, float, list[TrackedBox], FacecamCorner | None, bool, float, float, float | None]
        ] = []
        corner_counts: Counter[FacecamCorner] = Counter()

        can_grab = hasattr(cap, "grab")
        frame_idx = start_frame
        prev_ts: float | None = None
        prev_proxy_gray: Any = None
        prev_hsv_hist: Any = None

        while frame_idx < end_frame:
            is_sampled = (frame_idx - start_frame) % sample_stride == 0
            if not is_sampled and can_grab:
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if is_sampled:
                raw_pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC)) if hasattr(cap, "get") else -1.0
                if raw_pos_msec > 0.0 or (frame_idx == 0 and raw_pos_msec == 0.0):
                    candidate_ts = round(raw_pos_msec / 1000.0, 3)
                    if prev_ts is None or candidate_ts > prev_ts:
                        timestamp_sec = candidate_ts
                    else:
                        timestamp_sec = round(frame_idx / fps, 3)
                else:
                    timestamp_sec = round(frame_idx / fps, 3)
                prev_ts = timestamp_sec

                scene_cut, gp_motion, fc_motion, saliency_cx, prev_proxy_gray, prev_hsv_hist = (
                    self._compute_proxy_metrics(
                        frame,
                        prev_proxy_gray,
                        prev_hsv_hist,
                        frame_width=frame_width,
                        frame_height=frame_height,
                        webcam_box=cal_box,
                        scene_cut_threshold=l_cfg.scene_cut_hist_threshold,
                        cv2=cv2,
                        np=np,
                    )
                )

                raw_boxes = list(detector(frame))
                classified = self._classify_frame_detections(
                    raw_boxes,
                    sv,
                    np,
                    zones,
                    frame_width,
                    webcam_box=gate_box,
                    webcam_corner=cal_corner,
                    median_face_height=cal_med_h,
                    min_confidence=v_cfg.min_face_confidence if self._detector_fn is None else 0.0,
                )

                if (
                    cal_active
                    and gate_box is not None
                    and cal_corner is not None
                    and profile_detector is not None
                    and not any(item[6] == "facecam" for item in classified)
                ):
                    prof_boxes = profile_detector(frame, gate_box)
                    if prof_boxes:
                        prof_classified = self._classify_frame_detections(
                            prof_boxes,
                            sv,
                            np,
                            zones,
                            frame_width,
                            webcam_box=gate_box,
                            webcam_corner=cal_corner,
                            median_face_height=cal_med_h,
                            min_confidence=v_cfg.min_face_confidence,
                        )
                        classified.extend(prof_classified)

                nf_detections = [
                    norfair.Detection(
                        points=np.array([[x1, y1], [x2, y2]], dtype=float),
                        scores=np.array([conf, conf], dtype=float),
                        data={
                            "zone": zone,
                            "corner": corner,
                            "conf": conf,
                            "eye_y": eye_y,
                        },
                    )
                    for (x1, y1, x2, y2, conf, eye_y, zone, corner) in classified
                ]
                tracked_objs = tracker.update(detections=nf_detections)

                tracked_boxes: list[TrackedBox] = []
                frame_corner: FacecamCorner | None = None
                for obj in tracked_objs:
                    est = obj.estimate
                    x1 = max(0.0, min(float(frame_width), float(est[0][0])))
                    y1 = max(0.0, min(float(frame_height), float(est[0][1])))
                    x2 = max(x1, min(float(frame_width), float(est[1][0])))
                    y2 = max(y1, min(float(frame_height), float(est[1][1])))

                    det_data = getattr(getattr(obj, "last_detection", None), "data", None) or {}
                    zone_label: Literal["facecam", "gameplay"] = det_data.get("zone", "gameplay")
                    corner: FacecamCorner | None = det_data.get("corner")
                    conf = det_data.get("conf")
                    raw_eye_y = det_data.get("eye_y")
                    eye_y_val = (
                        max(y1, min(y2, float(raw_eye_y)))
                        if raw_eye_y is not None
                        else (y1 + 0.36 * max(0.0, y2 - y1))
                    )

                    if cal_active and gate_box is not None:
                        in_roi = _box_center_in_crop(x1, y1, x2, y2, gate_box)
                        in_scale = (
                            True
                            if cal_med_h is None
                            else (0.55 * cal_med_h <= (y2 - y1) <= 1.75 * cal_med_h)
                        )
                        if zone_label == "facecam" and not (in_roi and in_scale):
                            zone_label = "gameplay"
                            corner = None

                    if zone_label == "facecam" and corner is not None and frame_corner is None:
                        frame_corner = corner
                        corner_counts[corner] += 1

                    tracked_boxes.append(
                        TrackedBox(
                            track_id=int(obj.id) if getattr(obj, "id", None) is not None else None,
                            x1=round(x1, 2),
                            y1=round(y1, 2),
                            x2=round(x2, 2),
                            y2=round(y2, 2),
                            confidence=round(float(conf), 4) if conf is not None else None,
                            zone=zone_label,
                            corner=corner if zone_label == "facecam" else None,
                            eye_y=round(eye_y_val, 2),
                        )
                    )

                frame_records.append(
                    (
                        frame_idx,
                        timestamp_sec,
                        tracked_boxes,
                        frame_corner,
                        scene_cut,
                        gp_motion,
                        fc_motion,
                        saliency_cx,
                    )
                )

            frame_idx += 1

        if cal_active and cal_corner is not None:
            has_corner_webcam = True
            resolved_corner: FacecamCorner | None = cal_corner
        else:
            total_frames = max(1, len(frame_records))
            dominant_corner: FacecamCorner | None = (
                corner_counts.most_common(1)[0][0] if corner_counts else None
            )
            dominant_hits = corner_counts[dominant_corner] if dominant_corner is not None else 0
            has_corner_webcam = (
                dominant_corner is not None
                and (dominant_hits / total_frames) >= self.corner_webcam_min_presence
            )
            resolved_corner = dominant_corner if has_corner_webcam else None

        crop_mode: CropMode = "split_facecam_gameplay" if has_corner_webcam else "vertical_9_16"

        raw_primary_boxes: list[CropBox] = []
        raw_timestamps: list[float] = []
        raw_cuts: list[bool] = []
        active_primary_id: int | None = None
        last_primary_cx = frame_width / 2.0

        for _, ts_sec, boxes, _, scene_cut, _, _, saliency_cx in frame_records:
            gp_boxes = [b for b in boxes if b.zone == "gameplay"] if has_corner_webcam else boxes
            chosen_primary, active_primary_id = self._select_sticky_box(gp_boxes, active_primary_id)
            if chosen_primary is not None:
                last_primary_cx = 0.5 * (chosen_primary.x1 + chosen_primary.x2)
            elif l_cfg.enable_gameplay_saliency and saliency_cx is not None:
                last_primary_cx = saliency_cx
            elif scene_cut:
                last_primary_cx = frame_width / 2.0
            raw_primary_boxes.append(compute_vertical_crop_box(frame_width, frame_height, last_primary_cx))
            raw_timestamps.append(ts_sec)
            raw_cuts.append(scene_cut)

        primary_smoother = HysteresisCropSmoother(
            deadzone_enter_ratio=f_cfg.deadzone_enter_ratio,
            deadzone_exit_ratio=f_cfg.deadzone_exit_ratio,
            zoom_deadzone_ratio=f_cfg.zoom_deadzone_ratio,
            max_pan_px_per_sec=f_cfg.max_pan_px_per_sec,
            bound_x1=0,
            bound_y1=0,
            bound_x2=frame_width,
            bound_y2=frame_height,
        )
        smoothed_primary_crops = [
            primary_smoother.update(box, ts, scene_cut=cut)
            for box, ts, cut in zip(raw_primary_boxes, raw_timestamps, raw_cuts)
        ]

        gameplay_aspect = (9.0 / 16.0) / round(1.0 - self.facecam_ratio, 4)
        gp_crop_h = _make_even(frame_height)
        gp_crop_w = min(_make_even(frame_width), _make_even(int(round(gp_crop_h * gameplay_aspect))))
        gameplay_centers: list[float] = []
        last_gp_cx = frame_width / 2.0
        gp_last_ts: float | None = None
        deadzone_gp_px = l_cfg.gameplay_deadzone_ratio * float(frame_width)

        for _, ts_sec, _, _, scene_cut, _, _, saliency_cx in frame_records:
            target_cx = (
                saliency_cx
                if (l_cfg.enable_gameplay_saliency and saliency_cx is not None)
                else (frame_width / 2.0)
            )
            if not gameplay_centers or scene_cut:
                last_gp_cx = target_cx
            else:
                dt = max(1e-3, (ts_sec - gp_last_ts) if gp_last_ts is not None else 0.2)
                delta = target_cx - last_gp_cx
                if abs(delta) > deadzone_gp_px:
                    max_step = f_cfg.max_pan_px_per_sec * dt
                    step = max(-max_step, min(max_step, delta * 0.45))
                    last_gp_cx += step
            gp_last_ts = ts_sec
            gameplay_centers.append(last_gp_cx)

        roi_bounds = (
            (cal_box.x, cal_box.y, cal_box.x + cal_box.width, cal_box.y + cal_box.height)
            if (effective_clamp_to_roi and cal_box is not None)
            else (0, 0, frame_width, frame_height)
        )
        fc_smoother = HysteresisCropSmoother(
            deadzone_enter_ratio=f_cfg.deadzone_enter_ratio,
            deadzone_exit_ratio=f_cfg.deadzone_exit_ratio,
            zoom_deadzone_ratio=f_cfg.zoom_deadzone_ratio,
            max_pan_px_per_sec=f_cfg.max_pan_px_per_sec,
            bound_x1=roi_bounds[0],
            bound_y1=roi_bounds[1],
            bound_x2=roi_bounds[2],
            bound_y2=roi_bounds[3],
        )

        anchor_box = (
            calibration.anchor_face_box
            if (cal_active and calibration is not None and calibration.anchor_face_box is not None)
            else self._fallback_corner_box(frame_width, frame_height, resolved_corner)
        )
        last_facecam_box: TrackedBox = anchor_box
        last_face_seen_ts: float | None = None
        active_fc_track_id: int | None = None

        frames: list[FrameTracking] = []
        split_layouts: list[SplitScreenLayout] = []
        for idx, (
            (f_idx, ts_sec, boxes, _, scene_cut, gp_motion, fc_motion, _),
            primary_crop,
            gp_cx,
        ) in enumerate(zip(frame_records, smoothed_primary_crops, gameplay_centers)):
            split_layout: SplitScreenLayout | None = None
            facecam_visible: bool | None = None

            if has_corner_webcam and resolved_corner is not None:
                face_candidates = [
                    b
                    for b in boxes
                    if b.zone == "facecam" and (b.corner is None or b.corner == resolved_corner)
                ]
                chosen_fc, active_fc_track_id = self._select_sticky_box(
                    face_candidates,
                    active_fc_track_id,
                    preferred_corner=resolved_corner,
                )
                if chosen_fc is not None:
                    last_facecam_box = chosen_fc
                    last_face_seen_ts = ts_sec
                    facecam_visible = True
                else:
                    facecam_visible = False
                    if (
                        last_face_seen_ts is not None
                        and (ts_sec - last_face_seen_ts) > f_cfg.no_face_hold_sec
                    ):
                        last_facecam_box = anchor_box

                raw_split = compute_split_screen_layout(
                    frame_width,
                    frame_height,
                    last_facecam_box,
                    resolved_corner,
                    facecam_ratio=self.facecam_ratio,
                    webcam_box=cal_box,
                    target_eye_y_ratio=f_cfg.target_eye_y_ratio,
                    min_crown_margin_ratio=f_cfg.min_crown_margin_ratio,
                    target_face_height_ratio=f_cfg.target_face_height_ratio,
                    clamp_to_webcam_roi=effective_clamp_to_roi,
                    gameplay_center_x=gp_cx,
                )
                smoothed_fc_crop = fc_smoother.update(
                    raw_split.facecam_crop,
                    ts_sec,
                    scene_cut=scene_cut,
                )
                eff_gp_w = raw_split.gameplay_crop.width
                eff_gp_h = raw_split.gameplay_crop.height
                gp_x = max(0, min(int(round(gp_cx - eff_gp_w / 2.0)), max(0, frame_width - eff_gp_w)))
                gp_y = max(0, min(int(round(frame_height / 2.0 - eff_gp_h / 2.0)), max(0, frame_height - eff_gp_h)))
                split_layout = SplitScreenLayout(
                    facecam_crop=smoothed_fc_crop,
                    gameplay_crop=CropBox(x=gp_x, y=gp_y, width=eff_gp_w, height=eff_gp_h),
                    facecam_corner=resolved_corner,
                    facecam_ratio=self.facecam_ratio,
                    gameplay_ratio=raw_split.gameplay_ratio,
                )
                split_layouts.append(split_layout)

            frames.append(
                FrameTracking(
                    frame_index=f_idx,
                    timestamp_sec=ts_sec,
                    crop_mode=crop_mode,
                    primary_crop=primary_crop,
                    split_layout=split_layout,
                    detections=boxes,
                    scene_cut=scene_cut,
                    facecam_visible=facecam_visible,
                    gameplay_motion=gp_motion,
                    facecam_motion=fc_motion,
                )
            )

        effective_framing_cfg = (
            f_cfg
            if effective_clamp_to_roi == f_cfg.clamp_to_webcam_roi
            else f_cfg.model_copy(update={"clamp_to_webcam_roi": effective_clamp_to_roi})
        )
        layout_segments = compute_dynamic_layout_segments(
            frames,
            start_sec,
            end_sec,
            frame_width=frame_width,
            frame_height=frame_height,
            has_corner_webcam=has_corner_webcam,
            facecam_corner=resolved_corner,
            calibrated_webcam_box=cal_box,
            anchor_face_box=anchor_box if has_corner_webcam else None,
            base_crop_mode=crop_mode,
            base_facecam_ratio=self.facecam_ratio,
            layout_config=l_cfg,
            framing_config=effective_framing_cfg,
            words=words,
        )
        if l_cfg.enabled and len(layout_segments) > 1:
            last_seg_idx = len(layout_segments) - 1
            for f in frames:
                matched_seg: LayoutSegment | None = None
                for seg_idx, seg in enumerate(layout_segments):
                    if (seg.start_sec - 1e-6) <= f.timestamp_sec and (
                        f.timestamp_sec < seg.end_sec or seg_idx == last_seg_idx
                    ):
                        matched_seg = seg
                        break
                if matched_seg is None:
                    continue
                if matched_seg.crop_mode == "facecam_punchin":
                    f.crop_mode = "facecam_punchin"
                    f.split_layout = None
                    if matched_seg.primary_crop is not None:
                        f.primary_crop = matched_seg.primary_crop
                elif (
                    matched_seg.crop_mode == "split_facecam_gameplay"
                    and matched_seg.split_layout is not None
                    and matched_seg.facecam_ratio != self.facecam_ratio
                ):
                    f.crop_mode = matched_seg.crop_mode
                    f.split_layout = matched_seg.split_layout

        return ClipTracking(
            clip_id=clip_id,
            start_sec=start_sec,
            end_sec=end_sec,
            crop_mode=crop_mode,
            has_corner_webcam=has_corner_webcam,
            facecam_corner=resolved_corner,
            calibrated_webcam_box=cal_box,
            layout_segments=layout_segments,
            frames=frames,
        )

    def _fallback_corner_box(
        self,
        frame_width: int,
        frame_height: int,
        corner: FacecamCorner | None,
    ) -> TrackedBox:
        """Return a face-sized fallback box centered inside `corner` (never multiplied by 2.4x)."""
        resolved = corner or "top_left"
        px1, py1, px2, py2 = _corner_prior_rect(
            frame_width,
            frame_height,
            resolved,
            corner_width_ratio=self.corner_width_ratio,
            corner_height_ratio=self.corner_height_ratio,
        )
        fw = max(24.0, (px2 - px1) * 0.38)
        fh = max(24.0, (py2 - py1) * 0.42)
        cx = 0.5 * (px1 + px2)
        cy = py1 + 0.44 * (py2 - py1)
        x1 = max(float(px1), cx - fw / 2.0)
        y1 = max(float(py1), cy - fh / 2.0)
        x2 = min(float(px2), x1 + fw)
        y2 = min(float(py2), y1 + fh)
        return TrackedBox(
            x1=round(x1, 2),
            y1=round(y1, 2),
            x2=round(x2, 2),
            y2=round(y2, 2),
            zone="facecam",
            corner=resolved,
            eye_y=round(y1 + 0.36 * max(1.0, y2 - y1), 2),
        )

    def _build_detectors(self, cv2: Any, np: Any) -> tuple[Any, Any]:
        """Instantiate configured primary face detector and optional profile fallback."""
        v_cfg = self.config.vision
        if self._detector_fn is not None:
            return self._detector_fn, None
        detector = self._build_default_detector(
            cv2,
            backend=v_cfg.detector_backend,
            yunet_model_path=v_cfg.yunet_model_path,
            min_confidence=v_cfg.min_face_confidence,
            np_module=np,
        )
        profile_detector = self._build_profile_detector(
            cv2,
            min_confidence=v_cfg.min_face_confidence,
            np_module=np,
        )
        return detector, profile_detector

    @staticmethod
    def _extract_transcript_words(doc: TranscriptDocument | None) -> list[WordTimestamp]:
        if doc is None:
            return []
        return doc.words or [w for seg in doc.segments for w in seg.words]

    def _resolve_clip_words(
        self,
        manifest: JobManifest,
        clip: ClipSpec,
        clip_video_path: Path,
        *,
        fallback_words: Sequence[WordTimestamp],
        transcript_cache: dict[Path, list[WordTimestamp]],
    ) -> list[WordTimestamp] | None:
        """Resolve section-local words overlapping ``[clip.start_sec, clip.end_sec]``."""
        candidates = [
            self.config.paths.work_dir / manifest.job_id / "transcripts" / f"{clip.clip_id}.json",
        ]
        if clip.clip_source_path is not None:
            candidates.append(clip_video_path.parent / clip_video_path.stem / "transcript.json")

        words_pool: Sequence[WordTimestamp] = fallback_words
        for cand_path in candidates:
            if not cand_path.is_file():
                continue
            cached = transcript_cache.get(cand_path)
            if cached is None:
                try:
                    cached = self._extract_transcript_words(TranscriptDocument.load(cand_path))
                except Exception as exc:
                    logger.warning("[Stage 3] Failed loading clip transcript '%s': %s", cand_path, exc)
                    cached = []
                transcript_cache[cand_path] = cached
            if cached:
                words_pool = cached
                break

        if not words_pool:
            return None
        return [w for w in words_pool if w.end > clip.start_sec and w.start < clip.end_sec]

    def _track_multi_clip_sources(
        self,
        manifest: JobManifest,
        *,
        target_json: Path,
        sample_stride: int | None,
        transcript: TranscriptDocument | None,
        cv2: Any,
        sv: Any,
        norfair: Any,
        np: Any,
    ) -> TrackingDocument:
        """Track clips across per-clip section videos (`clip.clip_source_path`) in Two-Pass mode."""
        unique_sources: list[Path] = []
        seen_sources: set[Path] = set()
        for clip in manifest.clips:
            src = clip.clip_source_path or manifest.source_path
            if src not in seen_sources and src.is_file():
                seen_sources.add(src)
                unique_sources.append(src)
        if not unique_sources:
            raise FileNotFoundError(
                f"No existing source or section video found for tracking job '{manifest.job_id}'"
            )

        v_cfg = self.config.vision
        detector, profile_detector = self._build_detectors(cv2, np)

        first_cap = cv2.VideoCapture(str(unique_sources[0]))
        if not first_cap.isOpened():
            first_cap.release()
            raise RuntimeError(f"OpenCV failed to open video: '{unique_sources[0]}'")
        try:
            frame_width = max(2, int(first_cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            frame_height = max(2, int(first_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            fps = _safe_fps(first_cap.get(cv2.CAP_PROP_FPS), 30.0)
        finally:
            first_cap.release()

        resolved_stride = (
            max(1, int(sample_stride))
            if sample_stride is not None
            else max(1, int(round(fps / v_cfg.sample_fps)))
        )

        calibration = self.calibrate_webcam_multi_source(
            unique_sources,
            frame_width=frame_width,
            frame_height=frame_height,
            cv2=cv2,
            sv=sv,
            np=np,
            detector=detector,
        )

        resolved_transcript = transcript
        if (
            resolved_transcript is None
            and manifest.transcript_path is not None
            and manifest.transcript_path.is_file()
        ):
            try:
                resolved_transcript = TranscriptDocument.load(manifest.transcript_path)
            except Exception as exc:
                logger.warning(
                    "[Stage 3] Failed loading transcript '%s' for dynamic layout cadence: %s",
                    manifest.transcript_path,
                    exc,
                )
        fallback_words = self._extract_transcript_words(resolved_transcript)

        open_caps: dict[Path, tuple[Any, int, int, float]] = {}
        zones_cache: dict[tuple[int, int], dict[FacecamCorner, Any]] = {}
        transcript_cache: dict[Path, list[WordTimestamp]] = {}
        tracked_clips: list[ClipTracking] = []

        try:
            for clip in manifest.clips:
                clip_video_path = clip.clip_source_path or manifest.source_path
                if not clip_video_path.is_file():
                    raise FileNotFoundError(
                        f"Source video not found for clip '{clip.clip_id}': '{clip_video_path}'"
                    )

                cap_entry = open_caps.get(clip_video_path)
                if cap_entry is None:
                    clip_cap = cv2.VideoCapture(str(clip_video_path))
                    if not clip_cap.isOpened():
                        clip_cap.release()
                        raise RuntimeError(f"OpenCV failed to open video: '{clip_video_path}'")
                    c_w = max(2, int(clip_cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
                    c_h = max(2, int(clip_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                    c_fps = _safe_fps(clip_cap.get(cv2.CAP_PROP_FPS), fps)
                    cap_entry = (clip_cap, c_w, c_h, c_fps)
                    open_caps[clip_video_path] = cap_entry

                clip_cap, c_w, c_h, c_fps = cap_entry
                c_zones = zones_cache.get((c_w, c_h))
                if c_zones is None:
                    c_zones = self._build_polygon_zones(sv, np, c_w, c_h)
                    zones_cache[(c_w, c_h)] = c_zones

                c_stride = (
                    max(1, int(sample_stride))
                    if sample_stride is not None
                    else max(1, int(round(c_fps / v_cfg.sample_fps)))
                )
                clip_words = self._resolve_clip_words(
                    manifest,
                    clip,
                    clip_video_path,
                    fallback_words=fallback_words,
                    transcript_cache=transcript_cache,
                )
                scaled_calibration = _scale_calibration_to_frame(
                    calibration,
                    frame_width,
                    frame_height,
                    c_w,
                    c_h,
                )
                clip_tracking = self._track_clip(
                    clip_cap,
                    clip.clip_id,
                    clip.start_sec,
                    clip.end_sec,
                    frame_width=c_w,
                    frame_height=c_h,
                    fps=c_fps,
                    sample_stride=c_stride,
                    cv2=cv2,
                    sv=sv,
                    norfair=norfair,
                    np=np,
                    detector=detector,
                    zones=c_zones,
                    calibration=scaled_calibration,
                    profile_detector=profile_detector,
                    words=clip_words,
                )
                tracked_clips.append(clip_tracking)
                clip.crop_mode = clip_tracking.crop_mode
        finally:
            for clip_cap, _, _, _ in open_caps.values():
                clip_cap.release()

        doc_source = manifest.source_path if manifest.source_path.is_file() else unique_sources[0]
        doc = TrackingDocument(
            source_path=doc_source,
            frame_width=frame_width,
            frame_height=frame_height,
            fps=round(fps, 3),
            sample_stride=resolved_stride,
            webcam_calibration=calibration,
            clips=tracked_clips,
        )
        doc.save(target_json)
        manifest.tracking_data_path = target_json
        logger.info(
            "[Stage 3] Saved multi-clip tracking data (%d clip(s)) -> '%s'",
            len(tracked_clips),
            target_json,
        )
        return doc

    def track(
        self,
        manifest: JobManifest,
        *,
        output_path: Path | None = None,
        sample_stride: int | None = None,
        transcript: TranscriptDocument | None = None,
        dry_run: bool = False,
    ) -> TrackingDocument:
        """Track clips in `manifest.source_path` and persist `TrackingDocument` to `tracking.json`."""
        target_json = (
            output_path
            or manifest.tracking_data_path
            or (self.config.paths.work_dir / manifest.job_id / "tracking.json")
        )
        if dry_run:
            manifest.tracking_data_path = target_json
            logger.info("[Stage 3] Dry-run vision tracking -> '%s'", target_json)
            return TrackingDocument(
                source_path=manifest.source_path,
                frame_width=1920,
                frame_height=1080,
                fps=30.0,
                sample_stride=sample_stride or 1,
                clips=[],
            )

        cv2, sv, norfair, np = self._load_cv_stack()
        if any(clip.clip_source_path is not None for clip in manifest.clips):
            return self._track_multi_clip_sources(
                manifest,
                target_json=target_json,
                sample_stride=sample_stride,
                transcript=transcript,
                cv2=cv2,
                sv=sv,
                norfair=norfair,
                np=np,
            )

        if not manifest.source_path.is_file():
            raise FileNotFoundError(f"Source video not found for tracking: '{manifest.source_path}'")

        cap = cv2.VideoCapture(str(manifest.source_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video: '{manifest.source_path}'")

        try:
            frame_width = max(2, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            frame_height = max(2, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            video_duration = total_frames / fps
            v_cfg = self.config.vision
            resolved_stride = (
                max(1, int(sample_stride))
                if sample_stride is not None
                else max(1, int(round(fps / v_cfg.sample_fps)))
            )

            detector, profile_detector = self._build_detectors(cv2, np)

            zones = self._build_polygon_zones(sv, np, frame_width, frame_height)
            calibration = self.calibrate_webcam(
                cap,
                frame_width=frame_width,
                frame_height=frame_height,
                total_frames=total_frames,
                cv2=cv2,
                sv=sv,
                np=np,
                detector=detector,
            )

            clip_targets: list[tuple[str, float, float, ClipSpec | None]]
            if manifest.clips:
                clip_targets = [
                    (clip.clip_id, clip.start_sec, clip.end_sec, clip)
                    for clip in manifest.clips
                ]
            else:
                clip_targets = [("full_source", 0.0, round(max(0.1, video_duration), 3), None)]

            resolved_transcript = transcript
            if (
                resolved_transcript is None
                and manifest.transcript_path is not None
                and manifest.transcript_path.is_file()
            ):
                try:
                    resolved_transcript = TranscriptDocument.load(manifest.transcript_path)
                except Exception as exc:
                    logger.warning(
                        "[Stage 3] Failed loading transcript '%s' for dynamic layout cadence: %s",
                        manifest.transcript_path,
                        exc,
                    )
            all_words = (
                resolved_transcript.words
                or [w for seg in resolved_transcript.segments for w in seg.words]
                if resolved_transcript is not None
                else []
            )

            tracked_clips: list[ClipTracking] = []
            for clip_id, s_sec, e_sec, clip_ref in clip_targets:
                clip_words = (
                    [w for w in all_words if w.end > s_sec and w.start < e_sec]
                    if all_words
                    else None
                )
                clip_tracking = self._track_clip(
                    cap,
                    clip_id,
                    s_sec,
                    e_sec,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    fps=fps,
                    sample_stride=resolved_stride,
                    cv2=cv2,
                    sv=sv,
                    norfair=norfair,
                    np=np,
                    detector=detector,
                    zones=zones,
                    calibration=calibration,
                    profile_detector=profile_detector,
                    words=clip_words,
                )
                tracked_clips.append(clip_tracking)
                if clip_ref is not None:
                    clip_ref.crop_mode = clip_tracking.crop_mode
        finally:
            cap.release()

        doc = TrackingDocument(
            source_path=manifest.source_path,
            frame_width=frame_width,
            frame_height=frame_height,
            fps=round(fps, 3),
            sample_stride=resolved_stride,
            webcam_calibration=calibration,
            clips=tracked_clips,
        )
        doc.save(target_json)
        manifest.tracking_data_path = target_json
        logger.info(
            "[Stage 3] Saved tracking data (%d clip(s)) -> '%s'",
            len(tracked_clips),
            target_json,
        )
        return doc


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 3 vision tracking."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 3 vision tracker")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--manifest", type=Path, required=True, help="JobManifest JSON file")
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=None,
        help="Analyze every Nth frame (defaults to config.vision.sample_fps)",
    )
    parser.add_argument("--output", type=Path, help="Override tracking JSON output path")
    parser.add_argument("--dry-run", action="store_true", help="Plan tracking path without opening video")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone Stage 3 vision tracking."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from orchestrator import load_config

    config = load_config(args.config)
    manifest = JobManifest.load(args.manifest)
    doc = VisionTracker(config).track(
        manifest,
        output_path=args.output,
        sample_stride=args.sample_stride,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        manifest.save(args.manifest)
        logger.info("Tracked %d clip(s) -> '%s'", len(doc.clips), manifest.tracking_data_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
