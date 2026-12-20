"""Unit tests for Checkpoint 2A dynamic layout switching, jump-cuts, multi-segment FFmpeg & NLE sync."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pysubs2
import yaml

from assembly.captions import (
    CaptionRenderer,
    build_compacted_timeline_map,
    remap_source_time_to_compacted,
)
from post.project_exporters import (
    ProjectExporter,
    _timeline_spans,
    build_kdenlive_xml,
    build_shotcut_xml,
)
from schemas import (
    AppConfig,
    ClipAudioStats,
    ClipSpec,
    ClipTracking,
    CropBox,
    EditSegment,
    FrameTracking,
    JobManifest,
    LayoutSegment,
    SplitScreenLayout,
    TrackedBox,
    TrackingDocument,
    TranscriptDocument,
    WordTimestamp,
)
from vision.highlight_finder import (
    AudioRmsEnvelope,
    HighlightFinder,
    compute_dead_air_edit_segments,
)
from vision.tracker import (
    VisionTracker,
    compute_dynamic_layout_segments,
    compute_split_screen_layout,
)


def _make_test_config(tmp_dir: Path) -> AppConfig:
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["paths"]["data_dir"] = str(tmp_dir / "data")
    raw["paths"]["raw_dir"] = str(tmp_dir / "data" / "raw")
    raw["paths"]["work_dir"] = str(tmp_dir / "data" / "work")
    raw["paths"]["exports_dir"] = str(tmp_dir / "data" / "exports")
    raw["paths"]["vendor_dir"] = str(tmp_dir / "vendor")
    raw["paths"]["ytdlp_archive"] = str(tmp_dir / "data" / "raw" / "archive.txt")
    raw["paths"]["ytdlp_cookies"] = str(tmp_dir / "cookies.txt")
    raw["audio"]["vocab_overrides_path"] = str(tmp_dir / "vocab_overrides.json")
    return AppConfig.model_validate(raw)


class _FakeVideoCapture:
    """Deterministic in-memory VideoCapture double for VisionTracker tests."""

    def __init__(self, frames: list[np.ndarray], *, fps: float = 5.0) -> None:
        self._frames = frames
        self._fps = fps
        self._pos = 0
        self._height, self._width = frames[0].shape[:2]

    def isOpened(self) -> bool:
        return True

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self._fps)
        if prop_id == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self._frames))
        if prop_id == cv2.CAP_PROP_POS_MSEC:
            cur_idx = max(0, self._pos - 1)
            return float(cur_idx * 1000.0 / self._fps)
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        if prop_id == cv2.CAP_PROP_POS_FRAMES:
            self._pos = max(0, min(len(self._frames), int(round(value))))
            return True
        return False

    def grab(self) -> bool:
        if self._pos >= len(self._frames):
            return False
        self._pos += 1
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._pos >= len(self._frames):
            return False, None
        frame = self._frames[self._pos]
        self._pos += 1
        return True, frame

    def release(self) -> None:
        pass


def _make_synthetic_frames_for_state_machine(
    timestamps: list[float],
    fc_motions: list[float],
    gp_motions: list[float],
    *,
    webcam_box: CropBox,
    scene_cuts: set[float] | None = None,
    facecam_visible: bool = True,
) -> list[FrameTracking]:
    cuts = scene_cuts or set()
    face = TrackedBox(
        x1=float(webcam_box.x + webcam_box.width * 0.25),
        y1=float(webcam_box.y + webcam_box.height * 0.18),
        x2=float(webcam_box.x + webcam_box.width * 0.65),
        y2=float(webcam_box.y + webcam_box.height * 0.72),
        confidence=0.95,
        zone="facecam",
        corner="top_left",
        eye_y=float(webcam_box.y + webcam_box.height * 0.37),
    )
    split = compute_split_screen_layout(
        1920,
        1080,
        face,
        "top_left",
        facecam_ratio=0.35,
        webcam_box=webcam_box,
    )
    return [
        FrameTracking(
            frame_index=idx,
            timestamp_sec=ts,
            crop_mode="split_facecam_gameplay",
            primary_crop=CropBox(x=656, y=0, width=608, height=1080),
            split_layout=split,
            detections=[face],
            scene_cut=(ts in cuts),
            facecam_visible=facecam_visible,
            gameplay_motion=gp_m,
            facecam_motion=fc_m,
        )
        for idx, (ts, fc_m, gp_m) in enumerate(zip(timestamps, fc_motions, gp_motions))
    ]


class TestDynamicLayoutStateMachine(unittest.TestCase):
    def test_hysteresis_dwell_cooldown_and_low_res_420px_guardrail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_test_config(Path(tmp))
            cfg.vision.layout.enabled = True
            cfg.vision.layout.enter_confirm_sec = 1.2
            cfg.vision.layout.min_segment_duration_sec = 2.5
            cfg.vision.layout.switch_cooldown_sec = 2.0
            cfg.vision.layout.min_punchin_source_height = 420
            cfg.vision.layout.low_res_reaction_facecam_ratio = 0.55

            timestamps = [round(i * 0.2, 1) for i in range(61)]
            fc_motions: list[float] = []
            gp_motions: list[float] = []
            for ts in timestamps:
                if 1.0 <= ts <= 1.8:
                    fc_motions.append(25.0)
                    gp_motions.append(2.0)
                elif 3.2 <= ts <= 7.4:
                    fc_motions.append(24.0)
                    gp_motions.append(2.0)
                else:
                    fc_motions.append(1.5)
                    gp_motions.append(12.0)

            low_res_wb = CropBox(x=0, y=0, width=474, height=346)
            frames_low = _make_synthetic_frames_for_state_machine(
                timestamps, fc_motions, gp_motions, webcam_box=low_res_wb
            )
            segs_low = compute_dynamic_layout_segments(
                frames_low,
                0.0,
                12.0,
                frame_width=1920,
                frame_height=1080,
                has_corner_webcam=True,
                facecam_corner="top_left",
                calibrated_webcam_box=low_res_wb,
                anchor_face_box=frames_low[0].detections[0],
                base_crop_mode="split_facecam_gameplay",
                base_facecam_ratio=0.35,
                layout_config=cfg.vision.layout,
                framing_config=cfg.vision.framing,
            )

            self.assertEqual(len(segs_low), 3)
            self.assertEqual(segs_low[0].start_sec, 0.0)
            self.assertEqual(segs_low[-1].end_sec, 12.0)
            for i in range(len(segs_low) - 1):
                self.assertEqual(segs_low[i].end_sec, segs_low[i + 1].start_sec)
            for seg in segs_low:
                self.assertGreaterEqual(seg.end_sec - seg.start_sec, 2.5 - 1e-6)
                self.assertNotEqual(seg.crop_mode, "facecam_punchin")

            self.assertAlmostEqual(segs_low[0].facecam_ratio or 0.0, 0.35, places=2)
            self.assertAlmostEqual(segs_low[1].facecam_ratio or 0.0, 0.55, places=2)
            self.assertAlmostEqual(segs_low[2].facecam_ratio or 0.0, 0.35, places=2)
            self.assertAlmostEqual(segs_low[1].start_sec, 4.4, delta=0.25)
            fc1 = segs_low[1].split_layout.facecam_crop
            self.assertLessEqual(fc1.x + fc1.width, low_res_wb.width)
            self.assertLessEqual(fc1.y + fc1.height, low_res_wb.height)

            hi_res_wb = CropBox(x=0, y=0, width=640, height=480)
            frames_hi = _make_synthetic_frames_for_state_machine(
                timestamps, fc_motions, gp_motions, webcam_box=hi_res_wb
            )
            segs_hi = compute_dynamic_layout_segments(
                frames_hi,
                0.0,
                12.0,
                frame_width=1920,
                frame_height=1080,
                has_corner_webcam=True,
                facecam_corner="top_left",
                calibrated_webcam_box=hi_res_wb,
                anchor_face_box=frames_hi[0].detections[0],
                base_crop_mode="split_facecam_gameplay",
                base_facecam_ratio=0.35,
                layout_config=cfg.vision.layout,
                framing_config=cfg.vision.framing,
            )
            self.assertEqual([s.crop_mode for s in segs_hi], [
                "split_facecam_gameplay",
                "facecam_punchin",
                "split_facecam_gameplay",
            ])
            punch = segs_hi[1].primary_crop
            self.assertIsNotNone(punch)
            self.assertLessEqual(punch.x + punch.width, hi_res_wb.width)
            self.assertLessEqual(punch.y + punch.height, hi_res_wb.height)
            self.assertAlmostEqual(punch.width / float(punch.height), 9.0 / 16.0, delta=0.05)

            cfg.vision.layout.min_segment_duration_sec = 2.0
            cfg.vision.layout.switch_cooldown_sec = 5.0
            cfg.vision.layout.enter_confirm_sec = 0.6
            ts_c = [round(i * 0.2, 1) for i in range(91)]
            fc_c: list[float] = []
            gp_c: list[float] = []
            for ts in ts_c:
                if 2.0 <= ts <= 4.4 or 7.0 <= ts <= 14.0:
                    fc_c.append(24.0)
                    gp_c.append(2.0)
                else:
                    fc_c.append(1.0)
                    gp_c.append(12.0)
            frames_c = _make_synthetic_frames_for_state_machine(
                ts_c, fc_c, gp_c, webcam_box=hi_res_wb, scene_cuts={5.2}
            )
            segs_c = compute_dynamic_layout_segments(
                frames_c,
                0.0,
                18.0,
                frame_width=1920,
                frame_height=1080,
                has_corner_webcam=True,
                facecam_corner="top_left",
                calibrated_webcam_box=hi_res_wb,
                anchor_face_box=frames_c[0].detections[0],
                base_crop_mode="split_facecam_gameplay",
                base_facecam_ratio=0.35,
                layout_config=cfg.vision.layout,
                framing_config=cfg.vision.framing,
            )
            self.assertGreaterEqual(segs_c[1].end_sec - segs_c[1].start_sec, 5.0 - 1e-6)

    def test_vision_tracker_end_to_end_dynamic_layout_with_transcript_cadence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.vision.sample_fps = 5.0
            cfg.vision.layout.enabled = True
            cfg.vision.layout.enter_confirm_sec = 1.2
            cfg.vision.layout.min_segment_duration_sec = 2.5
            cfg.vision.layout.switch_cooldown_sec = 2.0

            frames: list[np.ndarray] = []
            for idx in range(60):
                ts = idx / 5.0
                frame = np.full((720, 1280, 3), (20, 25, 30), dtype=np.uint8)
                if ts < 3.0 or ts > 8.0:
                    gx = 700 + (idx % 2) * 180
                    cv2.rectangle(frame, (gx, 250), (gx + 160, 500), (230, 210, 40), thickness=-1)
                fc_bg = (210, 210, 210) if (3.0 <= ts <= 7.8 and idx % 2 == 1) else (40, 50, 65)
                cv2.rectangle(frame, (0, 0), (320, 220), fc_bg, thickness=-1)
                cv2.line(frame, (320, 0), (320, 220), (250, 250, 250), thickness=3)
                cv2.line(frame, (0, 220), (320, 220), (250, 250, 250), thickness=3)
                frames.append(frame)

            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"stub")

            words = [
                WordTimestamp(word=f"w{i}", start=round(3.0 + i * 0.4, 2), end=round(3.35 + i * 0.4, 2))
                for i in range(12)
            ]
            transcript = TranscriptDocument.from_segments(
                backend="whisper_stable",
                audio_path=tmp_dir / "vocals.wav",
                segments=[],
            )
            transcript.words = words
            t_path = tmp_dir / "transcript.json"
            transcript.save(t_path)

            manifest = JobManifest(
                job_id="dyn_e2e",
                source_path=src,
                transcript_path=t_path,
                clips=[ClipSpec(clip_id="clip_001", start_sec=0.0, end_sec=12.0, title="Reaction")],
            )
            cap = _FakeVideoCapture(frames, fps=5.0)
            tracker = VisionTracker(
                cfg,
                detector_fn=lambda _f: [(95.0, 45.0, 205.0, 155.0, 0.94, 85.0)],
            )
            with patch.object(cv2, "VideoCapture", return_value=cap):
                doc = tracker.track(manifest, sample_stride=1)

            clip_tr = doc.clips[0]
            self.assertGreaterEqual(len(clip_tr.layout_segments), 2)
            self.assertTrue(
                any(
                    seg.crop_mode == "split_facecam_gameplay"
                    and abs((seg.facecam_ratio or 0.0) - 0.55) < 1e-3
                    for seg in clip_tr.layout_segments
                )
            )
            self.assertFalse(any(seg.crop_mode == "facecam_punchin" for seg in clip_tr.layout_segments))


class TestAudioGatedJumpCuts(unittest.TestCase):
    def test_dead_air_jump_cuts_delete_quiet_air_preserve_pad_and_protect_loud_sfx(self) -> None:
        tokens: list[tuple[str, float, float]] = []
        t = 10.0
        while t + 0.4 <= 18.0:
            tokens.append(("word", round(t, 2), round(t + 0.4, 2)))
            t += 0.5
        tokens[-1] = ("word", tokens[-1][1], 18.0)
        t = 22.0
        while t + 0.4 <= 30.0:
            tokens.append(("word", round(t, 2), round(t + 0.4, 2)))
            t += 0.5
        t = 33.0
        while t + 0.4 <= 46.0:
            tokens.append(("word", round(t, 2), round(t + 0.4, 2)))
            t += 0.5
        tokens[-1] = ("done!", tokens[-1][1], 46.0)
        words = [
            WordTimestamp(word=w, start=s, end=e, speaker="SPEAKER_00")
            for w, s, e in tokens
        ]

        bins = [-22.0] * 500
        for idx in range(180, 220):
            bins[idx] = -42.0
        for idx in range(300, 330):
            bins[idx] = -14.0
        rms = AudioRmsEnvelope(hop_sec=0.10, rms_db=bins, duration_sec=50.0)

        segs = compute_dead_air_edit_segments(
            words,
            10.0,
            46.0,
            dead_air_min_gap_sec=1.5,
            dead_air_db_below_median=6.0,
            jump_cut_keep_pad_sec=0.20,
            rms_envelope=rms,
        )
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0].start_sec, 10.0, places=3)
        self.assertAlmostEqual(segs[0].end_sec, 18.2, places=3)
        self.assertAlmostEqual(segs[1].start_sec, 21.8, places=3)
        self.assertAlmostEqual(segs[1].end_sec, 46.0, places=3)

        self.assertTrue(segs[1].start_sec <= 30.0 and 33.0 <= segs[1].end_sec)

    def test_highlight_finder_respects_enable_dead_air_jump_cuts_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            words: list[WordTimestamp] = []
            t = 0.0
            for i in range(28):
                words.append(WordTimestamp(word="Watch" if i == 0 else f"tok{i}", start=round(t, 2), end=round(t + 0.4, 2), speaker="SPEAKER_00"))
                t += 0.5
            t = 18.0
            for i in range(28):
                words.append(WordTimestamp(word="done!" if i == 27 else f"end{i}", start=round(t, 2), end=round(t + 0.4, 2), speaker="SPEAKER_00"))
                t += 0.5

            transcript = TranscriptDocument.from_segments(
                backend="whisper_stable",
                audio_path=tmp_dir / "vocals.wav",
                segments=[],
            )
            transcript.words = words
            t_path = tmp_dir / "transcript.json"
            transcript.save(t_path)

            bins = [-22.0] * 350
            for idx in range(140, 180):
                bins[idx] = -44.0
            rms = AudioRmsEnvelope(hop_sec=0.10, rms_db=bins, duration_sec=35.0)

            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"stub")

            cfg_off = _make_test_config(tmp_dir)
            cfg_off.highlights.enable_dead_air_jump_cuts = False
            manifest_off = JobManifest(job_id="jc_off", source_path=src, transcript_path=t_path)
            with patch.dict(os.environ, {}, clear=True):
                clips_off = HighlightFinder(cfg_off).find_highlights(
                    manifest_off,
                    transcript=transcript,
                    rms_envelope=rms,
                )
            self.assertGreaterEqual(len(clips_off), 1)
            self.assertEqual(clips_off[0].edit_segments, [])

            cfg_on = _make_test_config(tmp_dir)
            cfg_on.highlights.enable_dead_air_jump_cuts = True
            manifest_on = JobManifest(job_id="jc_on", source_path=src, transcript_path=t_path)
            with patch.dict(os.environ, {}, clear=True):
                clips_on = HighlightFinder(cfg_on).find_highlights(
                    manifest_on,
                    transcript=transcript,
                    rms_envelope=rms,
                )
            self.assertGreaterEqual(len(clips_on), 1)
            self.assertEqual(len(clips_on[0].edit_segments), 2)


class TestPiecewiseCaptionsMultiSegmentFfmpegAndNle(unittest.TestCase):
    def _build_multi_segment_fixture(self, tmp_dir: Path):
        split_35 = SplitScreenLayout(
            facecam_crop=CropBox(x=8, y=38, width=464, height=288),
            gameplay_crop=CropBox(x=493, y=0, width=934, height=1080),
            facecam_corner="top_left",
            facecam_ratio=0.35,
            gameplay_ratio=0.65,
        )
        split_55 = SplitScreenLayout(
            facecam_crop=CropBox(x=20, y=10, width=440, height=320),
            gameplay_crop=CropBox(x=285, y=0, width=1350, height=1080),
            facecam_corner="top_left",
            facecam_ratio=0.55,
            gameplay_ratio=0.45,
        )
        punch_crop = CropBox(x=100, y=20, width=258, height=460)

        c1 = ClipSpec(
            clip_id="clip_001",
            start_sec=10.0,
            end_sec=26.0,
            title="MultiSeg Clip",
            crop_mode="split_facecam_gameplay",
            edit_segments=[
                EditSegment(start_sec=10.0, end_sec=15.2),
                EditSegment(start_sec=17.8, end_sec=26.0),
            ],
            audio_stats=ClipAudioStats(input_lufs=-18.0, input_true_peak_dbtp=-2.0, applied_gain_db=4.0),
        )
        t1 = ClipTracking(
            clip_id="clip_001",
            start_sec=10.0,
            end_sec=26.0,
            crop_mode="split_facecam_gameplay",
            has_corner_webcam=True,
            facecam_corner="top_left",
            calibrated_webcam_box=CropBox(x=0, y=0, width=640, height=480),
            layout_segments=[
                LayoutSegment(
                    start_sec=10.0,
                    end_sec=14.0,
                    crop_mode="split_facecam_gameplay",
                    facecam_ratio=0.35,
                    split_layout=split_35,
                    primary_crop=CropBox(x=656, y=0, width=608, height=1080),
                ),
                LayoutSegment(
                    start_sec=14.0,
                    end_sec=21.0,
                    crop_mode="facecam_punchin",
                    primary_crop=punch_crop,
                ),
                LayoutSegment(
                    start_sec=21.0,
                    end_sec=26.0,
                    crop_mode="split_facecam_gameplay",
                    facecam_ratio=0.55,
                    split_layout=split_55,
                    primary_crop=CropBox(x=656, y=0, width=608, height=1080),
                ),
            ],
            frames=[],
        )

        c2 = ClipSpec(
            clip_id="clip_002",
            start_sec=30.0,
            end_sec=35.0,
            title="Second Clip",
            crop_mode="vertical_9_16",
        )
        t2 = ClipTracking(
            clip_id="clip_002",
            start_sec=30.0,
            end_sec=35.0,
            crop_mode="vertical_9_16",
            has_corner_webcam=False,
            layout_segments=[
                LayoutSegment(
                    start_sec=30.0,
                    end_sec=35.0,
                    crop_mode="vertical_9_16",
                    primary_crop=CropBox(x=656, y=0, width=608, height=1080),
                )
            ],
            frames=[],
        )

        words = [
            WordTimestamp(word="Hello", start=10.5, end=11.0, speaker="SPEAKER_00"),
            WordTimestamp(word="chat!", start=11.1, end=11.6, speaker="SPEAKER_00"),
            WordTimestamp(word="Wait", start=14.2, end=14.8, speaker="SPEAKER_00"),
            WordTimestamp(word="ghost", start=16.0, end=16.5, speaker="SPEAKER_00"),
            WordTimestamp(word="Whoa!", start=18.2, end=18.9, speaker="SPEAKER_00"),
            WordTimestamp(word="Clutch!", start=22.0, end=22.8, speaker="SPEAKER_00"),
            WordTimestamp(word="GG", start=31.0, end=31.5, speaker="SPEAKER_00"),
        ]
        transcript = TranscriptDocument.from_segments(
            backend="whisper_stable",
            audio_path=tmp_dir / "vocals.wav",
            segments=[],
        )
        transcript.words = words
        return c1, t1, c2, t2, transcript

    def test_piecewise_caption_remap_per_segment_styles_and_zero_overlaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            renderer = CaptionRenderer(cfg)
            c1, t1, _, _, transcript = self._build_multi_segment_fixture(tmp_dir)

            spans = build_compacted_timeline_map(c1, t1, jump_cut_crossfade_ms=15)
            self.assertEqual(len(spans), 4)
            self.assertAlmostEqual(spans[-1].out_end_sec, 13.4, places=3)
            self.assertTrue(spans[2].is_jump_cut_before)
            self.assertIsNone(remap_source_time_to_compacted(16.2, spans))

            ass1 = tmp_dir / "c1.ass"
            renderer.generate_clip_subtitles(c1, transcript, ass1, clip_tracking=t1)
            subs = pysubs2.load(str(ass1), encoding="utf-8")

            all_text = " ".join(ev.text for ev in subs.events)
            self.assertNotIn("ghost", all_text)
            self.assertIn("Whoa!", all_text)
            self.assertIn("Clutch!", all_text)

            whoa_ev = next(ev for ev in subs.events if "Whoa!" in ev.text)
            clutch_ev = next(ev for ev in subs.events if "Clutch!" in ev.text)
            self.assertEqual(whoa_ev.start, 5600)
            self.assertEqual(clutch_ev.start, 9400)

            self.assertEqual(int(subs.styles[subs.events[0].style].alignment), 8)
            self.assertEqual(subs.styles[subs.events[0].style].marginv, 630)
            self.assertEqual(int(subs.styles[whoa_ev.style].alignment), 2)
            self.assertEqual(subs.styles[whoa_ev.style].marginv, 480)
            self.assertEqual(int(subs.styles[clutch_ev.style].alignment), 8)
            self.assertEqual(subs.styles[clutch_ev.style].marginv, 1014)

            for idx, ev in enumerate(subs.events):
                self.assertGreater(ev.end, ev.start)
                self.assertLessEqual(ev.end, 13400)
                if idx > 0:
                    self.assertLessEqual(subs.events[idx - 1].end, ev.start)

    def test_multi_segment_ffmpeg_concat_acrossfade_and_nle_subentry_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            renderer = CaptionRenderer(cfg)
            c1, t1, c2, t2, transcript = self._build_multi_segment_fixture(tmp_dir)

            src = tmp_dir / "vod.mp4"
            voc = tmp_dir / "vocals.wav"
            acc = tmp_dir / "no_vocals.wav"
            for p in (src, voc, acc):
                p.write_bytes(b"stub")

            ass1 = tmp_dir / "c1.ass"
            ass2 = tmp_dir / "c2.ass"
            renderer.generate_clip_subtitles(c1, transcript, ass1, clip_tracking=t1)
            renderer.generate_clip_subtitles(c2, transcript, ass2, clip_tracking=t2)

            out_mp4 = tmp_dir / "c1.mp4"
            cmd = renderer.build_render_command(
                src,
                ass1,
                out_mp4,
                c1,
                clip_tracking=t1,
                audio_override=voc,
                accompaniment_path=acc,
                source_fps=30.0,
                source_width=1920,
            )
            fc = cmd[cmd.index("-filter_complex") + 1]
            self.assertIn("[0:v]split=4[vin0][vin1][vin2][vin3]", fc)
            self.assertIn("concat=n=4:v=1:a=0", fc)
            self.assertIn("acrossfade=d=0.015:c1=qsin:c2=qsin", fc)
            self.assertIn("scale=1080:672:flags=lanczos", fc)
            self.assertIn("crop=w=258:h=460:x=100:y=20", fc)
            self.assertIn("scale=1080:1056:flags=lanczos", fc)
            self.assertIn("afade=t=out:st=13.375:d=0.025:curve=qsin", fc)

            c_no_cut = c1.model_copy(update={"edit_segments": []})
            cmd_no_cut = renderer.build_render_command(
                src,
                ass1,
                out_mp4,
                c_no_cut,
                clip_tracking=t1,
                source_fps=30.0,
                source_width=1920,
            )
            fc_no_cut = cmd_no_cut[cmd_no_cut.index("-filter_complex") + 1]
            self.assertIn("concat=n=3:v=1:a=0", fc_no_cut)
            self.assertNotIn("acrossfade", fc_no_cut)

            manifest = JobManifest(
                job_id="nle_2a",
                source_path=src,
                vocals_path=voc,
                accompaniment_path=acc,
                clips=[c1, c2],
            )
            tracking = TrackingDocument(
                source_path=src,
                frame_width=1920,
                frame_height=1080,
                fps=30.0,
                clips=[t1, t2],
            )
            tl_spans = _timeline_spans(manifest, 30.0, tracking=tracking)
            self.assertEqual(len(tl_spans), 5)
            self.assertAlmostEqual(tl_spans[4].tl_start_s, 13.4, places=3)

            exports = ProjectExporter(cfg).export_all(manifest, tracking=tracking)
            tl_ass = exports["kdenlive"].parent / "nle_2a_timeline.ass"
            tl_subs = pysubs2.load(str(tl_ass), encoding="utf-8")
            gg_ev = next(ev for ev in tl_subs.events if "GG" in ev.text)
            self.assertEqual(gg_ev.start, 14400)

            k_root = ET.fromstring(exports["kdenlive"].read_text(encoding="utf-8"))
            v1_entries = k_root.findall("./playlist[@id='playlist_video_gameplay']/entry")
            a1_entries = k_root.findall("./playlist[@id='playlist_audio_vocals']/entry")
            a2_entries = k_root.findall("./playlist[@id='playlist_audio_accompaniment']/entry")
            v2_children = list(k_root.find("./playlist[@id='playlist_video_facecam']"))
            v2_items = [el for el in v2_children if el.tag in ("entry", "blank")]

            self.assertEqual(len(v1_entries), 5)
            self.assertEqual(len(a1_entries), 5)
            self.assertEqual(len(a2_entries), 5)
            self.assertEqual(len(v2_items), 5)
            self.assertEqual([el.tag for el in v2_items], ["entry", "blank", "blank", "entry", "blank"])

            k_text = exports["kdenlive"].read_text(encoding="utf-8")
            self.assertIn("0 672 1080 1248 1", k_text)
            self.assertIn("0 1056 1080 864 1", k_text)

            s_root = ET.fromstring(exports["shotcut"].read_text(encoding="utf-8"))
            s_v1_entries = s_root.findall("./playlist[@id='playlist0']/entry")
            s_v2_items = [
                el
                for el in s_root.find("./playlist[@id='playlist1']")
                if el.tag in ("entry", "blank")
            ]
            self.assertEqual(len(s_v1_entries), 5)
            self.assertEqual([el.tag for el in s_v2_items], ["entry", "blank", "blank", "entry", "blank"])
            self.assertEqual(s_v1_entries[0].attrib["in"], "00:00:10.000")
            self.assertEqual(s_v1_entries[0].attrib["out"], "00:00:13.967")
            self.assertEqual(s_v1_entries[2].attrib["in"], "00:00:17.800")


if __name__ == "__main__":
    unittest.main()
