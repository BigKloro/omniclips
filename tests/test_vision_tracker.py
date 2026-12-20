"""Unit tests for Checkpoint 1A schemas, CLI wiring, webcam calibration, and vision tracking."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import yaml

from orchestrator import OmniClipsOrchestrator, build_arg_parser, load_config
from schemas import (
    AppConfig,
    ClipAudioStats,
    ClipSpec,
    CropBox,
    EditSegment,
    JobManifest,
    TrackedBox,
)
from vision.tracker import (
    HysteresisCropSmoother,
    VisionTracker,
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
    return AppConfig.model_validate(raw)


class _FakeVideoCapture:
    """In-memory deterministic VideoCapture double supporting POS_FRAMES & POS_MSEC."""

    def __init__(self, frames: list[np.ndarray], *, fps: float = 10.0) -> None:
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


def _make_bordered_webcam_frames(
    count: int = 24,
    *,
    width: int = 1280,
    height: int = 720,
    wc_w: int = 320,
    wc_h: int = 220,
    scene_cut_at: int | None = None,
    gameplay_center_x: int | None = None,
) -> list[np.ndarray]:
    """Generate synthetic frames with a sharp top-left webcam box and off-center gameplay motion."""
    frames: list[np.ndarray] = []
    for i in range(count):
        base_color = (20, 25, 30) if (scene_cut_at is None or i < scene_cut_at) else (20, 140, 210)
        frame = np.full((height, width, 3), base_color, dtype=np.uint8)

        cv2.rectangle(frame, (0, 0), (wc_w, wc_h), (45, 55, 70), thickness=-1)
        cv2.line(frame, (wc_w, 0), (wc_w, wc_h), (245, 245, 245), thickness=3)
        cv2.line(frame, (0, wc_h), (wc_w, wc_h), (245, 245, 245), thickness=3)

        if gameplay_center_x is not None:
            offset = ((i % 2) * 30) - 15
            gx = max(wc_w + 60, min(width - 80, gameplay_center_x + offset))
            gy = int(height * 0.52)
            cv2.rectangle(frame, (gx - 40, gy - 40), (gx + 40, gy + 40), (240, 220, 40), thickness=-1)

            wc_mx = 60 + ((i % 2) * 40)
            cv2.rectangle(frame, (wc_mx, 60), (wc_mx + 60, 120), (200, 180, 160), thickness=-1)

        frames.append(frame)
    return frames


def _make_frameless_greenscreen_frames(
    count: int = 24,
    *,
    width: int = 1280,
    height: int = 720,
) -> list[np.ndarray]:
    """Generate smooth gradient/uniform frames with NO webcam border edge (green-screen style)."""
    frames: list[np.ndarray] = []
    for _ in range(count):
        frame = np.full((height, width, 3), (32, 34, 38), dtype=np.uint8)
        frames.append(frame)
    return frames


class TestSchemasAndCliCheckpoint1A(unittest.TestCase):
    def test_backward_compatible_config_and_new_blocks(self) -> None:
        cfg = load_config(PROJECT_ROOT / "config.yaml")
        self.assertEqual(cfg.vision.calibration.facecam_ratio, 0.35)
        self.assertFalse(cfg.vision.layout.enabled)
        self.assertFalse(cfg.vision.vlm_keyframes.enabled)
        self.assertEqual(cfg.highlights.max_overlap_ratio, 0.15)
        self.assertEqual(cfg.assembly.audio.loudnorm_mode, "two_pass")

        raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
        for key in ("highlights", "vision", "assembly"):
            raw.pop(key, None)
        compat_cfg = AppConfig.model_validate(raw)
        self.assertEqual(compat_cfg.vision.calibration.corner_width_ratio, 0.30)
        self.assertEqual(compat_cfg.highlights.pre_roll_sec, 0.20)

    def test_clip_spec_edit_segments_and_effective_duration(self) -> None:
        clip = ClipSpec(
            clip_id="clip_001",
            start_sec=10.0,
            end_sec=50.0,
            title="Test",
            pre_roll_sec=0.2,
            post_roll_sec=0.4,
            hook_score=84.5,
            dead_air_ratio=0.05,
            edit_segments=[
                EditSegment(start_sec=10.0, end_sec=22.0),
                EditSegment(start_sec=26.0, end_sec=48.5),
            ],
            audio_stats=ClipAudioStats(
                input_lufs=-18.0,
                input_true_peak_dbtp=-1.2,
                input_lra_lu=6.4,
                applied_gain_db=4.0,
            ),
        )
        self.assertEqual(clip.duration_sec, 40.0)
        self.assertEqual(clip.effective_duration_sec, 34.5)

        with self.assertRaises(ValueError):
            ClipSpec(
                clip_id="bad_overlap",
                start_sec=10.0,
                end_sec=40.0,
                title="Bad",
                edit_segments=[
                    EditSegment(start_sec=10.0, end_sec=25.0),
                    EditSegment(start_sec=24.0, end_sec=35.0),
                ],
            )

        with self.assertRaises(ValueError):
            ClipSpec(
                clip_id="out_of_bounds",
                start_sec=10.0,
                end_sec=40.0,
                title="Bad",
                edit_segments=[EditSegment(start_sec=9.0, end_sec=30.0)],
            )

    def test_cli_local_and_url_aliases(self) -> None:
        parser = build_arg_parser()
        args_local = parser.parse_args(["--local", "sample.mp4"])
        self.assertEqual(args_local.source, Path("sample.mp4"))

        args_url = parser.parse_args(["--url", "https://youtu.be/abc"])
        self.assertEqual(args_url.source_url, "https://youtu.be/abc")


class TestVisionTrackerCheckpoint1A(unittest.TestCase):
    def test_init_defaults_fall_back_to_config_vision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_test_config(Path(tmp))
            cfg.vision.calibration.corner_width_ratio = 0.28
            cfg.vision.calibration.corner_height_ratio = 0.33
            cfg.vision.calibration.min_presence = 0.42
            cfg.vision.calibration.facecam_ratio = 0.40

            tracker = VisionTracker(cfg)
            self.assertEqual(tracker.corner_width_ratio, 0.28)
            self.assertEqual(tracker.corner_height_ratio, 0.33)
            self.assertEqual(tracker.corner_webcam_min_presence, 0.42)
            self.assertEqual(tracker.facecam_ratio, 0.40)

    def test_calibration_sobel_roi_and_greenscreen_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.vision.sample_fps = 10.0
            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"stub")

            frames_bordered = _make_bordered_webcam_frames(24, width=1280, height=720, wc_w=320, wc_h=220)
            cap1 = _FakeVideoCapture(frames_bordered, fps=10.0)

            def det_top_left(_frame: np.ndarray) -> list[tuple[float, float, float, float, float]]:
                return [(95.0, 45.0, 205.0, 155.0, 0.92)]

            tracker1 = VisionTracker(cfg, detector_fn=det_top_left)
            manifest1 = JobManifest(
                job_id="bordered",
                source_path=src,
                clips=[ClipSpec(clip_id="c1", start_sec=0.0, end_sec=2.0, title="C1")],
            )
            with patch.object(cv2, "VideoCapture", return_value=cap1):
                doc1 = tracker1.track(manifest1, sample_stride=1)

            cal1 = doc1.webcam_calibration
            self.assertIsNotNone(cal1)
            self.assertTrue(cal1.has_corner_webcam)
            self.assertEqual(cal1.corner, "top_left")
            self.assertFalse(cal1.fallback_roi_used)
            self.assertGreaterEqual(cal1.border_edge_snr or 0.0, 2.5)
            self.assertIsNotNone(cal1.webcam_box)
            self.assertLessEqual(cal1.webcam_box.width, 336)
            self.assertLessEqual(cal1.webcam_box.height, 236)

            frames_gs = _make_frameless_greenscreen_frames(24, width=1280, height=720)
            cap2 = _FakeVideoCapture(frames_gs, fps=10.0)
            tracker2 = VisionTracker(cfg, detector_fn=det_top_left)
            manifest2 = JobManifest(
                job_id="greenscreen",
                source_path=src,
                clips=[ClipSpec(clip_id="c1", start_sec=0.0, end_sec=2.0, title="C1")],
            )
            with patch.object(cv2, "VideoCapture", return_value=cap2):
                doc2 = tracker2.track(manifest2, sample_stride=1)

            cal2 = doc2.webcam_calibration
            self.assertIsNotNone(cal2)
            self.assertTrue(cal2.has_corner_webcam)
            self.assertEqual(cal2.corner, "top_left")
            self.assertTrue(cal2.fallback_roi_used)
            self.assertIsNotNone(cal2.webcam_box)
            self.assertLessEqual(cal2.webcam_box.x + cal2.webcam_box.width, int(round(1280 * 0.30)))
            self.assertLessEqual(cal2.webcam_box.y + cal2.webcam_box.height, int(round(720 * 0.35)))
            self.assertEqual(doc2.clips[0].crop_mode, "split_facecam_gameplay")

    def test_anti_npc_gating_frame0_dropout_clamping_and_rule_of_thirds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.vision.sample_fps = 10.0
            cfg.vision.framing.no_face_hold_sec = 1.0
            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"stub")

            frames = _make_bordered_webcam_frames(30, width=1280, height=720, wc_w=320, wc_h=220)
            cap = _FakeVideoCapture(frames, fps=10.0)

            call_idx = {"n": 0}

            def det_with_npc_and_frame0_dropout(_frame: np.ndarray) -> list[tuple[float, float, float, float, float, float]]:
                idx = call_idx["n"]
                call_idx["n"] += 1
                boxes: list[tuple[float, float, float, float, float, float]] = [
                    (50.0, 560.0, 160.0, 670.0, 0.95, 595.0),
                    (350.0, 80.0, 440.0, 170.0, 0.94, 110.0),
                ]
                if idx == 24:
                    return boxes
                if idx == 26:
                    boxes.append((80.0, 20.0, 260.0, 210.0, 0.91, 80.0))
                    return boxes
                boxes.append((100.0, 45.0, 190.0, 135.0, 0.96, 77.0))
                return boxes

            tracker = VisionTracker(cfg, detector_fn=det_with_npc_and_frame0_dropout)
            manifest = JobManifest(
                job_id="anti_npc",
                source_path=src,
                clips=[ClipSpec(clip_id="c1", start_sec=0.0, end_sec=2.0, title="C1")],
            )
            with patch.object(cv2, "VideoCapture", return_value=cap):
                doc = tracker.track(manifest, sample_stride=1)

            clip = doc.clips[0]
            self.assertEqual(clip.facecam_corner, "top_left")
            self.assertIsNotNone(clip.calibrated_webcam_box)
            wb = clip.calibrated_webcam_box
            f0 = clip.frames[0]
            self.assertIsNotNone(f0.split_layout)
            fc0 = f0.split_layout.facecam_crop
            self.assertGreaterEqual(fc0.x, wb.x)
            self.assertGreaterEqual(fc0.y, wb.y)
            self.assertLessEqual(fc0.x + fc0.width, wb.x + wb.width)
            self.assertLessEqual(fc0.y + fc0.height, wb.y + wb.height)

            for frame in clip.frames:
                fc = frame.split_layout.facecam_crop
                self.assertLessEqual(fc.x + fc.width, wb.x + wb.width)
                self.assertLessEqual(fc.y + fc.height, wb.y + wb.height)
                for det in frame.detections:
                    if det.zone == "facecam":
                        self.assertEqual(det.corner, "top_left")
                        self.assertIsNotNone(det.eye_y)
                        self.assertLessEqual(det.y2 - det.y1, 1.75 * 95.0)
                    else:
                        self.assertIsNone(det.corner)

            self.assertEqual(len(clip.layout_segments), 1)
            self.assertEqual(clip.layout_segments[0].start_sec, 0.0)
            self.assertEqual(clip.layout_segments[0].end_sec, 2.0)

    def test_rule_of_thirds_and_roi_clamp_helper(self) -> None:
        wb = CropBox(x=0, y=0, width=474, height=346)
        face = TrackedBox(x1=150.0, y1=80.0, x2=270.0, y2=200.0, zone="facecam", corner="top_left", eye_y=120.0)
        layout = compute_split_screen_layout(
            1920,
            1080,
            face,
            "top_left",
            facecam_ratio=0.35,
            webcam_box=wb,
            target_eye_y_ratio=0.36,
            min_crown_margin_ratio=0.04,
            target_face_height_ratio=0.45,
            clamp_to_webcam_roi=True,
        )
        fc = layout.facecam_crop
        self.assertLessEqual(fc.x + fc.width, wb.width)
        self.assertLessEqual(fc.y + fc.height, wb.height)
        eye_rel = (120.0 - fc.y) / float(fc.height)
        self.assertAlmostEqual(eye_rel, 0.36, delta=0.08)
        crown_margin = (face.y1 - fc.y) / float(fc.height)
        self.assertGreaterEqual(crown_margin, 0.04)

    def test_hysteresis_deadzone_slew_clamp_and_scene_cut_snap(self) -> None:
        smoother = HysteresisCropSmoother(
            deadzone_enter_ratio=0.035,
            deadzone_exit_ratio=0.015,
            zoom_deadzone_ratio=0.12,
            max_pan_px_per_sec=180.0,
            bound_x1=0,
            bound_y1=0,
            bound_x2=1920,
            bound_y2=1080,
        )
        b0 = smoother.update(CropBox(x=500, y=200, width=400, height=250), 0.0)
        b1 = smoother.update(CropBox(x=504, y=202, width=412, height=258), 0.2)
        self.assertEqual(b1, b0)

        b2 = smoother.update(CropBox(x=900, y=200, width=400, height=250), 0.4)
        self.assertLessEqual(abs(b2.x - b1.x), 38)
        self.assertGreater(b2.x, b1.x)

        b3 = smoother.update(CropBox(x=1200, y=300, width=400, height=250), 0.6, scene_cut=True)
        self.assertEqual(b3.x, 1200)
        self.assertEqual(b3.y, 300)

    def test_gameplay_saliency_masks_webcam_and_snaps_on_scene_cut(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.vision.sample_fps = 10.0
            cfg.vision.layout.enable_gameplay_saliency = True
            cfg.vision.layout.scene_cut_hist_threshold = 0.35
            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"stub")

            frames = _make_bordered_webcam_frames(
                24,
                width=1280,
                height=720,
                wc_w=320,
                wc_h=220,
                scene_cut_at=12,
                gameplay_center_x=1080,
            )
            cap = _FakeVideoCapture(frames, fps=10.0)
            tracker = VisionTracker(
                cfg,
                detector_fn=lambda _f: [(95.0, 45.0, 205.0, 155.0, 0.93)],
            )
            manifest = JobManifest(
                job_id="saliency",
                source_path=src,
                clips=[ClipSpec(clip_id="c1", start_sec=0.0, end_sec=2.4, title="Saliency")],
            )
            with patch.object(cv2, "VideoCapture", return_value=cap):
                doc = tracker.track(manifest, sample_stride=1)

            clip = doc.clips[0]
            self.assertTrue(any(f.scene_cut for f in clip.frames))
            gp_w = clip.frames[-1].split_layout.gameplay_crop.width
            center_x = (1280 - gp_w) // 2
            final_gp_x = clip.frames[-1].split_layout.gameplay_crop.x
            self.assertGreater(final_gp_x, center_x)

    def test_frameless_greenscreen_webcam_preserves_headroom_above_corner_prior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.vision.sample_fps = 10.0
            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"stub")

            frames = _make_frameless_greenscreen_frames(30, width=1280, height=720)
            cap = _FakeVideoCapture(frames, fps=10.0)
            call_idx = {"n": 0}

            def det_high_greenscreen(_frame: np.ndarray) -> list[tuple[float, float, float, float, float, float]]:
                idx = call_idx["n"]
                call_idx["n"] += 1
                npc_center = (560.0, 260.0, 660.0, 360.0, 0.95, 296.0)
                if idx < 24:
                    return [npc_center, (1106.0, 420.0, 1204.0, 520.0, 0.96, 456.0)]
                return [npc_center, (1106.0, 390.0, 1204.0, 490.0, 0.96, 426.0)]

            tracker = VisionTracker(cfg, detector_fn=det_high_greenscreen)
            manifest = JobManifest(
                job_id="greenscreen_headroom",
                source_path=src,
                clips=[ClipSpec(clip_id="c1", start_sec=0.0, end_sec=2.0, title="C1")],
            )
            with patch.object(cv2, "VideoCapture", return_value=cap):
                doc = tracker.track(manifest, sample_stride=1)

            cal = doc.webcam_calibration
            self.assertIsNotNone(cal)
            self.assertTrue(cal.has_corner_webcam)
            self.assertEqual(cal.corner, "bottom_right")
            self.assertTrue(cal.fallback_roi_used)

            clip = doc.clips[0]
            self.assertEqual(clip.crop_mode, "split_facecam_gameplay")
            last_frame = clip.frames[-1]
            self.assertTrue(last_frame.facecam_visible)
            fc_dets = [d for d in last_frame.detections if d.zone == "facecam"]
            gp_dets = [d for d in last_frame.detections if d.zone == "gameplay"]
            self.assertEqual(len(fc_dets), 1)
            self.assertEqual(len(gp_dets), 1)
            fc_crop = last_frame.split_layout.facecam_crop
            self.assertLess(fc_crop.y, fc_dets[0].y1)
            self.assertLess(fc_crop.y, cal.webcam_box.y)


if __name__ == "__main__":
    unittest.main()
