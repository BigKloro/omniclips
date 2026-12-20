"""Unit tests for Checkpoint 2B opt-in cloud VLM contact sheets, chunking & enhancer/editly fixes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import yaml

from assembly.editly_builder import EditlyCompilationBuilder, build_editly_spec
from post.enhancer import VideoEnhancer, probe_video_fps
from schemas import (
    AppConfig,
    ClipAudioStats,
    ClipSpec,
    EditSegment,
    JobManifest,
    TranscriptDocument,
    TranscriptSegment,
    WordTimestamp,
)
from vision.highlight_finder import (
    AudioRmsEnvelope,
    GeminiHighlightCandidate,
    GeminiHighlightResponse,
    HighlightFinder,
    build_transcript_prompt_windows,
    extract_vlm_contact_sheets,
    stitch_contact_sheet_jpeg,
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
    def __init__(self, frames: list[np.ndarray], *, fps: float = 30.0) -> None:
        self._frames = frames
        self._fps = fps
        self._pos = 0

    def isOpened(self) -> bool:
        return True

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self._fps)
        if prop_id == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self._frames))
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        if prop_id == cv2.CAP_PROP_POS_FRAMES:
            self._pos = max(0, min(len(self._frames) - 1, int(round(value))))
            return True
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._pos >= len(self._frames):
            return False, None
        return True, self._frames[self._pos]

    def release(self) -> None:
        pass


class TestCloudVlmAndSlidingWindows(unittest.TestCase):
    def _build_40min_transcript(self, tmp_dir: Path) -> tuple[TranscriptDocument, AudioRmsEnvelope]:
        segments: list[TranscriptSegment] = []
        words: list[WordTimestamp] = []
        bins = [-24.0] * 24000

        seg_id = 0
        for t in range(0, 2400, 20):
            s = float(t)
            e = float(t + 10)
            w_list = [
                WordTimestamp(word="Watch", start=s, end=s + 2.0, speaker="SPEAKER_00"),
                WordTimestamp(word="this", start=s + 2.5, end=s + 5.0, speaker="SPEAKER_00"),
                WordTimestamp(word="insane!" if t in (100, 860, 1900) else "moment.", start=s + 5.5, end=e, speaker="SPEAKER_00"),
            ]
            words.extend(w_list)
            segments.append(
                TranscriptSegment(
                    segment_id=seg_id,
                    start=s,
                    end=e,
                    text=" ".join(w.word for w in w_list),
                    speaker="SPEAKER_00",
                    words=w_list,
                )
            )
            seg_id += 1
            if t in (100, 860, 1900):
                for b in range(t * 10, (t + 10) * 10):
                    bins[b] = -12.0
            elif t == 400:
                for b in range(t * 10, (t + 10) * 10):
                    bins[b] = -40.0

        doc = TranscriptDocument(
            backend="whisper_stable",
            audio_path=tmp_dir / "vocals.wav",
            language="en",
            segments=segments,
            words=words,
        )
        rms = AudioRmsEnvelope(hop_sec=0.10, rms_db=bins, duration_sec=2400.0)
        return doc, rms

    def test_sliding_window_chunking_audio_annotations_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            self.assertFalse(cfg.vision.vlm_keyframes.enabled)
            transcript, rms = self._build_40min_transcript(tmp_dir)

            windows = build_transcript_prompt_windows(
                transcript,
                window_sec=900.0,
                overlap_sec=60.0,
                rms_envelope=rms,
            )
            self.assertEqual(len(windows), 3)
            self.assertEqual((windows[0].start_sec, windows[0].end_sec), (0.0, 900.0))
            self.assertEqual((windows[1].start_sec, windows[1].end_sec), (840.0, 1740.0))
            self.assertEqual((windows[2].start_sec, windows[2].end_sec), (1680.0, 2390.0))
            self.assertIn("[AUDIO: PEAK", windows[0].transcript_block)
            self.assertIn("[AUDIO: QUIET", windows[0].transcript_block)

            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"stub")
            manifest = JobManifest(job_id="vlm_win", source_path=src)
            recorded_contents: list[object] = []

            class _FakeModels:
                def __init__(self) -> None:
                    self.call_idx = 0

                def generate_content(self, **kwargs):
                    recorded_contents.append(kwargs["contents"])
                    idx = self.call_idx
                    self.call_idx += 1
                    if idx == 0:
                        cands = [
                            GeminiHighlightCandidate(
                                start_sec=845.0,
                                end_sec=890.0,
                                title="Overlap Winner",
                                virality_score=92.0,
                                rationale="Peak",
                            )
                        ]
                    elif idx == 1:
                        cands = [
                            GeminiHighlightCandidate(
                                start_sec=846.0,
                                end_sec=892.0,
                                title="Overlap Dup",
                                virality_score=80.0,
                                rationale="Dup",
                            )
                        ]
                    else:
                        cands = [
                            GeminiHighlightCandidate(
                                start_sec=1895.0,
                                end_sec=1935.0,
                                title="Late Peak",
                                virality_score=88.0,
                                rationale="Late",
                            )
                        ]
                    return type("_Resp", (), {"parsed": GeminiHighlightResponse(clips=cands), "text": None})()

            class _FakeClient:
                def __init__(self) -> None:
                    self.models = _FakeModels()

            shared_client = _FakeClient()
            finder = HighlightFinder(cfg, client_factory=lambda _k: shared_client)
            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": "fake"}),
                patch("vision.highlight_finder.extract_vlm_contact_sheets") as mock_extract,
            ):
                clips = finder.find_highlights(manifest, transcript=transcript, rms_envelope=rms)

            mock_extract.assert_not_called()
            self.assertEqual(len(recorded_contents), 3)
            self.assertTrue(all(isinstance(c, str) for c in recorded_contents))
            self.assertEqual(len(clips), 2)
            titles = {c.title for c in clips}
            self.assertIn("Overlap Winner", titles)
            self.assertIn("Late Peak", titles)
            self.assertNotIn("Overlap Dup", titles)

    def test_opencv_contact_sheet_encoding_cap_multimodal_and_fallback(self) -> None:
        frames = [
            np.full((720, 1280, 3), (40 * i, 80, 200), dtype=np.uint8)
            for i in range(4)
        ]
        jpg_bytes = stitch_contact_sheet_jpeg(frames, sheet_width=640, sheet_height=360, jpeg_quality=75)
        self.assertTrue(jpg_bytes.startswith(b"\xff\xd8"))
        decoded = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, (360, 640, 3))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"stub")
            fake_frames = [np.full((360, 640, 3), (30, 140, 220), dtype=np.uint8) for _ in range(300)]
            cands = [
                GeminiHighlightCandidate(
                    start_sec=float(i * 5),
                    end_sec=float(i * 5 + 3),
                    title=f"Cand {i}",
                    virality_score=90.0 - i,
                    rationale="Test",
                )
                for i in range(12)
            ]
            with patch.object(cv2, "VideoCapture", return_value=_FakeVideoCapture(fake_frames, fps=10.0)):
                sheets = extract_vlm_contact_sheets(
                    src,
                    cands,
                    frames_per_candidate=4,
                    max_contact_sheets=8,
                    jpeg_quality=70,
                )
            self.assertEqual(len(sheets), 8)
            self.assertTrue(all(s[3].startswith(b"\xff\xd8") for s in sheets))

            cfg = _make_test_config(tmp_dir)
            cfg.vision.vlm_keyframes.enabled = True
            cfg.vision.vlm_keyframes.max_contact_sheets = 2

            words = [
                WordTimestamp(word="Watch!" if i == 0 else f"w{i}", start=float(i), end=float(i) + 0.6)
                for i in range(40)
            ]
            transcript = TranscriptDocument.from_segments(
                backend="whisper_stable",
                audio_path=tmp_dir / "vocals.wav",
                segments=[],
            )
            transcript.words = words
            manifest = JobManifest(job_id="vlm_on", source_path=src)
            rms = AudioRmsEnvelope(hop_sec=0.10, rms_db=[-20.0] * 400, duration_sec=40.0)

            captured_contents: list[object] = []

            class _MmModels:
                def generate_content(self, **kwargs):
                    captured_contents.append(kwargs["contents"])
                    resp_obj = GeminiHighlightResponse(
                        clips=[
                            GeminiHighlightCandidate(
                                start_sec=0.0,
                                end_sec=35.0,
                                title="VLM Pick",
                                virality_score=94.0,
                                rationale="Visual spike",
                            )
                        ]
                    )
                    return type("_Resp", (), {"parsed": resp_obj, "text": None})()

            class _MmClient:
                models = _MmModels()

            finder = HighlightFinder(cfg, client_factory=lambda _k: _MmClient())
            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": "fake"}),
                patch.object(cv2, "VideoCapture", return_value=_FakeVideoCapture(fake_frames, fps=5.0)),
            ):
                clips = finder.find_highlights(manifest, transcript=transcript, rms_envelope=rms)

            self.assertEqual(len(clips), 1)
            self.assertEqual(len(captured_contents), 1)
            self.assertIsInstance(captured_contents[0], list)
            self.assertGreaterEqual(len(captured_contents[0]), 2)

            class _BrokenModels:
                def generate_content(self, **kwargs):
                    raise RuntimeError("503 Service Unavailable")

            class _BrokenClient:
                models = _BrokenModels()

            finder_err = HighlightFinder(cfg, client_factory=lambda _k: _BrokenClient())
            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": "fake"}),
                patch.object(cv2, "VideoCapture", return_value=_FakeVideoCapture(fake_frames, fps=5.0)),
            ):
                fallback_clips = finder_err.find_highlights(manifest, transcript=transcript, rms_envelope=rms)
            self.assertGreaterEqual(len(fallback_clips), 1)


class TestEnhancerAndEditlyFixes(unittest.TestCase):
    def test_enhancer_probes_60fps_without_slowmo_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.pipeline.enable_realesrgan = True
            cfg.pipeline.enable_rife = False

            esrgan_bin = tmp_dir / "realesrgan.exe"
            esrgan_bin.write_bytes(b"bin")
            cfg.binaries.realesrgan_ncnn_vulkan = esrgan_bin

            clip_mp4 = tmp_dir / "clip_001.mp4"
            clip_mp4.write_bytes(b"mp4")

            class _FakeStream:
                average_rate = Fraction(60, 1)
                base_rate = Fraction(60, 1)

            class _FakeAvContainer:
                streams = type("_S", (), {"video": [_FakeStream()]})()

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            class _FakeAv:
                @staticmethod
                def open(_path: str):
                    return _FakeAvContainer()

            self.assertEqual(probe_video_fps(clip_mp4, av_module=_FakeAv()), 60.0)

            with (
                patch("post.enhancer.shutil.which", return_value="ffprobe"),
                patch(
                    "post.enhancer.subprocess.run",
                    return_value=subprocess.CompletedProcess([], 0, stdout="60000/1001\n", stderr=""),
                ),
            ):
                self.assertAlmostEqual(
                    probe_video_fps(clip_mp4, av_module=object()),
                    59.94,
                    places=2,
                )

            clip = ClipSpec(
                clip_id="clip_001",
                start_sec=0.0,
                end_sec=10.0,
                title="60fps",
                rendered_path=clip_mp4,
            )
            manifest = JobManifest(job_id="enh_60", source_path=clip_mp4, clips=[clip])
            enhancer = VideoEnhancer(cfg)

            with (
                patch.object(enhancer, "_resolve_ffmpeg", return_value="ffmpeg"),
                patch.object(enhancer, "probe_clip_fps", return_value=60.0),
                patch.object(enhancer, "_run_subprocess") as mock_run,
            ):
                res = enhancer.enhance_clip(clip, manifest)

            self.assertTrue(res.realesrgan_ran)
            self.assertEqual(mock_run.call_count, 3)
            mux_cmd = res.commands[2]
            fr_idx = mux_cmd.index("-framerate")
            self.assertEqual(mux_cmd[fr_idx + 1], "60")

    def test_editly_builder_removes_start0_accompaniment_probes_fps_and_bounds_audionorm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.pipeline.enable_editly_compilation = True

            c1_mp4 = tmp_dir / "c1.mp4"
            c2_mp4 = tmp_dir / "c2.mp4"
            acc_wav = tmp_dir / "no_vocals.wav"
            for p in (c1_mp4, c2_mp4, acc_wav):
                p.write_bytes(b"stub")

            c1 = ClipSpec(
                clip_id="clip_001",
                start_sec=10.0,
                end_sec=40.0,
                title="One",
                virality_score=90.0,
                rendered_path=c1_mp4,
                edit_segments=[
                    EditSegment(start_sec=10.0, end_sec=20.0),
                    EditSegment(start_sec=25.0, end_sec=40.0),
                ],
                audio_stats=ClipAudioStats(input_lufs=-18.0, applied_gain_db=4.0),
            )
            c2 = ClipSpec(
                clip_id="clip_002",
                start_sec=50.0,
                end_sec=80.0,
                title="Two",
                virality_score=80.0,
                rendered_path=c2_mp4,
                audio_stats=ClipAudioStats(input_lufs=-16.0, applied_gain_db=2.0),
            )
            manifest = JobManifest(
                job_id="ed_job",
                source_path=c1_mp4,
                accompaniment_path=acc_wav,
                clips=[c1, c2],
            )

            spec_path = tmp_dir / "editly_spec.json"
            out_mp4 = tmp_dir / "compilation.mp4"

            builder = EditlyCompilationBuilder(cfg)
            with (
                patch.object(builder, "_resolve_npx", return_value="npx"),
                patch("assembly.editly_builder.probe_video_fps", return_value=60.0),
                patch(
                    "assembly.editly_builder.subprocess.run",
                    return_value=subprocess.CompletedProcess([], 0, stdout="", stderr=""),
                ),
            ):
                res = builder.build_compilation(
                    manifest,
                    output_path=out_mp4,
                    spec_path=spec_path,
                )

            self.assertIsNotNone(res)
            self.assertIsNone(res.background_audio_path)
            written = json.loads(spec_path.read_text(encoding="utf-8"))
            self.assertNotIn("audioTracks", written)
            self.assertEqual(written["fps"], 60)
            self.assertEqual(written["clips"][0]["duration"], 25.0)
            self.assertFalse(written["audioNorm"]["enable"])
            self.assertLessEqual(written["audioNorm"]["maxGain"], 12)

            unnormed = c2.model_copy(update={"audio_stats": None})
            spec_raw = build_editly_spec([unnormed], out_mp4, fps=59.94)
            self.assertEqual(spec_raw["fps"], 59.94)
            self.assertTrue(spec_raw["audioNorm"]["enable"])
            self.assertEqual(spec_raw["audioNorm"]["maxGain"], 12)


if __name__ == "__main__":
    unittest.main()
