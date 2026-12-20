"""Unit tests for Checkpoint 3B heatmap selection, multi-clip VisionTracker, and hybrid orchestrator."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import yaml

from ingest.ytdlp_fetcher import DuplicateDownloadError, FetchResult, YtdlpError
from orchestrator import (
    OmniClipsOrchestrator,
    build_arg_parser,
    estimate_section_audio_offset,
    rebase_transcript_for_section,
)
from schemas import (
    AppConfig,
    ClipSpec,
    DownloadedSection,
    EditSegment,
    HeatmapPoint,
    IngestConfig,
    JobManifest,
    JobStatus,
    TranscriptDocument,
    TranscriptSegment,
    VodMetadata,
    WordTimestamp,
)
from vision.highlight_finder import (
    AudioRmsEnvelope,
    HighlightFinder,
    extract_heatmap_sections,
    score_candidate_window,
    select_global_section_clips,
)
from vision.tracker import VisionTracker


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
    raw["binaries"]["whisper_cpp"] = str(tmp_dir / "bin" / "whisper-cli")
    raw["binaries"]["whisper_cpp_model"] = str(tmp_dir / "bin" / "models" / "ggml-large-v3-turbo-q8_0.bin")
    raw["binaries"]["whisper_cpp_vad_model"] = str(tmp_dir / "bin" / "models" / "ggml-silero-v5.1.2.bin")
    return AppConfig.model_validate(raw)


def _make_speech_transcript(
    audio_path: Path,
    *,
    windows: list[tuple[float, float, str]],
) -> TranscriptDocument:
    """Create a synthetic word-timestamped TranscriptDocument covering one or more intervals."""
    segments: list[TranscriptSegment] = []
    for win_s, win_e, prefix in windows:
        t = win_s
        word_idx = 0
        seg_words: list[WordTimestamp] = []
        while t + 0.28 <= win_e:
            is_end = (word_idx % 12 == 11)
            tok = f"{prefix}{word_idx}" + ("!" if is_end else "")
            if word_idx == 0:
                tok = "Wait"
            seg_words.append(
                WordTimestamp(
                    word=tok,
                    start=round(t, 3),
                    end=round(t + 0.25, 3),
                    probability=0.95,
                    speaker="SPEAKER_00",
                )
            )
            if is_end or (t + 0.65 > win_e):
                segments.append(
                    TranscriptSegment(
                        segment_id=len(segments),
                        start=seg_words[0].start,
                        end=seg_words[-1].end,
                        text=" ".join(w.word for w in seg_words),
                        speaker="SPEAKER_00",
                        words=list(seg_words),
                    )
                )
                seg_words.clear()
            t += 0.35
            word_idx += 1
        if seg_words:
            segments.append(
                TranscriptSegment(
                    segment_id=len(segments),
                    start=seg_words[0].start,
                    end=seg_words[-1].end,
                    text=" ".join(w.word for w in seg_words),
                    speaker="SPEAKER_00",
                    words=list(seg_words),
                )
            )
    return TranscriptDocument.from_segments(
        backend="whisper_stable",
        audio_path=audio_path,
        segments=segments,
        language="en",
    )


def _write_pcm_wav_samples(path: Path, samples: np.ndarray, *, sample_rate: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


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


def _make_bordered_webcam_frames(count: int = 30, *, color_seed: int = 0) -> list[np.ndarray]:
    width, height = 1280, 720
    wc_w, wc_h = 320, 220
    frames: list[np.ndarray] = []
    for idx in range(count):
        frame = np.full((height, width, 3), (20 + color_seed, 25, 35), dtype=np.uint8)
        cv2.rectangle(frame, (0, 0), (wc_w, wc_h), (45, 55, 70), thickness=-1)
        cv2.line(frame, (wc_w, 0), (wc_w, wc_h), (245, 245, 245), thickness=3)
        cv2.line(frame, (0, wc_h), (wc_w, wc_h), (245, 245, 245), thickness=3)
        cv2.rectangle(
            frame,
            (90 + (idx % 3), 50),
            (210 + (idx % 3), 180),
            (180, 140, 120),
            thickness=-1,
        )
        frames.append(frame)
    return frames


class TestHeatmapPeakSelection(unittest.TestCase):
    def test_extract_heatmap_sections_nms_plateau_clamping_and_merge(self) -> None:
        heatmap = [
            HeatmapPoint(start_time=0.0, end_time=10.0, value=0.40),
            HeatmapPoint(start_time=10.0, end_time=20.0, value=0.90),
            HeatmapPoint(start_time=20.0, end_time=30.0, value=0.60),
            HeatmapPoint(start_time=30.0, end_time=40.0, value=0.80),
            HeatmapPoint(start_time=40.0, end_time=50.0, value=0.50),
            HeatmapPoint(start_time=300.0, end_time=310.0, value=0.40),
            HeatmapPoint(start_time=310.0, end_time=320.0, value=0.75),
            HeatmapPoint(start_time=320.0, end_time=330.0, value=0.75),
            HeatmapPoint(start_time=330.0, end_time=340.0, value=0.35),
            HeatmapPoint(start_time=360.0, end_time=370.0, value=0.68),
            HeatmapPoint(start_time=370.0, end_time=380.0, value=0.30),
            HeatmapPoint(start_time=3580.0, end_time=3590.0, value=0.82),
            HeatmapPoint(start_time=3590.0, end_time=3600.0, value=0.20),
        ]
        cfg = IngestConfig(
            heatmap_min_peaks=2,
            heatmap_peak_threshold=0.55,
            heatmap_min_peak_distance_sec=45.0,
            heatmap_window_pad_sec=25.0,
            heatmap_max_candidate_sections=7,
            merge_gap_sec=5.0,
        )
        sections = extract_heatmap_sections(heatmap, 3600.0, cfg)
        self.assertEqual(
            sections,
            [
                (0.0, 40.0, 0.9),
                (295.0, 390.0, 0.75),
                (3560.0, 3600.0, 0.82),
            ],
        )

    def test_extract_heatmap_sections_returns_empty_when_below_min_peaks_or_cap(self) -> None:
        heatmap = [
            HeatmapPoint(start_time=10.0, end_time=20.0, value=0.85),
            HeatmapPoint(start_time=20.0, end_time=30.0, value=0.40),
        ]
        self.assertEqual(extract_heatmap_sections(heatmap, 1200.0, IngestConfig(heatmap_min_peaks=2)), [])
        self.assertEqual(extract_heatmap_sections([], 1200.0, IngestConfig()), [])

        many_peaks = [
            HeatmapPoint(start_time=100.0 * i, end_time=100.0 * i + 10.0, value=0.6 + 0.05 * i)
            for i in range(1, 6)
        ]
        capped = extract_heatmap_sections(
            many_peaks,
            2000.0,
            IngestConfig(heatmap_max_candidate_sections=2, heatmap_min_peaks=2),
        )
        self.assertEqual(len(capped), 2)
        self.assertEqual(capped, [(380.0, 430.0, 0.8), (480.0, 530.0, 0.85)])

    def test_heatmap_tiebreak_boost_bounded_and_global_selection(self) -> None:
        words = [
            WordTimestamp(
                word="Wait" if i == 0 else (f"word{i}!" if i % 15 == 14 else f"word{i}"),
                start=i * 0.4,
                end=i * 0.4 + 0.3,
            )
            for i in range(100)
        ]
        rms_good = AudioRmsEnvelope(hop_sec=0.1, rms_db=[-18.0] * 400, duration_sec=40.0)
        base_score = score_candidate_window(words, 0.0, 40.0, rms_envelope=rms_good)
        boosted_score = score_candidate_window(
            words, 0.0, 40.0, rms_envelope=rms_good, section_heatmap_score=1.0
        )
        self.assertGreater(boosted_score, base_score)
        self.assertLessEqual(boosted_score - base_score, 6.05)

        dead_words = [
            WordTimestamp(word="Uh", start=0.0, end=0.25),
            *[
                WordTimestamp(word=f"w{i}", start=4.0 + i * 0.4, end=4.0 + i * 0.4 + 0.3)
                for i in range(60)
            ],
            WordTimestamp(word="done.", start=38.0, end=38.4),
        ]
        rms_bins = [-18.0] * 400
        for b in range(5, 38):
            rms_bins[b] = -50.0
        for b in range(290, 375):
            rms_bins[b] = -50.0
        rms_dead = AudioRmsEnvelope(hop_sec=0.1, rms_db=rms_bins, duration_sec=40.0)
        dead_score = score_candidate_window(
            dead_words, 0.0, 38.4, rms_envelope=rms_dead, section_heatmap_score=1.0
        )
        self.assertGreater(base_score, dead_score)

        c1 = ClipSpec(
            clip_id="clip_001",
            start_sec=5.0,
            end_sec=40.0,
            title="Sec 1 High",
            virality_score=88.0,
            section_offset_sec=100.0,
            vod_start_sec=105.0,
            vod_end_sec=140.0,
        )
        c2_overlap = ClipSpec(
            clip_id="clip_001",
            start_sec=12.0,
            end_sec=47.0,
            title="Sec 2 Overlapping VOD",
            virality_score=80.0,
            section_offset_sec=100.0,
            vod_start_sec=112.0,
            vod_end_sec=147.0,
        )
        c3 = ClipSpec(
            clip_id="clip_001",
            start_sec=5.0,
            end_sec=45.0,
            title="Sec 3 Clean",
            virality_score=84.0,
            section_offset_sec=500.0,
            vod_start_sec=505.0,
            vod_end_sec=545.0,
        )
        selected = select_global_section_clips([[c1], [c2_overlap, c3]], max_clips=2, max_overlap_ratio=0.15)
        self.assertEqual([c.clip_id for c in selected], ["clip_001", "clip_002"])
        self.assertEqual([c.title for c in selected], ["Sec 1 High", "Sec 3 Clean"])


class TestMultiClipVisionTracker(unittest.TestCase):
    def test_multi_clip_calibration_sampling_and_per_clip_tracking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.vision.calibration.sample_frames = 24
            cfg.vision.calibration.min_presence = 0.6

            sec_paths = [
                tmp_dir / "sections" / "section_001.mp4",
                tmp_dir / "sections" / "section_002.mp4",
                tmp_dir / "sections" / "section_003.mp4",
            ]
            sec_paths[0].parent.mkdir(parents=True, exist_ok=True)
            for idx, sp in enumerate(sec_paths):
                sp.write_bytes(b"stub-mp4")

            frames_by_path = {
                str(sec_paths[0]): _make_bordered_webcam_frames(30, color_seed=0),
                str(sec_paths[1]): _make_bordered_webcam_frames(30, color_seed=2),
                str(sec_paths[2]): _make_bordered_webcam_frames(30, color_seed=4),
            }
            opened_paths: list[str] = []

            def fake_videocapture(path_str: str) -> _FakeVideoCapture:
                opened_paths.append(path_str)
                return _FakeVideoCapture(frames_by_path[path_str], fps=10.0)

            def fake_detector(frame: np.ndarray) -> list[tuple[float, float, float, float, float]]:
                return [(90.0, 50.0, 210.0, 180.0, 0.95)]

            manifest = JobManifest(
                job_id="multi_clip_job",
                source_path=tmp_dir / "non_existent_full_vod.mp4",
                clips=[
                    ClipSpec(
                        clip_id="clip_001",
                        start_sec=0.2,
                        end_sec=2.0,
                        title="Clip 1",
                        clip_source_path=sec_paths[0],
                        section_offset_sec=100.0,
                        vod_start_sec=100.2,
                        vod_end_sec=102.0,
                    ),
                    ClipSpec(
                        clip_id="clip_002",
                        start_sec=0.5,
                        end_sec=2.5,
                        title="Clip 2",
                        clip_source_path=sec_paths[1],
                        section_offset_sec=500.0,
                        vod_start_sec=500.5,
                        vod_end_sec=502.5,
                    ),
                    ClipSpec(
                        clip_id="clip_003",
                        start_sec=0.0,
                        end_sec=1.8,
                        title="Clip 3",
                        clip_source_path=sec_paths[2],
                        section_offset_sec=900.0,
                        vod_start_sec=900.0,
                        vod_end_sec=901.8,
                    ),
                ],
            )

            tracker = VisionTracker(cfg, detector_fn=fake_detector)
            with patch("cv2.VideoCapture", side_effect=fake_videocapture):
                doc = tracker.track(manifest, sample_stride=2)

            self.assertIsNotNone(doc.webcam_calibration)
            assert doc.webcam_calibration is not None
            self.assertTrue(doc.webcam_calibration.has_corner_webcam)
            self.assertEqual(doc.webcam_calibration.corner, "top_left")
            self.assertEqual(doc.webcam_calibration.sampled_frames, 24)
            for sp in sec_paths:
                self.assertGreaterEqual(opened_paths.count(str(sp)), 2)

            self.assertEqual(len(doc.clips), 3)
            for clip, tracked in zip(manifest.clips, doc.clips, strict=True):
                self.assertEqual(tracked.clip_id, clip.clip_id)
                self.assertEqual(tracked.start_sec, clip.start_sec)
                self.assertEqual(tracked.end_sec, clip.end_sec)
                self.assertTrue(tracked.frames)
                self.assertLessEqual(tracked.frames[-1].timestamp_sec, 3.0)
                self.assertGreaterEqual(tracked.frames[0].timestamp_sec, clip.start_sec - 0.15)


class TestEstimateSectionAudioOffset(unittest.TestCase):
    def test_recovers_positive_and_negative_keyframe_lag_and_rebases_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sr = 16000
            rng = np.random.default_rng(42)
            t_full = np.arange(sr * 20, dtype=np.float32) / float(sr)
            full_sig = (
                0.4 * rng.standard_normal(t_full.size).astype(np.float32)
                + 0.35 * np.sin(2.0 * np.pi * (220.0 + 40.0 * t_full) * t_full).astype(np.float32)
            )
            pass1_wav = _write_pcm_wav_samples(tmp_dir / "pass1_audio.wav", full_sig, sample_rate=sr)

            start_late = int(round(10.35 * sr))
            sec_late_wav = _write_pcm_wav_samples(
                tmp_dir / "section_late.wav",
                full_sig[start_late : start_late + 6 * sr],
                sample_rate=sr,
            )
            est_late = estimate_section_audio_offset(pass1_wav, sec_late_wav, 10.0, search_margin_sec=2.0)
            self.assertAlmostEqual(est_late, 10.35, delta=0.02)

            start_early = int(round(9.75 * sr))
            sec_early_wav = _write_pcm_wav_samples(
                tmp_dir / "section_early.wav",
                full_sig[start_early : start_early + 6 * sr],
                sample_rate=sr,
            )
            est_early = estimate_section_audio_offset(pass1_wav, sec_early_wav, 10.0, search_margin_sec=2.0)
            self.assertAlmostEqual(est_early, 9.75, delta=0.02)

            global_doc = _make_speech_transcript(
                pass1_wav,
                windows=[(0.0, 5.0, "pre"), (10.35, 16.0, "sec"), (18.0, 20.0, "post")],
            )
            rebased = rebase_transcript_for_section(
                global_doc,
                section_offset_sec=10.35,
                section_duration_sec=5.5,
                section_audio_path=sec_late_wav,
            )
            self.assertGreater(len(rebased.words), 5)
            self.assertAlmostEqual(rebased.words[0].start, 0.0, delta=0.01)
            self.assertTrue(all(w.end <= 5.5 + 1e-3 for w in rebased.words))
            self.assertTrue(all(w.word.startswith("Wait") or w.word.startswith("sec") for w in rebased.words))


class TestHybridOrchestratorRouting(unittest.TestCase):
    def test_cli_flags_and_legacy_local_livestream_short_vod_bypass(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            ["--url", "https://youtube.com/watch?v=x", "--ingest-mode", "two_pass_audio", "--force"]
        )
        self.assertEqual(args.ingest_mode, "two_pass_audio")
        self.assertTrue(args.force)
        args_sp = parser.parse_args(["--url", "https://youtube.com/watch?v=x", "--single-pass"])
        self.assertTrue(args_sp.single_pass)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            local_src = tmp_dir / "local.mp4"
            local_src.write_bytes(b"local-mp4")

            local_manifest = JobManifest(job_id="local_job", source_path=local_src)
            with patch("ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata") as mock_probe:
                OmniClipsOrchestrator(cfg).stage_1_ingest(local_manifest)
            mock_probe.assert_not_called()
            self.assertIsNone(local_manifest.ingest_mode)

            live_out = tmp_dir / "live.mp4"
            live_out.write_bytes(b"x" * 2048)
            live_meta = VodMetadata(
                video_id="live1",
                extractor="youtube",
                title="Live",
                duration_sec=0.0,
                is_live=True,
                estimated_filesize_bytes=None,
            )
            live_manifest = JobManifest(job_id="live_job", source_path=tmp_dir / "placeholder.mp4")
            with (
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata", return_value=live_meta),
                patch(
                    "ingest.ytdlp_fetcher.YtdlpFetcher.fetch",
                    return_value=FetchResult(
                        url="https://youtube.com/watch?v=live1",
                        output_path=live_out,
                        video_id="live1",
                    ),
                ) as mock_fetch,
            ):
                OmniClipsOrchestrator(cfg).stage_1_ingest(
                    live_manifest,
                    source_url="https://youtube.com/watch?v=live1",
                )
            mock_fetch.assert_called_once()
            self.assertEqual(live_manifest.ingest_mode, "single_pass")

            short_out = tmp_dir / "short.mp4"
            short_out.write_bytes(b"x" * 4096)
            short_meta = VodMetadata(
                video_id="short1",
                extractor="youtube",
                title="Short VOD",
                duration_sec=450.0,
                is_live=False,
                estimated_filesize_bytes=4096,
            )
            short_manifest = JobManifest(job_id="short_job", source_path=tmp_dir / "placeholder2.mp4")
            with (
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata", return_value=short_meta),
                patch(
                    "ingest.ytdlp_fetcher.YtdlpFetcher.fetch",
                    return_value=FetchResult(
                        url="https://youtube.com/watch?v=short1",
                        output_path=short_out,
                        video_id="short1",
                    ),
                ) as mock_fetch_short,
            ):
                OmniClipsOrchestrator(cfg).stage_1_ingest(
                    short_manifest,
                    source_url="https://youtube.com/watch?v=short1",
                )
            mock_fetch_short.assert_called_once()
            self.assertEqual(short_manifest.ingest_mode, "single_pass")

    def test_archive_precheck_blocks_before_any_media_download(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.paths.ytdlp_archive.parent.mkdir(parents=True, exist_ok=True)
            cfg.paths.ytdlp_archive.write_text("youtube dup123\n", encoding="utf-8")

            dup_meta = VodMetadata(
                video_id="dup123",
                extractor="youtube",
                title="Already Archived",
                duration_sec=3600.0,
            )
            manifest = JobManifest(job_id="dup_job", source_path=tmp_dir / "raw.mp4")
            with (
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata", return_value=dup_meta),
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.download_audio_only") as mock_audio,
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.download_sections") as mock_sec,
            ):
                with self.assertRaises(DuplicateDownloadError):
                    OmniClipsOrchestrator(cfg).stage_1_ingest(
                        manifest,
                        source_url="https://youtube.com/watch?v=dup123",
                    )
            mock_audio.assert_not_called()
            mock_sec.assert_not_called()

    def test_heatmap_first_mode_a_end_to_end_stage1_to_stage3_and_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.pipeline.enable_demucs = True
            cfg.pipeline.asr_backend = "whisper_cpp"
            cfg.binaries.whisper_cpp.parent.mkdir(parents=True, exist_ok=True)
            cfg.binaries.whisper_cpp.write_text("stub", encoding="utf-8")
            cfg.binaries.whisper_cpp_model.parent.mkdir(parents=True, exist_ok=True)
            cfg.binaries.whisper_cpp_model.write_text("stub", encoding="utf-8")
            cfg.binaries.whisper_cpp_vad_model.parent.mkdir(parents=True, exist_ok=True)
            cfg.binaries.whisper_cpp_vad_model.write_text("stub", encoding="utf-8")

            meta = VodMetadata(
                video_id="hm_vid",
                extractor="youtube",
                title="Long Stream With Heatmap",
                duration_sec=7200.0,
                is_live=False,
                estimated_filesize_bytes=3_500_000_000,
                heatmap=[
                    HeatmapPoint(start_time=600.0, end_time=610.0, value=0.88),
                    HeatmapPoint(start_time=2400.0, end_time=2410.0, value=0.95),
                ],
            )

            sec_dir = cfg.paths.work_dir / "hm_job" / "sections"
            sec1_path = sec_dir / "section_001.mp4"
            sec2_path = sec_dir / "section_002.mp4"
            sec1_path.parent.mkdir(parents=True, exist_ok=True)
            sec1_path.write_bytes(b"stub-sec-1")
            sec2_path.write_bytes(b"stub-sec-2")

            downloaded = [
                DownloadedSection(
                    section_id="section_001",
                    vod_start_sec=580.0,
                    vod_end_sec=630.0,
                    file_path=sec1_path,
                    actual_duration_sec=50.0,
                    peak_heatmap_value=0.88,
                    filesize_bytes=100_000_000,
                ),
                DownloadedSection(
                    section_id="section_002",
                    vod_start_sec=2380.0,
                    vod_end_sec=2430.0,
                    file_path=sec2_path,
                    actual_duration_sec=50.0,
                    peak_heatmap_value=0.95,
                    filesize_bytes=100_000_000,
                ),
            ]

            cleaned_sources: list[Path] = []

            def fake_stem_clean(self_sc: Any, m: JobManifest, **kw: Any) -> Any:
                cleaned_sources.append(m.source_path)
                stems_out = kw["output_dir"] / "htdemucs" / m.source_path.stem
                stems_out.mkdir(parents=True, exist_ok=True)
                v_path = stems_out / "vocals.wav"
                a_path = stems_out / "no_vocals.wav"
                v_path.write_bytes(b"RIFFstub")
                a_path.write_bytes(b"RIFFstub")
                m.vocals_path = v_path
                m.accompaniment_path = a_path
                return None

            def fake_transcribe(self_tr: Any, m: JobManifest, **kw: Any) -> TranscriptDocument:
                out_json = kw["output_path"]
                doc = _make_speech_transcript(m.source_path, windows=[(0.5, 45.0, "hm")])
                doc.save(out_json)
                m.transcript_path = out_json
                return doc

            manifest = JobManifest(job_id="hm_job", source_path=cfg.paths.raw_dir / "hm_job.mp4")
            orch = OmniClipsOrchestrator(cfg)

            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": ""}),
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata", return_value=meta),
                patch(
                    "ingest.ytdlp_fetcher.YtdlpFetcher.download_audio_only",
                    side_effect=AssertionError("Mode A should not fall back to Audio-First"),
                ),
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.download_sections", return_value=downloaded),
                patch("audio.stem_cleaner.StemCleaner.clean", autospec=True, side_effect=fake_stem_clean),
                patch("audio.transcriber.Transcriber.transcribe", autospec=True, side_effect=fake_transcribe),
                patch("audio.diarizer.Diarizer.diarize", return_value=None),
                patch("vision.tracker.VisionTracker.track", return_value=None) as mock_track,
                patch("assembly.captions.CaptionRenderer.generate_clip_subtitles"),
                patch("assembly.captions.CaptionRenderer.render_clip"),
                patch("assembly.editly_builder.EditlyCompilationBuilder.build_compilation"),
                patch("post.enhancer.VideoEnhancer.enhance_manifest"),
                patch("post.project_exporters.ProjectExporter.export_all"),
            ):
                res = orch.run(manifest, source_url="https://youtube.com/watch?v=hm_vid")

            self.assertEqual(res.status, JobStatus.COMPLETED)
            self.assertEqual(res.ingest_mode, "two_pass_heatmap")
            self.assertTrue(res.heatmap_used)
            self.assertEqual(cleaned_sources, [sec1_path, sec2_path])
            self.assertTrue(res.clips)
            self.assertEqual([c.clip_id for c in res.clips], [f"clip_{i + 1:03d}" for i in range(len(res.clips))])
            for clip in res.clips:
                self.assertIn(clip.clip_source_path, {sec1_path, sec2_path})
                self.assertIsNotNone(clip.clip_vocals_path)
                self.assertIsNotNone(clip.clip_accompaniment_path)
                self.assertGreater(clip.vod_start_sec, 500.0)
                self.assertLess(clip.end_sec, 55.0)
                self.assertIsNotNone(clip.heatmap_score)
                self.assertTrue((cfg.paths.work_dir / "hm_job" / "transcripts" / f"{clip.clip_id}.json").is_file())

            mock_track.assert_called_once()
            self.assertIsNotNone(res.ingest_stats)
            assert res.ingest_stats is not None
            self.assertEqual(res.ingest_stats.pass1_bytes, 0)
            self.assertEqual(res.ingest_stats.pass2_bytes, 200_000_000)
            self.assertAlmostEqual(res.ingest_stats.bandwidth_saved_pct, 94.29, places=2)
            self.assertIn("youtube hm_vid", cfg.paths.ytdlp_archive.read_text(encoding="utf-8"))

    def test_audio_first_mode_b_skips_pass1_demucs_retranscribes_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.pipeline.enable_demucs = True
            cfg.ingest.pass1_skip_demucs = True
            cfg.ingest.retranscribe_sections = True
            cfg.ingest.cleanup_pass1_audio = True
            cfg.pipeline.asr_backend = "whisper_cpp"
            cfg.binaries.whisper_cpp.parent.mkdir(parents=True, exist_ok=True)
            cfg.binaries.whisper_cpp.write_text("stub", encoding="utf-8")
            cfg.binaries.whisper_cpp_model.parent.mkdir(parents=True, exist_ok=True)
            cfg.binaries.whisper_cpp_model.write_text("stub", encoding="utf-8")
            cfg.binaries.whisper_cpp_vad_model.parent.mkdir(parents=True, exist_ok=True)
            cfg.binaries.whisper_cpp_vad_model.write_text("stub", encoding="utf-8")

            meta = VodMetadata(
                video_id="aud_vid",
                extractor="youtube",
                title="Long Stream No Heatmap",
                duration_sec=3600.0,
                is_live=False,
                estimated_filesize_bytes=2_000_000_000,
                heatmap=[],
            )
            job_work = cfg.paths.work_dir / "aud_job"
            pass1_audio = job_work / "pass1_audio.m4a"
            pass1_audio.parent.mkdir(parents=True, exist_ok=True)
            pass1_audio.write_bytes(b"stub-pass1-audio")

            sec1_path = job_work / "sections" / "section_001.mp4"
            sec1_path.parent.mkdir(parents=True, exist_ok=True)
            sec1_path.write_bytes(b"stub-sec1-mp4")

            downloaded = [
                DownloadedSection(
                    section_id="section_001",
                    vod_start_sec=1195.0,
                    vod_end_sec=1245.0,
                    file_path=sec1_path,
                    actual_duration_sec=50.0,
                    filesize_bytes=80_000_000,
                )
            ]

            demucs_inputs: list[Path] = []
            asr_inputs: list[Path] = []

            def fake_stem_clean(self_sc: Any, m: JobManifest, **kw: Any) -> Any:
                demucs_inputs.append(m.source_path)
                stems_out = kw["output_dir"] / "htdemucs" / m.source_path.stem
                stems_out.mkdir(parents=True, exist_ok=True)
                v_path = stems_out / "vocals.wav"
                a_path = stems_out / "no_vocals.wav"
                v_path.write_bytes(b"RIFFstub")
                a_path.write_bytes(b"RIFFstub")
                m.vocals_path = v_path
                m.accompaniment_path = a_path
                return None

            def fake_transcribe(self_tr: Any, m: JobManifest, **kw: Any) -> TranscriptDocument:
                asr_inputs.append(m.source_path)
                out_json = kw["output_path"]
                if m.source_path == pass1_audio:
                    doc = _make_speech_transcript(pass1_audio, windows=[(1200.0, 1240.0, "p1")])
                else:
                    doc = _make_speech_transcript(sec1_path, windows=[(5.0, 45.0, "sec")])
                doc.save(out_json)
                m.transcript_path = out_json
                return doc

            manifest = JobManifest(job_id="aud_job", source_path=cfg.paths.raw_dir / "aud_job.mp4")
            orch = OmniClipsOrchestrator(cfg)

            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": ""}),
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata", return_value=meta),
                patch(
                    "ingest.ytdlp_fetcher.YtdlpFetcher.download_audio_only",
                    return_value=(pass1_audio, 50_000_000),
                ),
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.download_sections", return_value=downloaded),
                patch("audio.stem_cleaner.StemCleaner.clean", autospec=True, side_effect=fake_stem_clean),
                patch("audio.transcriber.Transcriber.transcribe", autospec=True, side_effect=fake_transcribe),
                patch("audio.diarizer.Diarizer.diarize", return_value=None),
                patch("vision.tracker.VisionTracker.track", return_value=None),
                patch("assembly.captions.CaptionRenderer.generate_clip_subtitles"),
                patch("assembly.captions.CaptionRenderer.render_clip"),
                patch("assembly.editly_builder.EditlyCompilationBuilder.build_compilation"),
                patch("post.enhancer.VideoEnhancer.enhance_manifest"),
                patch("post.project_exporters.ProjectExporter.export_all"),
            ):
                res = orch.run(manifest, source_url="https://youtube.com/watch?v=aud_vid")

            self.assertEqual(res.ingest_mode, "two_pass_audio")
            self.assertEqual(demucs_inputs, [sec1_path])
            self.assertEqual(asr_inputs, [pass1_audio, sec1_path])
            self.assertEqual(len(res.clips), 1)
            c0 = res.clips[0]
            self.assertEqual(c0.clip_source_path, sec1_path)
            self.assertLess(c0.end_sec, 50.0)
            self.assertGreaterEqual(c0.vod_start_sec, 1195.0)
            self.assertIsNotNone(res.ingest_stats)
            assert res.ingest_stats is not None
            self.assertEqual(res.ingest_stats.pass1_bytes, 50_000_000)
            self.assertEqual(res.ingest_stats.pass2_bytes, 80_000_000)
            self.assertEqual(res.ingest_stats.total_downloaded_bytes, 130_000_000)
            self.assertAlmostEqual(res.ingest_stats.bandwidth_saved_pct, 93.5, places=2)
            self.assertIn("youtube aud_vid", cfg.paths.ytdlp_archive.read_text(encoding="utf-8"))
            self.assertFalse(pass1_audio.exists())

    def test_audio_first_fast_mode_retranscribe_false_uses_xcorr_offset_and_rebases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.pipeline.enable_demucs = False
            cfg.ingest.retranscribe_sections = False
            cfg.pipeline.asr_backend = "whisper_cpp"
            cfg.binaries.whisper_cpp.parent.mkdir(parents=True, exist_ok=True)
            cfg.binaries.whisper_cpp.write_text("stub", encoding="utf-8")
            cfg.binaries.whisper_cpp_model.parent.mkdir(parents=True, exist_ok=True)
            cfg.binaries.whisper_cpp_model.write_text("stub", encoding="utf-8")
            cfg.binaries.whisper_cpp_vad_model.parent.mkdir(parents=True, exist_ok=True)
            cfg.binaries.whisper_cpp_vad_model.write_text("stub", encoding="utf-8")

            meta = VodMetadata(
                video_id="fast_vid",
                extractor="youtube",
                title="Fast Mode VOD",
                duration_sec=3600.0,
                estimated_filesize_bytes=1_000_000_000,
                heatmap=[],
            )
            job_work = cfg.paths.work_dir / "fast_job"
            pass1_audio = job_work / "pass1_audio.wav"
            pass1_audio.parent.mkdir(parents=True, exist_ok=True)
            pass1_audio.write_bytes(b"RIFFstub")
            sec1_path = job_work / "sections" / "section_001.mp4"
            sec1_path.parent.mkdir(parents=True, exist_ok=True)
            sec1_path.write_bytes(b"mp4stub")

            downloaded = [
                DownloadedSection(
                    section_id="section_001",
                    vod_start_sec=995.0,
                    vod_end_sec=1045.0,
                    file_path=sec1_path,
                    actual_duration_sec=50.0,
                    filesize_bytes=60_000_000,
                )
            ]

            asr_calls: list[Path] = []

            def fake_transcribe(self_tr: Any, m: JobManifest, **kw: Any) -> TranscriptDocument:
                asr_calls.append(m.source_path)
                doc = _make_speech_transcript(pass1_audio, windows=[(1000.0, 1040.0, "fast")])
                doc.save(kw["output_path"])
                m.transcript_path = kw["output_path"]
                return doc

            manifest = JobManifest(job_id="fast_job", source_path=cfg.paths.raw_dir / "fast_job.mp4")
            orch = OmniClipsOrchestrator(cfg)

            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": ""}),
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata", return_value=meta),
                patch(
                    "ingest.ytdlp_fetcher.YtdlpFetcher.download_audio_only",
                    return_value=(pass1_audio, 20_000_000),
                ),
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.download_sections", return_value=downloaded),
                patch("orchestrator.estimate_section_audio_offset", return_value=995.35),
                patch("audio.transcriber.Transcriber.transcribe", autospec=True, side_effect=fake_transcribe),
                patch("audio.diarizer.Diarizer.diarize", return_value=None),
                patch("vision.tracker.VisionTracker.track", return_value=None),
            ):
                orch.stage_1_ingest(manifest, source_url="https://youtube.com/watch?v=fast_vid")
                orch.stage_2_audio_asr(manifest)
                orch.stage_3_vision_highlights(manifest)

            self.assertEqual(asr_calls, [pass1_audio])
            self.assertEqual(len(manifest.clips), 1)
            c0 = manifest.clips[0]
            self.assertAlmostEqual(c0.section_offset_sec, 995.35, places=2)
            self.assertAlmostEqual(c0.start_sec, c0.vod_start_sec - 995.35, delta=0.02)
            clip_t = TranscriptDocument.load(job_work / "transcripts" / "clip_001.json")
            self.assertLess(clip_t.words[0].start, 10.0)

    def test_pass2_error_falls_back_to_single_pass_without_premature_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.ingest.fallback_to_single_pass_on_error = True

            meta = VodMetadata(
                video_id="fb_vid",
                extractor="youtube",
                title="Fallback VOD",
                duration_sec=3600.0,
                estimated_filesize_bytes=1_000_000_000,
                heatmap=[
                    HeatmapPoint(start_time=200.0, end_time=210.0, value=0.9),
                    HeatmapPoint(start_time=600.0, end_time=610.0, value=0.85),
                ],
            )
            full_mp4 = cfg.paths.raw_dir / "fb_vid_full.mp4"
            full_mp4.parent.mkdir(parents=True, exist_ok=True)
            full_mp4.write_bytes(b"full" * 1000)

            manifest = JobManifest(job_id="fb_job", source_path=cfg.paths.raw_dir / "fb_job.mp4")
            orch = OmniClipsOrchestrator(cfg)

            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": ""}),
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata", return_value=meta),
                patch(
                    "ingest.ytdlp_fetcher.YtdlpFetcher.download_sections",
                    side_effect=YtdlpError("HLS cut failed", returncode=1, stderr="err", command=[]),
                ),
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.record_in_archive") as mock_rec,
                patch(
                    "ingest.ytdlp_fetcher.YtdlpFetcher.fetch",
                    return_value=FetchResult(
                        url="https://youtube.com/watch?v=fb_vid",
                        output_path=full_mp4,
                        video_id="fb_vid",
                    ),
                ) as mock_fetch,
            ):
                orch.stage_1_ingest(manifest, source_url="https://youtube.com/watch?v=fb_vid")

            mock_rec.assert_not_called()
            mock_fetch.assert_called_once()
            self.assertEqual(manifest.ingest_mode, "single_pass")
            self.assertEqual(manifest.source_path, full_mp4)


if __name__ == "__main__":
    unittest.main()
