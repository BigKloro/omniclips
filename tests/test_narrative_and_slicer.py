"""Unit tests for Checkpoint 1A narrative cuts, pre/post-roll, RMS hooks, and fallback."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fractions import Fraction
import yaml

from assembly.slicer import VideoSlicer
from schemas import AppConfig, JobManifest, TranscriptDocument, WordTimestamp
from vision.highlight_finder import (
    AudioRmsEnvelope,
    HighlightFinder,
    analyze_dead_air,
    apply_pre_post_roll,
    generate_heuristic_candidates,
    score_candidate_window,
    score_hook_window,
    snap_to_word_boundaries,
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


def _build_word_stream(
    tokens: list[tuple[str, float, float]],
    *,
    speaker: str | None = "SPEAKER_00",
) -> list[WordTimestamp]:
    return [
        WordTimestamp(word=word, start=round(s, 3), end=round(e, 3), probability=0.95, speaker=speaker)
        for word, s, e in tokens
    ]


class TestNarrativeBoundarySnapping(unittest.TestCase):
    def test_forward_start_scan_no_longer_dead_code_and_avoids_dangling_comma(self) -> None:
        tokens: list[tuple[str, float, float]] = [
            ("alpha", 0.0, 0.4),
            ("beta", 0.5, 0.9),
            ("gamma", 7.8, 8.2),
            ("delta", 8.3, 8.7),
            ("prelude", 8.8, 9.2),
            ("leadin", 9.3, 9.7),
            ("epsilon.", 9.8, 10.1),
            ("Wait,", 10.6, 11.0),
        ]
        t = 11.1
        for i in range(60):
            word = "bro!" if i % 10 == 9 else f"word{i}"
            tokens.append((word, t, t + 0.4))
            t += 0.5
        tokens.extend(
            [
                ("ever.", 41.2, 41.7),
                ("Yes,", 41.8, 42.1),
                ("apparently", 42.9, 43.4),
                ("amazing.", 43.5, 44.0),
            ]
        )
        words = _build_word_stream(tokens)

        snapped = snap_to_word_boundaries(
            words,
            raw_start=10.1,
            raw_end=41.9,
            min_duration_sec=30.0,
            max_duration_sec=58.0,
            snap_window_sec=2.0,
            pause_boundary_sec=0.45,
        )
        self.assertIsNotNone(snapped)
        s_sec, e_sec, seg_words = snapped
        self.assertEqual(seg_words[0].word, "Wait,")
        self.assertEqual(s_sec, 10.6)
        self.assertEqual(seg_words[-1].word, "ever.")
        self.assertEqual(e_sec, 41.7)

    def test_pre_post_roll_respects_clearance_max_dur_and_rms_tail(self) -> None:
        words = _build_word_stream(
            [
                ("Earlier.", 0.0, 9.85),
                ("Watch", 10.0, 10.4),
                ("this", 10.5, 10.9),
                ("insane", 11.0, 11.5),
                ("moment!", 40.0, 41.0),
                ("Next", 44.0, 44.5),
            ]
        )
        bins = [-20.0] * 410 + [-22.0] * 7 + [-45.0] * 40
        rms = AudioRmsEnvelope(hop_sec=0.10, rms_db=bins, duration_sec=45.7)

        p_start, p_end, pre, post = apply_pre_post_roll(
            words,
            start_idx=1,
            end_idx=4,
            pre_roll_sec=0.20,
            post_roll_sec=0.35,
            post_roll_max_tail_sec=1.00,
            boundary_word_clearance_sec=0.08,
            max_duration_sec=58.0,
            rms_envelope=rms,
        )
        self.assertAlmostEqual(pre, 0.07, places=2)
        self.assertAlmostEqual(p_start, 9.93, places=2)
        self.assertGreater(post, 0.35)
        self.assertLessEqual(post, 1.00)
        self.assertLessEqual(p_end - p_start, 58.0)


class TestRmsHooksAndDeadAir(unittest.TestCase):
    def test_audio_gated_dead_air_protects_loud_sfx_climax(self) -> None:
        words = _build_word_stream(
            [
                ("Look!", 0.0, 0.5),
                ("Bro", 0.6, 1.0),
                ("watch", 1.1, 1.6),
                ("out!", 1.7, 2.2),
                ("Whoa!", 5.2, 5.8),
                ("Did", 5.9, 6.2),
                ("you", 6.3, 6.6),
                ("see", 6.7, 7.0),
                ("that?", 7.1, 7.6),
            ]
        )
        loud_bins = [-24.0] * 22 + [-14.0] * 30 + [-24.0] * 28
        rms_loud = AudioRmsEnvelope(hop_sec=0.10, rms_db=loud_bins, duration_sec=8.0)

        ratio_loud, gaps_loud, _ = analyze_dead_air(words, 0.0, 8.0, rms_envelope=rms_loud)
        self.assertEqual(ratio_loud, 0.0)
        self.assertEqual(gaps_loud, [])

        quiet_bins = [-24.0] * 22 + [-40.0] * 30 + [-24.0] * 28
        rms_quiet = AudioRmsEnvelope(hop_sec=0.10, rms_db=quiet_bins, duration_sec=8.0)
        ratio_quiet, gaps_quiet, _ = analyze_dead_air(words, 0.0, 8.0, rms_envelope=rms_quiet)
        self.assertGreater(ratio_quiet, 0.30)
        self.assertEqual(len(gaps_quiet), 1)

    def test_language_agnostic_hook_scoring_indonesian_and_filler_penalty(self) -> None:
        strong_id = _build_word_stream(
            [
                ("Gila!", 0.0, 0.4),
                ("Serius", 0.45, 0.9),
                ("parah", 0.95, 1.4),
                ("banget", 1.45, 1.9),
                ("momen", 1.95, 2.3),
                ("ini!", 2.35, 2.8),
            ]
        )
        weak_filler = _build_word_stream(
            [
                ("uh", 0.0, 0.3),
                ("gitu", 2.4, 2.8),
            ]
        )
        rms = AudioRmsEnvelope(hop_sec=0.10, rms_db=[-16.0] * 4 + [-42.0] * 20 + [-26.0] * 10, duration_sec=3.4)
        rms_strong = AudioRmsEnvelope(hop_sec=0.10, rms_db=[-15.0] * 30, duration_sec=3.0)

        s_strong = score_hook_window(strong_id, 0.0, 3.0, rms_envelope=rms_strong, global_median_db=-24.0)
        s_weak = score_hook_window(weak_filler, 0.0, 3.0, rms_envelope=rms, global_median_db=-24.0)
        self.assertGreater(s_strong, s_weak + 30.0)

    def test_dedup_tight_overlap_and_gemini_runtime_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.highlights.max_overlap_ratio = 0.15
            cfg.highlights.gemini_fallback_to_heuristic = True

            tokens: list[tuple[str, float, float]] = []
            t = 0.5
            for i in range(160):
                if i == 0:
                    w = "Watch"
                elif i == 79:
                    w = "done."
                elif i == 80:
                    t += 1.0
                    w = "Wait"
                elif i % 12 == 11:
                    w = "insane!"
                else:
                    w = f"tok{i}"
                tokens.append((w, t, t + 0.42))
                t += 0.55
            words = _build_word_stream(tokens)
            transcript = TranscriptDocument.from_segments(
                backend="whisper_stable",
                audio_path=tmp_dir / "vocals.wav",
                segments=[],
                language="en",
            )
            transcript.words = words
            t_path = tmp_dir / "transcript.json"
            transcript.save(t_path)

            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"not-a-real-mp4")
            manifest = JobManifest(job_id="hl_test", source_path=src, transcript_path=t_path)

            class _FailingModels:
                def generate_content(self, **kwargs):
                    raise RuntimeError("429 Quota Exceeded / Timeout")

            class _FailingClient:
                models = _FailingModels()

            finder = HighlightFinder(cfg, client_factory=lambda _key: _FailingClient())
            with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
                clips = finder.find_highlights(manifest, transcript=transcript)

            self.assertGreaterEqual(len(clips), 1)
            for clip in clips:
                self.assertGreaterEqual(clip.duration_sec, 30.0)
                self.assertLessEqual(clip.duration_sec, 58.0)
                self.assertIsNotNone(clip.pre_roll_sec)
                self.assertIsNotNone(clip.post_roll_sec)
                self.assertIsNotNone(clip.hook_score)
                self.assertIsNotNone(clip.dead_air_ratio)

            for i in range(len(clips)):
                for j in range(i + 1, len(clips)):
                    a, b = clips[i], clips[j]
                    inter = max(0.0, min(a.end_sec, b.end_sec) - max(a.start_sec, b.start_sec))
                    min_dur = min(a.duration_sec, b.duration_sec)
                    self.assertLessEqual(inter / min_dur, 0.15 + 1e-6)


class TestPyAvSlicerFixes(unittest.TestCase):
    def test_inspect_media_and_slice_preserves_bframes_drops_early_audio_and_aligns_start_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            src = tmp_dir / "vod.ts"
            src.write_bytes(b"ts")
            out = tmp_dir / "slice.mp4"

            class _FakePacket:
                def __init__(self, stream, pts: int, dts: int, *, is_keyframe: bool = False) -> None:
                    self.stream = stream
                    self.pts = pts
                    self.dts = dts
                    self.is_keyframe = is_keyframe
                    self.size = 100

            class _FakeStream:
                def __init__(self, index: int, tb: Fraction, *, is_video: bool, start_ticks: int) -> None:
                    self.index = index
                    self.time_base = tb
                    self.start_time = start_ticks
                    self.duration = int(30.0 / float(tb))
                    self.codec_context = type(
                        "_CC",
                        (),
                        {"name": "h264" if is_video else "aac", "has_b_frames": 2 if is_video else 0},
                    )()
                    if is_video:
                        self.width = 1920
                        self.height = 1080
                        self.average_rate = Fraction(60, 1)
                        self.base_rate = Fraction(60, 1)
                        self.has_b_frames = 2
                    else:
                        self.rate = 48000
                        self.channels = 2

            v_stream = _FakeStream(0, Fraction(1, 1000), is_video=True, start_ticks=100_000)
            a_stream = _FakeStream(1, Fraction(1, 48000), is_video=False, start_ticks=4_800_000)

            packets = [
                _FakePacket(a_stream, int(109.2 * 48000), int(109.2 * 48000)),
                _FakePacket(v_stream, 109_800, 109_600, is_keyframe=True),
                _FakePacket(v_stream, 109_700, 109_550, is_keyframe=False),
                _FakePacket(a_stream, int(109.85 * 48000), int(109.85 * 48000)),
                _FakePacket(v_stream, 110_050, 109_700, is_keyframe=False),
                _FakePacket(v_stream, 109_900, 109_800, is_keyframe=False),
                _FakePacket(v_stream, 112_600, 112_400, is_keyframe=False),
                _FakePacket(v_stream, 111_950, 112_450, is_keyframe=False),
                _FakePacket(a_stream, int(112.20 * 48000), int(112.20 * 48000)),
                _FakePacket(v_stream, 112_700, 112_600, is_keyframe=False),
                _FakePacket(a_stream, int(112.60 * 48000), int(112.60 * 48000)),
            ]

            muxed_video: list[tuple[int, int]] = []
            muxed_audio: list[tuple[int, int]] = []
            seek_calls: list[int] = []

            class _FakeContainer:
                def __init__(self, mode: str) -> None:
                    self._mode = mode
                    self.start_time = 100_000_000
                    self.duration = 30_000_000
                    self.streams = type("_Streams", (), {"video": [v_stream], "audio": [a_stream]})()

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def add_stream_from_template(self, in_stream, **kwargs):
                    return in_stream

                def seek(self, target: int, **kwargs):
                    seek_calls.append(target)

                def demux(self, *streams):
                    return iter(packets)

                def mux(self, pkt):
                    if pkt.stream.index == 0:
                        muxed_video.append((pkt.pts, pkt.dts))
                    else:
                        muxed_audio.append((pkt.pts, pkt.dts))

            class _FakeAv:
                time_base = 1_000_000

                def open(self, path: str, mode: str = "r"):
                    return _FakeContainer(mode)

            slicer = VideoSlicer(cfg, av_module=_FakeAv())
            meta = slicer.inspect_media(src)
            self.assertEqual(meta.start_time_sec, 100.0)
            self.assertEqual(meta.audio_start_time_sec, 100.0)
            self.assertTrue(meta.has_b_frames)
            self.assertFalse(meta.is_vfr)
            self.assertEqual(meta.r_frame_rate, 60.0)

            res = slicer.slice_segment(src, out, 10.0, 12.0, clip_id="c1")
            self.assertEqual(seek_calls, [110_000_000])
            self.assertEqual(res.container_start_sec, 100.0)
            self.assertAlmostEqual(res.actual_start_sec, 9.8, places=2)
            self.assertAlmostEqual(res.trim_lead_sec, 0.2, places=2)
            self.assertEqual(len(muxed_audio), 2)
            self.assertGreater(muxed_audio[0][0], 0)
            self.assertEqual([dts for _, dts in muxed_video], [0, 100, 200, 2800, 2850])
            self.assertIn((2350, 2850), muxed_video)


if __name__ == "__main__":
    unittest.main()
