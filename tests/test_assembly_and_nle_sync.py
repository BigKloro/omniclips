"""Unit tests for Checkpoint 1B safe-zone captions, single-pass FFmpeg polish, and NLE sync."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pysubs2
import yaml

from assembly.captions import (
    CaptionRenderer,
    _build_pan_x_expression,
    chunk_words_for_clip,
    format_active_word_ass_text,
)
from post.project_exporters import (
    ProjectExporter,
    build_kdenlive_xml,
    build_shotcut_xml,
    build_timeline_subtitles,
)
from schemas import (
    AppConfig,
    ClipAudioStats,
    ClipSpec,
    ClipTracking,
    CropBox,
    FrameTracking,
    JobManifest,
    LayoutSegment,
    SplitScreenLayout,
    TrackingDocument,
    TranscriptDocument,
    WordTimestamp,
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


def _make_split_tracking(clip_id: str, start_sec: float, end_sec: float) -> ClipTracking:
    f0_split = SplitScreenLayout(
        facecam_crop=CropBox(x=0, y=0, width=900, height=560),
        gameplay_crop=CropBox(x=493, y=0, width=934, height=1080),
        facecam_corner="top_left",
        facecam_ratio=0.35,
        gameplay_ratio=0.65,
    )
    med_split = SplitScreenLayout(
        facecam_crop=CropBox(x=8, y=38, width=464, height=288),
        gameplay_crop=CropBox(x=620, y=0, width=934, height=1080),
        facecam_corner="top_left",
        facecam_ratio=0.35,
        gameplay_ratio=0.65,
    )
    return ClipTracking(
        clip_id=clip_id,
        start_sec=start_sec,
        end_sec=end_sec,
        crop_mode="split_facecam_gameplay",
        has_corner_webcam=True,
        facecam_corner="top_left",
        calibrated_webcam_box=CropBox(x=0, y=0, width=474, height=346),
        layout_segments=[
            LayoutSegment(
                start_sec=start_sec,
                end_sec=end_sec,
                crop_mode="split_facecam_gameplay",
                facecam_ratio=0.35,
                split_layout=med_split,
                primary_crop=CropBox(x=620, y=0, width=608, height=1080),
            )
        ],
        frames=[
            FrameTracking(
                frame_index=0,
                timestamp_sec=start_sec,
                crop_mode="split_facecam_gameplay",
                primary_crop=CropBox(x=493, y=0, width=608, height=1080),
                split_layout=f0_split,
                scene_cut=False,
            ),
            FrameTracking(
                frame_index=15,
                timestamp_sec=start_sec + 1.0,
                crop_mode="split_facecam_gameplay",
                primary_crop=CropBox(x=620, y=0, width=608, height=1080),
                split_layout=med_split,
                scene_cut=True,
            ),
        ],
    )


class TestSafeZoneCaptionsCheckpoint1B(unittest.TestCase):
    def test_split_and_fullscreen_safe_zones_wrap_style_and_zero_overlaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            renderer = CaptionRenderer(cfg)
            self.assertEqual(renderer.font_name, "Arial Black")
            self.assertEqual(renderer.font_size, 76.0)

            words = [
                WordTimestamp(word="Game", start=10.00, end=10.04, speaker="SPEAKER_00"),
                WordTimestamp(word="of", start=10.03, end=10.06, speaker="SPEAKER_00"),
                WordTimestamp(word="the", start=10.05, end=10.08, speaker="SPEAKER_00"),
                WordTimestamp(word="year", start=10.07, end=10.45, speaker="SPEAKER_00"),
                WordTimestamp(word="chat!", start=10.46, end=10.90, speaker="SPEAKER_00"),
            ]
            transcript = TranscriptDocument.from_segments(
                backend="whisper_stable",
                audio_path=tmp_dir / "vocals.wav",
                segments=[],
                language="en",
            )
            transcript.words = words

            split_clip = ClipSpec(
                clip_id="c_split",
                start_sec=10.0,
                end_sec=15.0,
                title="Split",
                crop_mode="split_facecam_gameplay",
            )
            split_track = _make_split_tracking("c_split", 10.0, 15.0)
            split_ass = tmp_dir / "split.ass"
            renderer.generate_clip_subtitles(split_clip, transcript, split_ass, clip_tracking=split_track)
            subs_split = pysubs2.load(str(split_ass), encoding="utf-8")
            self.assertEqual(subs_split.info["WrapStyle"], "0")
            style_s = subs_split.styles["Speaker_SPEAKER_00"]
            self.assertEqual(int(style_s.alignment), 8)
            self.assertGreaterEqual(style_s.marginv, 230)
            self.assertLessEqual(style_s.marginv, 1440 - int(round(76.0 * 2.4)))
            self.assertEqual(style_s.marginl, 90)
            self.assertEqual(style_s.marginr, 150)

            for idx, ev in enumerate(subs_split.events):
                self.assertIn("\\fscy106", ev.text)
                self.assertNotIn("\\fscx", ev.text)
                self.assertGreater(ev.end, ev.start)
                if idx > 0:
                    self.assertLessEqual(subs_split.events[idx - 1].end, ev.start)

            full_clip = ClipSpec(
                clip_id="c_full",
                start_sec=10.0,
                end_sec=15.0,
                title="Full",
                crop_mode="vertical_9_16",
            )
            full_ass = tmp_dir / "full.ass"
            renderer.generate_clip_subtitles(full_clip, transcript, full_ass)
            subs_full = pysubs2.load(str(full_ass), encoding="utf-8")
            style_f = subs_full.styles["Speaker_SPEAKER_00"]
            self.assertEqual(int(style_f.alignment), 2)
            self.assertEqual(style_f.marginv, 480)
            self.assertEqual(style_f.marginl, 80)
            self.assertEqual(style_f.marginr, 180)

    def test_orphan_balancing_and_active_word_no_horizontal_wobble(self) -> None:
        words = [
            WordTimestamp(word="Game", start=0.0, end=0.3),
            WordTimestamp(word="of", start=0.32, end=0.5),
            WordTimestamp(word="the", start=0.52, end=0.7),
            WordTimestamp(word="year.", start=0.72, end=1.1),
        ]
        chunks = chunk_words_for_clip(words, 0.0, 2.0, max_words_per_chunk=3, max_chars_per_chunk=18, balance_orphans=True)
        self.assertEqual([[w.word for w in c.words] for c in chunks], [["Game", "of"], ["the", "year."]])

        line = format_active_word_ass_text(
            chunks[0].words,
            0,
            base_rgb=(255, 255, 255),
            active_rgb=(255, 230, 0),
        )
        self.assertIn("\\fscy106", line)
        self.assertNotIn("\\fscx", line)


class TestPanExpressionAndFfmpegCommandCheckpoint1B(unittest.TestCase):
    def test_pan_x_expression_snaps_across_scene_cut_and_clamps_bounds(self) -> None:
        frames = [
            FrameTracking(
                frame_index=0,
                timestamp_sec=10.0,
                crop_mode="split_facecam_gameplay",
                primary_crop=CropBox(x=100, y=0, width=608, height=1080),
                split_layout=SplitScreenLayout(
                    facecam_crop=CropBox(x=0, y=0, width=464, height=288),
                    gameplay_crop=CropBox(x=200, y=0, width=934, height=1080),
                    facecam_corner="top_left",
                ),
                scene_cut=False,
            ),
            FrameTracking(
                frame_index=15,
                timestamp_sec=11.0,
                crop_mode="split_facecam_gameplay",
                primary_crop=CropBox(x=250, y=0, width=608, height=1080),
                split_layout=SplitScreenLayout(
                    facecam_crop=CropBox(x=0, y=0, width=464, height=288),
                    gameplay_crop=CropBox(x=400, y=0, width=934, height=1080),
                    facecam_corner="top_left",
                ),
                scene_cut=False,
            ),
            FrameTracking(
                frame_index=30,
                timestamp_sec=12.0,
                crop_mode="split_facecam_gameplay",
                primary_crop=CropBox(x=900, y=0, width=608, height=1080),
                split_layout=SplitScreenLayout(
                    facecam_crop=CropBox(x=0, y=0, width=464, height=288),
                    gameplay_crop=CropBox(x=1200, y=0, width=934, height=1080),
                    facecam_corner="top_left",
                ),
                scene_cut=True,
            ),
        ]
        expr = _build_pan_x_expression(frames, 10.0, use_gameplay_crop=True, max_x=986)
        self.assertTrue(expr.startswith("clip("))
        self.assertIn(",0,986)", expr)
        self.assertIn("if(lt(t,2.000),400,986)", expr)

    def test_single_pass_demucs_remix_fontsdir_and_two_pass_loudnorm_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            fonts_dir = tmp_dir / "fonts"
            fonts_dir.mkdir(parents=True, exist_ok=True)
            cfg.assembly.captions.fonts_dir = fonts_dir

            src = tmp_dir / "vod.mp4"
            voc = tmp_dir / "vocals.wav"
            acc = tmp_dir / "no_vocals.wav"
            ass = tmp_dir / "clip_001.ass"
            out = tmp_dir / "clip_001.mp4"
            for p in (src, voc, acc):
                p.write_bytes(b"stub")
            ass.write_text("[Script Info]\n", encoding="utf-8")

            clip = ClipSpec(
                clip_id="clip_001",
                start_sec=30.0,
                end_sec=65.0,
                title="Test",
                crop_mode="split_facecam_gameplay",
                subtitles_path=ass,
            )
            tracking = _make_split_tracking("clip_001", 30.0, 65.0)
            renderer = CaptionRenderer(cfg)

            pass1_json = json.dumps(
                {
                    "input_i": "-18.40",
                    "input_tp": "-2.10",
                    "input_lra": "6.80",
                    "input_thresh": "-28.50",
                    "target_offset": "-0.30",
                }
            )
            pass1_proc = subprocess.CompletedProcess([], 0, stdout="", stderr=f"[Parsed_loudnorm] {pass1_json}")
            pass2_proc = subprocess.CompletedProcess([], 0, stdout="", stderr="")
            recorded_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                recorded_cmds.append(cmd)
                return pass1_proc if len(recorded_cmds) == 1 else pass2_proc

            with (
                patch.object(renderer, "_resolve_ffmpeg", return_value="ffmpeg"),
                patch("assembly.captions.subprocess.run", side_effect=fake_run),
            ):
                renderer.render_clip(
                    clip,
                    src,
                    out,
                    clip_tracking=tracking,
                    audio_override=voc,
                    accompaniment_path=acc,
                    source_fps=60.0,
                    source_width=1920,
                    container_start_sec=0.5,
                    audio_start_time_sec=0.5,
                )

            self.assertEqual(len(recorded_cmds), 2)
            cmd2 = recorded_cmds[1]
            self.assertIn("-copyts", cmd2)
            self.assertIn("-start_at_zero", cmd2)
            ss_indices = [i for i, tok in enumerate(cmd2) if tok == "-ss"]
            self.assertEqual(len(ss_indices), 3)

            fc = cmd2[cmd2.index("-filter_complex") + 1]
            self.assertIn("crop=w=464:h=288:x=8:y=38", fc)
            self.assertIn("split=2[vtop][vbot]", fc)
            self.assertIn("fps=60", fc)
            self.assertIn("fontsdir=", fc)
            self.assertIn("amix=inputs=2:duration=shortest:normalize=0:dropout_transition=0", fc)
            self.assertIn("volume=-9.00dB", fc)
            self.assertIn("linear=true", fc)
            ln_pos = fc.index("loudnorm=")
            rs_pos = fc.index("aresample=48000")
            af_pos = fc.index("afade=t=in")
            self.assertLess(ln_pos, rs_pos)
            self.assertLess(rs_pos, af_pos)

            self.assertIsNotNone(clip.audio_stats)
            self.assertEqual(clip.audio_stats.input_lufs, -18.4)
            self.assertIsNotNone(clip.audio_stats.applied_gain_db)

    def test_silent_clip_guard_skips_pass2_loudnorm_without_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            renderer = CaptionRenderer(cfg)
            src = tmp_dir / "vod.mp4"
            ass = tmp_dir / "c1.ass"
            out = tmp_dir / "c1.mp4"
            src.write_bytes(b"stub")
            ass.write_text("[Script Info]\n", encoding="utf-8")
            clip = ClipSpec(
                clip_id="c1",
                start_sec=0.0,
                end_sec=30.0,
                title="Silent",
                subtitles_path=ass,
            )

            inf_json = json.dumps(
                {
                    "input_i": "-inf",
                    "input_tp": "-inf",
                    "input_lra": "0.00",
                    "input_thresh": "-inf",
                    "target_offset": "inf",
                }
            )
            recorded: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                recorded.append(cmd)
                return subprocess.CompletedProcess([], 0, stdout="", stderr=inf_json)

            with (
                patch.object(renderer, "_resolve_ffmpeg", return_value="ffmpeg"),
                patch("assembly.captions.subprocess.run", side_effect=fake_run),
            ):
                renderer.render_clip(clip, src, out)

            self.assertEqual(len(recorded), 2)
            self.assertIsNone(clip.audio_stats)
            fc2 = recorded[1][recorded[1].index("-filter_complex") + 1]
            self.assertNotIn("loudnorm=", fc2)


class TestNleExportersCheckpoint1B(unittest.TestCase):
    def test_kdenlive_shotcut_timeline_ass_absolute_paths_crop_and_volume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            src = tmp_dir / "vod.mp4"
            voc = tmp_dir / "vocals.wav"
            acc = tmp_dir / "no_vocals.wav"
            src.write_bytes(b"mp4")
            voc.write_bytes(b"wav")
            acc.write_bytes(b"wav")

            ass1 = tmp_dir / "c1.ass"
            ass2 = tmp_dir / "c2.ass"
            for ass_p, alignment, text in ((ass1, 8, "First"), (ass2, 2, "Second")):
                f = pysubs2.SSAFile()
                f.info["PlayResX"] = "1080"
                f.info["PlayResY"] = "1920"
                f.styles["Speaker_SPEAKER_00"] = pysubs2.SSAStyle(alignment=alignment)
                f.append(pysubs2.SSAEvent(start=100, end=1200, text=text, style="Speaker_SPEAKER_00"))
                f.save(str(ass_p), encoding="utf-8")

            c1 = ClipSpec(
                clip_id="clip_001",
                start_sec=10.0,
                end_sec=40.0,
                title="One",
                crop_mode="split_facecam_gameplay",
                subtitles_path=ass1,
                audio_stats=ClipAudioStats(input_lufs=-18.0, input_true_peak_dbtp=-2.0, applied_gain_db=4.0),
            )
            c2 = ClipSpec(
                clip_id="clip_002",
                start_sec=50.0,
                end_sec=80.0,
                title="Two",
                crop_mode="vertical_9_16",
                subtitles_path=ass2,
                audio_stats=ClipAudioStats(input_lufs=-16.0, input_true_peak_dbtp=-1.8, applied_gain_db=2.0),
            )
            manifest = JobManifest(
                job_id="nle_job",
                source_path=src,
                vocals_path=voc,
                accompaniment_path=acc,
                clips=[c1, c2],
            )
            t1 = _make_split_tracking("clip_001", 10.0, 40.0)
            t2 = ClipTracking(
                clip_id="clip_002",
                start_sec=50.0,
                end_sec=80.0,
                crop_mode="vertical_9_16",
                has_corner_webcam=False,
                layout_segments=[
                    LayoutSegment(
                        start_sec=50.0,
                        end_sec=80.0,
                        crop_mode="vertical_9_16",
                        primary_crop=CropBox(x=600, y=0, width=608, height=1080),
                    )
                ],
                frames=[],
            )
            tracking = TrackingDocument(
                source_path=src,
                frame_width=1920,
                frame_height=1080,
                fps=30.0,
                clips=[t1, t2],
            )

            exports = ProjectExporter(cfg).export_all(manifest, tracking=tracking)
            self.assertIn("kdenlive", exports)
            self.assertIn("shotcut", exports)

            tl_ass = exports["kdenlive"].parent / "nle_job_timeline.ass"
            self.assertTrue(tl_ass.is_file())
            tl_subs = pysubs2.load(str(tl_ass), encoding="utf-8")
            self.assertEqual(len(tl_subs.events), 2)
            self.assertEqual(tl_subs.events[0].start, 100)
            self.assertGreaterEqual(tl_subs.events[1].start, 30_000)

            k_root = ET.fromstring(exports["kdenlive"].read_text(encoding="utf-8"))
            self.assertEqual(k_root.attrib["root"], "")
            k_text = exports["kdenlive"].read_text(encoding="utf-8")
            self.assertIn(tl_ass.resolve().as_posix(), k_text)
            self.assertNotIn("\\:", k_text)
            self.assertIn("qtblend", k_text)
            self.assertIn("4.00dB", k_text)

            s_root = ET.fromstring(exports["shotcut"].read_text(encoding="utf-8"))
            self.assertEqual(s_root.attrib["root"], "")
            pl0 = s_root.find("./playlist[@id='playlist0']")
            first_entry = pl0.find("./entry")
            self.assertEqual(first_entry.attrib["in"], "00:00:10.000")
            self.assertEqual(first_entry.attrib["out"], "00:00:39.967")
            s_text = exports["shotcut"].read_text(encoding="utf-8")
            self.assertIn("affine", s_text)
            self.assertIn("-5.00dB", s_text)


if __name__ == "__main__":
    unittest.main()
