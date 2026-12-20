"""End-to-end real-FFmpeg and pipeline regression tests for OmniClips Studio."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import yaml

from assembly.captions import CaptionRenderer
from assembly.compilation_renderer import CompilationRenderer
from assembly.slicer import VideoSlicer
from post.project_exporters import (
    build_kdenlive_xml,
    build_shotcut_xml,
    build_timeline_subtitles,
)
from post.publish_checker import PublishChecker
from post.scoreboard import ScoreboardManager
from schemas import (
    AppConfig,
    ClipSpec,
    ClipTracking,
    CompilationSegment,
    CompilationSpec,
    CropBox,
    EditSegment,
    FrameTracking,
    JobManifest,
    JobStatus,
    PathsConfig,
    SplitScreenLayout,
    TranscriptDocument,
    TranscriptSegment,
    WordTimestamp,
)
from vision.tracker import VisionTracker


def _synth_mp4(
    out_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    duration_sec: float = 4.0,
    with_audio: bool = True,
    sine_freq: int = 440,
) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise unittest.SkipTest("ffmpeg not installed on PATH")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size={width}x{height}:rate={fps}:duration={duration_sec}",
    ]
    if with_audio:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={sine_freq}:sample_rate=48000:duration={duration_sec}",
            ]
        )
    cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.append("-an")
    cmd.append(str(out_path))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed synthesizing fixture {out_path}: {proc.stderr[-600:]}")
    return out_path


def _make_cfg(root: Path) -> AppConfig:
    repo_root = Path(__file__).resolve().parent.parent
    raw = yaml.safe_load((repo_root / "config.yaml").read_text(encoding="utf-8"))
    data_dir = root / "data"
    raw["paths"]["data_dir"] = str(data_dir)
    raw["paths"]["raw_dir"] = str(data_dir / "raw")
    raw["paths"]["work_dir"] = str(data_dir / "work")
    raw["paths"]["exports_dir"] = str(data_dir / "exports")
    raw["paths"]["vendor_dir"] = str(root / "vendor")
    raw["paths"]["ytdlp_archive"] = str(data_dir / "raw" / "archive.txt")
    raw["paths"]["ytdlp_cookies"] = str(root / "cookies.txt")
    raw["audio"]["vocab_overrides_path"] = str(root / "vocab_overrides.json")
    raw["scoreboard"]["csv_path"] = str(data_dir / "scoreboard.csv")
    return AppConfig.model_validate(raw)


def _sample_transcript(duration_sec: float = 4.0) -> TranscriptDocument:
    words = [
        WordTimestamp(word="Watch", start=0.2, end=0.7),
        WordTimestamp(word="this", start=0.7, end=1.2),
        WordTimestamp(word="insane", start=1.2, end=1.9),
        WordTimestamp(word="clutch", start=1.9, end=2.6),
        WordTimestamp(word="play", start=2.6, end=min(3.5, duration_sec)),
    ]
    return TranscriptDocument(
        backend="whisper_stable",
        audio_path=Path("audio.wav"),
        language="en",
        segments=[
            TranscriptSegment(
                segment_id=0,
                start=0.2,
                end=words[-1].end,
                text="Watch this insane clutch play",
                speaker="SPEAKER_00",
                words=words,
            )
        ],
    )


class TestE2EMediaAndPipeline(unittest.TestCase):
    def test_ass_special_chars_path_and_all_five_crop_modes_plus_tall_blurred_bg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            renderer = CaptionRenderer(cfg)
            src_16_9 = _synth_mp4(root / "O'Brien (part=1)" / "vod_16_9.mp4", width=1280, height=720, duration_sec=3.0)
            src_tall = _synth_mp4(root / "vod_tall.mp4", width=720, height=1600, duration_sec=3.0)
            transcript = _sample_transcript(3.0)

            special_ass = root / "O'Brien's" / "a=b,c" / "clip.ass"
            clip = ClipSpec(
                clip_id="c_blur",
                title="Special path blur",
                hook_text="WAIT FOR IT",
                start_sec=0.0,
                end_sec=2.5,
                crop_mode="blurred_bg",
            )
            renderer.generate_clip_subtitles(clip, transcript, special_ass)
            clip.subtitles_path = special_ass
            out_blur = root / "out_blur.mp4"
            renderer.render_clip(
                clip,
                src_16_9,
                out_blur,
                source_fps=30.0,
                source_width=1280,
                source_height=720,
                use_single_pass=True,
            )
            meta = VideoSlicer(cfg).inspect_media(out_blur)
            self.assertEqual((meta.width, meta.height), (1080, 1920))

            # Tall portrait blurred_bg (> 9:16) must not fail overlay/scale
            tall_clip = ClipSpec(
                clip_id="c_tall",
                title="Tall blur",
                start_sec=0.0,
                end_sec=2.5,
                crop_mode="blurred_bg",
            )
            tall_ass = root / "tall.ass"
            renderer.generate_clip_subtitles(tall_clip, transcript, tall_ass)
            tall_clip.subtitles_path = tall_ass
            out_tall = root / "out_tall.mp4"
            renderer.render_clip(
                tall_clip,
                src_tall,
                out_tall,
                source_fps=30.0,
                source_width=720,
                source_height=1600,
                use_single_pass=True,
            )
            tall_meta = VideoSlicer(cfg).inspect_media(out_tall)
            self.assertEqual((tall_meta.width, tall_meta.height), (1080, 1920))

            # Remaining 4 crop modes render cleanly to 1080x1920
            tracking = ClipTracking(
                clip_id="c_modes",
                crop_mode="split_facecam_gameplay",
                start_sec=0.0,
                end_sec=2.5,
                frames=[
                    FrameTracking(
                        frame_index=0,
                        timestamp_sec=0.0,
                        crop_mode="split_facecam_gameplay",
                        primary_crop=CropBox(x=240, y=0, width=404, height=720),
                        split_layout=SplitScreenLayout(
                            facecam_crop=CropBox(x=0, y=0, width=320, height=240),
                            gameplay_crop=CropBox(x=300, y=0, width=600, height=720),
                            facecam_ratio=0.35,
                            facecam_corner="top_left",
                        ),
                    )
                ],
            )
            for mode in ("vertical_9_16", "facecam_punchin", "fullscreen", "split_facecam_gameplay"):
                m_clip = ClipSpec(
                    clip_id=f"m_{mode}",
                    title=mode,
                    start_sec=0.0,
                    end_sec=2.5,
                    crop_mode=mode,
                )
                ass_p = root / f"{mode}.ass"
                renderer.generate_clip_subtitles(m_clip, transcript, ass_p)
                m_clip.subtitles_path = ass_p
                out_p = root / f"{mode}.mp4"
                renderer.render_clip(
                    m_clip,
                    src_16_9,
                    out_p,
                    clip_tracking=tracking,
                    source_fps=30.0,
                    source_width=1280,
                    source_height=720,
                    use_single_pass=True,
                )
                m_meta = VideoSlicer(cfg).inspect_media(out_p)
                self.assertEqual((m_meta.width, m_meta.height), (1080, 1920))

    def test_video_only_compilation_synthesizes_anullsrc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            silent_src = _synth_mp4(root / "silent.mp4", width=1280, height=720, duration_sec=2.5, with_audio=False)
            comp = CompilationSpec(
                compilation_id="comp_silent",
                mode="thematic_compilation",
                title="Silent Montage",
                segments=[
                    CompilationSegment(
                        segment_id="seg_1",
                        clip_source_path=silent_src,
                        start_sec=0.0,
                        end_sec=2.0,
                        chapter_label="Part 1",
                    )
                ],
            )
            manifest = JobManifest(
                job_id="comp_job",
                source_path=silent_src,
                clips=[],
            )
            comp_renderer = CompilationRenderer(cfg)
            out_mp4 = root / "comp_out.mp4"
            comp_renderer.render_compilation(
                manifest,
                comp,
                output_mp4=out_mp4,
                crop_mode_override="fullscreen",
            )
            meta = VideoSlicer(cfg).inspect_media(out_mp4)
            self.assertEqual((meta.width, meta.height), (1080, 1920))
            self.assertIsNotNone(meta.audio_codec)

    def test_multi_res_tracking_does_not_emit_oob_crop_boxes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            tracker = VisionTracker(cfg)
            src_1080 = _synth_mp4(root / "src_1080.mp4", width=1920, height=1080, duration_sec=1.5)
            src_720 = _synth_mp4(root / "src_720.mp4", width=1280, height=720, duration_sec=1.5)
            clips = [
                ClipSpec(
                    clip_id="c1080",
                    title="1080",
                    start_sec=0.0,
                    end_sec=1.2,
                    crop_mode="split_facecam_gameplay",
                    clip_source_path=src_1080,
                ),
                ClipSpec(
                    clip_id="c720",
                    title="720",
                    start_sec=0.0,
                    end_sec=1.2,
                    crop_mode="split_facecam_gameplay",
                    clip_source_path=src_720,
                ),
            ]
            manifest = JobManifest(job_id="multi_res", source_path=src_1080, clips=clips)
            doc = tracker.track(manifest)
            self.assertEqual(len(doc.clips), 2)
            for ct in doc.clips:
                for fr in ct.frames:
                    if fr.split_layout is not None:
                        fc = fr.split_layout.facecam_crop
                        gp = fr.split_layout.gameplay_crop
                        self.assertLessEqual(fc.x + fc.width, ct.source_width)
                        self.assertLessEqual(fc.y + fc.height, ct.source_height)
                        self.assertLessEqual(gp.x + gp.width, ct.source_width)
                        self.assertLessEqual(gp.y + gp.height, ct.source_height)

    def test_single_pass_false_audio_stem_preseek_subtraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            cfg.assembly.slicing.use_intermediate_raw_slice = True
            renderer = CaptionRenderer(cfg)
            clip = ClipSpec(
                clip_id="c_stem",
                title="Stem sync",
                start_sec=60.0,
                end_sec=75.0,
                crop_mode="fullscreen",
            )
            cmd = renderer.build_render_command(
                root / "raw_slice.mp4",
                root / "clip.ass",
                root / "out.mp4",
                clip,
                audio_override=root / "vocals.wav",
                trim_lead_sec=1.5,
                audio_start_time_sec=58.5,
                use_single_pass=False,
                dry_run=True,
            )
            fc = cmd[cmd.index("-filter_complex") + 1]
            self.assertIn("atrim=start=1.500:end=16.500", fc)

    def test_publish_checker_loudness_and_edit_segments_banned_phrases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            cfg.publish.rules.banned_phrases = ["forbidden_slur"]
            checker = PublishChecker(cfg)
            clip = ClipSpec(
                clip_id="c_pub",
                title="Clean title",
                hook_text="INSANE PLAY",
                hook_score=95.0,
                dead_air_ratio=0.02,
                start_sec=0.0,
                end_sec=20.0,
                crop_mode="blurred_bg",
                edit_segments=[EditSegment(start_sec=0.0, end_sec=12.0)],
            )
            from schemas import ClipAudioStats

            target_tp = float(cfg.assembly.audio.true_peak_dbtp)
            clip.audio_stats = ClipAudioStats(
                input_lufs=-24.0,
                input_true_peak_dbtp=-2.5,
                input_lra_lu=6.0,
                applied_gain_db=round(target_tp - (-2.5), 2),
            )
            words = [
                WordTimestamp(word="Clean", start=0.5, end=2.0),
                WordTimestamp(word="exciting", start=2.5, end=5.0),
                WordTimestamp(word="play", start=5.5, end=11.0),
                WordTimestamp(word="forbidden_slur", start=14.0, end=18.0),
            ]
            manifest = JobManifest(
                job_id="pub_job",
                source_path=root / "raw.mp4",
                creator_name="Streamer",
                clips=[clip],
            )
            res = checker.evaluate_clip(clip, manifest, transcript_words=words)
            self.assertEqual(res.tier, "A", str(res.model_dump()))

    def test_nle_exporters_preserve_hook_layer_and_explicit_fps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            clip = ClipSpec(
                clip_id="c_nle",
                title="Hook Clip",
                hook_text="BIG PLAY",
                start_sec=0.0,
                end_sec=4.0,
                crop_mode="split_facecam_gameplay",
            )
            transcript = _sample_transcript(5.0)
            clip_ass = root / "c_nle.ass"
            CaptionRenderer(cfg).generate_clip_subtitles(clip, transcript, clip_ass)
            clip.subtitles_path = clip_ass

            manifest = JobManifest(
                job_id="nle_job",
                status=JobStatus.COMPLETED,
                source_path=root / "raw.mp4",
                clips=[clip],
            )
            ass_path = root / "timeline.ass"
            build_timeline_subtitles(manifest, ass_path)
            import pysubs2

            subs = pysubs2.load(str(ass_path))
            layers = {ev.layer for ev in subs.events}
            self.assertIn(1, layers)
            self.assertIn(0, layers)

            kdenlive = build_kdenlive_xml(manifest, fps=60.0)
            shotcut = build_shotcut_xml(manifest, fps=60.0)
            self.assertIn('frame_rate_num="60"', kdenlive)
            self.assertIn('frame_rate_num="60"', shotcut)

    def test_scoreboard_utf8_bom_and_concurrent_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            csv_path = Path(cfg.scoreboard.csv_path)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            # Simulate Excel UTF-8 BOM CSV
            csv_path.write_text(
                "\ufeffclip_uid,job_id,clip_id,crop_mode,duration_sec,publish_tier,hook_text,platform,post_url,posted_at,views_24h,views_72h,avg_watch_pct,likes,notes\n"
                "j1:c1,j1,c1,blurred_bg,22.5,A,Hook,tiktok,,,1200,3400,65.5,99,initial\n",
                encoding="utf-8",
            )
            mgr = ScoreboardManager(cfg)
            entries = mgr.load_entries()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].clip_uid, "j1:c1")
            self.assertEqual(entries[0].views_24h, 1200)

            errors: list[Exception] = []

            def worker(idx: int) -> None:
                try:
                    c = ClipSpec(clip_id=f"c_{idx}", title=f"T{idx}", start_sec=0.0, end_sec=15.0)
                    m = JobManifest(job_id=f"job_{idx}", source_path=root / "raw.mp4", clips=[c])
                    mgr.log_job(m)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            final_entries = mgr.load_entries()
            self.assertEqual(len(final_entries), 7)


if __name__ == "__main__":
    unittest.main()
