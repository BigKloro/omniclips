"""Unit tests for RFC-004 Checkpoint 4A: schemas, config, HookTitle overlay, blurred_bg, and CLI overrides."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pysubs2
import yaml
from pydantic import ValidationError

import orchestrator
from assembly.captions import (
    CaptionRenderer,
    extract_local_hook_phrase,
    format_hook_title_ass_text,
    resolve_hook_text,
    wrap_hook_title_lines,
)
from orchestrator import OmniClipsOrchestrator, load_config
from schemas import (
    AppConfig,
    CampaignRulesConfig,
    ClipSpec,
    ClipTracking,
    CropBox,
    DiscoveryCandidate,
    DiscoveryConfig,
    EditSegment,
    FrameTracking,
    HookOverlayConfig,
    JobManifest,
    LayoutSegment,
    MultilangConfig,
    PublishCheckReport,
    PublishConfig,
    ScoreboardConfig,
    ScoreboardEntry,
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
    split_layout = SplitScreenLayout(
        facecam_crop=CropBox(x=8, y=38, width=464, height=288),
        gameplay_crop=CropBox(x=520, y=0, width=934, height=1080),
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
                split_layout=split_layout,
                primary_crop=CropBox(x=520, y=0, width=608, height=1080),
            )
        ],
        frames=[
            FrameTracking(
                frame_index=0,
                timestamp_sec=start_sec,
                crop_mode="split_facecam_gameplay",
                primary_crop=CropBox(x=520, y=0, width=608, height=1080),
                split_layout=split_layout,
                scene_cut=False,
            )
        ],
    )


def _sample_transcript(tmp_dir: Path) -> TranscriptDocument:
    words = [
        WordTimestamp(word="Wait", start=10.05, end=10.25, speaker="SPEAKER_00"),
        WordTimestamp(word="watch", start=10.28, end=10.55, speaker="SPEAKER_00"),
        WordTimestamp(word="this", start=10.58, end=10.80, speaker="SPEAKER_00"),
        WordTimestamp(word="insane", start=10.82, end=11.15, speaker="SPEAKER_00"),
        WordTimestamp(word="clutch!", start=11.18, end=11.60, speaker="SPEAKER_00"),
        WordTimestamp(word="No", start=11.80, end=11.95, speaker="SPEAKER_00"),
        WordTimestamp(word="way", start=11.98, end=12.25, speaker="SPEAKER_00"),
        WordTimestamp(word="bro.", start=12.28, end=12.70, speaker="SPEAKER_00"),
    ]
    doc = TranscriptDocument.from_segments(
        backend="whisper_stable",
        audio_path=tmp_dir / "vocals.wav",
        segments=[],
        language="en",
    )
    doc.words = words
    return doc


class TestRfc004SchemasAndConfig(unittest.TestCase):
    def test_backward_compatible_config_without_rfc004_blocks_and_strict_forbid(self) -> None:
        raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
        raw.pop("publish", None)
        raw.pop("discovery", None)
        raw.pop("scoreboard", None)
        raw["assembly"]["captions"].pop("blurred_bg_sigma", None)
        raw["assembly"]["captions"].pop("hook_overlay", None)
        raw["assembly"]["captions"].pop("multilang", None)

        cfg = AppConfig.model_validate(raw)
        self.assertEqual(cfg.assembly.captions.blurred_bg_sigma, 24.0)
        self.assertEqual(cfg.assembly.captions.hook_overlay, HookOverlayConfig())
        self.assertEqual(cfg.assembly.captions.multilang, MultilangConfig())
        self.assertEqual(cfg.publish, PublishConfig())
        self.assertEqual(cfg.discovery, DiscoveryConfig())
        self.assertEqual(cfg.scoreboard, ScoreboardConfig())

        raw_bad = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
        raw_bad["publish"]["unknown_key"] = 123
        with self.assertRaises(ValidationError):
            AppConfig.model_validate(raw_bad)

    def test_repo_config_loads_with_exact_rfc004_defaults_and_bounds(self) -> None:
        cfg = load_config(PROJECT_ROOT / "config.yaml")
        cap = cfg.assembly.captions
        self.assertEqual(cap.blurred_bg_sigma, 24.0)
        self.assertTrue(cap.hook_overlay.enabled)
        self.assertEqual(cap.hook_overlay.duration_sec, 3.0)
        self.assertFalse(cap.hook_overlay.auto_generate_local)
        self.assertIsNone(cap.hook_overlay.font_name)
        self.assertEqual(cap.hook_overlay.font_size, 62.0)
        self.assertEqual(cap.hook_overlay.box_style, "pill")
        self.assertEqual(cap.hook_overlay.max_chars_per_line, 22)
        self.assertEqual(cap.hook_overlay.max_lines, 2)
        self.assertEqual(cap.hook_overlay.fullscreen_margin_v, 300)
        self.assertEqual(cap.hook_overlay.seam_gap_px, 24)
        self.assertEqual(cap.hook_overlay.fade_in_ms, 120)
        self.assertEqual(cap.hook_overlay.fade_out_ms, 180)
        self.assertFalse(cap.multilang.enabled)
        self.assertEqual(cap.multilang.backend, "local_glossary")
        self.assertEqual(cap.multilang.target_languages, [])
        self.assertFalse(cap.multilang.render_translated_videos)

        self.assertTrue(cfg.publish.enabled)
        self.assertEqual(cfg.publish.min_publish_score, 55.0)
        self.assertEqual(cfg.publish.tier_a_score, 75.0)
        self.assertEqual(cfg.publish.max_dead_air_ratio, 0.20)
        self.assertFalse(cfg.publish.skip_render_below_min_score)
        self.assertEqual(cfg.publish.rules.name, "default")
        self.assertIn("free download", cfg.publish.rules.banned_phrases)
        self.assertEqual(cfg.discovery.default_hours, 24)
        self.assertEqual(cfg.discovery.fetch_limit, 30)
        self.assertEqual(cfg.discovery.top_results, 10)
        self.assertEqual(cfg.scoreboard.csv_path, "./data/scoreboard.csv")

        with self.assertRaises(ValidationError):
            AppConfig.model_validate({
                **cfg.model_dump(),
                "assembly": {
                    **cfg.assembly.model_dump(),
                    "captions": {**cap.model_dump(), "blurred_bg_sigma": 3.5},
                },
            })
        with self.assertRaises(ValidationError):
            AppConfig.model_validate({
                **cfg.model_dump(),
                "assembly": {
                    **cfg.assembly.model_dump(),
                    "captions": {**cap.model_dump(), "blurred_bg_sigma": 65.0},
                },
            })
        with self.assertRaises(ValidationError):
            CampaignRulesConfig(min_duration_sec=30.0, max_duration_sec=10.0)
        with self.assertRaises(ValidationError):
            PublishConfig(min_publish_score=80.0, tier_a_score=70.0)

    def test_legacy_manifest_compat_and_rfc004_runtime_models_roundtrip(self) -> None:
        legacy_json = json.dumps(
            {
                "job_id": "legacy_01",
                "source_path": "data/raw/vod.mp4",
                "clips": [
                    {
                        "clip_id": "clip_001",
                        "start_sec": 10.0,
                        "end_sec": 42.0,
                        "title": "Legacy Clip",
                        "crop_mode": "split_facecam_gameplay",
                    }
                ],
            }
        )
        legacy = JobManifest.model_validate_json(legacy_json)
        self.assertIsNone(legacy.creator_name)
        self.assertIsNone(legacy.publish_report_path)
        self.assertIsNone(legacy.discovery_candidate)
        self.assertIsNone(legacy.clips[0].hook_text)
        self.assertIsNone(legacy.clips[0].publish_tier)
        self.assertIsNone(legacy.clips[0].publish_ready)
        self.assertIsNone(legacy.clips[0].publish_check)
        self.assertEqual(legacy.clips[0].multilang_subtitles, {})

        report = PublishCheckReport(
            passed=True,
            tier="A",
            score=84.5,
            dead_air_ratio=0.05,
            credit_line="Credit: TestStreamer",
            suggested_caption="Watch this! Credit: TestStreamer",
            checked_duration_sec=32.0,
        )
        cand = DiscoveryCandidate(
            video_id="abc123",
            title="Huge Update VOD",
            url="https://www.youtube.com/watch?v=abc123",
            channel="TestStreamer",
            mode="vod",
            duration_sec=7200.0,
            view_count=50000,
            views_per_hour=5000.0,
            age_hours=10.0,
        )
        entry = ScoreboardEntry(
            clip_uid="job_4a:clip_001",
            job_id="job_4a",
            clip_id="clip_001",
            creator="TestStreamer",
            hook_text="Wait for the ending",
            crop_mode="blurred_bg",
            duration_sec=32.0,
            publish_tier="A",
            publish_ready=True,
            views_24h=4200,
        )
        self.assertEqual(entry.crop_mode, "blurred_bg")

        clip = ClipSpec(
            clip_id="clip_001",
            start_sec=10.0,
            end_sec=42.0,
            title="Blurred Clip",
            crop_mode="blurred_bg",
            hook_text="Wait for the ending",
            publish_tier="A",
            publish_ready=True,
            publish_check=report,
            multilang_subtitles={"es": "data/work/job_4a/captions/clip_001.es.ass"},
        )
        manifest = JobManifest(
            job_id="job_4a",
            source_path=Path("data/raw/vod.mp4"),
            clips=[clip],
            creator_name="TestStreamer",
            publish_report_path="data/exports/job_4a/publish_report.json",
            discovery_candidate=cand,
        )
        reloaded = JobManifest.model_validate_json(manifest.model_dump_json())
        self.assertEqual(reloaded.creator_name, "TestStreamer")
        self.assertEqual(reloaded.discovery_candidate.video_id, "abc123")
        self.assertEqual(reloaded.clips[0].crop_mode, "blurred_bg")
        self.assertEqual(reloaded.clips[0].publish_check.tier, "A")
        self.assertEqual(reloaded.clips[0].multilang_subtitles["es"], "data/work/job_4a/captions/clip_001.es.ass")


class TestHookTitleOverlay(unittest.TestCase):
    def test_wrap_format_and_local_phrase_extraction(self) -> None:
        wrapped = wrap_hook_title_lines(
            "This insane getaway nearly failed at the final second",
            max_chars_per_line=22,
            max_lines=2,
        )
        self.assertEqual(len(wrapped), 2)
        self.assertTrue(all(len(line) <= 22 for line in wrapped))

        long_word = wrap_hook_title_lines("Supercalifragilisticexpialidocious", max_chars_per_line=22, max_lines=2)
        self.assertEqual(long_word, ["Supercalifragilisticex"])

        formatted = format_hook_title_ass_text(wrapped, fade_in_ms=120, fade_out_ms=180)
        self.assertTrue(formatted.startswith(r"{\fad(120,180)}"))
        self.assertIn(r"\N", formatted)

        words = [
            WordTimestamp(word="Wait", start=0.1, end=0.3),
            WordTimestamp(word="for", start=0.32, end=0.45),
            WordTimestamp(word="the", start=0.48, end=0.60),
            WordTimestamp(word="ending!", start=0.62, end=1.0),
            WordTimestamp(word="Extra", start=1.2, end=1.5),
        ]
        self.assertEqual(extract_local_hook_phrase(words, "Fallback Title"), "Wait for the ending!")
        self.assertEqual(extract_local_hook_phrase([], "Fallback Title Here"), "Fallback Title Here")

        clip = ClipSpec(
            clip_id="c1",
            start_sec=0.0,
            end_sec=10.0,
            title="Title",
            hook_text="Clip Hook",
        )
        cfg_on = HookOverlayConfig(enabled=True, auto_generate_local=True)
        self.assertEqual(resolve_hook_text(clip, cfg_on, explicit_override="CLI Hook", opening_words=words), "CLI Hook")
        self.assertEqual(resolve_hook_text(clip, cfg_on, opening_words=words), "Clip Hook")

        clip_no_hook = ClipSpec(clip_id="c2", start_sec=0.0, end_sec=10.0, title="Title")
        self.assertEqual(resolve_hook_text(clip_no_hook, cfg_on, opening_words=words), "Wait for the ending!")
        self.assertIsNone(resolve_hook_text(clip_no_hook, HookOverlayConfig(enabled=True, auto_generate_local=False), opening_words=words))
        self.assertIsNone(resolve_hook_text(clip, HookOverlayConfig(enabled=False), explicit_override="CLI Hook", opening_words=words))

    def test_hook_title_layer1_split_non_collision_and_dialogue_zero_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            renderer = CaptionRenderer(cfg)
            transcript = _sample_transcript(tmp_dir)

            clip = ClipSpec(
                clip_id="c_split",
                start_sec=10.0,
                end_sec=20.0,
                title="Split Clutch",
                crop_mode="split_facecam_gameplay",
                hook_text="Wait until the final second of this clutch",
            )
            tracking = _make_split_tracking("c_split", 10.0, 20.0)
            ass_path = tmp_dir / "split_hook.ass"
            renderer.generate_clip_subtitles(clip, transcript, ass_path, clip_tracking=tracking)

            subs = pysubs2.load(str(ass_path), encoding="utf-8")
            self.assertEqual(subs.info["WrapStyle"], "0")
            self.assertIn("HookTitle", subs.styles)

            hook_style = subs.styles["HookTitle"]
            dialogue_style = subs.styles["Speaker_SPEAKER_00"]
            self.assertEqual(int(hook_style.alignment), 8)
            self.assertEqual(int(hook_style.borderstyle), 3)
            self.assertEqual(hook_style.marginl, 90)
            self.assertEqual(hook_style.marginr, 150)
            self.assertGreaterEqual(hook_style.marginv, 180)

            hook_events = [ev for ev in subs.events if ev.style == "HookTitle"]
            dialogue_events = [ev for ev in subs.events if ev.style != "HookTitle"]
            self.assertEqual(len(hook_events), 1)
            self.assertGreater(len(dialogue_events), 0)

            hook_ev = hook_events[0]
            self.assertEqual(hook_ev.layer, 1)
            self.assertEqual(hook_ev.start, 0)
            self.assertEqual(hook_ev.end, 3000)
            self.assertTrue(hook_ev.text.startswith(r"{\fad(120,180)}"))
            self.assertIn(r"\N", hook_ev.text)
            lines = hook_ev.text.split("}", 1)[1].split(r"\N")
            self.assertLessEqual(len(lines), 2)
            self.assertTrue(all(len(line) <= 22 for line in lines))

            est_height = renderer._estimate_hook_box_height(
                len(lines),
                cfg.assembly.captions.hook_overlay.font_size,
                cfg.assembly.captions.hook_overlay.box_style,
            )
            self.assertLessEqual(
                hook_style.marginv + est_height,
                dialogue_style.marginv - cfg.assembly.captions.hook_overlay.seam_gap_px,
            )

            for idx, ev in enumerate(dialogue_events):
                self.assertEqual(ev.layer, 0)
                self.assertGreater(ev.end, ev.start)
                if idx > 0:
                    self.assertLessEqual(dialogue_events[idx - 1].end, ev.start)

    def test_hook_title_fullscreen_blurred_bg_outline_clamping_and_omission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.assembly.captions.hook_overlay.box_style = "outline"
            cfg.assembly.captions.hook_overlay.duration_sec = 3.0
            renderer = CaptionRenderer(cfg)
            transcript = _sample_transcript(tmp_dir)

            short_clip = ClipSpec(
                clip_id="c_blur",
                start_sec=10.0,
                end_sec=11.8,
                title="Short Blurred",
                crop_mode="blurred_bg",
                hook_text="Huge play",
            )
            ass_blur = tmp_dir / "blur_hook.ass"
            renderer.generate_clip_subtitles(short_clip, transcript, ass_blur)
            subs_blur = pysubs2.load(str(ass_blur), encoding="utf-8")
            hook_style = subs_blur.styles["HookTitle"]
            dialogue_style = subs_blur.styles["Speaker_SPEAKER_00"]
            self.assertEqual(int(hook_style.alignment), 8)
            self.assertEqual(hook_style.marginv, 300)
            self.assertEqual(int(hook_style.borderstyle), 1)
            self.assertGreaterEqual(hook_style.outline, 8.0)
            self.assertGreaterEqual(hook_style.shadow, 4.0)
            self.assertEqual(int(dialogue_style.alignment), 2)
            self.assertEqual(dialogue_style.marginv, 480)
            hook_events = [ev for ev in subs_blur.events if ev.style == "HookTitle"]
            self.assertEqual(len(hook_events), 1)
            self.assertEqual(hook_events[0].start, 0)
            self.assertEqual(hook_events[0].end, 1800)

            cfg.assembly.captions.hook_overlay.enabled = False
            ass_off = tmp_dir / "disabled_hook.ass"
            CaptionRenderer(cfg).generate_clip_subtitles(short_clip, transcript, ass_off, hook_text="Forced")
            subs_off = pysubs2.load(str(ass_off), encoding="utf-8")
            self.assertNotIn("HookTitle", subs_off.styles)
            self.assertFalse(any(ev.style == "HookTitle" for ev in subs_off.events))


class TestBlurredBgRenderCommand(unittest.TestCase):
    def test_blurred_bg_filtergraph_preserves_copyts_cfr_ass_and_two_pass_loudnorm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            fonts_dir = tmp_dir / "fonts"
            fonts_dir.mkdir(parents=True, exist_ok=True)
            cfg.assembly.captions.fonts_dir = fonts_dir
            cfg.assembly.captions.blurred_bg_sigma = 30.0

            src = tmp_dir / "vod.mp4"
            voc = tmp_dir / "vocals.wav"
            acc = tmp_dir / "no_vocals.wav"
            ass = tmp_dir / "clip_blur.ass"
            out = tmp_dir / "clip_blur.mp4"

            clip = ClipSpec(
                clip_id="clip_blur",
                start_sec=20.0,
                end_sec=50.0,
                title="Wide Gameplay",
                crop_mode="blurred_bg",
                subtitles_path=ass,
            )
            tracking = _make_split_tracking("clip_blur", 20.0, 50.0)
            renderer = CaptionRenderer(cfg)
            loudnorm_stats = {
                "input_i": -17.5,
                "input_tp": -2.0,
                "input_lra": 6.0,
                "input_thresh": -28.0,
                "target_offset": -0.5,
            }
            cmd = renderer.build_render_command(
                src,
                ass,
                out,
                clip,
                clip_tracking=tracking,
                audio_override=voc,
                accompaniment_path=acc,
                source_fps=60.0,
                source_width=1920,
                loudnorm_stats=loudnorm_stats,
            )

            self.assertIn("-copyts", cmd)
            self.assertIn("-start_at_zero", cmd)
            self.assertEqual(cmd.count("-ss"), 3)

            fc = cmd[cmd.index("-filter_complex") + 1]
            self.assertIn("trim=start=20.000:end=50.000,setpts=PTS-STARTPTS,fps=60", fc)
            self.assertIn(",split=2[bg_in][fg_in];", fc)
            self.assertIn(
                "[bg_in]scale=1080:1920:force_original_aspect_ratio=increase,"
                "crop=1080:1920,gblur=sigma=30[bg];",
                fc,
            )
            self.assertIn(
                "[fg_in]scale=1080:-2:force_original_aspect_ratio=decrease[fg];",
                fc,
            )
            self.assertIn("[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,ass=", fc)
            self.assertIn("fontsdir=", fc)
            self.assertIn("amix=inputs=2:duration=shortest:normalize=0:dropout_transition=0", fc)
            self.assertIn("linear=true", fc)
            self.assertLess(fc.index("loudnorm="), fc.index("aresample=48000"))
            self.assertLess(fc.index("aresample=48000"), fc.index("afade=t=in"))

    def test_blurred_bg_supports_multi_segment_jump_cuts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            clip = ClipSpec(
                clip_id="clip_blur_jc",
                start_sec=10.0,
                end_sec=30.0,
                title="Jump Cut Blurred",
                crop_mode="blurred_bg",
                edit_segments=[
                    EditSegment(start_sec=10.0, end_sec=18.0),
                    EditSegment(start_sec=22.0, end_sec=30.0),
                ],
            )
            cmd = CaptionRenderer(cfg).build_render_command(
                tmp_dir / "vod.mp4",
                tmp_dir / "clip.ass",
                tmp_dir / "clip.mp4",
                clip,
                source_fps=30.0,
                source_width=1920,
            )
            fc = cmd[cmd.index("-filter_complex") + 1]
            self.assertIn("[bg_in0][fg_in0]", fc)
            self.assertIn("[bg_in1][fg_in1]", fc)
            self.assertIn("gblur=sigma=24[bg0]", fc)
            self.assertIn("gblur=sigma=24[bg1]", fc)
            self.assertIn("[vseg0][vseg1]concat=n=2:v=1:a=0,ass=", fc)


class TestCliOverrides(unittest.TestCase):
    def test_parser_and_dry_run_apply_hook_crop_mode_and_creator(self) -> None:
        parser = orchestrator.build_arg_parser()
        args = parser.parse_args(
            [
                "--source",
                "vod.mp4",
                "--hook",
                "Insane finish",
                "--crop-mode",
                "blurred_bg",
                "--creator",
                "ChannelOne",
                "--dry-run",
            ]
        )
        self.assertEqual(args.hook, "Insane finish")
        self.assertEqual(args.crop_mode, "blurred_bg")
        self.assertEqual(args.creator, "ChannelOne")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_path = tmp_dir / "config.yaml"
            raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
            raw["paths"]["data_dir"] = str(tmp_dir / "data")
            raw["paths"]["raw_dir"] = str(tmp_dir / "data" / "raw")
            raw["paths"]["work_dir"] = str(tmp_dir / "data" / "work")
            raw["paths"]["exports_dir"] = str(tmp_dir / "data" / "exports")
            raw["paths"]["vendor_dir"] = str(tmp_dir / "vendor")
            raw["paths"]["ytdlp_archive"] = str(tmp_dir / "data" / "raw" / "archive.txt")
            raw["paths"]["ytdlp_cookies"] = str(tmp_dir / "cookies.txt")
            cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

            manifest_path = tmp_dir / "manifest.json"
            manifest = JobManifest(
                job_id="cli_job",
                source_path=tmp_dir / "vod.mp4",
                clips=[
                    ClipSpec(
                        clip_id="clip_001",
                        start_sec=0.0,
                        end_sec=20.0,
                        title="Original",
                        crop_mode="split_facecam_gameplay",
                    )
                ],
            )
            manifest.save(manifest_path)

            captured: list[JobManifest] = []
            orig_run = OmniClipsOrchestrator.run

            def spy_run(self_orch, m, **kwargs):
                res = orig_run(self_orch, m, **kwargs)
                captured.append(res)
                return res

            with patch.object(OmniClipsOrchestrator, "run", autospec=True, side_effect=spy_run):
                rc = orchestrator.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--manifest",
                        str(manifest_path),
                        "--hook",
                        "Wait for it!",
                        "--crop-mode",
                        "blurred_bg",
                        "--creator",
                        "CreatorXYZ",
                        "--dry-run",
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(len(captured), 1)
            res = captured[0]
            self.assertEqual(res.creator_name, "CreatorXYZ")
            self.assertEqual(res.clips[0].hook_text, "Wait for it!")
            self.assertEqual(res.clips[0].crop_mode, "blurred_bg")

    def test_stage4_applies_hook_and_blurred_bg_override_over_split_tracking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            orch = OmniClipsOrchestrator(cfg)

            transcript = _sample_transcript(tmp_dir)
            transcript_path = tmp_dir / "transcript.json"
            transcript.save(transcript_path)

            tracking_path = tmp_dir / "tracking.json"
            TrackingDocument(
                source_path=tmp_dir / "vod.mp4",
                frame_width=1920,
                frame_height=1080,
                fps=30.0,
                clips=[_make_split_tracking("clip_001", 10.0, 20.0)],
            ).save(tracking_path)

            manifest = JobManifest(
                job_id="stage4_override",
                source_path=tmp_dir / "vod.mp4",
                transcript_path=transcript_path,
                tracking_data_path=tracking_path,
                clips=[
                    ClipSpec(
                        clip_id="clip_001",
                        start_sec=10.0,
                        end_sec=20.0,
                        title="Split Clip",
                        crop_mode="split_facecam_gameplay",
                    )
                ],
            )
            with patch.object(orch, "_executable_exists", return_value=False):
                orch.stage_4_subtitles_assembly(
                    manifest,
                    dry_run=False,
                    hook_text="Stage 4 Hook",
                    crop_mode="blurred_bg",
                )

            self.assertEqual(manifest.clips[0].hook_text, "Stage 4 Hook")
            self.assertEqual(manifest.clips[0].crop_mode, "blurred_bg")
            subs = pysubs2.load(str(manifest.clips[0].subtitles_path), encoding="utf-8")
            self.assertIn("HookTitle", subs.styles)
            self.assertEqual(int(subs.styles["HookTitle"].alignment), 8)
            self.assertEqual(subs.styles["HookTitle"].marginv, 300)
            self.assertEqual(int(subs.styles["Speaker_SPEAKER_00"].alignment), 2)
            self.assertEqual(subs.styles["Speaker_SPEAKER_00"].marginv, 480)


if __name__ == "__main__":
    unittest.main()
