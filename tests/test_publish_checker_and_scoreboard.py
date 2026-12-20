"""Unit tests for RFC-004 Checkpoint 4B: PublishChecker, pre-filtering, ScoreboardManager, and Web Bridge."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import av
import yaml
from fastapi.testclient import TestClient

import orchestrator
from orchestrator import OmniClipsOrchestrator
from post.publish_checker import (
    PublishChecker,
    format_publish_summary_table,
    inspect_rendered_clip_media,
    load_campaign_rules,
)
from post.scoreboard import (
    SCOREBOARD_COLUMNS,
    ScoreboardManager,
    format_scoreboard_report,
)
from schemas import (
    AppConfig,
    ClipAudioStats,
    ClipSpec,
    JobManifest,
    TranscriptDocument,
    WordTimestamp,
)
from vision.highlight_finder import apply_publish_pre_filter, should_skip_clip_render
from web.bridge import create_app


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


def _write_synthetic_mp4(
    path: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    duration_sec: float = 12.0,
    fps: int = 10,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_count = max(1, int(round(duration_sec * fps)))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, fps)
        frame = av.VideoFrame(width, height, "yuv420p")
        for idx in range(frame_count):
            frame.pts = idx
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return path


class TestPublishChecker(unittest.TestCase):
    def test_tier_a_b_skip_loudness_duration_aspect_and_banned_phrases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            checker = PublishChecker(cfg)

            good_mp4 = _write_synthetic_mp4(
                tmp_dir / "good.mp4",
                width=1080,
                height=1920,
                duration_sec=12.0,
                fps=10,
            )
            bad_aspect_mp4 = _write_synthetic_mp4(
                tmp_dir / "wide.mp4",
                width=1280,
                height=720,
                duration_sec=5.0,
                fps=10,
            )
            dur, w, h = inspect_rendered_clip_media(good_mp4)
            self.assertEqual((w, h), (1080, 1920))
            self.assertIsNotNone(dur)
            self.assertGreaterEqual(dur, 11.0)

            words = [
                WordTimestamp(word="Watch", start=10.1, end=10.4),
                WordTimestamp(word="this", start=10.5, end=10.8),
                WordTimestamp(word="botanical", start=10.9, end=11.2),
                WordTimestamp(word="clutch", start=11.3, end=11.7),
                WordTimestamp(word="Free", start=30.1, end=30.4),
                WordTimestamp(word="download", start=30.5, end=30.9),
            ]

            clip_a = ClipSpec(
                clip_id="clip_a",
                start_sec=10.0,
                end_sec=22.0,
                title="Tier A Play",
                virality_score=86.0,
                dead_air_ratio=0.08,
                hook_text="Wait until the ending!",
                rendered_path=good_mp4,
                audio_stats=ClipAudioStats(
                    input_lufs=-18.0,
                    input_true_peak_dbtp=-5.5,
                    applied_gain_db=4.0,
                ),
            )
            clip_b = ClipSpec(
                clip_id="clip_b",
                start_sec=15.0,
                end_sec=27.0,
                title="Tier B Play",
                virality_score=None,
                hook_score=64.0,
                dead_air_ratio=0.15,
                hook_text="Clean reaction",
            )
            clip_skip_score = ClipSpec(
                clip_id="clip_low",
                start_sec=40.0,
                end_sec=55.0,
                title="Weak Play",
                virality_score=48.0,
                dead_air_ratio=0.32,
            )
            clip_skip_rules = ClipSpec(
                clip_id="clip_bad",
                start_sec=30.0,
                end_sec=35.0,
                title="Violation Play",
                virality_score=91.0,
                dead_air_ratio=0.05,
                hook_text="Try this AFK  Bot trick",
                rendered_path=bad_aspect_mp4,
                audio_stats=ClipAudioStats(
                    input_lufs=-22.0,
                    input_true_peak_dbtp=-0.2,
                    applied_gain_db=0.0,
                ),
            )

            manifest = JobManifest(
                job_id="pub_job",
                source_path=tmp_dir / "vod.mp4",
                creator_name="StreamerOne",
                clips=[clip_a, clip_b, clip_skip_score, clip_skip_rules],
            )
            summary = checker.evaluate_job(manifest, transcript_words=words)

            self.assertEqual(summary["total_clips"], 4)
            self.assertEqual(summary["publish_ready_count"], 2)
            self.assertEqual(summary["tier_counts"], {"A": 1, "B": 1, "skip": 2})
            self.assertIsNotNone(manifest.publish_report_path)
            report_file = Path(manifest.publish_report_path)
            self.assertTrue(report_file.is_file())
            disk_payload = json.loads(report_file.read_text(encoding="utf-8"))
            self.assertEqual(disk_payload["tier_counts"], {"A": 1, "B": 1, "skip": 2})

            self.assertEqual(clip_a.publish_tier, "A")
            self.assertTrue(clip_a.publish_ready)
            self.assertEqual(clip_a.publish_check.violations, [])

            self.assertEqual(clip_b.publish_tier, "B")
            self.assertTrue(clip_b.publish_ready)
            self.assertEqual(clip_b.publish_check.score, 64.0)

            self.assertEqual(clip_skip_score.publish_tier, "skip")
            self.assertFalse(clip_skip_score.publish_ready)
            self.assertEqual(len(clip_skip_score.publish_check.violations), 2)

            self.assertEqual(clip_skip_rules.publish_tier, "skip")
            self.assertFalse(clip_skip_rules.publish_ready)
            joined = " | ".join(clip_skip_rules.publish_check.violations)
            self.assertIn("below min_duration_sec", joined)
            self.assertIn("1280x720", joined)
            self.assertIn("Loudness", joined)
            self.assertIn("True peak", joined)
            self.assertIn("free download", joined)
            self.assertIn("afk bot", joined)

            table = format_publish_summary_table(summary)
            self.assertIn("clip_a", table)
            self.assertIn("clip_bad", table)

    def test_credit_caption_pack_missing_creator_warning_and_campaign_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)

            yaml_rules = tmp_dir / "campaign.yaml"
            yaml_rules.write_text(
                yaml.safe_dump(
                    {
                        "rules": {
                            "name": "gta_launch_campaign",
                            "min_duration_sec": 10.0,
                            "max_duration_sec": 45.0,
                            "credit_template": "Credits: @{creator}",
                            "required_hashtags": ["GTA6", "#Shorts"],
                            "banned_phrases": ["spoilers"],
                        }
                    }
                ),
                encoding="utf-8",
            )
            json_rules = tmp_dir / "campaign.json"
            json_rules.write_text(
                json.dumps(
                    {
                        "name": "json_campaign",
                        "required_hashtags": ["Gaming"],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(load_campaign_rules(json_rules).name, "json_campaign")

            checker = PublishChecker(cfg, rules_override=yaml_rules)
            clip = ClipSpec(
                clip_id="clip_001",
                start_sec=0.0,
                end_sec=20.0,
                title="Big Moment",
                virality_score=80.0,
                hook_text="Wait for the twist!",
            )
            manifest_with_creator = JobManifest(
                job_id="camp_1",
                source_path=tmp_dir / "vod.mp4",
                creator_name="CreatorAlpha",
                clips=[clip],
            )
            rep1 = checker.evaluate_clip(clip, manifest_with_creator)
            self.assertTrue(rep1.passed)
            self.assertEqual(rep1.warnings, [])
            self.assertEqual(rep1.credit_line, "Credits: @CreatorAlpha")
            self.assertEqual(
                rep1.suggested_caption,
                "Wait for the twist!\nCredits: @CreatorAlpha\n#GTA6 #Shorts",
            )

            manifest_no_creator = JobManifest(
                job_id="camp_2",
                source_path=tmp_dir / "vod.mp4",
                creator_name=None,
                clips=[clip],
            )
            rep2 = checker.evaluate_clip(clip, manifest_no_creator)
            self.assertTrue(rep2.passed)
            self.assertEqual(rep2.credit_line, "")
            self.assertTrue(any("creator_name" in w for w in rep2.warnings))
            self.assertEqual(rep2.suggested_caption, "Wait for the twist!\n#GTA6 #Shorts")


class TestHighlightPreFilterAndOrchestrator(unittest.TestCase):
    def test_only_publish_ready_skips_rendering_weak_clips_while_keeping_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.publish.skip_render_below_min_score = True

            keep_clip = ClipSpec(
                clip_id="clip_keep",
                start_sec=1.0,
                end_sec=15.0,
                title="Strong",
                virality_score=82.0,
                dead_air_ratio=0.05,
            )
            skip_clip = ClipSpec(
                clip_id="clip_drop",
                start_sec=20.0,
                end_sec=35.0,
                title="Weak",
                virality_score=35.0,
                dead_air_ratio=0.10,
            )
            filtered = apply_publish_pre_filter([keep_clip, skip_clip], cfg.publish)
            self.assertEqual([c.clip_id for c in filtered], ["clip_keep"])
            self.assertFalse(should_skip_clip_render(keep_clip, cfg.publish))
            self.assertTrue(should_skip_clip_render(skip_clip, cfg.publish))
            self.assertEqual(skip_clip.publish_tier, "skip")
            self.assertIsNotNone(skip_clip.publish_check)

            transcript = TranscriptDocument.from_segments(
                backend="whisper_stable",
                audio_path=tmp_dir / "vocals.wav",
                segments=[],
            )
            transcript.words = [
                WordTimestamp(word="Strong", start=1.2, end=1.6),
                WordTimestamp(word="Weak", start=20.2, end=20.6),
            ]
            t_path = tmp_dir / "transcript.json"
            transcript.save(t_path)

            clip1 = keep_clip.model_copy(update={"publish_tier": None, "publish_ready": None, "publish_check": None})
            clip2 = skip_clip.model_copy(update={"publish_tier": None, "publish_ready": None, "publish_check": None})
            manifest = JobManifest(
                job_id="prefilter_job",
                source_path=tmp_dir / "vod.mp4",
                transcript_path=t_path,
                creator_name="CreatorOne",
                clips=[clip1, clip2],
            )
            orch = OmniClipsOrchestrator(cfg)
            rendered_ids: list[str] = []

            def fake_render(self_ren, clip, *args, **kwargs):
                rendered_ids.append(clip.clip_id)
                out_p = args[1]
                _write_synthetic_mp4(out_p, width=1080, height=1920, duration_sec=14.0, fps=5)
                clip.rendered_path = out_p
                return out_p

            with (
                patch.object(orch, "_executable_exists", return_value=True),
                patch("assembly.captions.CaptionRenderer.render_clip", autospec=True, side_effect=fake_render),
            ):
                orch.stage_4_subtitles_assembly(manifest, dry_run=False)
                orch.stage_5_enhance_export(manifest, dry_run=False)

            self.assertEqual(rendered_ids, ["clip_keep"])
            self.assertIsNotNone(clip1.rendered_path)
            self.assertIsNone(clip2.rendered_path)
            self.assertIsNone(clip2.subtitles_path)
            self.assertEqual(clip1.publish_tier, "A")
            self.assertEqual(clip2.publish_tier, "skip")
            self.assertEqual(len(manifest.exports["mp4"]), 1)

            entries = ScoreboardManager(cfg).load_entries()
            self.assertEqual(len(entries), 2)

    def test_cli_flags_and_scoreboard_subcommands(self) -> None:
        parser = orchestrator.build_arg_parser()
        args = parser.parse_args(
            [
                "--source",
                "vod.mp4",
                "--campaign",
                "rules.yaml",
                "--only-publish-ready",
                "--dry-run",
            ]
        )
        self.assertEqual(args.campaign, Path("rules.yaml"))
        self.assertTrue(args.only_publish_ready)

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

            manifest = JobManifest(
                job_id="sb_cli_job",
                source_path=tmp_dir / "vod.mp4",
                creator_name="ClipKing",
                clips=[
                    ClipSpec(
                        clip_id="clip_001",
                        start_sec=0.0,
                        end_sec=25.0,
                        title="CLI Test",
                        hook_text="Wait for the clutch",
                        crop_mode="blurred_bg",
                        publish_tier="A",
                        publish_ready=True,
                    )
                ],
            )
            manifest.save(tmp_dir / "data" / "work" / "sb_cli_job" / "manifest.json")

            rc_log = orchestrator.main(
                ["scoreboard", "log", "--config", str(cfg_path), "--job-id", "sb_cli_job"]
            )
            self.assertEqual(rc_log, 0)

            rc_upd = orchestrator.main(
                [
                    "scoreboard",
                    "update",
                    "--config",
                    str(cfg_path),
                    "--clip-uid",
                    "sb_cli_job:clip_001",
                    "--platform",
                    "tiktok",
                    "--posted-at",
                    "2026-11-20T12:00:00+00:00",
                    "--views-24h",
                    "4200",
                    "--views-72h",
                    "11800",
                    "--avg-watch-pct",
                    "74.5",
                    "--notes",
                    "seam hook worked",
                ]
            )
            self.assertEqual(rc_upd, 0)

            rc_rep = orchestrator.main(["scoreboard", "report", "--config", str(cfg_path)])
            self.assertEqual(rc_rep, 0)

            loaded = ScoreboardManager(csv_path=tmp_dir / "data" / "scoreboard.csv").load_entries()
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].views_24h, 4200)
            self.assertEqual(loaded[0].views_72h, 11800)
            self.assertEqual(loaded[0].notes, "seam hook worked")


class TestScoreboardManager(unittest.TestCase):
    def test_idempotent_upsert_atomic_update_and_grouped_analytics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            manager = ScoreboardManager(cfg)

            m1 = JobManifest(
                job_id="j_sb",
                source_path=tmp_dir / "vod.mp4",
                source_url="https://youtube.com/watch?v=abc123",
                creator_name="CreatorA",
                clips=[
                    ClipSpec(
                        clip_id="clip_001",
                        start_sec=0.0,
                        end_sec=30.0,
                        title="One",
                        crop_mode="split_facecam_gameplay",
                        hook_text="Top hook",
                        hook_score=85.0,
                        dead_air_ratio=0.05,
                        publish_tier="A",
                        publish_ready=True,
                    ),
                    ClipSpec(
                        clip_id="clip_002",
                        start_sec=40.0,
                        end_sec=65.0,
                        title="Two",
                        crop_mode="blurred_bg",
                        hook_text=None,
                        hook_score=65.0,
                        dead_air_ratio=0.12,
                        publish_tier="B",
                        publish_ready=True,
                    ),
                    ClipSpec(
                        clip_id="clip_003",
                        start_sec=70.0,
                        end_sec=90.0,
                        title="Three",
                        crop_mode="blurred_bg",
                        hook_text="Second hook",
                        hook_score=78.0,
                        dead_air_ratio=0.09,
                        publish_tier="A",
                        publish_ready=True,
                    ),
                ],
            )
            manager.log_job(m1, exported_at="2026-11-20T00:00:00+00:00")
            self.assertTrue(manager.csv_path.is_file())

            with manager.csv_path.open("r", encoding="utf-8", newline="") as fh:
                header = next(csv.reader(fh))
            self.assertEqual(tuple(header), SCOREBOARD_COLUMNS)

            manager.update_entry(
                "j_sb:clip_001",
                posted_at="2026-11-20T01:00:00+00:00",
                platform="tiktok",
                post_url="https://tiktok.com/@c/1",
                views_24h=4000,
                views_72h=10000,
                avg_watch_pct=72.0,
                likes=350,
                notes="strong hook",
            )
            manager.update_entry(
                "j_sb:clip_002",
                posted_at="2026-11-20T02:00:00+00:00",
                platform="shorts",
                views_24h=1000,
                views_72h=2000,
                avg_watch_pct=50.0,
            )
            manager.update_entry(
                "j_sb:clip_003",
                posted_at="2026-11-20T03:00:00+00:00",
                platform="reels",
            )

            m1.clips[0].publish_tier = "B"
            manager.log_job(m1, exported_at="2026-11-21T00:00:00+00:00")
            entries = {e.clip_uid: e for e in manager.load_entries()}
            self.assertEqual(len(entries), 3)
            self.assertEqual(entries["j_sb:clip_001"].publish_tier, "B")
            self.assertEqual(entries["j_sb:clip_001"].views_24h, 4000)
            self.assertEqual(entries["j_sb:clip_001"].views_72h, 10000)
            self.assertEqual(entries["j_sb:clip_001"].notes, "strong hook")
            self.assertEqual(entries["j_sb:clip_001"].exported_at, "2026-11-20T00:00:00+00:00")

            with self.assertRaises(KeyError):
                manager.update_entry("missing:clip", views_24h=100)

            now = datetime(2026, 11, 23, 12, 0, 0, tzinfo=timezone.utc)
            report = manager.build_report(now=now)
            self.assertEqual(report["total_clips"], 3)
            self.assertEqual(report["posted_clips"], 3)
            self.assertEqual(report["overall"]["mean_views_24h"], 2500.0)
            self.assertEqual(report["overall"]["median_views_24h"], 2500.0)
            self.assertEqual(report["overall"]["mean_views_72h"], 6000.0)
            self.assertEqual(report["by_crop_mode"]["split_facecam_gameplay"]["mean_views_24h"], 4000.0)
            self.assertEqual(report["by_crop_mode"]["blurred_bg"]["count"], 2)
            self.assertEqual(report["by_hook_presence"]["with_hook"]["count"], 2)
            self.assertEqual(report["by_hook_presence"]["without_hook"]["mean_views_24h"], 1000.0)
            self.assertEqual([d["clip_uid"] for d in report["due_for_checkin_24h"]], ["j_sb:clip_003"])
            self.assertEqual([d["clip_uid"] for d in report["due_for_checkin_72h"]], ["j_sb:clip_003"])
            self.assertIn("Scoreboard Report:", format_scoreboard_report(report))


class TestWebBridgePublishAndScoreboard(unittest.TestCase):
    def test_publish_report_and_scoreboard_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            job_work = cfg.paths.work_dir / "wb_job"
            manifest = JobManifest(
                job_id="wb_job",
                source_path=tmp_dir / "vod.mp4",
                creator_name="WebStreamer",
                clips=[
                    ClipSpec(
                        clip_id="clip_001",
                        start_sec=0.0,
                        end_sec=25.0,
                        title="Web Clip",
                        virality_score=84.0,
                        dead_air_ratio=0.04,
                        hook_text="Watch this play",
                    )
                ],
            )
            manifest.save(job_work / "manifest.json")
            ScoreboardManager(cfg).log_job(manifest)

            client = TestClient(create_app(cfg))

            r_live = client.get("/api/jobs/wb_job/publish-report")
            self.assertEqual(r_live.status_code, 200)
            live_data = r_live.json()
            self.assertEqual(live_data["job_id"], "wb_job")
            self.assertEqual(live_data["tier_counts"]["A"], 1)

            PublishChecker(cfg).evaluate_job(manifest)
            manifest.save(job_work / "manifest.json")
            r_saved = client.get("/api/jobs/wb_job/publish-report")
            self.assertEqual(r_saved.status_code, 200)
            self.assertEqual(r_saved.json()["publish_ready_count"], 1)

            r_sb = client.get("/api/scoreboard")
            self.assertEqual(r_sb.status_code, 200)
            sb_json = r_sb.json()
            self.assertEqual(len(sb_json["entries"]), 1)
            self.assertEqual(sb_json["entries"][0]["clip_uid"], "wb_job:clip_001")
            self.assertEqual(sb_json["report"]["total_clips"], 1)

            r_post = client.post(
                "/api/scoreboard/wb_job:clip_001",
                json={
                    "platform": "shorts",
                    "posted_at": "2026-11-20T12:00:00+00:00",
                    "views_24h": 5500,
                    "avg_watch_pct": 81.2,
                    "notes": "performed great",
                },
            )
            self.assertEqual(r_post.status_code, 200)
            self.assertEqual(r_post.json()["views_24h"], 5500)
            self.assertEqual(r_post.json()["platform"], "shorts")

            self.assertEqual(
                client.post("/api/scoreboard/wb_job:missing", json={"views_24h": 10}).status_code,
                404,
            )
            self.assertEqual(
                client.post("/api/scoreboard/wb_job:clip_001", json={"views_24h": -5}).status_code,
                422,
            )


if __name__ == "__main__":
    unittest.main()
