"""Unit & integration tests for expanded FastAPI Web Bridge and CaptionStyle overrides."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from fastapi.testclient import TestClient

from assembly.captions import CaptionRenderer, parse_hex_rgb, rgb_to_ass_bgr
from schemas import (
    AppConfig,
    ClipSpec,
    HeatmapPoint,
    JobManifest,
    TranscriptDocument,
    TranscriptSegment,
    VodMetadata,
    WordTimestamp,
)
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
    raw["scoreboard"]["csv_path"] = str(tmp_dir / "data" / "scoreboard.csv")
    return AppConfig.model_validate(raw)


def _sample_transcript(audio_path: Path) -> TranscriptDocument:
    words = [
        WordTimestamp(word="Wait", start=1.0, end=1.3),
        WordTimestamp(word="what", start=1.35, end=1.6),
        WordTimestamp(word="is", start=1.65, end=1.8),
        WordTimestamp(word="happening", start=1.85, end=2.3),
        WordTimestamp(word="right", start=2.35, end=2.6),
        WordTimestamp(word="now!", start=2.65, end=3.0),
        WordTimestamp(word="Let", start=5.5, end=5.7),
        WordTimestamp(word="us", start=5.75, end=5.9),
        WordTimestamp(word="go!", start=5.95, end=6.3),
    ]
    seg1 = TranscriptSegment(
        segment_id=0,
        start=1.0,
        end=3.0,
        text="Wait what is happening right now!",
        words=words[:6],
    )
    seg2 = TranscriptSegment(
        segment_id=1,
        start=5.5,
        end=6.3,
        text="Let us go!",
        words=words[6:],
    )
    return TranscriptDocument.from_segments(
        backend="whisper_stable",
        audio_path=audio_path,
        segments=[seg1, seg2],
        language="en",
    )


class TestCaptionStyleActiveWordColor(unittest.TestCase):
    def test_parse_hex_rgb_and_ass_generation_with_active_word_color(self) -> None:
        self.assertEqual(parse_hex_rgb("#22D3EE"), (34, 211, 238))
        self.assertEqual(parse_hex_rgb("ff6b35"), (255, 107, 53))
        self.assertIsNone(parse_hex_rgb("invalid"))
        self.assertEqual(rgb_to_ass_bgr(34, 211, 238), "&HEED322&")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.assembly.captions.font_name = "Bebas Neue"
            cfg.assembly.captions.font_size = 84.0
            cfg.assembly.captions.outline = 8.0
            cfg.assembly.captions.uppercase = True
            cfg.assembly.captions.active_word_color = "#22D3EE"

            vod = tmp_dir / "vod.mp4"
            vod.write_bytes(b"FAKE")
            transcript = _sample_transcript(vod)
            clip = ClipSpec(
                clip_id="clip_001",
                start_sec=0.5,
                end_sec=7.0,
                title="Test Clip",
                crop_mode="fullscreen",
            )
            ass_out = tmp_dir / "clip_001.ass"
            CaptionRenderer(cfg).generate_clip_subtitles(clip, transcript, ass_out)

            ass_text = ass_out.read_text(encoding="utf-8")
            self.assertIn("Bebas Neue", ass_text)
            self.assertIn("&HEED322&", ass_text)
            self.assertIn("WAIT", ass_text)


class TestExpandedWebBridgeAPI(unittest.TestCase):
    def test_cors_vercel_tunnel_and_system_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.paths.raw_dir.mkdir(parents=True, exist_ok=True)
            (cfg.paths.raw_dir / "demo_stream.mp4").write_bytes(b"MP4_BYTES")

            fonts_dir = tmp_dir / "fonts"
            fonts_dir.mkdir(parents=True, exist_ok=True)
            (fonts_dir / "Custom_Streamer_Bold.ttf").write_bytes(b"NOT_A_REAL_TTF")
            cfg.assembly.captions.fonts_dir = fonts_dir

            client = TestClient(create_app(cfg, api_token="test-token"))

            for origin in (
                "https://omniclips-studio.vercel.app",
                "https://my-box.trycloudflare.com",
            ):
                preflight = client.options(
                    "/api/health",
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "content-type,ngrok-skip-browser-warning",
                    },
                )
                self.assertEqual(preflight.status_code, 200)
                self.assertEqual(preflight.headers.get("access-control-allow-origin"), origin)

            auth_headers = {"Authorization": "Bearer test-token"}
            r_sys = client.get("/api/system/status", headers=auth_headers)
            self.assertEqual(r_sys.status_code, 200)
            sys_json = r_sys.json()
            self.assertIn("binaries", sys_json)
            self.assertEqual(len(sys_json["raw_files"]), 1)
            self.assertEqual(sys_json["raw_files"][0]["name"], "demo_stream.mp4")

            r_fonts = client.get("/api/fonts", headers=auth_headers)
            self.assertEqual(r_fonts.status_code, 200)
            fonts_json = r_fonts.json()
            self.assertEqual(fonts_json["fonts_dir"], str(fonts_dir))
            self.assertIn("Custom Streamer Bold", fonts_json["all_fonts"])

            r_cfg = client.get("/api/config", headers=auth_headers)
            self.assertEqual(r_cfg.status_code, 200)
            r_patch = client.patch(
                "/api/config",
                json={"highlights": {"max_clips": 8}, "assembly": {"captions": {"uppercase": True}}},
                headers=auth_headers,
            )
            self.assertEqual(r_patch.status_code, 200)
            self.assertEqual(r_patch.json()["highlights"]["max_clips"], 8)
            self.assertTrue(r_patch.json()["assembly"]["captions"]["uppercase"])

            self.assertEqual(client.get("/api/vocab", headers=auth_headers).json(), {})
            r_vocab = client.put("/api/vocab", json={"vice city": "Vice City", "lucia": "Lucia"}, headers=auth_headers)
            self.assertEqual(r_vocab.status_code, 200)
            self.assertEqual(client.get("/api/vocab", headers=auth_headers).json()["vice city"], "Vice City")

    def test_jobs_run_with_duration_and_caption_style_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.paths.raw_dir.mkdir(parents=True, exist_ok=True)
            sample = cfg.paths.raw_dir / "sample_vod.mp4"
            sample.write_bytes(b"SYNTHETIC_VOD")

            client = TestClient(create_app(cfg))

            bad_resp = client.post(
                "/api/jobs/run",
                json={
                    "local_source": "sample_vod.mp4",
                    "min_duration_sec": 40.0,
                    "max_duration_sec": 15.0,
                    "dry_run": True,
                },
            )
            self.assertEqual(bad_resp.status_code, 422)

            run_resp = client.post(
                "/api/jobs/run",
                json={
                    "local_source": "sample_vod.mp4",
                    "job_id": "ui_run_test",
                    "max_clips": 6,
                    "min_duration_sec": 12.0,
                    "max_duration_sec": 38.0,
                    "crop_mode": "blurred_bg",
                    "hook_text": "No way he survived that!",
                    "auto_generate_hook": True,
                    "creator_name": "TestCreator",
                    "caption_style": {
                        "font_name": "Impact",
                        "font_size": 88.0,
                        "outline": 8.5,
                        "uppercase": True,
                        "active_word_color": "#FF6B35",
                    },
                    "dry_run": True,
                },
            )
            self.assertEqual(run_resp.status_code, 200)
            task_id = run_resp.json()["task_id"]

            deadline = time.monotonic() + 5.0
            task_data = None
            while time.monotonic() < deadline:
                t_resp = client.get(f"/api/tasks/{task_id}")
                self.assertEqual(t_resp.status_code, 200)
                task_data = t_resp.json()
                if task_data["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)

            self.assertIsNotNone(task_data)
            self.assertEqual(task_data["status"], "completed", task_data)
            applied = task_data["result"]["applied_overrides"]
            self.assertEqual(applied["max_clips"], 6)
            self.assertEqual(applied["min_duration_sec"], 12.0)
            self.assertEqual(applied["max_duration_sec"], 38.0)
            self.assertEqual(applied["caption_style"]["font_name"], "Impact")
            self.assertEqual(applied["caption_style"]["font_size"], 88.0)
            self.assertEqual(applied["caption_style"]["outline"], 8.5)
            self.assertTrue(applied["caption_style"]["uppercase"])
            self.assertEqual(applied["caption_style"]["active_word_color"], "#FF6B35")

    def test_clip_studio_safe_zone_edit_rerender_translate_and_nle_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.binaries.ffmpeg = str(tmp_dir / "nonexistent_ffmpeg")

            job_work = cfg.paths.work_dir / "studio_job"
            job_work.mkdir(parents=True, exist_ok=True)
            vod_path = cfg.paths.raw_dir / "studio_vod.mp4"
            vod_path.parent.mkdir(parents=True, exist_ok=True)
            vod_path.write_bytes(b"RAW_VIDEO")

            transcript = _sample_transcript(vod_path)
            t_path = job_work / "transcript.json"
            transcript.save(t_path)

            VodMetadata(
                video_id="studio_vod",
                extractor="youtube",
                title="Studio VOD",
                duration_sec=120.0,
                heatmap=[HeatmapPoint(start_time=0.0, end_time=10.0, value=0.9)],
            ).save if False else (job_work / "vod_metadata.json").write_text(
                VodMetadata(
                    video_id="studio_vod",
                    extractor="youtube",
                    title="Studio VOD",
                    duration_sec=120.0,
                    heatmap=[HeatmapPoint(start_time=0.0, end_time=10.0, value=0.9)],
                ).model_dump_json(indent=2),
                encoding="utf-8",
            )

            glossary_path = tmp_dir / "glossary.json"
            glossary_path.write_text(
                json.dumps({"id": {"Wait": "Tunggu", "what": "apa", "go!": "gas!"}}),
                encoding="utf-8",
            )
            cfg.assembly.captions.multilang.glossary_path = str(glossary_path)

            manifest = JobManifest(
                job_id="studio_job",
                source_path=vod_path,
                transcript_path=t_path,
                creator_name="StudioCreator",
                clips=[
                    ClipSpec(
                        clip_id="clip_001",
                        start_sec=0.8,
                        end_sec=6.6,
                        title="Wait what clip",
                        virality_score=86.0,
                        hook_score=91.0,
                        dead_air_ratio=0.05,
                        crop_mode="split_facecam_gameplay",
                    )
                ],
            )
            manifest.save(job_work / "manifest.json")

            client = TestClient(create_app(cfg))

            r_sz = client.get("/api/jobs/studio_job/clips/clip_001/safe-zone?crop_mode=split_facecam_gameplay")
            self.assertEqual(r_sz.status_code, 200)
            sz_json = r_sz.json()
            self.assertEqual(sz_json["canvas_width"], 1080)
            self.assertEqual(sz_json["canvas_height"], 1920)
            self.assertEqual(sz_json["anchor_mode"], "split_seam")

            r_vm = client.get("/api/jobs/studio_job/vod-metadata")
            self.assertEqual(r_vm.status_code, 200)
            self.assertEqual(r_vm.json()["metadata"]["title"], "Studio VOD")

            r_patch = client.patch(
                "/api/jobs/studio_job/clips/clip_001",
                json={
                    "auto_generate_hook": True,
                    "snap_to_words": True,
                    "apply_dead_air_jump_cuts": True,
                },
            )
            self.assertEqual(r_patch.status_code, 200)
            patched_clip = r_patch.json()
            self.assertTrue(patched_clip["hook_text"])
            self.assertGreaterEqual(len(patched_clip["edit_segments"]), 1)

            r_rerender = client.post(
                "/api/jobs/studio_job/clips/clip_001/rerender",
                json={
                    "crop_mode": "blurred_bg",
                    "hook_text": "Custom Hook Title!",
                    "caption_style": {
                        "font_name": "Montserrat",
                        "font_size": 78.0,
                        "outline": 7.0,
                        "uppercase": True,
                        "active_word_color": "#22D3EE",
                    },
                },
            )
            self.assertEqual(r_rerender.status_code, 200)
            rr_json = r_rerender.json()
            self.assertEqual(rr_json["clip"]["crop_mode"], "blurred_bg")
            self.assertEqual(rr_json["clip"]["hook_text"], "Custom Hook Title!")

            r_sub = client.get("/api/jobs/studio_job/clips/clip_001/subtitles")
            self.assertEqual(r_sub.status_code, 200)
            ass_content = r_sub.json()["content"]
            self.assertIn("Montserrat", ass_content)
            self.assertIn("&HEED322&", ass_content)
            self.assertIn("Custom Hook Title!", ass_content)

            r_put_sub = client.put(
                "/api/jobs/studio_job/clips/clip_001/subtitles",
                json={"content": ass_content},
            )
            self.assertEqual(r_put_sub.status_code, 200)

            r_trans = client.post(
                "/api/jobs/studio_job/clips/clip_001/translate",
                json={"target_languages": ["id"], "backend": "local_glossary"},
            )
            self.assertEqual(r_trans.status_code, 200)
            self.assertIn("id", r_trans.json()["multilang_subtitles"])
            self.assertIn("multilang_subtitles:clip_001:id", r_trans.json()["media_urls"])

            r_ml_media = client.get("/api/jobs/studio_job/media/multilang_subtitles:clip_001:id")
            self.assertEqual(r_ml_media.status_code, 200)
            self.assertIn("Tunggu", r_ml_media.text)

            r_nle = client.post("/api/jobs/studio_job/exports/nle")
            self.assertEqual(r_nle.status_code, 200)
            self.assertIn("kdenlive", r_nle.json()["media_urls"])
            self.assertIn("shotcut", r_nle.json()["media_urls"])
            r_kden = client.get("/api/jobs/studio_job/media/kdenlive")
            self.assertEqual(r_kden.status_code, 200)
            self.assertIn("<mlt", r_kden.text)


if __name__ == "__main__":
    unittest.main()
