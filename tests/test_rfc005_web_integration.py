"""Integration tests for RFC-005 Checkpoint 5D (FastAPI bridge & Web Workstation UI)."""

from __future__ import annotations

import json
import re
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

from schemas import (
    AppConfig,
    ClipAudioStats,
    CompilationSegment,
    CompilationSpec,
    JobManifest,
)
from web.bridge import create_app


def _make_test_config(tmp_dir: Path, *, lexicon_dir: Path | None = None) -> AppConfig:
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
    if lexicon_dir is not None:
        raw["supercut"]["lexicon_dir"] = str(lexicon_dir)
    else:
        raw["supercut"]["lexicon_dir"] = str(PROJECT_ROOT / "lexicons")
    return AppConfig.model_validate(raw)


def _poll_task(client: TestClient, task_id: str, timeout_sec: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    last_data: dict | None = None
    while time.monotonic() < deadline:
        resp = client.get(f"/api/tasks/{task_id}")
        assert resp.status_code == 200, resp.text
        last_data = resp.json()
        if last_data["status"] in ("completed", "failed"):
            return last_data
        time.sleep(0.03)
    raise AssertionError(f"Task '{task_id}' did not finish within {timeout_sec}s: {last_data}")


class TestRfc005WebIntegration(unittest.TestCase):
    def test_lexicons_list_and_custom_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_bundled = _make_test_config(tmp_dir, lexicon_dir=PROJECT_ROOT / "lexicons")
            client_bundled = TestClient(create_app(cfg_bundled))
            r_list = client_bundled.get("/api/lexicons")
            self.assertEqual(r_list.status_code, 200)
            bundled_names = {item["name"] for item in r_list.json()["lexicons"]}
            self.assertIn("id_profanity", bundled_names)
            self.assertIn("gaming_hype", bundled_names)

            custom_lex_dir = tmp_dir / "custom_lexicons"
            cfg_custom = _make_test_config(tmp_dir, lexicon_dir=custom_lex_dir)
            client_custom = TestClient(create_app(cfg_custom))

            r_bad_name = client_custom.post(
                "/api/lexicons/..%2Fevil",
                json={"language": "id", "patterns": ["gacor"]},
            )
            self.assertIn(r_bad_name.status_code, (400, 404))

            r_bad_rx = client_custom.post(
                "/api/lexicons/my_preset",
                json={"language": "id", "patterns": [], "regex": ["[unclosed"]},
            )
            self.assertEqual(r_bad_rx.status_code, 422)

            r_save = client_custom.post(
                "/api/lexicons/streamer_slang",
                json={
                    "language": "id",
                    "patterns": ["Gacor ", "mantap", "gacor", "auto win"],
                    "regex": [r"\bm+v+p+\b"],
                },
            )
            self.assertEqual(r_save.status_code, 200, r_save.text)
            saved_json = r_save.json()
            self.assertTrue(saved_json["saved"])
            self.assertEqual(saved_json["name"], "streamer_slang")
            self.assertEqual(saved_json["patterns"], ["Gacor", "mantap", "auto win"])
            self.assertEqual(saved_json["pattern_count"], 3)
            self.assertEqual(saved_json["regex_count"], 1)

            r_after = client_custom.get("/api/lexicons")
            self.assertEqual(r_after.status_code, 200)
            after_names = {item["name"] for item in r_after.json()["lexicons"]}
            self.assertIn("streamer_slang", after_names)
            persisted = json.loads((custom_lex_dir / "streamer_slang.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["patterns"], ["Gacor", "mantap", "auto win"])

    def test_jobs_run_dry_run_all_four_clip_modes_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.paths.raw_dir.mkdir(parents=True, exist_ok=True)
            (cfg.paths.raw_dir / "vod_sample.mp4").write_bytes(b"SYNTHETIC")

            client = TestClient(create_app(cfg))

            r_hi = client.post(
                "/api/jobs/run",
                json={
                    "local_source": "vod_sample.mp4",
                    "job_id": "dry_highlights",
                    "clip_mode": "highlights",
                    "min_duration_sec": 12.0,
                    "max_duration_sec": 42.0,
                    "llm_model": "gemini-3.8-flash-custom",
                    "dry_run": True,
                },
            )
            self.assertEqual(r_hi.status_code, 200, r_hi.text)
            self.assertEqual(r_hi.json()["clip_mode"], "highlights")
            t_hi = _poll_task(client, r_hi.json()["task_id"])
            self.assertEqual(t_hi["status"], "completed", t_hi)
            self.assertEqual(t_hi["result"]["manifest"]["clip_mode"], "highlights")
            self.assertEqual(t_hi["result"]["applied_overrides"]["min_duration_sec"], 12.0)
            self.assertEqual(t_hi["result"]["applied_overrides"]["max_duration_sec"], 42.0)
            self.assertEqual(t_hi["result"]["applied_overrides"]["llm_model"], "gemini-3.8-flash-custom")

            r_bad_range = client.post(
                "/api/jobs/run",
                json={
                    "local_source": "vod_sample.mp4",
                    "clip_mode": "one_part_story",
                    "range_spec": "not-a-time-range",
                    "dry_run": True,
                },
            )
            self.assertEqual(r_bad_range.status_code, 422)

            r_story = client.post(
                "/api/jobs/run",
                json={
                    "local_source": "vod_sample.mp4",
                    "job_id": "dry_story",
                    "clip_mode": "one_part_story",
                    "range_spec": "00:01:00-00:02:30",
                    "condense_mode": "llm_narrative",
                    "min_duration_sec": 18.0,
                    "max_duration_sec": 110.0,
                    "llm_model": "gemini-hydrogen-preview",
                    "dry_run": True,
                },
            )
            self.assertEqual(r_story.status_code, 200, r_story.text)
            self.assertEqual(r_story.json()["clip_mode"], "one_part_story")
            t_story = _poll_task(client, r_story.json()["task_id"])
            self.assertEqual(t_story["status"], "completed", t_story)
            self.assertEqual(t_story["result"]["manifest"]["clip_mode"], "one_part_story")
            self.assertEqual(t_story["result"]["applied_overrides"]["range_spec"], "00:01:00-00:02:30")
            self.assertEqual(t_story["result"]["applied_overrides"]["condense_mode"], "llm_narrative")
            self.assertEqual(t_story["result"]["applied_overrides"]["min_duration_sec"], 18.0)
            self.assertEqual(t_story["result"]["applied_overrides"]["max_duration_sec"], 110.0)
            self.assertEqual(t_story["result"]["applied_overrides"]["llm_model"], "gemini-hydrogen-preview")

            r_sup = client.post(
                "/api/jobs/run",
                json={
                    "local_source": "vod_sample.mp4",
                    "job_id": "dry_supercut",
                    "clip_mode": "supercut_keywords",
                    "keywords": "anjing, anjir, gacor",
                    "lexicon": "id_profanity",
                    "censor_bleep": True,
                    "supercut_sort": "build_up",
                    "show_counter": False,
                    "dry_run": True,
                },
            )
            self.assertEqual(r_sup.status_code, 200, r_sup.text)
            self.assertEqual(r_sup.json()["clip_mode"], "supercut_keywords")
            t_sup = _poll_task(client, r_sup.json()["task_id"])
            self.assertEqual(t_sup["status"], "completed", t_sup)
            self.assertEqual(t_sup["result"]["manifest"]["clip_mode"], "supercut_keywords")
            self.assertEqual(t_sup["result"]["applied_overrides"]["keywords"], ["anjing", "anjir", "gacor"])
            self.assertEqual(t_sup["result"]["applied_overrides"]["lexicon"], "id_profanity")
            self.assertTrue(t_sup["result"]["applied_overrides"]["censor_bleep"])
            self.assertEqual(t_sup["result"]["applied_overrides"]["supercut_sort"], "build_up")
            self.assertFalse(t_sup["result"]["applied_overrides"]["show_counter"])

            r_them_urls = client.post(
                "/api/jobs/run",
                json={
                    "job_id": "dry_thematic_urls",
                    "clip_mode": "thematic_compilation",
                    "topic_prompt": "Teori first person GTA 6",
                    "extra_urls": [
                        "https://www.youtube.com/watch?v=vid_alpha_01",
                        "https://www.youtube.com/watch?v=vid_beta_02",
                    ],
                    "show_chapter_badges": True,
                    "show_creator_credit": True,
                    "llm_model": "gemini-2.5-pro",
                    "dry_run": True,
                },
            )
            self.assertEqual(r_them_urls.status_code, 200, r_them_urls.text)
            self.assertEqual(r_them_urls.json()["clip_mode"], "thematic_compilation")
            t_them_urls = _poll_task(client, r_them_urls.json()["task_id"])
            self.assertEqual(t_them_urls["status"], "completed", t_them_urls)
            self.assertEqual(t_them_urls["result"]["manifest"]["clip_mode"], "thematic_compilation")
            self.assertEqual(len(t_them_urls["result"]["manifest"]["extra_sources"]), 2)
            self.assertEqual(t_them_urls["result"]["applied_overrides"]["llm_model"], "gemini-2.5-pro")

            r_them_disc = client.post(
                "/api/jobs/run",
                json={
                    "clip_mode": "thematic_compilation",
                    "discover_topic": "GTA 6 trailer mysteries",
                    "discover_top": 3,
                    "dry_run": True,
                },
            )
            self.assertEqual(r_them_disc.status_code, 200, r_them_disc.text)
            self.assertEqual(r_them_disc.json()["clip_mode"], "thematic_compilation")
            t_them_disc = _poll_task(client, r_them_disc.json()["task_id"])
            self.assertEqual(t_them_disc["status"], "completed", t_them_disc)
            self.assertEqual(t_them_disc["result"]["applied_overrides"]["discover_topic"], "GTA 6 trailer mysteries")
            self.assertEqual(t_them_disc["result"]["applied_overrides"]["discover_top"], 3)

    def test_compilation_artifacts_and_media_serving(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            job_work = cfg.paths.work_dir / "thematic_comp_demo"
            job_exports = cfg.paths.exports_dir / "thematic_comp_demo"
            job_work.mkdir(parents=True, exist_ok=True)
            job_exports.mkdir(parents=True, exist_ok=True)

            vod_path = cfg.paths.raw_dir / "src_1.mp4"
            vod_path.parent.mkdir(parents=True, exist_ok=True)
            vod_path.write_bytes(b"RAW_SOURCE")

            comp_mp4 = job_exports / "thematic_comp_demo_thematic.mp4"
            comp_mp4.write_bytes(b"FAKE_COMPILATION_MP4_BYTES")
            comp_ass = job_work / "captions" / "thematic_comp_demo_thematic.ass"
            comp_ass.parent.mkdir(parents=True, exist_ok=True)
            comp_ass.write_text("[Script Info]\nTitle: Thematic Compilation\n", encoding="utf-8")

            manifest = JobManifest(
                job_id="thematic_comp_demo",
                source_path=vod_path,
                clip_mode="thematic_compilation",
                compilation=CompilationSpec(
                    compilation_id="comp_001",
                    mode="thematic_compilation",
                    title="GTA 6 First Person Theories",
                    topic_prompt="Teori kamera first person GTA 6",
                    output_path=comp_mp4,
                    subtitle_path=comp_ass,
                    total_duration_sec=24.0,
                    audio_stats=ClipAudioStats(
                        input_lufs=-18.5,
                        input_true_peak_dbtp=-3.0,
                        applied_gain_db=4.5,
                    ),
                    segments=[
                        CompilationSegment(
                            segment_id="seg_01",
                            source_id="src_01",
                            start_sec=10.0,
                            end_sec=22.0,
                            chapter_label="Teori #1: POV Interior",
                            creator_credit="@CreatorA",
                            relevance_score=94.0,
                        ),
                        CompilationSegment(
                            segment_id="seg_02",
                            source_id="src_02",
                            start_sec=40.0,
                            end_sec=52.0,
                            chapter_label="Teori #2: Refleksi Spion",
                            creator_credit="@CreatorB",
                            relevance_score=89.0,
                        ),
                    ],
                ),
                exports={"compilation": comp_mp4},
            )
            manifest.save(job_work / "manifest.json")

            client = TestClient(create_app(cfg))

            r_jobs = client.get("/api/jobs")
            self.assertEqual(r_jobs.status_code, 200)
            summary = next(j for j in r_jobs.json() if j["job_id"] == "thematic_comp_demo")
            self.assertEqual(summary["clip_mode"], "thematic_compilation")
            self.assertTrue(summary["has_compilation"])

            r_man = client.get("/api/jobs/thematic_comp_demo/manifest")
            self.assertEqual(r_man.status_code, 200)
            man_json = r_man.json()
            self.assertEqual(man_json["clip_mode"], "thematic_compilation")
            self.assertEqual(len(man_json["compilation"]["segments"]), 2)
            self.assertEqual(
                man_json["compilation"]["segments"][0]["chapter_label"],
                "Teori #1: POV Interior",
            )

            r_tl = client.get("/api/jobs/thematic_comp_demo/timeline")
            self.assertEqual(r_tl.status_code, 200)
            media_urls = r_tl.json()["media_urls"]
            self.assertEqual(media_urls["compilation"], "/api/jobs/thematic_comp_demo/media/compilation")
            self.assertEqual(
                media_urls["compilation_subtitles"],
                "/api/jobs/thematic_comp_demo/media/compilation_subtitles",
            )

            r_mp4 = client.get("/api/jobs/thematic_comp_demo/media/compilation")
            self.assertEqual(r_mp4.status_code, 200)
            self.assertEqual(r_mp4.content, b"FAKE_COMPILATION_MP4_BYTES")

            r_ass = client.get("/api/jobs/thematic_comp_demo/media/compilation_subtitles")
            self.assertEqual(r_ass.status_code, 200)
            self.assertIn("Thematic Compilation", r_ass.text)

    def test_frontend_root_serves_4_mode_launcher_and_safe_zone_markup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_test_config(Path(tmp))
            client = TestClient(create_app(cfg))

            r_root = client.get("/")
            self.assertEqual(r_root.status_code, 200)
            self.assertIn("text/html", r_root.headers.get("content-type", ""))
            html_body = r_root.text
            self.assertIn("OmniClips Studio", html_body)

            match = re.search(r'src="(/assets/[^"]+\.js)"', html_body)
            self.assertIsNotNone(match, f"Expected Vite JS bundle script tag in GET /: {html_body}")
            js_resp = client.get(match.group(1))
            self.assertEqual(js_resp.status_code, 200)
            js_text = js_resp.text

            for token in (
                "Auto Highlights",
                "One-Part Story",
                "Keyword Supercut",
                "Topic Compilation",
                "one_part_story",
                "supercut_keywords",
                "thematic_compilation",
                "/api/lexicons",
                "Safe zones",
                "TOP UI HAZARD",
                "DESCRIPTION & AUDIO BAR HAZARD",
            ):
                self.assertIn(token, js_text)


if __name__ == "__main__":
    unittest.main()
