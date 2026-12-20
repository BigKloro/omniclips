"""Regression tests for local-file job_id sanitization, archive reuse, and API sync."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from fastapi.testclient import TestClient

from ingest.ytdlp_fetcher import (
    DuplicateDownloadError,
    find_local_file_for_video_id,
)
from orchestrator import OmniClipsOrchestrator
from schemas import AppConfig, JobManifest, StageName, VodMetadata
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


class TestLocalSourceAndArchiveReuse(unittest.TestCase):
    def test_find_local_file_for_video_id_prefers_complete_video_and_skips_part(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            (raw_dir / "vid123_title.f400.mp4.part").write_bytes(b"1234567890")
            (raw_dir / "vid123_title.vtt").write_text("WEBVTT", encoding="utf-8")
            (raw_dir / "vid123_title.info.json").write_text("{}", encoding="utf-8")
            self.assertIsNone(find_local_file_for_video_id(raw_dir, "vid123"))

            audio_only = raw_dir / "vid123_title.m4a"
            audio_only.write_bytes(b"AUDIO" * 50)
            self.assertEqual(find_local_file_for_video_id(raw_dir, "vid123"), audio_only)

            full_mp4 = raw_dir / "vid123_title....mp4"
            full_mp4.write_bytes(b"MP4DATA")
            self.assertEqual(find_local_file_for_video_id(raw_dir, "vid123"), full_mp4)

    def test_stage1_reuses_cached_local_file_when_archived_and_blocks_if_only_part(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.paths.raw_dir.mkdir(parents=True, exist_ok=True)
            cfg.paths.ytdlp_archive.write_text("youtube zYTPbx83wCQ\nyoutube partOnly1\n", encoding="utf-8")

            cached_mp4 = cfg.paths.raw_dir / "zYTPbx83wCQ_AKU_KETEMU....mp4"
            cached_mp4.write_bytes(b"CACHED_MP4")
            (cfg.paths.raw_dir / "partOnly1_incomplete.f400.mp4.part").write_bytes(b"PARTIAL")

            meta_cached = VodMetadata(
                video_id="zYTPbx83wCQ",
                extractor="youtube",
                title="Cached Video",
                duration_sec=3600.0,
                estimated_filesize_bytes=1_000_000_000,
            )
            manifest_cached = JobManifest(job_id="zYTPbx83wCQ", source_path=tmp_dir / "unused.mp4")
            with (
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata", return_value=meta_cached),
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.download_audio_only") as mock_audio,
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.download_sections") as mock_sec,
            ):
                OmniClipsOrchestrator(cfg).stage_1_ingest(
                    manifest_cached,
                    source_url="https://www.youtube.com/watch?v=zYTPbx83wCQ&t=1s",
                )
            mock_audio.assert_not_called()
            mock_sec.assert_not_called()
            self.assertEqual(manifest_cached.source_path, cached_mp4)
            self.assertIn(StageName.INGEST, manifest_cached.completed_stages)
            self.assertEqual(manifest_cached.ingest_stats.total_downloaded_bytes, 0)
            self.assertEqual(manifest_cached.ingest_stats.bandwidth_saved_pct, 100.0)

            meta_part = VodMetadata(
                video_id="partOnly1",
                extractor="youtube",
                title="Only Partial File",
                duration_sec=3600.0,
            )
            manifest_part = JobManifest(job_id="partOnly1", source_path=tmp_dir / "unused2.mp4")
            with patch("ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata", return_value=meta_part):
                with self.assertRaises(DuplicateDownloadError):
                    OmniClipsOrchestrator(cfg).stage_1_ingest(
                        manifest_part,
                        source_url="https://www.youtube.com/watch?v=partOnly1",
                    )

    def test_local_source_dotted_filename_sanitized_and_synced_with_archive_and_probe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.paths.raw_dir.mkdir(parents=True, exist_ok=True)
            cfg.paths.ytdlp_archive.write_text("youtube MWQtXTTAgeM\n", encoding="utf-8")

            archived_named = (
                cfg.paths.raw_dir
                / "MWQtXTTAgeM_AKU_BERTEMU_DENGAN_RED_HULK...._Grand_Theft_Auto_VI_GAMEPLAY_7.mp4"
            )
            archived_named.write_bytes(b"VIDEO_BYTES")
            plain_dotted = cfg.paths.raw_dir / "My Stream Clip....Final (2026).mp4"
            plain_dotted.write_bytes(b"PLAIN_BYTES")

            client = TestClient(create_app(cfg))

            r_status = client.get("/api/system/status")
            self.assertEqual(r_status.status_code, 200)
            raw_map = {item["name"]: item for item in r_status.json()["raw_files"]}
            self.assertEqual(raw_map[archived_named.name]["suggested_job_id"], "MWQtXTTAgeM")
            sanitized_plain = raw_map[plain_dotted.name]["suggested_job_id"]
            self.assertNotIn("..", sanitized_plain)
            self.assertRegex(sanitized_plain, r"^[A-Za-z0-9_-]+$")

            r_run_archived = client.post(
                "/api/jobs/run",
                json={"local_source": archived_named.name, "dry_run": True},
            )
            self.assertEqual(r_run_archived.status_code, 200, r_run_archived.text)
            self.assertEqual(r_run_archived.json()["job_id"], "MWQtXTTAgeM")

            r_run_plain = client.post(
                "/api/jobs/run",
                json={"local_source": plain_dotted.name, "dry_run": True},
            )
            self.assertEqual(r_run_plain.status_code, 200, r_run_plain.text)
            self.assertEqual(r_run_plain.json()["job_id"], sanitized_plain)

            probe_meta = VodMetadata(
                video_id="MWQtXTTAgeM",
                extractor="youtube",
                title="Red Hulk GTA VI",
                duration_sec=1800.0,
            )
            with patch("ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata", return_value=probe_meta):
                r_probe = client.post(
                    "/api/ingest/probe",
                    json={"url": "https://www.youtube.com/watch?v=MWQtXTTAgeM"},
                )
            self.assertEqual(r_probe.status_code, 200, r_probe.text)
            p_data = r_probe.json()
            self.assertTrue(p_data["in_archive"])
            self.assertEqual(p_data["local_file"], archived_named.name)
            self.assertEqual(p_data["suggested_job_id"], "MWQtXTTAgeM")


if __name__ == "__main__":
    unittest.main()
