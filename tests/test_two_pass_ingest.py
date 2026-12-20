"""Unit tests for Checkpoint 3A schemas, config, and Two-Pass yt-dlp fetcher."""

from __future__ import annotations

import builtins
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import av
import yaml
from pydantic import ValidationError

from ingest.ytdlp_fetcher import (
    YtdlpError,
    YtdlpFetcher,
    download_audio_only,
    download_sections,
    format_section_spec,
    format_section_timestamp,
    is_in_archive,
    merge_time_windows,
    probe_media_duration_sec,
    probe_vod_metadata,
    record_in_archive,
)
from orchestrator import load_config
from schemas import (
    AppConfig,
    ClipSpec,
    DownloadedSection,
    HeatmapPoint,
    IngestConfig,
    IngestStats,
    JobManifest,
    VodMetadata,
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


def _write_synthetic_mp4(path: Path, *, duration_sec: float = 1.0, fps: int = 10) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_count = max(1, int(round(duration_sec * fps)))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for _ in range(frame_count):
            frame = av.VideoFrame(64, 64, "yuv420p")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return path


class TestTwoPassSchemasAndConfig(unittest.TestCase):
    def test_repo_config_loads_with_exact_rfc003_defaults(self) -> None:
        cfg = load_config(PROJECT_ROOT / "config.yaml")
        ing = cfg.ingest
        self.assertEqual(ing.mode, "auto")
        self.assertEqual(ing.min_vod_duration_sec, 600.0)
        self.assertTrue(ing.prefer_heatmap)
        self.assertEqual(ing.heatmap_min_peaks, 2)
        self.assertEqual(ing.heatmap_peak_threshold, 0.55)
        self.assertEqual(ing.heatmap_min_peak_distance_sec, 45.0)
        self.assertEqual(ing.heatmap_window_pad_sec, 25.0)
        self.assertEqual(ing.heatmap_max_candidate_sections, 7)
        self.assertEqual(ing.audio_first_section_pad_before_sec, 5.0)
        self.assertEqual(ing.audio_first_section_pad_after_sec, 5.0)
        self.assertTrue(ing.pass1_skip_demucs)
        self.assertTrue(ing.retranscribe_sections)
        self.assertEqual(ing.max_video_height, 1080)
        self.assertTrue(ing.use_no_direct_merge)
        self.assertTrue(ing.force_keyframes_at_cuts)
        self.assertEqual(ing.merge_gap_sec, 5.0)
        self.assertEqual(ing.inter_section_delay_sec, 1.0)
        self.assertTrue(ing.fallback_to_single_pass_on_error)
        self.assertFalse(ing.cleanup_pass1_audio)

    def test_backward_compatible_config_without_ingest_block_and_strict_forbid(self) -> None:
        raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
        raw.pop("ingest", None)
        cfg = AppConfig.model_validate(raw)
        self.assertEqual(cfg.ingest, IngestConfig())

        raw_bad = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
        raw_bad["ingest"]["unknown_field"] = True
        with self.assertRaises(ValidationError):
            AppConfig.model_validate(raw_bad)

    def test_heatmap_point_and_downloaded_section_validation(self) -> None:
        pt = HeatmapPoint(start_time=10.0, end_time=20.0, value=0.75)
        self.assertEqual(pt.value, 0.75)

        with self.assertRaises(ValidationError):
            HeatmapPoint(start_time=20.0, end_time=20.0, value=0.5)
        with self.assertRaises(ValidationError):
            HeatmapPoint(start_time=10.0, end_time=20.0, value=1.2)
        with self.assertRaises(ValidationError):
            HeatmapPoint(start_time=10.0, end_time=20.0, value=-0.1)

        with self.assertRaises(ValidationError):
            DownloadedSection(
                section_id="section_001",
                vod_start_sec=50.0,
                vod_end_sec=40.0,
                file_path="data/work/section_001.mp4",
            )

        sec = DownloadedSection(
            section_id="section_001",
            vod_start_sec=10.0,
            vod_end_sec=70.0,
            file_path="data/work/section_001.mp4",
            actual_duration_sec=60.12,
            peak_heatmap_value=0.91,
            filesize_bytes=123456,
        )
        self.assertIsInstance(sec.file_path, Path)

    def test_manifest_and_clip_spec_backward_compat_and_rfc003_roundtrip(self) -> None:
        legacy_manifest_json = json.dumps(
            {
                "job_id": "legacy_job",
                "source_path": "data/raw/vod.mp4",
                "clips": [
                    {
                        "clip_id": "clip_001",
                        "start_sec": 10.0,
                        "end_sec": 55.0,
                        "title": "Legacy Clip",
                    }
                ],
            }
        )
        legacy = JobManifest.model_validate_json(legacy_manifest_json)
        self.assertIsNone(legacy.ingest_mode)
        self.assertIsNone(legacy.source_url)
        self.assertIsNone(legacy.audio_source_path)
        self.assertIsNone(legacy.vod_duration_sec)
        self.assertFalse(legacy.heatmap_used)
        self.assertEqual(legacy.downloaded_sections, [])
        self.assertIsNone(legacy.ingest_stats)
        self.assertIsNone(legacy.clips[0].clip_source_path)
        self.assertEqual(legacy.clips[0].section_offset_sec, 0.0)

        with self.assertRaises(ValidationError):
            ClipSpec(
                clip_id="bad_vod_bounds",
                start_sec=0.0,
                end_sec=30.0,
                title="Bad VOD bounds",
                vod_start_sec=120.0,
                vod_end_sec=100.0,
            )

        rich_manifest = JobManifest(
            job_id="twopass_job",
            source_path=Path("data/work/twopass_job/sections/section_001.mp4"),
            ingest_mode="two_pass_heatmap",
            source_url="https://www.youtube.com/watch?v=abc123",
            audio_source_path=Path("data/work/twopass_job/pass1_audio.m4a"),
            vod_duration_sec=7200.0,
            heatmap_used=True,
            downloaded_sections=[
                DownloadedSection(
                    section_id="section_001",
                    vod_start_sec=300.0,
                    vod_end_sec=365.0,
                    file_path=Path("data/work/twopass_job/sections/section_001.mp4"),
                    actual_duration_sec=65.2,
                    peak_heatmap_value=0.88,
                    filesize_bytes=4_500_000,
                )
            ],
            ingest_stats=IngestStats(
                resolved_mode="two_pass_heatmap",
                pass1_bytes=0,
                pass2_bytes=4_500_000,
                total_downloaded_bytes=4_500_000,
                estimated_full_vod_bytes=3_500_000_000,
                bandwidth_saved_pct=99.87,
                sections_downloaded=1,
            ),
            clips=[
                ClipSpec(
                    clip_id="clip_001",
                    start_sec=5.0,
                    end_sec=50.0,
                    title="Peak Clip",
                    clip_source_path=Path("data/work/twopass_job/sections/section_001.mp4"),
                    clip_vocals_path=Path("data/work/twopass_job/stems/section_001/vocals.wav"),
                    clip_accompaniment_path=Path(
                        "data/work/twopass_job/stems/section_001/no_vocals.wav"
                    ),
                    section_offset_sec=300.0,
                    vod_start_sec=305.0,
                    vod_end_sec=350.0,
                    heatmap_score=0.88,
                )
            ],
        )
        reloaded = JobManifest.model_validate_json(rich_manifest.model_dump_json())
        self.assertEqual(reloaded.ingest_mode, "two_pass_heatmap")
        self.assertEqual(reloaded.downloaded_sections[0].section_id, "section_001")
        self.assertEqual(reloaded.clips[0].vod_start_sec, 305.0)
        self.assertEqual(reloaded.ingest_stats.sections_downloaded, 1)


class TestMergeTimeWindows(unittest.TestCase):
    def test_clamp_sort_overlap_and_gap_merging(self) -> None:
        windows = [
            (120.0, 160.0),
            (-15.0, 20.0),
            (25.0, 45.0),
            (130.0, 145.0),
            (155.0, 190.0),
            (195.01, 260.0),
            (240.0, 300.0),
            (80.0, 80.0),
        ]
        merged = merge_time_windows(windows, merge_gap_sec=5.0, max_duration_sec=220.0)
        self.assertEqual(merged, [(0.0, 45.0), (120.0, 190.0), (195.01, 220.0)])

    def test_edge_cases(self) -> None:
        self.assertEqual(merge_time_windows([], 5.0, 100.0), [])
        self.assertEqual(merge_time_windows([(10.0, 20.0)], 5.0, 0.0), [])
        with self.assertRaises(ValueError):
            merge_time_windows([(10.0, 20.0)], -1.0, 100.0)


class TestProbeVodMetadata(unittest.TestCase):
    def test_parses_heatmap_filters_malformed_and_estimates_1080p_size(self) -> None:
        seen_cmds: list[list[str]] = []
        payload: dict[str, Any] = {
            "id": "dQw4w9WgXcQ",
            "extractor_key": "Youtube",
            "title": "GTA 6 Long VOD",
            "duration": 7200.0,
            "is_live": False,
            "live_status": "was_live",
            "formats": [
                {"format_id": "sb0", "ext": "mhtml", "protocol": "mhtml", "vcodec": "none", "acodec": "none"},
                {"format_id": "401", "height": 2160, "vcodec": "av01", "acodec": "none", "filesize": 9_000_000_000},
                {"format_id": "137", "height": 1080, "vcodec": "avc1", "acodec": "none", "filesize": 3_000_000_000, "tbr": 3300},
                {"format_id": "299", "height": 1080, "vcodec": "avc1", "acodec": "none", "filesize": 3_400_000_000, "tbr": 3800},
                {"format_id": "140", "vcodec": "none", "acodec": "mp4a", "filesize_approx": 110_000_000, "abr": 128},
                {"format_id": "18", "height": 360, "vcodec": "avc1", "acodec": "mp4a", "filesize": 400_000_000},
            ],
            "heatmap": [
                {"start_time": 120.0, "end_time": 150.0, "value": 0.92},
                {"start_time": 30.0, "end_time": 60.0, "value": 0.65},
                "invalid-string-entry",
                {"start_time": 90.0, "end_time": 90.0, "value": 0.8},
                {"start_time": 10.0, "end_time": 20.0, "value": 1.5},
                {"start_time": 10.0, "end_time": 20.0, "value": -0.2},
                {"start_time": 10.0, "value": 0.5},
                {"start_time": 200.0, "end_time": 210.0, "value": float("nan")},
            ],
        }

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        with patch("ingest.ytdlp_fetcher.subprocess.run", side_effect=fake_run):
            meta = probe_vod_metadata(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                cookies_path=Path("cookies.txt"),
            )

        self.assertIsInstance(meta, VodMetadata)
        self.assertEqual(meta.video_id, "dQw4w9WgXcQ")
        self.assertEqual(meta.extractor, "youtube")
        self.assertEqual(meta.title, "GTA 6 Long VOD")
        self.assertEqual(meta.duration_sec, 7200.0)
        self.assertFalse(meta.is_live)
        self.assertEqual(meta.estimated_filesize_bytes, 3_510_000_000)
        self.assertEqual(len(meta.heatmap), 2)
        self.assertEqual(meta.heatmap[0].start_time, 30.0)
        self.assertEqual(meta.heatmap[1].start_time, 120.0)

        cmd = seen_cmds[0]
        self.assertIn("--skip-download", cmd)
        self.assertIn("--dump-single-json", cmd)
        self.assertIn("--no-playlist", cmd)
        self.assertIn("--cookies", cmd)
        self.assertNotIn("--download-archive", cmd)

    def test_missing_heatmap_livestream_and_bitrate_fallback(self) -> None:
        payload = {
            "id": "live123",
            "extractor": "twitch",
            "title": "Active Stream",
            "duration": None,
            "is_live": True,
            "live_status": "is_live",
            "heatmap": None,
        }
        with patch(
            "ingest.ytdlp_fetcher.subprocess.run",
            return_value=subprocess.CompletedProcess(["yt-dlp"], 0, stdout=json.dumps(payload), stderr=""),
        ):
            live_meta = probe_vod_metadata("https://twitch.tv/live123")
        self.assertTrue(live_meta.is_live)
        self.assertEqual(live_meta.duration_sec, 0.0)
        self.assertEqual(live_meta.heatmap, [])
        self.assertIsNone(live_meta.estimated_filesize_bytes)

        bitrate_payload = {
            "id": "br123",
            "extractor_key": "Youtube",
            "title": "Bitrate Est",
            "duration": 100.0,
            "formats": [
                {"height": 720, "vcodec": "avc1", "acodec": "none", "tbr": 2000.0},
                {"vcodec": "none", "acodec": "mp4a", "abr": 128.0},
            ],
        }
        with patch(
            "ingest.ytdlp_fetcher.subprocess.run",
            return_value=subprocess.CompletedProcess(
                ["yt-dlp"], 0, stdout=json.dumps(bitrate_payload), stderr=""
            ),
        ):
            br_meta = probe_vod_metadata("https://youtube.com/watch?v=br123")
        self.assertEqual(br_meta.estimated_filesize_bytes, 26_600_000)

        with patch(
            "ingest.ytdlp_fetcher.subprocess.run",
            return_value=subprocess.CompletedProcess(["yt-dlp"], 1, stdout="", stderr="network error"),
        ):
            with self.assertRaises(YtdlpError):
                probe_vod_metadata("https://youtube.com/watch?v=fail")


class TestDownloadAudioAndSections(unittest.TestCase):
    def test_timestamp_formatting(self) -> None:
        self.assertEqual(format_section_timestamp(0.0), "00:00:00.000")
        self.assertEqual(format_section_timestamp(3661.25), "01:01:01.250")
        self.assertEqual(format_section_spec(65.5, 130.75), "*00:01:05.500-00:02:10.750")

    def test_download_audio_only_flags_and_no_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "work"
            cookies = Path(tmp) / "cookies.txt"
            cookies.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
            seen_cmds: list[list[str]] = []

            def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(cmd)
                audio_file = out_dir / "pass1_audio.m4a"
                audio_file.write_bytes(b"a" * 4096)
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=f"OMNICLIPS_RESULT:vid123\t{audio_file}\n",
                    stderr="",
                )

            with patch("ingest.ytdlp_fetcher.subprocess.run", side_effect=fake_run):
                audio_path, size_bytes = download_audio_only(
                    "https://www.youtube.com/watch?v=vid123",
                    out_dir,
                    cookies_path=cookies,
                )

            self.assertEqual(audio_path, out_dir / "pass1_audio.m4a")
            self.assertEqual(size_bytes, 4096)
            cmd = seen_cmds[0]
            self.assertIn("-f", cmd)
            self.assertEqual(cmd[cmd.index("-f") + 1], "bestaudio/best")
            self.assertIn("--no-playlist", cmd)
            self.assertIn("--cookies", cmd)
            self.assertNotIn("--download-archive", cmd)

    def test_download_sections_flags_sleep_duration_and_no_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sections"
            cookies = Path(tmp) / "cookies.txt"
            cookies.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
            seen_cmds: list[list[str]] = []
            sleep_calls: list[float] = []

            def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(cmd)
                idx = len(seen_cmds)
                mp4_path = out_dir / f"section_{idx:03d}.mp4"
                _write_synthetic_mp4(mp4_path, duration_sec=1.0, fps=10)
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=f"OMNICLIPS_RESULT:vid123\t{mp4_path}\n",
                    stderr="",
                )

            cfg = IngestConfig(inter_section_delay_sec=1.25)
            windows = [(10.0, 30.0, 0.7), (33.0, 50.0, 0.9), (200.0, 260.0, 0.8)]

            with (
                patch("ingest.ytdlp_fetcher.subprocess.run", side_effect=fake_run),
                patch("ingest.ytdlp_fetcher.time.sleep", side_effect=sleep_calls.append),
            ):
                sections = download_sections(
                    "https://www.youtube.com/watch?v=vid123",
                    windows,
                    out_dir,
                    cfg,
                    cookies_path=cookies,
                )

            self.assertEqual(len(sections), 2)
            self.assertEqual(len(seen_cmds), 2)
            self.assertEqual(sleep_calls, [1.25])

            self.assertEqual(sections[0].section_id, "section_001")
            self.assertEqual(sections[0].vod_start_sec, 10.0)
            self.assertEqual(sections[0].vod_end_sec, 50.0)
            self.assertEqual(sections[0].peak_heatmap_value, 0.9)
            self.assertGreater(sections[0].filesize_bytes, 0)
            self.assertEqual(sections[0].actual_duration_sec, 1.0)

            self.assertEqual(sections[1].section_id, "section_002")
            self.assertEqual(sections[1].vod_start_sec, 200.0)
            self.assertEqual(sections[1].vod_end_sec, 260.0)

            for cmd, expected_spec in zip(
                seen_cmds,
                ["*00:00:10.000-00:00:50.000", "*00:03:20.000-00:04:20.000"],
                strict=True,
            ):
                self.assertIn("--download-sections", cmd)
                self.assertEqual(cmd[cmd.index("--download-sections") + 1], expected_spec)
                self.assertIn("--force-keyframes-at-cuts", cmd)
                self.assertIn("--compat-options", cmd)
                self.assertEqual(cmd[cmd.index("--compat-options") + 1], "no-direct-merge")
                self.assertIn("-f", cmd)
                self.assertEqual(
                    cmd[cmd.index("-f") + 1],
                    "bestvideo[height<=1080]+bestaudio/best[height<=1080]",
                )
                self.assertIn("--merge-output-format", cmd)
                self.assertEqual(cmd[cmd.index("--merge-output-format") + 1], "mp4")
                self.assertIn("--no-playlist", cmd)
                self.assertIn("--cookies", cmd)
                self.assertNotIn("--download-archive", cmd)

    def test_download_sections_optional_flags_and_single_section_no_sleep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sections"
            seen_cmds: list[list[str]] = []
            sleep_calls: list[float] = []

            def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(cmd)
                mp4_path = out_dir / "section_001.mp4"
                mp4_path.write_bytes(b"non-media-dummy")
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=f"OMNICLIPS_RESULT:vid123\t{mp4_path}\n",
                    stderr="",
                )

            cfg = IngestConfig(
                max_video_height=720,
                use_no_direct_merge=False,
                force_keyframes_at_cuts=False,
            )
            with (
                patch("ingest.ytdlp_fetcher.subprocess.run", side_effect=fake_run),
                patch("ingest.ytdlp_fetcher.time.sleep", side_effect=sleep_calls.append),
            ):
                sections = download_sections(
                    "https://www.youtube.com/watch?v=vid123",
                    [(5.0, 25.0)],
                    out_dir,
                    cfg,
                )

            self.assertEqual(len(sections), 1)
            self.assertEqual(sleep_calls, [])
            self.assertIsNone(sections[0].actual_duration_sec)
            cmd = seen_cmds[0]
            self.assertNotIn("--force-keyframes-at-cuts", cmd)
            self.assertNotIn("--compat-options", cmd)
            self.assertEqual(
                cmd[cmd.index("-f") + 1],
                "bestvideo[height<=720]+bestaudio/best[height<=720]",
            )
            self.assertNotIn("--download-archive", cmd)

    def test_probe_media_duration_ffprobe_fallback_and_fetcher_wrappers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dummy_mp4 = tmp_dir / "clip.mp4"
            dummy_mp4.write_bytes(b"stub")

            orig_import = builtins.__import__

            def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
                if name == "av":
                    raise ImportError("mocked missing av")
                return orig_import(name, *args, **kwargs)

            with (
                patch("builtins.__import__", side_effect=fake_import),
                patch(
                    "ingest.ytdlp_fetcher.subprocess.run",
                    return_value=subprocess.CompletedProcess(["ffprobe"], 0, stdout="42.345\n", stderr=""),
                ),
            ):
                dur = probe_media_duration_sec(dummy_mp4)
            self.assertEqual(dur, 42.345)

            cfg = _make_test_config(tmp_dir)
            fetcher = YtdlpFetcher(cfg)
            cookies_file = cfg.paths.ytdlp_cookies
            cookies_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

            legacy_cmd = fetcher.build_command(
                "https://www.youtube.com/watch?v=live1",
                live_from_start=True,
                binary="yt-dlp",
            )
            self.assertIn("--live-from-start", legacy_cmd)
            self.assertIn("--cookies", legacy_cmd)
            self.assertIn("--download-archive", legacy_cmd)

            with (
                patch.object(fetcher, "_resolve_binary", return_value="yt-dlp"),
                patch(
                    "ingest.ytdlp_fetcher.subprocess.run",
                    return_value=subprocess.CompletedProcess(
                        ["yt-dlp"],
                        0,
                        stdout=json.dumps(
                            {
                                "id": "wrap1",
                                "extractor_key": "Youtube",
                                "title": "Wrapped",
                                "duration": 1800.0,
                            }
                        ),
                        stderr="",
                    ),
                ) as mock_run,
            ):
                wrapped_meta = fetcher.probe_vod_metadata("https://www.youtube.com/watch?v=wrap1")
                self.assertEqual(wrapped_meta.video_id, "wrap1")
                self.assertIn(str(cookies_file), mock_run.call_args[0][0])

            audio_out = tmp_dir / "audio_wrap"
            with (
                patch.object(fetcher, "_resolve_binary", return_value="yt-dlp"),
                patch(
                    "ingest.ytdlp_fetcher.subprocess.run",
                    side_effect=lambda cmd, **kw: (
                        audio_out.mkdir(parents=True, exist_ok=True),
                        (audio_out / "pass1_audio.m4a").write_bytes(b"12345"),
                        subprocess.CompletedProcess(
                            cmd, 0, stdout=f"OMNICLIPS_RESULT:wrap1\t{audio_out / 'pass1_audio.m4a'}\n", stderr=""
                        ),
                    )[-1],
                ),
            ):
                a_path, a_bytes = fetcher.download_audio_only(
                    "https://www.youtube.com/watch?v=wrap1",
                    audio_out,
                )
                self.assertEqual(a_bytes, 5)
                self.assertEqual(a_path.name, "pass1_audio.m4a")

            sec_out = tmp_dir / "sec_wrap"
            with (
                patch.object(fetcher, "_resolve_binary", return_value="yt-dlp"),
                patch(
                    "ingest.ytdlp_fetcher.subprocess.run",
                    side_effect=lambda cmd, **kw: (
                        sec_out.mkdir(parents=True, exist_ok=True),
                        (sec_out / "section_001.mp4").write_bytes(b"mp4bytes"),
                        subprocess.CompletedProcess(
                            cmd, 0, stdout=f"OMNICLIPS_RESULT:wrap1\t{sec_out / 'section_001.mp4'}\n", stderr=""
                        ),
                    )[-1],
                ),
            ):
                secs = fetcher.download_sections(
                    "https://www.youtube.com/watch?v=wrap1",
                    [(10.0, 40.0)],
                    sec_out,
                )
                self.assertEqual(len(secs), 1)
                self.assertEqual(secs[0].filesize_bytes, 8)

            self.assertFalse(fetcher.is_in_archive("youtube", "wrap1"))
            self.assertTrue(fetcher.record_in_archive("youtube", "wrap1"))
            self.assertTrue(fetcher.is_in_archive("youtube", "wrap1"))


class TestArchiveHelpers(unittest.TestCase):
    def test_is_in_archive_and_record_deduplication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "nested" / "archive.txt"
            self.assertFalse(is_in_archive(archive_path, "youtube", "NwQKirh2dxE"))

            added_1 = record_in_archive(archive_path, "Youtube", "NwQKirh2dxE")
            self.assertTrue(added_1)
            self.assertTrue(is_in_archive(archive_path, "youtube", "NwQKirh2dxE"))
            self.assertTrue(is_in_archive(archive_path, "YOUTUBE", "NwQKirh2dxE"))
            self.assertFalse(is_in_archive(archive_path, "youtube", "nwqkirh2dxe"))

            added_dup = record_in_archive(archive_path, "youtube", "NwQKirh2dxE")
            self.assertFalse(added_dup)
            lines = archive_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines, ["youtube NwQKirh2dxE"])

    def test_record_in_archive_handles_missing_trailing_newline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "archive.txt"
            archive_path.write_text("youtube first123", encoding="utf-8")
            self.assertTrue(record_in_archive(archive_path, "twitch", "second456"))
            self.assertEqual(
                archive_path.read_text(encoding="utf-8").splitlines(),
                ["youtube first123", "twitch second456"],
            )


if __name__ == "__main__":
    unittest.main()
