"""Unit tests for RFC-004 Checkpoint 4C: DiscoveryRadar and opt-in Multi-Language Translator."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pysubs2
import yaml

import orchestrator
from assembly.captions import CaptionRenderer
from assembly.translator import (
    BaseCaptionTranslator,
    GeminiCaptionTranslator,
    LocalGlossaryTranslator,
    translate_ass_file,
)
from ingest.discovery import (
    DiscoveryRadar,
    format_discovery_table,
    load_archived_video_ids,
    pick_discovery_candidate,
)
from orchestrator import OmniClipsOrchestrator
from schemas import (
    AppConfig,
    ClipSpec,
    JobManifest,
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


class _SpyTranslator(BaseCaptionTranslator):
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping
        self.calls: list[tuple[list[str], str]] = []

    def translate_batch(self, texts: list[str], target_lang: str) -> list[str]:
        self.calls.append((list(texts), target_lang))
        return [self.mapping.get(t, t) for t in texts]


class TestDiscoveryRadar(unittest.TestCase):
    def test_vod_ranking_shorts_exclusion_hours_filter_archive_and_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.discovery.top_results = 3
            cfg.discovery.default_hours = 24

            archive_file = cfg.paths.ytdlp_archive
            archive_file.parent.mkdir(parents=True, exist_ok=True)
            archive_content = "# comment\nyoutube vid_fast\nyoutube vid_other\n"
            archive_file.write_text(archive_content, encoding="utf-8")

            cookies_file = cfg.paths.ytdlp_cookies
            cookies_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

            radar = DiscoveryRadar(cfg)
            cmd = radar.build_command("gta 6", mode="vod", fetch_limit=15, ytdlp_bin="yt-dlp")
            self.assertIn("--flat-playlist", cmd)
            self.assertIn("--dump-single-json", cmd)
            self.assertIn("--cookies", cmd)
            self.assertNotIn("--download-archive", cmd)
            self.assertEqual(cmd[-1], "ytsearch15:gta 6")

            url_cmd = radar.build_command(
                "https://www.youtube.com/@SomeCreator/videos",
                fetch_limit=12,
                ytdlp_bin="yt-dlp",
            )
            self.assertIn("--playlist-end", url_cmd)
            self.assertEqual(url_cmd[-1], "https://www.youtube.com/@SomeCreator/videos")

            now_ts = time.time()
            payload = {
                "entries": [
                    {
                        "id": "vid_short_dur",
                        "title": "Quick Short",
                        "duration": 58,
                        "view_count": 500_000,
                        "timestamp": now_ts - 3600,
                        "channel": "ShortsChan",
                    },
                    {
                        "id": "vid_short_url",
                        "title": "Short URL",
                        "url": "https://www.youtube.com/shorts/vid_short_url",
                        "duration": 180,
                        "view_count": 500_000,
                        "timestamp": now_ts - 3600,
                    },
                    {
                        "id": "vid_live",
                        "title": "Active Live",
                        "is_live": True,
                        "live_status": "is_live",
                        "concurrent_view_count": 9000,
                        "duration": None,
                        "timestamp": now_ts - 1800,
                    },
                    {
                        "id": "vid_old",
                        "title": "Too Old VOD",
                        "duration": 3600,
                        "view_count": 900_000,
                        "timestamp": now_ts - (48 * 3600),
                        "channel": "OldChan",
                    },
                    {
                        "id": "vid_fast",
                        "title": "Fast Viral VOD",
                        "duration": 2400,
                        "view_count": 10_000,
                        "timestamp": now_ts - 3600,
                        "channel": "FastCreator",
                    },
                    {
                        "id": "vid_med",
                        "title": "Steady VOD",
                        "duration": 3600,
                        "view_count": 20_000,
                        "timestamp": now_ts - (10 * 3600),
                        "channel": "MedCreator",
                    },
                    {
                        "id": "vid_nodate",
                        "title": "Missing Timestamp VOD",
                        "duration": 1800,
                        "view_count": 12_000,
                        "channel": "NoDateChan",
                    },
                ]
            }
            fake_proc = subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")

            with (
                patch.object(radar, "_resolve_ytdlp", return_value="yt-dlp"),
                patch("ingest.discovery.subprocess.run", return_value=fake_proc),
            ):
                candidates = radar.discover("gta 6", mode="vod", hours=24, top=3, now_ts=now_ts)

            self.assertEqual(
                [c.video_id for c in candidates],
                ["vid_fast", "vid_med", "vid_nodate"],
            )
            self.assertEqual(candidates[0].views_per_hour, 10000.0)
            self.assertTrue(candidates[0].already_archived)
            self.assertFalse(candidates[1].already_archived)
            self.assertIsNone(candidates[2].age_hours)
            self.assertEqual(candidates[2].views_per_hour, 500.0)
            self.assertEqual(archive_file.read_text(encoding="utf-8"), archive_content)
            self.assertEqual(load_archived_video_ids(archive_file), {"vid_fast", "vid_other"})

            snapshots = list(cfg.paths.work_dir.glob("discovery_gta_6_*.json"))
            self.assertEqual(len(snapshots), 1)
            snap_data = json.loads(snapshots[0].read_text(encoding="utf-8"))
            self.assertEqual(len(snap_data["candidates"]), 3)

            table = format_discovery_table(candidates, mode="vod")
            self.assertIn("[ARCHIVED]", table)
            self.assertIn("FastCreator", table)

    def test_live_mode_sorts_by_concurrent_viewers_and_falls_back_to_view_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            radar = DiscoveryRadar(cfg)
            entries = [
                {"id": "vod_1", "title": "Not Live", "is_live": False, "view_count": 999999},
                {
                    "id": "live_low",
                    "title": "Small Stream",
                    "is_live": True,
                    "concurrent_view_count": 450,
                    "channel": "SmallLive",
                },
                {
                    "id": "live_top",
                    "title": "Main Stream",
                    "live_status": "is_live",
                    "concurrent_view_count": 12500,
                    "channel": "BigLive",
                },
                {
                    "id": "live_fallback",
                    "title": "Fallback Viewers",
                    "is_live": True,
                    "view_count": 3200,
                    "channel": "MidLive",
                },
            ]
            cands = radar.parse_entries(entries, mode="live", top=5)
            self.assertEqual(
                [c.video_id for c in cands],
                ["live_top", "live_fallback", "live_low"],
            )
            self.assertEqual(cands[0].concurrent_viewers, 12500)
            self.assertEqual(cands[1].concurrent_viewers, 3200)
            table = format_discovery_table(cands, mode="live")
            self.assertIn("Viewers", table)
            self.assertIn("12,500", table)


class TestDiscoverCliHandoff(unittest.TestCase):
    def test_discover_pick_wires_candidate_and_creator_without_breaking_legacy_cli(self) -> None:
        legacy_args = orchestrator.build_arg_parser().parse_args(["--local", "vod.mp4", "--dry-run"])
        self.assertEqual(legacy_args.source, Path("vod.mp4"))
        legacy_url = orchestrator.build_arg_parser().parse_args(["--url", "https://youtu.be/xyz", "--dry-run"])
        self.assertEqual(legacy_url.source_url, "https://youtu.be/xyz")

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

            now_ts = time.time()
            payload = {
                "entries": [
                    {
                        "id": "pick_vid_1",
                        "title": "Picked GTA 6 VOD",
                        "webpage_url": "https://www.youtube.com/watch?v=pick_vid_1",
                        "channel": "StreamLegend",
                        "duration": 3600,
                        "view_count": 24000,
                        "timestamp": now_ts - 7200,
                    }
                ]
            }
            fake_proc = subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")

            captured: list[tuple[JobManifest, dict]] = []

            def spy_run(self_orch, manifest, **kwargs):
                captured.append((manifest, kwargs))
                return manifest

            with (
                patch("ingest.discovery.DiscoveryRadar._resolve_ytdlp", return_value="yt-dlp"),
                patch("ingest.discovery.subprocess.run", return_value=fake_proc),
                patch.object(OmniClipsOrchestrator, "run", autospec=True, side_effect=spy_run),
            ):
                rc = orchestrator.main(
                    [
                        "discover",
                        "--config",
                        str(cfg_path),
                        "--query",
                        "gta 6",
                        "--pick",
                        "1",
                        "--no-save",
                        "--dry-run",
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(len(captured), 1)
            picked_manifest, run_kwargs = captured[0]
            self.assertEqual(picked_manifest.job_id, "pick_vid_1")
            self.assertEqual(picked_manifest.creator_name, "StreamLegend")
            self.assertIsNotNone(picked_manifest.discovery_candidate)
            self.assertEqual(picked_manifest.discovery_candidate.video_id, "pick_vid_1")
            self.assertEqual(run_kwargs["source_url"], "https://www.youtube.com/watch?v=pick_vid_1")
            self.assertEqual(run_kwargs["creator_name"], "StreamLegend")

            with (
                patch("ingest.discovery.DiscoveryRadar._resolve_ytdlp", return_value="yt-dlp"),
                patch("ingest.discovery.subprocess.run", return_value=fake_proc),
            ):
                with self.assertRaises(SystemExit):
                    orchestrator.main(
                        [
                            "discover",
                            "--config",
                            str(cfg_path),
                            "--query",
                            "gta 6",
                            "--pick",
                            "99",
                            "--no-save",
                        ]
                    )

            with self.assertRaises(ValueError):
                pick_discovery_candidate([], 1)


class TestMultilangTranslatorAndCaptions(unittest.TestCase):
    def test_translate_ass_preserves_timestamps_layers_styles_and_zero_overlaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            renderer = CaptionRenderer(cfg)

            words = [
                WordTimestamp(word="Watch", start=0.10, end=0.40, speaker="SPEAKER_00"),
                WordTimestamp(word="this", start=0.42, end=0.70, speaker="SPEAKER_00"),
                WordTimestamp(word="clutch!", start=0.72, end=1.20, speaker="SPEAKER_00"),
            ]
            transcript = TranscriptDocument.from_segments(
                backend="whisper_stable",
                audio_path=tmp_dir / "vocals.wav",
                segments=[],
            )
            transcript.words = words
            clip = ClipSpec(
                clip_id="c_tr",
                start_sec=0.0,
                end_sec=6.0,
                title="Clutch",
                crop_mode="split_facecam_gameplay",
                hook_text="Wait until the ending!",
            )
            src_ass = tmp_dir / "c_tr.ass"
            renderer.generate_clip_subtitles(clip, transcript, src_ass)
            src_subs = pysubs2.load(str(src_ass), encoding="utf-8")

            spy = _SpyTranslator(
                {
                    "Watch this clutch!": "Mira esta gran jugada!",
                    "Wait until the ending!": "Espera hasta el gran final!",
                }
            )
            out_ass = tmp_dir / "c_tr.es.ass"
            translate_ass_file(src_ass, "es", spy, out_ass)

            self.assertEqual(len(spy.calls), 1)
            self.assertEqual(spy.calls[0][1], "es")
            self.assertEqual(
                set(spy.calls[0][0]),
                {"Watch this clutch!", "Wait until the ending!"},
            )

            out_subs = pysubs2.load(str(out_ass), encoding="utf-8")
            self.assertEqual(out_subs.info["WrapStyle"], "0")
            self.assertEqual(int(out_subs.styles["HookTitle"].borderstyle), 3)
            self.assertEqual(
                out_subs.styles["HookTitle"].marginv,
                src_subs.styles["HookTitle"].marginv,
            )
            self.assertEqual(len(out_subs.events), len(src_subs.events))

            dialogue_evs = [ev for ev in out_subs.events if ev.style != "HookTitle"]
            hook_evs = [ev for ev in out_subs.events if ev.style == "HookTitle"]
            self.assertEqual(len(hook_evs), 1)
            self.assertEqual(hook_evs[0].layer, 1)
            self.assertTrue(hook_evs[0].text.startswith(r"{\fad(120,180)}"))
            self.assertIn(r"\N", hook_evs[0].text)
            self.assertIn("Espera hasta el", hook_evs[0].text)

            for src_ev, dst_ev in zip(src_subs.events, out_subs.events):
                self.assertEqual(dst_ev.start, src_ev.start)
                self.assertEqual(dst_ev.end, src_ev.end)
                self.assertEqual(dst_ev.layer, src_ev.layer)
                self.assertEqual(dst_ev.style, src_ev.style)

            for idx, ev in enumerate(dialogue_evs):
                self.assertEqual(ev.layer, 0)
                self.assertIn(r"\fscy106", ev.text)
                self.assertIn("jugada!", ev.text)
                if idx > 0:
                    self.assertLessEqual(dialogue_evs[idx - 1].end, ev.start)

    def test_gemini_translator_success_and_graceful_fallback(self) -> None:
        fallback = LocalGlossaryTranslator(glossary={"id": {"Watch this": "Tonton ini"}})

        class _GoodModels:
            def generate_content(self, **kwargs):
                return SimpleNamespace(
                    parsed=None,
                    text=json.dumps({"translations": ["Tonton ini sekarang", "Tunggu akhir"]}),
                )

        good_client = SimpleNamespace(models=_GoodModels())
        tr_ok = GeminiCaptionTranslator(fallback=fallback, client=good_client)
        self.assertEqual(
            tr_ok.translate_batch(["Watch this now", "Wait end"], "id"),
            ["Tonton ini sekarang", "Tunggu akhir"],
        )

        class _BrokenModels:
            def generate_content(self, **kwargs):
                raise RuntimeError("503 Quota Exceeded")

        bad_client = SimpleNamespace(models=_BrokenModels())
        tr_fb = GeminiCaptionTranslator(fallback=fallback, client=bad_client)
        self.assertEqual(
            tr_fb.translate_batch(["Watch this", "Unmapped phrase"], "id"),
            ["Tonton ini", "Unmapped phrase"],
        )

    def test_caption_renderer_multilang_opt_in_and_render_translated_videos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            glossary_file = tmp_dir / "glossary.json"
            glossary_file.write_text(
                json.dumps(
                    {
                        "es": {"Watch this": "Mira esto", "Big Hook": "Gran Gancho"},
                        "id": {"Watch this": "Tonton ini", "Big Hook": "Judul Keren"},
                    }
                ),
                encoding="utf-8",
            )

            words = [
                WordTimestamp(word="Watch", start=0.10, end=0.50, speaker="SPEAKER_00"),
                WordTimestamp(word="this", start=0.52, end=1.00, speaker="SPEAKER_00"),
            ]
            transcript = TranscriptDocument.from_segments(
                backend="whisper_stable",
                audio_path=tmp_dir / "vocals.wav",
                segments=[],
            )
            transcript.words = words

            clip_default = ClipSpec(
                clip_id="c_def",
                start_sec=0.0,
                end_sec=5.0,
                title="Def",
                hook_text="Big Hook",
            )
            CaptionRenderer(cfg).generate_clip_subtitles(
                clip_default,
                transcript,
                tmp_dir / "captions" / "c_def.ass",
            )
            self.assertEqual(clip_default.multilang_subtitles, {})

            cfg.assembly.captions.multilang.enabled = True
            cfg.assembly.captions.multilang.target_languages = ["es", "id"]
            cfg.assembly.captions.multilang.glossary_path = str(glossary_file)
            cfg.assembly.captions.multilang.render_translated_videos = True

            clip_ml = ClipSpec(
                clip_id="c_ml",
                start_sec=0.0,
                end_sec=5.0,
                title="ML",
                crop_mode="blurred_bg",
                hook_text="Big Hook",
            )
            renderer = CaptionRenderer(cfg)
            ass_out = tmp_dir / "captions" / "c_ml.ass"
            renderer.generate_clip_subtitles(clip_ml, transcript, ass_out)

            self.assertEqual(sorted(clip_ml.multilang_subtitles.keys()), ["es", "id"])
            es_ass = Path(clip_ml.multilang_subtitles["es"])
            id_ass = Path(clip_ml.multilang_subtitles["id"])
            self.assertTrue(es_ass.is_file())
            self.assertTrue(id_ass.is_file())
            es_text = es_ass.read_text(encoding="utf-8")
            id_text = id_ass.read_text(encoding="utf-8")
            self.assertIn("Mira", es_text)
            self.assertIn("esto", es_text)
            self.assertIn("Gran Gancho", es_text)
            self.assertIn("Tonton", id_text)
            self.assertIn("ini", id_text)
            self.assertIn("Judul Keren", id_text)

            src_vid = tmp_dir / "vod.mp4"
            src_vid.write_bytes(b"stub")
            out_mp4 = tmp_dir / "clips" / "c_ml.mp4"

            pass1_json = json.dumps(
                {
                    "input_i": "-18.0",
                    "input_tp": "-2.0",
                    "input_lra": "6.0",
                    "input_thresh": "-28.0",
                    "target_offset": "0.0",
                }
            )
            recorded_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                recorded_cmds.append(cmd)
                if len(recorded_cmds) == 1:
                    return subprocess.CompletedProcess([], 0, stdout="", stderr=pass1_json)
                return subprocess.CompletedProcess([], 0, stdout="", stderr="")

            with (
                patch.object(renderer, "_resolve_ffmpeg", return_value="ffmpeg"),
                patch("assembly.captions.subprocess.run", side_effect=fake_run),
            ):
                renderer.render_clip(clip_ml, src_vid, out_mp4)

            self.assertEqual(len(recorded_cmds), 4)
            outputs = [cmd[-1] for cmd in recorded_cmds[1:]]
            self.assertEqual(
                outputs,
                [
                    str(out_mp4),
                    str(out_mp4.with_name("c_ml_es.mp4")),
                    str(out_mp4.with_name("c_ml_id.mp4")),
                ],
            )
            self.assertIn("linear=true", recorded_cmds[2][recorded_cmds[2].index("-filter_complex") + 1])
            self.assertIn("linear=true", recorded_cmds[3][recorded_cmds[3].index("-filter_complex") + 1])


if __name__ == "__main__":
    unittest.main()
