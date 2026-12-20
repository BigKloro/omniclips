"""Unit tests for Checkpoint 3C per-clip assembly, multi-producer NLE export sync, and web bridge."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pysubs2
import yaml
from fastapi import HTTPException
from fastapi.testclient import TestClient

from assembly.captions import CaptionRenderer
from assembly.slicer import MediaMetadata, SliceResult, VideoSlicer
from orchestrator import OmniClipsOrchestrator
from post.project_exporters import ProjectExporter, build_kdenlive_xml, build_shotcut_xml
from schemas import (
    AppConfig,
    ClipAudioStats,
    ClipSpec,
    ClipTracking,
    CropBox,
    DownloadedSection,
    EditSegment,
    IngestStats,
    JobManifest,
    LayoutSegment,
    SplitScreenLayout,
    TrackingDocument,
    TranscriptDocument,
    TranscriptSegment,
    WordTimestamp,
)
from web.bridge import _resolve_job_section_file, _resolve_manifest_media, create_app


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
    branding_raw = raw.get("assembly", {}).get("branding")
    if isinstance(branding_raw, dict):
        if isinstance(branding_raw.get("watermark"), dict):
            branding_raw["watermark"]["enabled"] = False
        if isinstance(branding_raw.get("outro"), dict):
            branding_raw["outro"]["enabled"] = False
    return AppConfig.model_validate(raw)


def _make_split_tracking(clip_id: str, start_sec: float, end_sec: float) -> ClipTracking:
    split = SplitScreenLayout(
        facecam_crop=CropBox(x=10, y=10, width=320, height=220),
        gameplay_crop=CropBox(x=400, y=0, width=1080, height=1080),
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
        layout_segments=[
            LayoutSegment(
                start_sec=start_sec,
                end_sec=end_sec,
                crop_mode="split_facecam_gameplay",
                facecam_ratio=0.35,
                split_layout=split,
            )
        ],
        frames=[],
    )


def _make_word_doc(audio_path: Path, words: list[tuple[str, float, float]]) -> TranscriptDocument:
    wts = [
        WordTimestamp(word=text, start=s, end=e, probability=0.95, speaker="SPEAKER_00")
        for text, s, e in words
    ]
    seg = TranscriptSegment(
        segment_id=0,
        start=wts[0].start,
        end=wts[-1].end,
        text=" ".join(w.word for w in wts),
        speaker="SPEAKER_00",
        words=wts,
    )
    return TranscriptDocument.from_segments(
        backend="whisper_stable",
        audio_path=audio_path,
        segments=[seg],
        language="en",
    )


class TestTwoPassAssemblyAndSlicer(unittest.TestCase):
    def test_build_render_command_uses_per_clip_media_and_falls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            renderer = CaptionRenderer(cfg)

            legacy_src = tmp_dir / "legacy_vod.mp4"
            legacy_voc = tmp_dir / "legacy_vocals.wav"
            legacy_acc = tmp_dir / "legacy_acc.wav"
            sec_src = tmp_dir / "sections" / "section_001.mp4"
            sec_voc = tmp_dir / "sections" / "section_001" / "vocals.wav"
            sec_acc = tmp_dir / "sections" / "section_001" / "no_vocals.wav"
            ass_path = tmp_dir / "c1.ass"
            out_mp4 = tmp_dir / "c1.mp4"

            clip_two_pass = ClipSpec(
                clip_id="clip_001",
                start_sec=12.0,
                end_sec=42.0,
                title="Two-Pass Clip",
                clip_source_path=sec_src,
                clip_vocals_path=sec_voc,
                clip_accompaniment_path=sec_acc,
                section_offset_sec=600.0,
                vod_start_sec=612.0,
                vod_end_sec=642.0,
            )
            stats = {
                "input_i": -18.5,
                "input_tp": -2.1,
                "input_lra": 6.0,
                "input_thresh": -28.5,
                "target_offset": 0.0,
            }
            cmd = renderer.build_render_command(
                legacy_src,
                ass_path,
                out_mp4,
                clip_two_pass,
                audio_override=legacy_voc,
                accompaniment_path=legacy_acc,
                loudnorm_stats=stats,
            )

            self.assertIn("-copyts", cmd)
            self.assertIn("-start_at_zero", cmd)
            self.assertIn("-ss", cmd)
            self.assertEqual(cmd[cmd.index("-ss") + 1], "7.000")
            inputs = [cmd[idx + 1] for idx, tok in enumerate(cmd) if tok == "-i"]
            self.assertEqual(inputs, [str(sec_src), str(sec_voc), str(sec_acc)])

            fc = cmd[cmd.index("-filter_complex") + 1]
            self.assertIn("trim=start=12.000:end=42.000", fc)
            self.assertIn("atrim=start=12.000:end=42.000", fc)
            self.assertIn("amix=inputs=2:duration=shortest:normalize=0", fc)
            self.assertIn("loudnorm=", fc)
            self.assertIn("aresample=48000,afade=t=in", fc)

            clip_legacy = ClipSpec(
                clip_id="clip_legacy",
                start_sec=12.0,
                end_sec=42.0,
                title="Legacy Clip",
            )
            cmd_legacy = renderer.build_render_command(
                legacy_src,
                ass_path,
                out_mp4,
                clip_legacy,
                audio_override=legacy_voc,
                accompaniment_path=legacy_acc,
            )
            inputs_legacy = [cmd_legacy[idx + 1] for idx, tok in enumerate(cmd_legacy) if tok == "-i"]
            self.assertEqual(inputs_legacy, [str(legacy_src), str(legacy_voc), str(legacy_acc)])

    def test_generate_clip_subtitles_resolves_per_clip_and_vod_global_with_zero_overlaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            renderer = CaptionRenderer(cfg)

            job_work = cfg.paths.work_dir / "tp_job"
            sec_mp4 = job_work / "sections" / "section_001.mp4"
            sec_mp4.parent.mkdir(parents=True, exist_ok=True)
            sec_mp4.write_bytes(b"mp4")

            per_clip_t = job_work / "transcripts" / "clip_001.json"
            per_clip_doc = _make_word_doc(
                sec_mp4,
                [
                    ("First", 5.0, 5.4),
                    ("part!", 5.4, 5.9),
                    ("skipped", 15.0, 15.6),
                    ("Second", 22.0, 22.5),
                    ("part!", 22.5, 23.0),
                ],
            )
            per_clip_doc.save(per_clip_t)
            dummy_global = _make_word_doc(sec_mp4, [("unrelated", 999.0, 999.5)])

            clip = ClipSpec(
                clip_id="clip_001",
                start_sec=5.0,
                end_sec=25.0,
                title="JumpCut Two-Pass",
                clip_source_path=sec_mp4,
                section_offset_sec=600.0,
                edit_segments=[
                    EditSegment(start_sec=5.0, end_sec=10.0),
                    EditSegment(start_sec=21.0, end_sec=25.0),
                ],
            )
            ass_out = job_work / "captions" / "clip_001.ass"
            renderer.generate_clip_subtitles(
                clip,
                dummy_global,
                ass_out,
                clip_tracking=_make_split_tracking("clip_001", 5.0, 25.0),
                work_dir=job_work,
            )
            subs = pysubs2.load(str(ass_out), encoding="utf-8")
            self.assertEqual(subs.info["WrapStyle"], "0")
            self.assertEqual(subs.styles["Speaker_SPEAKER_00"].alignment, 8)
            self.assertGreaterEqual(len(subs.events), 4)
            self.assertEqual(subs.events[0].start, 0)
            self.assertLess(subs.events[-1].end, 10_000)
            for idx in range(len(subs.events) - 1):
                self.assertLessEqual(subs.events[idx].end, subs.events[idx + 1].start)

            global_only_doc = _make_word_doc(
                sec_mp4,
                [("Global", 605.0, 605.5), ("word!", 605.5, 606.2)],
            )
            clip2 = ClipSpec(
                clip_id="clip_002",
                start_sec=5.0,
                end_sec=15.0,
                title="Global Fallback",
                clip_source_path=sec_mp4,
                section_offset_sec=600.0,
            )
            ass_out2 = job_work / "captions" / "clip_002.ass"
            renderer.generate_clip_subtitles(clip2, global_only_doc, ass_out2)
            subs2 = pysubs2.load(str(ass_out2), encoding="utf-8")
            self.assertEqual(len(subs2.events), 2)
            self.assertEqual(subs2.events[0].start, 0)

    def test_video_slicer_and_orchestrator_stage4_resolve_per_clip_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            job_work = cfg.paths.work_dir / "stage4_tp"
            sec1 = job_work / "sections" / "section_001.mp4"
            sec2 = job_work / "sections" / "section_002.mp4"
            voc1 = job_work / "sections" / "section_001" / "vocals.wav"
            acc1 = job_work / "sections" / "section_001" / "no_vocals.wav"
            voc2 = job_work / "sections" / "section_002" / "vocals.wav"
            acc2 = job_work / "sections" / "section_002" / "no_vocals.wav"
            for p in (sec1, sec2, voc1, acc1, voc2, acc2):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"stub")

            c1 = ClipSpec(
                clip_id="clip_001",
                start_sec=2.0,
                end_sec=32.0,
                title="Sec 1 Clip",
                clip_source_path=sec1,
                clip_vocals_path=voc1,
                clip_accompaniment_path=acc1,
            )
            c2 = ClipSpec(
                clip_id="clip_002",
                start_sec=4.0,
                end_sec=34.0,
                title="Sec 2 Clip",
                clip_source_path=sec2,
                clip_vocals_path=voc2,
                clip_accompaniment_path=acc2,
            )
            manifest = JobManifest(
                job_id="stage4_tp",
                source_path=tmp_dir / "missing_full_vod.mp4",
                clips=[c1, c2],
            )

            slicer = VideoSlicer(cfg)
            sliced_sources: list[Path] = []

            def fake_slice(self_s: Any, src: Path, out: Path, s: float, e: float, **kw: Any) -> SliceResult:
                sliced_sources.append(src)
                return SliceResult(
                    clip_id=kw["clip_id"],
                    source_path=src,
                    output_path=out,
                    requested_start_sec=s,
                    requested_end_sec=e,
                    actual_start_sec=s,
                    actual_end_sec=e,
                    trim_lead_sec=0.0,
                    packets_muxed=10,
                )

            with patch.object(VideoSlicer, "slice_segment", autospec=True, side_effect=fake_slice):
                slicer.slice_clips(manifest)
            self.assertEqual(sliced_sources, [sec1, sec2])

            _make_word_doc(sec1, [("Alpha", 2.0, 2.5), ("one!", 2.5, 3.0)]).save(
                job_work / "transcripts" / "clip_001.json"
            )
            _make_word_doc(sec2, [("Beta", 4.0, 4.5), ("two!", 4.5, 5.0)]).save(
                job_work / "transcripts" / "clip_002.json"
            )

            render_calls: list[tuple[str, Path, Path | None, Path | None]] = []

            def fake_render(self_r: Any, clip: ClipSpec, in_vid: Path, out_mp4: Path, **kw: Any) -> Path:
                render_calls.append(
                    (clip.clip_id, in_vid, kw.get("audio_override"), kw.get("accompaniment_path"))
                )
                clip.rendered_path = out_mp4
                return out_mp4

            orch = OmniClipsOrchestrator(cfg)
            meta1 = MediaMetadata(path=sec1, duration_sec=45.0, width=1920, height=1080, fps=30.0)
            meta2 = MediaMetadata(path=sec2, duration_sec=45.0, width=1920, height=1080, fps=60.0)

            with (
                patch.object(orch, "_executable_exists", return_value=True),
                patch.object(
                    VideoSlicer,
                    "inspect_media",
                    side_effect=lambda p: meta1 if p == sec1 else meta2,
                ),
                patch.object(CaptionRenderer, "render_clip", autospec=True, side_effect=fake_render),
                patch("assembly.editly_builder.EditlyCompilationBuilder.build_compilation"),
            ):
                orch.stage_4_subtitles_assembly(manifest)

            self.assertEqual(
                render_calls,
                [
                    ("clip_001", sec1, voc1, acc1),
                    ("clip_002", sec2, voc2, acc2),
                ],
            )
            self.assertTrue(c1.subtitles_path is not None and c1.subtitles_path.is_file())
            self.assertTrue(c2.subtitles_path is not None and c2.subtitles_path.is_file())


class TestMultiProducerNleExporters(unittest.TestCase):
    def test_three_clip_two_pass_kdenlive_and_shotcut_dedup_producers_and_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            sec1 = tmp_dir / "sections" / "section_001.mp4"
            sec2 = tmp_dir / "sections" / "section_002.mp4"
            voc1 = tmp_dir / "sections" / "section_001" / "vocals.wav"
            acc1 = tmp_dir / "sections" / "section_001" / "no_vocals.wav"
            voc2 = tmp_dir / "sections" / "section_002" / "vocals.wav"
            acc2 = tmp_dir / "sections" / "section_002" / "no_vocals.wav"
            for p in (sec1, sec2, voc1, acc1, voc2, acc2):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"stub")

            ass_paths: list[Path] = []
            for idx, txt in enumerate(("First", "Second", "Third"), start=1):
                ap = tmp_dir / f"c{idx}.ass"
                sub = pysubs2.SSAFile()
                sub.info["PlayResX"] = "1080"
                sub.info["PlayResY"] = "1920"
                sub.styles["Speaker_SPEAKER_00"] = pysubs2.SSAStyle(alignment=8 if idx != 2 else 2)
                sub.append(pysubs2.SSAEvent(start=100, end=1200, text=txt, style="Speaker_SPEAKER_00"))
                sub.save(str(ap), encoding="utf-8")
                ass_paths.append(ap)

            c1 = ClipSpec(
                clip_id="clip_001",
                start_sec=5.0,
                end_sec=20.0,
                title="JumpCut Split Sec1",
                crop_mode="split_facecam_gameplay",
                clip_source_path=sec1,
                clip_vocals_path=voc1,
                clip_accompaniment_path=acc1,
                subtitles_path=ass_paths[0],
                edit_segments=[
                    EditSegment(start_sec=5.0, end_sec=10.0),
                    EditSegment(start_sec=14.0, end_sec=20.0),
                ],
                audio_stats=ClipAudioStats(input_lufs=-18.0, input_true_peak_dbtp=-2.0, applied_gain_db=4.0),
            )
            c2 = ClipSpec(
                clip_id="clip_002",
                start_sec=25.0,
                end_sec=35.0,
                title="Vertical Sec1",
                crop_mode="vertical_9_16",
                clip_source_path=sec1,
                clip_vocals_path=voc1,
                clip_accompaniment_path=acc1,
                subtitles_path=ass_paths[1],
                audio_stats=ClipAudioStats(input_lufs=-16.0, input_true_peak_dbtp=-1.8, applied_gain_db=2.0),
            )
            c3 = ClipSpec(
                clip_id="clip_003",
                start_sec=2.0,
                end_sec=12.0,
                title="Split Sec2",
                crop_mode="split_facecam_gameplay",
                clip_source_path=sec2,
                clip_vocals_path=voc2,
                clip_accompaniment_path=acc2,
                subtitles_path=ass_paths[2],
                audio_stats=ClipAudioStats(input_lufs=-15.0, input_true_peak_dbtp=-1.6, applied_gain_db=1.0),
            )
            manifest = JobManifest(
                job_id="tp_nle_job",
                source_path=sec1,
                ingest_mode="two_pass_heatmap",
                clips=[c1, c2, c3],
            )
            tracking = TrackingDocument(
                source_path=sec1,
                frame_width=1920,
                frame_height=1080,
                fps=30.0,
                clips=[
                    _make_split_tracking("clip_001", 5.0, 20.0),
                    ClipTracking(
                        clip_id="clip_002",
                        start_sec=25.0,
                        end_sec=35.0,
                        crop_mode="vertical_9_16",
                        has_corner_webcam=False,
                        layout_segments=[
                            LayoutSegment(
                                start_sec=25.0,
                                end_sec=35.0,
                                crop_mode="vertical_9_16",
                                primary_crop=CropBox(x=600, y=0, width=608, height=1080),
                            )
                        ],
                        frames=[],
                    ),
                    _make_split_tracking("clip_003", 2.0, 12.0),
                ],
            )

            exports = ProjectExporter(cfg).export_all(manifest, tracking=tracking)
            self.assertIn("kdenlive", exports)
            self.assertIn("shotcut", exports)

            tl_ass = exports["kdenlive"].parent / "tp_nle_job_timeline.ass"
            self.assertTrue(tl_ass.is_file())
            tl_subs = pysubs2.load(str(tl_ass), encoding="utf-8")
            self.assertEqual(len(tl_subs.events), 3)
            self.assertEqual(tl_subs.events[0].start, 100)
            self.assertGreaterEqual(tl_subs.events[1].start, 11_000)
            self.assertGreaterEqual(tl_subs.events[2].start, 21_000)

            k_text = exports["kdenlive"].read_text(encoding="utf-8")
            k_root = ET.fromstring(k_text)
            self.assertEqual(k_root.attrib["root"], "")
            self.assertNotIn("\\:", k_text)
            k_producers = {p.attrib["id"]: p for p in k_root.findall("./producer")}
            self.assertIn("producer_video_0", k_producers)
            self.assertIn("producer_video_1", k_producers)
            self.assertNotIn("producer_video_2", k_producers)
            self.assertIn("producer_vocals_0", k_producers)
            self.assertIn("producer_vocals_1", k_producers)
            self.assertIn("producer_accomp_0", k_producers)
            self.assertIn("producer_accomp_1", k_producers)

            k_v1_entries = k_root.findall("./playlist[@id='playlist_video_gameplay']/entry")
            self.assertEqual(
                [e.attrib["producer"] for e in k_v1_entries],
                ["producer_video_0", "producer_video_0", "producer_video_0", "producer_video_1"],
            )
            k_a1_entries = k_root.findall("./playlist[@id='playlist_audio_vocals']/entry")
            self.assertEqual(
                [e.attrib["producer"] for e in k_a1_entries],
                ["producer_vocals_0", "producer_vocals_0", "producer_vocals_0", "producer_vocals_1"],
            )
            k_a2_entries = k_root.findall("./playlist[@id='playlist_audio_accompaniment']/entry")
            self.assertEqual(
                [e.attrib["producer"] for e in k_a2_entries],
                ["producer_accomp_0", "producer_accomp_0", "producer_accomp_0", "producer_accomp_1"],
            )
            self.assertIn("4.00dB", k_text)
            self.assertIn("-5.00dB", k_text)
            self.assertIn("qtblend", k_text)
            self.assertIn("use_profile", k_text)

            s_text = exports["shotcut"].read_text(encoding="utf-8")
            s_root = ET.fromstring(s_text)
            self.assertEqual(s_root.attrib["root"], "")
            s_v1_entries = s_root.findall("./playlist[@id='playlist0']/entry")
            self.assertEqual(
                [e.attrib["producer"] for e in s_v1_entries],
                ["producer_video_0", "producer_video_0", "producer_video_0", "producer_video_1"],
            )
            self.assertEqual(s_v1_entries[0].attrib["in"], "00:00:05.000")
            self.assertEqual(s_v1_entries[0].attrib["out"], "00:00:09.967")
            self.assertEqual(s_v1_entries[3].attrib["in"], "00:00:02.000")
            self.assertEqual(s_v1_entries[3].attrib["out"], "00:00:11.967")
            self.assertIn("affine", s_text)

    def test_single_pass_regression_keeps_shared_producer_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "vod.mp4"
            voc = tmp_dir / "vocals.wav"
            acc = tmp_dir / "no_vocals.wav"
            src.write_bytes(b"mp4")
            voc.write_bytes(b"wav")
            acc.write_bytes(b"wav")

            manifest = JobManifest(
                job_id="sp_job",
                source_path=src,
                vocals_path=voc,
                accompaniment_path=acc,
                clips=[
                    ClipSpec(clip_id="clip_001", start_sec=10.0, end_sec=40.0, title="SP 1"),
                    ClipSpec(clip_id="clip_002", start_sec=50.0, end_sec=80.0, title="SP 2"),
                ],
            )
            k_root = ET.fromstring(build_kdenlive_xml(manifest))
            k_pids = {p.attrib["id"] for p in k_root.findall("./producer")}
            self.assertIn("producer_source_video", k_pids)
            self.assertIn("producer_audio_vocals", k_pids)
            self.assertIn("producer_audio_accompaniment", k_pids)

            s_root = ET.fromstring(build_shotcut_xml(manifest))
            s_pids = {p.attrib["id"] for p in s_root.findall("./producer")}
            self.assertEqual(s_pids, {"black", "producer0", "producer1", "producer2", "producer3"})


class TestWebBridgeTwoPassSections(unittest.TestCase):
    def test_serves_sections_and_two_pass_manifest_while_blocking_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            job_work = cfg.paths.work_dir / "web_tp_job"
            sections_dir = job_work / "sections"
            sections_dir.mkdir(parents=True, exist_ok=True)
            sec1 = sections_dir / "section_001.mp4"
            sec1.write_bytes(b"SECTION_001_BYTES")
            voc1 = sections_dir / "section_001" / "vocals.wav"
            voc1.parent.mkdir(parents=True, exist_ok=True)
            voc1.write_bytes(b"VOCALS_001_BYTES")

            outside_secret = tmp_dir / "secret.txt"
            outside_secret.write_text("TOP_SECRET", encoding="utf-8")

            manifest = JobManifest(
                job_id="web_tp_job",
                source_path=sec1,
                ingest_mode="two_pass_heatmap",
                downloaded_sections=[
                    DownloadedSection(
                        section_id="section_001",
                        vod_start_sec=100.0,
                        vod_end_sec=150.0,
                        file_path=sec1,
                        filesize_bytes=len(b"SECTION_001_BYTES"),
                    )
                ],
                ingest_stats=IngestStats(
                    resolved_mode="two_pass_heatmap",
                    pass1_bytes=0,
                    pass2_bytes=17,
                    total_downloaded_bytes=17,
                    estimated_full_vod_bytes=1700,
                    bandwidth_saved_pct=99.0,
                    sections_downloaded=1,
                ),
                clips=[
                    ClipSpec(
                        clip_id="clip_001",
                        start_sec=5.0,
                        end_sec=40.0,
                        title="Web Section Clip",
                        clip_source_path=sec1,
                        clip_vocals_path=voc1,
                    )
                ],
            )
            manifest.save(job_work / "manifest.json")

            app = create_app(cfg)
            client = TestClient(app)

            r_jobs = client.get("/api/jobs")
            self.assertEqual(r_jobs.status_code, 200)
            self.assertEqual(r_jobs.json()[0]["ingest_mode"], "two_pass_heatmap")

            r_manifest = client.get("/api/jobs/web_tp_job/manifest")
            self.assertEqual(r_manifest.status_code, 200)
            m_json = r_manifest.json()
            self.assertEqual(m_json["ingest_stats"]["bandwidth_saved_pct"], 99.0)
            self.assertIn("section_001.mp4", m_json["clips"][0]["clip_source_path"])

            r_tl = client.get("/api/jobs/web_tp_job/timeline")
            self.assertEqual(r_tl.status_code, 200)
            media_urls = r_tl.json()["media_urls"]
            self.assertIn("clip_source:clip_001", media_urls)
            self.assertIn("clip_vocals:clip_001", media_urls)
            self.assertIn("section:section_001", media_urls)

            for url_path, expected in (
                ("/api/jobs/web_tp_job/sections/section_001.mp4", b"SECTION_001_BYTES"),
                ("/api/jobs/web_tp_job/media/sections/section_001.mp4", b"SECTION_001_BYTES"),
                ("/api/jobs/web_tp_job/media/clip_source:clip_001", b"SECTION_001_BYTES"),
                ("/api/jobs/web_tp_job/media/section:section_001", b"SECTION_001_BYTES"),
                ("/api/jobs/web_tp_job/media/clip_vocals:clip_001", b"VOCALS_001_BYTES"),
            ):
                resp = client.get(url_path)
                self.assertEqual(resp.status_code, 200, url_path)
                self.assertEqual(resp.content, expected, url_path)

            for bad_rel in ("../secret.txt", "sub/../../secret.txt", "..\\secret.txt", "/etc/passwd", "C:/secret.txt"):
                with self.assertRaises(HTTPException) as ctx:
                    _resolve_job_section_file(cfg, "web_tp_job", bad_rel)
                self.assertIn(ctx.exception.status_code, (400, 403))

            bad_manifest = manifest.model_copy(
                update={
                    "clips": [
                        ClipSpec(
                            clip_id="clip_escape",
                            start_sec=0.0,
                            end_sec=10.0,
                            title="Escape",
                            clip_source_path=outside_secret,
                        )
                    ]
                }
            )
            with self.assertRaises(HTTPException) as ctx_escape:
                _resolve_manifest_media(bad_manifest, "clip_source:clip_escape", config=cfg)
            self.assertEqual(ctx_escape.exception.status_code, 403)

            r_trav = client.get("/api/jobs/web_tp_job/sections/..%2F..%2Fsecret.txt")
            self.assertIn(r_trav.status_code, (400, 403, 404))


if __name__ == "__main__":
    unittest.main()
