"""Unit tests for RFC-005 Checkpoint 5C: Thematic Multi-Source Compilation, Overlays & NLE Sync."""

from __future__ import annotations

import json
import os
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

import orchestrator
from assembly.compilation_renderer import CompilationRenderer, build_per_segment_loudnorm_filter
from ingest.ytdlp_fetcher import YtdlpFetcher, ingest_multi_source_audio_pass1, probe_vod_metadata
from orchestrator import OmniClipsOrchestrator, build_arg_parser
from post.project_exporters import ProjectExporter, build_kdenlive_xml, build_shotcut_xml
from schemas import (
    AppConfig,
    ClipAudioStats,
    ClipTracking,
    CompilationSegment,
    CompilationSpec,
    CropBox,
    DiscoveryCandidate,
    DownloadedSection,
    FrameTracking,
    JobManifest,
    JobStatus,
    LayoutSegment,
    SourceAsset,
    SplitScreenLayout,
    TrackingDocument,
    TranscriptDocument,
    VodMetadata,
    WordTimestamp,
)
from vision.curation_modes import (
    ThematicCompilationResponse,
    ThematicSegmentCandidate,
    find_thematic_segments,
)
from vision.llm_client import LlmClient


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


def _make_timed_transcript(
    audio_path: Path,
    sentences: list[tuple[float, float, list[str]]],
    *,
    speaker: str = "SPEAKER_00",
    language: str = "id",
) -> TranscriptDocument:
    words: list[WordTimestamp] = []
    for start_t, end_t, tokens in sentences:
        n = max(1, len(tokens))
        step = (end_t - start_t) / float(n)
        for i, tok in enumerate(tokens):
            ws = round(start_t + i * step, 3)
            we = round(max(ws + 0.05, start_t + (i + 1) * step - 0.03), 3)
            words.append(
                WordTimestamp(
                    word=tok,
                    start=ws,
                    end=we,
                    probability=0.95,
                    speaker=speaker,
                )
            )
    doc = TranscriptDocument.from_segments(
        backend="whisper_stable",
        audio_path=audio_path,
        segments=[],
        language=language,
    )
    doc.words = words
    return doc


class TestMultiSourceIngestionAndRouting(unittest.TestCase):
    def test_probe_metadata_uploader_and_multi_source_pass1_respects_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            archive_path = cfg.paths.ytdlp_archive
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            archive_path.write_text("youtube vid_archived\n", encoding="utf-8")

            probe_json = json.dumps(
                {
                    "id": "vid_probe",
                    "extractor_key": "Youtube",
                    "title": "GTA 6 First Person Deep Dive",
                    "channel": "CreatorAlpha",
                    "duration": 900.0,
                }
            )
            with patch(
                "ingest.ytdlp_fetcher.subprocess.run",
                return_value=subprocess.CompletedProcess(["yt-dlp"], 0, stdout=probe_json, stderr=""),
            ):
                probed = probe_vod_metadata("https://www.youtube.com/watch?v=vid_probe")
            self.assertEqual(probed.uploader, "CreatorAlpha")
            self.assertEqual(probed.title, "GTA 6 First Person Deep Dive")

            metas = {
                "https://www.youtube.com/watch?v=vid_1": VodMetadata(
                    video_id="vid_1",
                    extractor="youtube",
                    title="First Person Theory Part 1",
                    uploader="CreatorAlpha",
                    duration_sec=1200.0,
                    estimated_filesize_bytes=400_000_000,
                ),
                "https://www.youtube.com/watch?v=vid_archived": VodMetadata(
                    video_id="vid_archived",
                    extractor="youtube",
                    title="Already Clipped Video",
                    uploader="OldCreator",
                    duration_sec=1000.0,
                ),
                "https://www.youtube.com/watch?v=vid_2": VodMetadata(
                    video_id="vid_2",
                    extractor="youtube",
                    title="GTA 6 Cockpit Reflection",
                    uploader="CreatorBeta",
                    duration_sec=950.0,
                    estimated_filesize_bytes=350_000_000,
                ),
            }
            dl_calls: list[tuple[str, Path]] = []

            def fake_dl_audio(self_f: YtdlpFetcher, url: str, out_dir: Path, **kw):
                dl_calls.append((url, out_dir))
                out_dir.mkdir(parents=True, exist_ok=True)
                audio_file = out_dir / "pass1_audio.m4a"
                audio_file.write_bytes(b"pass1-audio")
                return audio_file, 1024

            job_work = cfg.paths.work_dir / "multi_pass1"
            manifest = JobManifest(
                job_id="multi_pass1",
                source_path=tmp_dir / "placeholder.mp4",
                clip_mode="thematic_compilation",
            )

            with (
                patch.object(YtdlpFetcher, "probe_vod_metadata", side_effect=lambda u, **kw: metas[u]),
                patch.object(YtdlpFetcher, "download_audio_only", autospec=True, side_effect=fake_dl_audio),
            ):
                assets = ingest_multi_source_audio_pass1(
                    [
                        "https://www.youtube.com/watch?v=vid_1",
                        "https://www.youtube.com/watch?v=vid_archived",
                        "https://www.youtube.com/watch?v=vid_2",
                    ],
                    job_work,
                    cfg,
                    manifest=manifest,
                )

            self.assertEqual(len(assets), 2)
            self.assertEqual(len(manifest.extra_sources), 2)
            self.assertEqual([a.source_id for a in assets], ["src_01", "src_02"])
            self.assertEqual([a.creator_name for a in assets], ["CreatorAlpha", "CreatorBeta"])
            self.assertEqual([u for u, _ in dl_calls], [
                "https://www.youtube.com/watch?v=vid_1",
                "https://www.youtube.com/watch?v=vid_2",
            ])
            self.assertTrue((job_work / "sources" / "src_01" / "vod_metadata.json").is_file())
            self.assertTrue((job_work / "sources" / "src_02" / "vod_metadata.json").is_file())
            self.assertEqual(archive_path.read_text(encoding="utf-8").strip(), "youtube vid_archived")

    def test_discover_topic_and_urls_pass2_routes_only_selected_sources_and_timestamps(self) -> None:
        parser = build_arg_parser()
        parsed_urls = parser.parse_args(
            [
                "--urls",
                "https://www.youtube.com/watch?v=u1",
                "https://www.youtube.com/watch?v=u2",
                "--topic-prompt",
                "Teori first person GTA 6",
            ]
        )
        self.assertEqual(len(parsed_urls.urls), 2)
        self.assertEqual(parsed_urls.discover_top, 4)

        parsed_disc = parser.parse_args(
            [
                "--discover-topic",
                "GTA 6 first person theory",
                "--discover-top",
                "3",
            ]
        )
        self.assertEqual(parsed_disc.discover_topic, "GTA 6 first person theory")
        self.assertEqual(parsed_disc.discover_top, 3)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.pipeline.enable_demucs = True
            cfg.pipeline.asr_backend = "whisper_cpp"
            cfg.binaries.whisper_cpp.parent.mkdir(parents=True, exist_ok=True)
            cfg.binaries.whisper_cpp.write_text("stub", encoding="utf-8")
            cfg.binaries.whisper_cpp_model.parent.mkdir(parents=True, exist_ok=True)
            cfg.binaries.whisper_cpp_model.write_text("stub", encoding="utf-8")
            cfg.binaries.whisper_cpp_vad_model.parent.mkdir(parents=True, exist_ok=True)
            cfg.binaries.whisper_cpp_vad_model.write_text("stub", encoding="utf-8")

            cands = [
                DiscoveryCandidate(
                    video_id="d_arch",
                    title="Archived Theory",
                    url="https://www.youtube.com/watch?v=d_arch",
                    channel="ArchivedChan",
                    mode="vod",
                    duration_sec=800.0,
                    view_count=50000,
                    views_per_hour=5000.0,
                    already_archived=True,
                ),
                DiscoveryCandidate(
                    video_id="d_1",
                    title="Theory One",
                    url="https://www.youtube.com/watch?v=d_1",
                    channel="ChanOne",
                    mode="vod",
                    duration_sec=900.0,
                    view_count=40000,
                    views_per_hour=4000.0,
                    already_archived=False,
                ),
                DiscoveryCandidate(
                    video_id="d_2",
                    title="Theory Two",
                    url="https://www.youtube.com/watch?v=d_2",
                    channel="ChanTwo",
                    mode="vod",
                    duration_sec=900.0,
                    view_count=30000,
                    views_per_hour=3000.0,
                    already_archived=False,
                ),
                DiscoveryCandidate(
                    video_id="d_3",
                    title="Unrelated Cooking Stream",
                    url="https://www.youtube.com/watch?v=d_3",
                    channel="ChanThree",
                    mode="vod",
                    duration_sec=900.0,
                    view_count=20000,
                    views_per_hour=2000.0,
                    already_archived=False,
                ),
            ]
            metas = {
                "https://www.youtube.com/watch?v=d_1": VodMetadata(
                    video_id="d_1",
                    extractor="youtube",
                    title="Theory One",
                    uploader="ChanOne",
                    duration_sec=900.0,
                    estimated_filesize_bytes=300_000_000,
                ),
                "https://www.youtube.com/watch?v=d_2": VodMetadata(
                    video_id="d_2",
                    extractor="youtube",
                    title="Theory Two",
                    uploader="ChanTwo",
                    duration_sec=900.0,
                    estimated_filesize_bytes=300_000_000,
                ),
                "https://www.youtube.com/watch?v=d_3": VodMetadata(
                    video_id="d_3",
                    extractor="youtube",
                    title="Unrelated Cooking Stream",
                    uploader="ChanThree",
                    duration_sec=900.0,
                    estimated_filesize_bytes=300_000_000,
                ),
            }

            def fake_dl_audio(self_f, url: str, out_dir: Path, **kw):
                out_dir.mkdir(parents=True, exist_ok=True)
                p = out_dir / "pass1_audio.m4a"
                p.write_bytes(b"pass1-bytes")
                return p, 10_000_000

            pass2_calls: list[tuple[str, list[tuple[float, float]]]] = []

            def fake_dl_sections(self_f, url: str, windows, out_dir: Path, **kw):
                pass2_calls.append((url, list(windows)))
                out_dir.mkdir(parents=True, exist_ok=True)
                sec_mp4 = out_dir / "section_001.mp4"
                sec_mp4.write_bytes(b"sec-mp4-bytes")
                s0, e0 = windows[0]
                return [
                    DownloadedSection(
                        section_id="section_001",
                        vod_start_sec=s0,
                        vod_end_sec=e0,
                        file_path=sec_mp4,
                        actual_duration_sec=round(e0 - s0, 3),
                        filesize_bytes=5_000_000,
                    )
                ]

            def fake_stem_clean(self_sc, m: JobManifest, **kw):
                stems_dir = kw["output_dir"] / "htdemucs" / m.source_path.stem
                stems_dir.mkdir(parents=True, exist_ok=True)
                v = stems_dir / "vocals.wav"
                a = stems_dir / "no_vocals.wav"
                v.write_bytes(b"RIFFvoc")
                a.write_bytes(b"RIFFacc")
                m.vocals_path = v
                m.accompaniment_path = a

            def fake_transcribe(self_tr, m: JobManifest, **kw):
                path_str = str(m.source_path)
                if "src_01" in path_str and "section" not in path_str:
                    doc = _make_timed_transcript(
                        m.source_path,
                        [(120.0, 134.0, ["Trailer", "GTA", "6", "nunjukin", "POV", "interior", "mobil", "keren."])],
                    )
                elif "src_02" in path_str and "section" not in path_str:
                    doc = _make_timed_transcript(
                        m.source_path,
                        [(240.0, 254.0, ["Spion", "mobil", "first", "person", "memantul", "real", "time", "banget."])],
                    )
                elif "src_03" in path_str and "section" not in path_str:
                    doc = _make_timed_transcript(
                        m.source_path,
                        [(50.0, 65.0, ["Resep", "nasi", "goreng", "spesial", "pakai", "telur", "asin."])],
                    )
                else:
                    doc = _make_timed_transcript(
                        m.source_path,
                        [(5.0, 18.5, ["Refined", "section", "first", "person", "sync", "sempurna."])],
                    )
                doc.save(kw["output_path"])
                m.transcript_path = kw["output_path"]
                return doc

            llm_payload = ThematicCompilationResponse(
                title="Teori First Person GTA 6",
                hook_text="Teori First Person GTA 6",
                segments=[
                    ThematicSegmentCandidate(
                        source_id="src_01",
                        start_sec=120.0,
                        end_sec=134.0,
                        chapter_label="Teori #1: POV Interior",
                        relevance_score=94.0,
                        rationale="Shows cockpit camera detail.",
                    ),
                    ThematicSegmentCandidate(
                        source_id="src_02",
                        start_sec=240.0,
                        end_sec=254.0,
                        chapter_label="Teori #2: Mirror Reflection",
                        relevance_score=91.0,
                        rationale="Explains mirror shader raytracing.",
                    ),
                ],
            )
            fake_llm_client_obj = object()

            rendered_specs: list[CompilationSpec] = []

            def fake_render(self_r, m, comp, tracking_doc, config, **kw):
                rendered_specs.append(comp)
                out_mp4 = cfg.paths.exports_dir / m.job_id / f"{comp.compilation_id}.mp4"
                out_mp4.parent.mkdir(parents=True, exist_ok=True)
                out_mp4.write_bytes(b"mp4-out")
                comp.output_path = out_mp4
                m.exports["compilation"] = out_mp4
                return out_mp4

            manifest = JobManifest(
                job_id="thematic_disc_e2e",
                source_path=cfg.paths.raw_dir / "placeholder.mp4",
                clip_mode="thematic_compilation",
            )
            orch = OmniClipsOrchestrator(cfg)

            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
                patch("ingest.discovery.DiscoveryRadar.discover", return_value=cands),
                patch.object(YtdlpFetcher, "probe_vod_metadata", side_effect=lambda u, **kw: metas[u]),
                patch.object(YtdlpFetcher, "download_audio_only", autospec=True, side_effect=fake_dl_audio),
                patch.object(YtdlpFetcher, "download_sections", autospec=True, side_effect=fake_dl_sections),
                patch("audio.stem_cleaner.StemCleaner.clean", autospec=True, side_effect=fake_stem_clean),
                patch("audio.transcriber.Transcriber.transcribe", autospec=True, side_effect=fake_transcribe),
                patch("audio.diarizer.Diarizer.diarize", return_value=None),
                patch("vision.llm_client.LlmClient.is_available", return_value=True),
                patch("vision.llm_client.LlmClient.generate_json", return_value=llm_payload),
                patch("vision.tracker.VisionTracker.track", return_value=None) as mock_track,
                patch(
                    "assembly.compilation_renderer.CompilationRenderer.render_compilation",
                    autospec=True,
                    side_effect=fake_render,
                ),
                patch("post.enhancer.VideoEnhancer.enhance_manifest"),
                patch("post.project_exporters.ProjectExporter.export_all") as mock_export_all,
            ):
                del fake_llm_client_obj
                res = orch.run(
                    manifest,
                    discover_topic="GTA 6 first person theory",
                    discover_top=3,
                    clip_mode="thematic_compilation",
                    topic_prompt="Teori first person GTA 6",
                )

            self.assertEqual(res.status, JobStatus.COMPLETED)
            self.assertEqual(len(res.extra_sources), 3)
            self.assertEqual(
                [u for u, _ in pass2_calls],
                [
                    "https://www.youtube.com/watch?v=d_1",
                    "https://www.youtube.com/watch?v=d_2",
                ],
            )
            self.assertIsNotNone(res.compilation)
            assert res.compilation is not None
            self.assertEqual(len(res.compilation.segments), 2)
            for seg in res.compilation.segments:
                self.assertIsNotNone(seg.clip_source_path)
                self.assertIsNotNone(seg.vocals_path)
                self.assertIsNotNone(seg.transcript_path)
                self.assertLess(seg.end_sec, 30.0)
            mock_track.assert_called_once()
            mock_export_all.assert_called_once()
            self.assertEqual(len(rendered_specs), 1)
            archive_lines = cfg.paths.ytdlp_archive.read_text(encoding="utf-8").splitlines()
            self.assertIn("youtube d_1", archive_lines)
            self.assertIn("youtube d_2", archive_lines)
            self.assertNotIn("youtube d_3", archive_lines)

    def test_thematic_dry_run_cli_with_urls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
            raw["paths"]["data_dir"] = str(tmp_dir / "data")
            raw["paths"]["raw_dir"] = str(tmp_dir / "data" / "raw")
            raw["paths"]["work_dir"] = str(tmp_dir / "data" / "work")
            raw["paths"]["exports_dir"] = str(tmp_dir / "data" / "exports")
            raw["paths"]["vendor_dir"] = str(tmp_dir / "vendor")
            raw["paths"]["ytdlp_archive"] = str(tmp_dir / "data" / "raw" / "archive.txt")
            raw["paths"]["ytdlp_cookies"] = str(tmp_dir / "cookies.txt")
            cfg_path = tmp_dir / "config.yaml"
            cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
                rc = orchestrator.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--urls",
                        "https://www.youtube.com/watch?v=th_a",
                        "https://www.youtube.com/watch?v=th_b",
                        "--topic-prompt",
                        "GTA 6 first person theories",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc, 0)


class TestThematicTopicGuidedRetrieval(unittest.TestCase):
    def test_llm_structured_json_word_snapping_clamping_and_dedupe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.thematic.min_segment_sec = 8.0
            cfg.thematic.max_segment_sec = 16.0
            cfg.thematic.max_segments = 4
            cfg.thematic.max_total_duration_sec = 35.0
            cfg.thematic.dedupe_semantic_points = True

            doc1 = _make_timed_transcript(
                tmp_dir / "s1.wav",
                [
                    (0.0, 4.0, ["Intro", "selamat", "datang", "semua."]),
                    (
                        5.2,
                        15.0,
                        [
                            "Kamera",
                            "first",
                            "person",
                            "interior",
                            "mobil",
                            "GTA",
                            "6",
                            "punya",
                            "refleksi",
                            "spion",
                            "realistis.",
                        ],
                    ),
                    (
                        20.0,
                        31.0,
                        [
                            "Animasi",
                            "tangan",
                            "memegang",
                            "setir",
                            "saat",
                            "mengemudi",
                            "berubah",
                            "dinamis",
                            "sekali.",
                        ],
                    ),
                ],
            )
            doc2 = _make_timed_transcript(
                tmp_dir / "s2.wav",
                [
                    (
                        2.0,
                        12.5,
                        [
                            "Kamera",
                            "first",
                            "person",
                            "interior",
                            "mobil",
                            "GTA",
                            "6",
                            "memiliki",
                            "refleksi",
                            "spion",
                            "realistis.",
                        ],
                    ),
                    (
                        15.0,
                        25.5,
                        [
                            "Mode",
                            "tembak",
                            "first",
                            "person",
                            "menggunakan",
                            "recoil",
                            "iron",
                            "sight",
                            "baru.",
                        ],
                    ),
                ],
            )

            manifest = JobManifest(
                job_id="th_llm",
                source_path=tmp_dir / "s1.mp4",
                clip_mode="thematic_compilation",
                extra_sources=[
                    SourceAsset(source_id="src_01", creator_name="CreatorAlpha", duration_sec=32.0),
                    SourceAsset(source_id="src_02", creator_name="@CreatorBeta", duration_sec=26.0),
                ],
            )

            captured_prompts: list[str] = []

            class FakeGeminiClient:
                class models:
                    @staticmethod
                    def generate_content(*, model, contents, config):
                        captured_prompts.append(str(contents))
                        return type(
                            "Resp",
                            (),
                            {
                                "parsed": ThematicCompilationResponse(
                                    title="Teori Kamera First Person GTA 6",
                                    hook_text="Teori First Person GTA 6",
                                    segments=[
                                        ThematicSegmentCandidate(
                                            source_id="src_01",
                                            start_sec=5.5,
                                            end_sec=14.6,
                                            chapter_label="Teori #1: POV Interior",
                                            relevance_score=95.0,
                                            rationale="Introduces cockpit mirror detail.",
                                        ),
                                        ThematicSegmentCandidate(
                                            source_id="src_02",
                                            start_sec=2.1,
                                            end_sec=12.4,
                                            chapter_label="Teori #2: POV Interior",
                                            relevance_score=90.0,
                                            rationale="Repeats mirror detail.",
                                        ),
                                        ThematicSegmentCandidate(
                                            source_id="src_02",
                                            start_sec=15.2,
                                            end_sec=34.0,
                                            chapter_label="Teori #2: Iron Sight Recoil",
                                            relevance_score=89.0,
                                            rationale="Distinct weapon ADS theory.",
                                        ),
                                        ThematicSegmentCandidate(
                                            source_id="src_01",
                                            start_sec=20.2,
                                            end_sec=30.8,
                                            chapter_label="Teori #3: Dynamic Steering",
                                            relevance_score=85.0,
                                            rationale="Steering wheel animation.",
                                        ),
                                        ThematicSegmentCandidate(
                                            source_id="src_01",
                                            start_sec=0.0,
                                            end_sec=9.0,
                                            chapter_label="Teori #4: Overflow Segment",
                                            relevance_score=70.0,
                                            rationale="Exceeds total duration cap.",
                                        ),
                                    ],
                                )
                            },
                        )()

            client = LlmClient(cfg, client=FakeGeminiClient())
            comp = find_thematic_segments(
                manifest,
                {"src_01": doc1, "src_02": doc2},
                "Teori first person di GTA 6",
                cfg,
                client,
            )

            self.assertEqual(len(captured_prompts), 1)
            self.assertIn("[src_01 | CreatorAlpha]", captured_prompts[0])
            self.assertIn("[src_02 | @CreatorBeta]", captured_prompts[0])

            self.assertEqual(comp.mode, "thematic_compilation")
            self.assertEqual(len(comp.segments), 3)
            self.assertEqual(
                [s.chapter_label for s in comp.segments],
                [
                    "Teori #1: POV Interior",
                    "Teori #2: Iron Sight Recoil",
                    "Teori #3: Dynamic Steering",
                ],
            )
            self.assertEqual(
                [s.creator_credit for s in comp.segments],
                ["@CreatorAlpha", "@CreatorBeta", "@CreatorAlpha"],
            )
            for seg in comp.segments:
                dur = seg.end_sec - seg.start_sec
                self.assertGreaterEqual(dur, cfg.thematic.min_segment_sec - 1e-3)
                self.assertLessEqual(dur, cfg.thematic.max_segment_sec + 1e-3)
            self.assertLessEqual(comp.segments[1].end_sec, 26.0 + 1e-3)
            self.assertLessEqual(comp.total_duration_sec, cfg.thematic.max_total_duration_sec + 1e-3)

    def test_offline_tfidf_fallback_without_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.thematic.min_segment_sec = 8.0
            cfg.thematic.max_segment_sec = 16.0
            cfg.thematic.max_segments = 2

            doc1 = _make_timed_transcript(
                tmp_dir / "f1.wav",
                [
                    (0.0, 14.0, ["Hari", "ini", "kita", "bahas", "cuaca", "hujan", "deras", "sekali", "di", "kota."]),
                    (
                        18.0,
                        32.0,
                        [
                            "Teori",
                            "first",
                            "person",
                            "mirror",
                            "GTA",
                            "6",
                            "nunjukin",
                            "bayangan",
                            "lucia",
                            "di",
                            "kaca.",
                        ],
                    ),
                ],
            )
            doc2 = _make_timed_transcript(
                tmp_dir / "f2.wav",
                [
                    (
                        2.0,
                        15.0,
                        [
                            "Menurutku",
                            "first",
                            "person",
                            "perspective",
                            "interior",
                            "GTA",
                            "6",
                            "super",
                            "detail.",
                        ],
                    ),
                    (17.0, 29.0, ["Jangan", "lupa", "subscribe", "dan", "like", "channel", "gaming", "kami."]),
                ],
            )

            manifest = JobManifest(
                job_id="th_offline",
                source_path=tmp_dir / "f1.mp4",
                clip_mode="thematic_compilation",
                extra_sources=[
                    SourceAsset(source_id="src_01", creator_name="IndoGamer", duration_sec=33.0),
                    SourceAsset(source_id="src_02", creator_name="ViceAnalyst", duration_sec=30.0),
                ],
            )

            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
                comp = find_thematic_segments(
                    manifest,
                    {"src_01": doc1, "src_02": doc2},
                    "first person mirror GTA 6",
                    cfg,
                    LlmClient(cfg),
                )

            self.assertEqual(comp.mode, "thematic_compilation")
            self.assertEqual(len(comp.segments), 2)
            by_src = {s.source_id: s for s in comp.segments}
            self.assertIn("src_01", by_src)
            self.assertIn("src_02", by_src)
            self.assertGreater(by_src["src_01"].start_sec, 14.0)
            self.assertLess(by_src["src_02"].start_sec, 10.0)
            for seg in comp.segments:
                dur = seg.end_sec - seg.start_sec
                self.assertGreaterEqual(dur, 8.0 - 1e-3)
                self.assertLessEqual(dur, 16.0 + 1e-3)


class TestThematicOverlaysAndPerSegmentLoudnorm(unittest.TestCase):
    def _make_thematic_setup(
        self,
        tmp_dir: Path,
        *,
        num_segments: int = 3,
        single_creator: bool = False,
    ) -> tuple[JobManifest, CompilationSpec, TrackingDocument]:
        vid1 = tmp_dir / "src_a.mp4"
        vid2 = tmp_dir / "src_b.mp4"
        voc1 = tmp_dir / "src_a_vocals.wav"
        acc1 = tmp_dir / "src_a_no_vocals.wav"
        voc2 = tmp_dir / "src_b_vocals.wav"
        acc2 = tmp_dir / "src_b_no_vocals.wav"
        for p in (vid1, vid2, voc1, acc1, voc2, acc2):
            p.write_bytes(b"stub")

        tr1 = _make_timed_transcript(
            voc1,
            [
                (10.2, 14.5, ["Teori", "pertama", "kamera", "interior."]),
                (15.0, 19.6, ["Spion", "mobil", "memantul", "nyata."]),
            ],
        )
        tr1_p = tmp_dir / "tr1.json"
        tr1.save(tr1_p)

        tr2 = _make_timed_transcript(
            voc2,
            [(5.2, 16.8, ["Senjata", "iron", "sight", "first", "person", "baru."])],
        )
        tr2_p = tmp_dir / "tr2.json"
        tr2.save(tr2_p)

        split_layout = SplitScreenLayout(
            facecam_crop=CropBox(x=0, y=0, width=320, height=240),
            gameplay_crop=CropBox(x=420, y=0, width=608, height=1080),
            facecam_corner="top_left",
            facecam_ratio=0.35,
            gameplay_ratio=0.65,
        )

        segments: list[CompilationSegment] = []
        tracked: list[ClipTracking] = []
        base_specs = [
            ("src_01", 10.0, 20.0, vid1, voc1, acc1, tr1_p, "Teori #1: POV Interior", "@CreatorAlpha", -22.5, 8.5),
            ("src_02", 5.0, 17.0, vid2, voc2, acc2, tr2_p, "Teori #2: Iron Sight", "@CreatorBeta" if not single_creator else "@CreatorAlpha", -10.2, -3.8),
            ("src_01", 10.0, 20.0, vid1, voc1, acc1, tr1_p, "Teori #3: Mirror Detail", "@CreatorAlpha", -18.0, 4.0),
        ]

        for idx in range(num_segments):
            sid, s, e, vp, vocp, accp, trp, lbl, cr, in_lufs, gain_db = base_specs[idx % len(base_specs)]
            seg_id = f"seg_{idx + 1:03d}"
            segments.append(
                CompilationSegment(
                    segment_id=seg_id,
                    source_id=sid,
                    start_sec=s,
                    end_sec=e,
                    clip_source_path=vp,
                    vocals_path=vocp,
                    accompaniment_path=accp,
                    transcript_path=trp,
                    chapter_label=lbl,
                    creator_credit=cr,
                    relevance_score=90.0 - idx,
                    audio_stats=ClipAudioStats(
                        input_lufs=in_lufs,
                        input_true_peak_dbtp=-2.0,
                        input_lra_lu=5.0,
                        applied_gain_db=gain_db,
                    ),
                )
            )
            is_split = idx == 0
            tracked.append(
                ClipTracking(
                    clip_id=seg_id,
                    start_sec=s,
                    end_sec=e,
                    crop_mode="split_facecam_gameplay" if is_split else "vertical_9_16",
                    has_corner_webcam=is_split,
                    facecam_corner="top_left" if is_split else None,
                    layout_segments=[
                        LayoutSegment(
                            start_sec=s,
                            end_sec=e,
                            crop_mode="split_facecam_gameplay" if is_split else "vertical_9_16",
                            facecam_ratio=0.35 if is_split else None,
                            split_layout=split_layout if is_split else None,
                            primary_crop=None if is_split else CropBox(x=600, y=0, width=608, height=1080),
                        )
                    ],
                    frames=[
                        FrameTracking(
                            frame_index=0,
                            timestamp_sec=s,
                            crop_mode="split_facecam_gameplay" if is_split else "vertical_9_16",
                            primary_crop=CropBox(x=600, y=0, width=608, height=1080),
                            split_layout=split_layout if is_split else None,
                        )
                    ],
                )
            )

        comp = CompilationSpec(
            compilation_id="th_comp",
            mode="thematic_compilation",
            title="Teori First Person GTA 6",
            hook_text="Teori First Person GTA 6",
            topic_prompt="Teori first person GTA 6",
            segments=segments,
            total_duration_sec=round(sum(seg.end_sec - seg.start_sec for seg in segments), 3),
        )
        manifest = JobManifest(
            job_id="th_render_job",
            source_path=vid1,
            clip_mode="thematic_compilation",
            extra_sources=[
                SourceAsset(source_id="src_01", creator_name="CreatorAlpha", local_path=vid1),
                SourceAsset(
                    source_id="src_02",
                    creator_name="CreatorBeta" if not single_creator else "CreatorAlpha",
                    local_path=vid2,
                ),
            ],
            compilation=comp,
        )
        tracking = TrackingDocument(
            source_path=vid1,
            frame_width=1920,
            frame_height=1080,
            fps=30.0,
            clips=tracked,
        )
        return manifest, comp, tracking

    def test_chapter_badges_and_multi_creator_credit_ass_zero_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            manifest, comp, tracking = self._make_thematic_setup(tmp_dir, num_segments=3, single_creator=False)
            ass_path = tmp_dir / "captions" / "thematic.ass"

            CompilationRenderer(cfg).generate_compilation_subtitles(
                manifest, comp, None, ass_path, tracking_doc=tracking
            )
            self.assertTrue(ass_path.is_file())
            subs = pysubs2.load(str(ass_path), encoding="utf-8")

            layer0 = [ev for ev in subs.events if ev.layer == 0]
            layer1 = [ev for ev in subs.events if ev.layer == 1]
            chapters = [ev for ev in subs.events if ev.layer == 2 and ev.style == "ChapterBadge"]
            credits = [ev for ev in subs.events if ev.layer == 2 and ev.style == "CreatorCredit"]

            self.assertGreaterEqual(len(layer0), 6)
            self.assertEqual(len(layer1), 1)
            self.assertEqual(
                [ev.text for ev in chapters],
                ["Teori #1: POV Interior", "Teori #2: Iron Sight", "Teori #3: Mirror Detail"],
            )
            self.assertEqual(
                [ev.text for ev in credits],
                ["cr: @CreatorAlpha", "cr: @CreatorBeta", "cr: @CreatorAlpha"],
            )

            for stream in (layer0, chapters, credits):
                for idx in range(1, len(stream)):
                    self.assertLessEqual(stream[idx - 1].end, stream[idx].start)

            ch_style = subs.styles["ChapterBadge"]
            hk_style = subs.styles["HookTitle"]
            cr_style = subs.styles["CreatorCredit"]
            self.assertEqual(int(ch_style.alignment), 7)
            self.assertLess(ch_style.marginv + 70, hk_style.marginv)
            self.assertEqual(int(cr_style.alignment), 1)
            self.assertLess(cr_style.marginv, cfg.assembly.captions.fullscreen_margin_v - 70)

            single_dir = tmp_dir / "single"
            single_dir.mkdir(parents=True, exist_ok=True)
            ms, cs, ts = self._make_thematic_setup(single_dir, num_segments=2, single_creator=True)
            ass_single = tmp_dir / "captions" / "single_creator.ass"
            CompilationRenderer(cfg).generate_compilation_subtitles(
                ms, cs, None, ass_single, tracking_doc=ts
            )
            subs_single = pysubs2.load(str(ass_single), encoding="utf-8")
            self.assertEqual([ev for ev in subs_single.events if ev.style == "CreatorCredit"], [])
            self.assertEqual(len([ev for ev in subs_single.events if ev.style == "ChapterBadge"]), 2)

            cfg.thematic.show_chapter_badges = False
            cfg.thematic.show_creator_credit = False
            ass_off = tmp_dir / "captions" / "badges_off.ass"
            CompilationRenderer(cfg).generate_compilation_subtitles(
                manifest, comp, None, ass_off, tracking_doc=tracking
            )
            subs_off = pysubs2.load(str(ass_off), encoding="utf-8")
            self.assertEqual([ev for ev in subs_off.events if ev.layer == 2], [])

    def test_per_segment_loudnorm_filtergraph_and_master_true_peak_limiter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.thematic.per_segment_loudnorm = True
            manifest, comp, tracking = self._make_thematic_setup(tmp_dir, num_segments=2, single_creator=False)
            for seg in comp.segments:
                seg.audio_stats = None

            renderer = CompilationRenderer(cfg)
            probe_1 = json.dumps(
                {
                    "input_i": "-22.5",
                    "input_tp": "-4.0",
                    "input_lra": "6.0",
                    "input_thresh": "-33.0",
                    "target_offset": "8.5",
                }
            )
            probe_2 = json.dumps(
                {
                    "input_i": "-10.2",
                    "input_tp": "-0.4",
                    "input_lra": "4.5",
                    "input_thresh": "-20.2",
                    "target_offset": "-3.8",
                }
            )
            recorded_cmds: list[list[str]] = []
            null_count = 0

            def fake_run(cmd, **kwargs):
                nonlocal null_count
                recorded_cmds.append(list(cmd))
                if "-f" in cmd and "null" in cmd:
                    null_count += 1
                    payload = probe_1 if null_count == 1 else probe_2
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=payload)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                patch.object(renderer._caption_renderer, "_resolve_ffmpeg", return_value="ffmpeg"),
                patch("assembly.compilation_renderer.subprocess.run", side_effect=fake_run),
            ):
                out_mp4 = renderer.render_compilation(manifest, comp, tracking, cfg)

            self.assertIsNotNone(out_mp4)
            self.assertEqual(len(recorded_cmds), 3)
            render_cmd = recorded_cmds[-1]
            fc = render_cmd[render_cmd.index("-filter_complex") + 1]

            self.assertIn("measured_I=-22.50", fc)
            self.assertIn("measured_I=-10.20", fc)
            self.assertIn("linear=true,aresample=48000[aseg0]", fc)
            self.assertIn("linear=true,aresample=48000[aseg1]", fc)
            self.assertLess(fc.index("measured_I=-22.50"), fc.index("acrossfade="))
            self.assertLess(fc.index("measured_I=-10.20"), fc.index("acrossfade="))
            self.assertIn("alimiter=limit=", fc)
            self.assertGreater(fc.index("alimiter=limit="), fc.index("acrossfade="))

            assert comp.segments[0].audio_stats is not None
            assert comp.segments[1].audio_stats is not None
            self.assertEqual(comp.segments[0].audio_stats.input_lufs, -22.5)
            self.assertEqual(comp.segments[1].audio_stats.input_lufs, -10.2)

            filt = build_per_segment_loudnorm_filter(
                json.loads(probe_1),
                cfg.assembly.audio,
            )
            self.assertIn("I=-14.0:TP=-1.5", filt)
            self.assertIn("linear=true,aresample=48000", filt)

            m_chunk, c_chunk, t_chunk = self._make_thematic_setup(
                tmp_dir / "chunked", num_segments=14, single_creator=False
            ) if False else (None, None, None)
            del m_chunk, c_chunk, t_chunk
            chunk_dir = tmp_dir / "chunked"
            chunk_dir.mkdir(parents=True, exist_ok=True)
            mc, cc, tc = self._make_thematic_setup(chunk_dir, num_segments=14, single_creator=False)
            for seg in cc.segments:
                seg.audio_stats = None
            chunk_cmds: list[list[str]] = []

            def fake_chunk_run(cmd, **kwargs):
                chunk_cmds.append(list(cmd))
                if "-f" in cmd and "null" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=probe_1)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            chunk_renderer = CompilationRenderer(cfg)
            with (
                patch.object(chunk_renderer._caption_renderer, "_resolve_ffmpeg", return_value="ffmpeg"),
                patch("assembly.compilation_renderer.subprocess.run", side_effect=fake_chunk_run),
            ):
                out_chunk_mp4 = chunk_renderer.render_compilation(mc, cc, tc, cfg)

            self.assertIsNotNone(out_chunk_mp4)
            self.assertEqual(len(chunk_cmds), 29)
            final_chunk_fc = chunk_cmds[-1][chunk_cmds[-1].index("-filter_complex") + 1]
            self.assertIn("alimiter=limit=", final_chunk_fc)
            first_chunk_fc = chunk_cmds[14][chunk_cmds[14].index("-filter_complex") + 1]
            self.assertIn("measured_I=-22.50", first_chunk_fc)
            self.assertIn("linear=true,aresample=48000", first_chunk_fc)


class TestMultiSourceCompilationNleExport(unittest.TestCase):
    def test_thematic_and_supercut_nle_exports_dedup_producers_and_shotcut_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            helper = TestThematicOverlaysAndPerSegmentLoudnorm()
            manifest, comp, tracking = helper._make_thematic_setup(
                tmp_dir, num_segments=3, single_creator=False
            )

            ass_path = tmp_dir / "captions" / "th_comp.ass"
            CompilationRenderer(cfg).generate_compilation_subtitles(
                manifest, comp, None, ass_path, tracking_doc=tracking
            )

            exports = ProjectExporter(cfg).export_all(manifest, tracking=tracking)
            self.assertIn("kdenlive", exports)
            self.assertIn("shotcut", exports)

            k_text = exports["kdenlive"].read_text(encoding="utf-8")
            k_root = ET.fromstring(k_text)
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
                ["producer_video_0", "producer_video_1", "producer_video_0"],
            )
            v2_el = k_root.find("./playlist[@id='playlist_video_facecam']")
            k_v2_children = list(v2_el) if v2_el is not None else []
            self.assertEqual([el.tag for el in k_v2_children if el.tag in ("entry", "blank")], ["entry", "blank", "blank"])

            k_a1_entries = k_root.findall("./playlist[@id='playlist_audio_vocals']/entry")
            self.assertEqual(
                [e.attrib["producer"] for e in k_a1_entries],
                ["producer_vocals_0", "producer_vocals_1", "producer_vocals_0"],
            )
            self.assertIn("8.50dB", k_text)
            self.assertIn("-3.80dB", k_text)
            self.assertIn("-0.50dB", k_text)
            self.assertIn("-12.80dB", k_text)
            self.assertIn("qtblend", k_text)
            self.assertIn("avfilter.subtitles", k_text)
            self.assertIn("th_comp.ass", k_text)

            s_text = exports["shotcut"].read_text(encoding="utf-8")
            s_root = ET.fromstring(s_text)
            s_v1_entries = s_root.findall("./playlist[@id='playlist0']/entry")
            self.assertEqual(
                [e.attrib["producer"] for e in s_v1_entries],
                ["producer_video_0", "producer_video_1", "producer_video_0"],
            )
            self.assertEqual(s_v1_entries[0].attrib["in"], "00:00:10.000")
            self.assertEqual(s_v1_entries[0].attrib["out"], "00:00:19.967")
            self.assertEqual(s_v1_entries[1].attrib["in"], "00:00:05.000")
            self.assertEqual(s_v1_entries[1].attrib["out"], "00:00:16.967")
            self.assertIn("affine", s_text)
            self.assertIn("avfilter.subtitles", s_text)

            sc_ass = tmp_dir / "sc.ass"
            sc_ass.write_text("[Script Info]\n", encoding="utf-8")
            sc_manifest = JobManifest(
                job_id="sc_nle",
                source_path=tmp_dir / "src_a.mp4",
                clip_mode="supercut_keywords",
                compilation=CompilationSpec(
                    compilation_id="sc_nle_comp",
                    mode="supercut_keywords",
                    title="Supercut NLE",
                    subtitle_path=sc_ass,
                    segments=[
                        CompilationSegment(
                            segment_id="seg_001",
                            start_sec=2.0,
                            end_sec=5.0,
                            clip_source_path=tmp_dir / "src_a.mp4",
                            matched_keywords=["anjing"],
                        )
                    ],
                ),
            )
            sc_k = ET.fromstring(build_kdenlive_xml(sc_manifest))
            sc_s = ET.fromstring(build_shotcut_xml(sc_manifest))
            self.assertEqual(len(sc_k.findall("./playlist[@id='playlist_video_gameplay']/entry")), 1)
            sc_entry = sc_s.find("./playlist[@id='playlist0']/entry")
            assert sc_entry is not None
            self.assertEqual(sc_entry.attrib["in"], "00:00:02.000")
            self.assertEqual(sc_entry.attrib["out"], "00:00:04.967")


if __name__ == "__main__":
    unittest.main()
