"""Unit tests for RFC-005 Checkpoint 5B: Keyword Supercuts & Native Compilation Renderer."""

from __future__ import annotations

import json
import os
import subprocess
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

import orchestrator
from assembly.compilation_renderer import CompilationRenderer, build_censor_bleep_filter
from orchestrator import OmniClipsOrchestrator, build_arg_parser
from schemas import (
    AppConfig,
    ClipTracking,
    CompilationSegment,
    CompilationSpec,
    CropBox,
    DownloadedSection,
    EditSegment,
    FrameTracking,
    JobManifest,
    JobStatus,
    SplitScreenLayout,
    TrackingDocument,
    TranscriptDocument,
    VodMetadata,
    WordTimestamp,
)
from vision.curation_modes import find_supercut_segments, load_supercut_lexicon
from vision.highlight_finder import AudioRmsEnvelope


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
    raw["supercut"]["lexicon_dir"] = str(PROJECT_ROOT / "lexicons")
    return AppConfig.model_validate(raw)


def _words(specs: list[tuple[str, float, float]], *, speaker: str = "SPEAKER_00") -> list[WordTimestamp]:
    return [
        WordTimestamp(word=w, start=round(s, 3), end=round(e, 3), probability=0.95, speaker=speaker)
        for w, s, e in specs
    ]


class TestSupercutLexiconAndMatcher(unittest.TestCase):
    def test_load_lexicons_by_path_preset_and_inline_merge(self) -> None:
        lex_id = load_supercut_lexicon(PROJECT_ROOT / "lexicons" / "id_profanity.json")
        self.assertEqual(lex_id.name, "id_profanity")
        self.assertEqual(lex_id.language, "id")
        self.assertIn("anjing", lex_id.patterns)
        self.assertTrue(lex_id.compiled_regex)

        lex_hype = load_supercut_lexicon(
            "gaming_hype",
            keywords="Sakit Banget, clutch, custom catchphrase, re:\\bpecah+\\b",
            lexicon_dir=PROJECT_ROOT / "lexicons",
        )
        self.assertEqual(lex_hype.name, "gaming_hype")
        self.assertIn("no way", lex_hype.patterns)
        self.assertIn("custom catchphrase", lex_hype.patterns)
        self.assertEqual(lex_hype.patterns.count("clutch"), 1)
        self.assertIn(r"\bpecah+\b", lex_hype.regex)

        with self.assertRaises(FileNotFoundError):
            load_supercut_lexicon("missing_lexicon_xyz", lexicon_dir=PROJECT_ROOT / "lexicons")

    def test_word_boundary_safety_multi_word_phrases_and_censor_spans(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.supercut.merge_gap_sec = 0.2

            tokens = _words(
                [
                    ("Banjir", 0.5, 0.9),
                    ("masuk", 1.0, 1.3),
                    ("pantai", 1.4, 1.8),
                    ("banjiiir", 2.0, 2.5),
                    ("Anjir!", 5.0, 5.4),
                    ("gila", 6.0, 6.3),
                    ("Bro", 19.3, 19.6),
                    ("no", 20.0, 20.3),
                    ("way!", 20.4, 20.8),
                    ("Ini", 34.5, 34.8),
                    ("sakit", 35.0, 35.4),
                    ("banget,", 35.5, 35.9),
                    ("serius!", 36.2, 36.7),
                    ("Waduh", 49.4, 49.8),
                    ("anjiiir", 50.0, 50.5),
                    ("parah!", 50.8, 51.2),
                ]
            )
            doc = TranscriptDocument.from_segments(
                backend="whisper_stable",
                audio_path=tmp_dir / "vocals.wav",
                segments=[],
            )
            doc.words = tokens
            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"stub")
            manifest = JobManifest(job_id="sc_wb", source_path=src, clip_mode="supercut_keywords")

            comp = find_supercut_segments(
                manifest,
                doc,
                cfg,
                keywords="no way, sakit banget",
                lexicon="id_profanity",
            )
            self.assertEqual(comp.mode, "supercut_keywords")
            self.assertEqual(len(comp.segments), 4)

            self.assertGreater(comp.segments[0].start_sec, 3.0)
            self.assertEqual(comp.segments[0].censor_spans, [EditSegment(start_sec=5.0, end_sec=5.4)])
            self.assertEqual(comp.segments[1].matched_keywords, ["no way"])
            self.assertEqual(comp.segments[1].censor_spans, [EditSegment(start_sec=20.0, end_sec=20.8)])
            self.assertEqual(comp.segments[2].matched_keywords, ["sakit banget"])
            self.assertEqual(comp.segments[3].matched_keywords, ["anjiiir"])

    def test_merging_rms_gating_build_up_sort_and_caps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.supercut.merge_gap_sec = 1.8
            cfg.supercut.pre_pad_sec = 0.75
            cfg.supercut.post_pad_sec = 1.25
            cfg.supercut.min_hit_duration_sec = 1.5
            cfg.supercut.max_hit_duration_sec = 6.0

            tokens = _words(
                [
                    ("anjing", 5.0, 5.4),
                    ("bangsat", 6.2, 6.6),
                    ("anjir", 18.0, 18.4),
                    ("goblok", 30.0, 30.4),
                    ("tolol", 45.0, 45.4),
                ]
            )
            doc = TranscriptDocument.from_segments(
                backend="whisper_stable",
                audio_path=tmp_dir / "vocals.wav",
                segments=[],
            )
            doc.words = tokens
            bins = [-24.0] * 500
            for b in range(42, 80):
                bins[b] = -16.0
            for b in range(170, 200):
                bins[b] = -34.0
            for b in range(290, 320):
                bins[b] = -8.0
            for b in range(440, 470):
                bins[b] = -19.0
            rms = AudioRmsEnvelope(hop_sec=0.10, rms_db=bins, duration_sec=50.0)

            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"stub")
            manifest = JobManifest(job_id="sc_sort", source_path=src, clip_mode="supercut_keywords")

            cfg.supercut.min_rms_db_above_median = 3.0
            cfg.supercut.sort_order = "build_up"
            comp_bu = find_supercut_segments(
                manifest, doc, cfg, lexicon="id_profanity", rms_envelope=rms
            )
            self.assertEqual(len(comp_bu.segments), 3)
            self.assertEqual(comp_bu.segments[0].hit_count, 1)
            self.assertEqual(comp_bu.segments[1].hit_count, 2)
            self.assertEqual(comp_bu.segments[1].matched_keywords, ["anjing", "bangsat"])
            self.assertEqual(len(comp_bu.segments[1].censor_spans), 2)
            self.assertEqual(comp_bu.segments[2].matched_keywords, ["goblok"])

            cfg.supercut.sort_order = "energy_desc"
            comp_desc = find_supercut_segments(
                manifest, doc, cfg, lexicon="id_profanity", rms_envelope=rms
            )
            self.assertEqual(comp_desc.segments[0].matched_keywords, ["goblok"])

            cfg.supercut.sort_order = "chronological"
            cfg.supercut.max_hits = 2
            cfg.supercut.max_total_duration_sec = 4.5
            comp_cap = find_supercut_segments(
                manifest, doc, cfg, lexicon="id_profanity", rms_envelope=rms
            )
            self.assertLessEqual(len(comp_cap.segments), 2)
            self.assertLessEqual(comp_cap.total_duration_sec, 4.5 + 1e-6)


class TestUnifiedCompilationSubtitlesAndFilters(unittest.TestCase):
    def _make_sample_compilation(
        self,
        tmp_dir: Path,
        *,
        num_segments: int = 3,
    ) -> tuple[JobManifest, CompilationSpec, TranscriptDocument, TrackingDocument]:
        vid = tmp_dir / "vod.mp4"
        voc = tmp_dir / "vocals.wav"
        acc = tmp_dir / "no_vocals.wav"
        for p in (vid, voc, acc):
            p.write_bytes(b"stub")

        words: list[WordTimestamp] = []
        segments: list[CompilationSegment] = []
        tracked_clips: list[ClipTracking] = []
        split_layout = SplitScreenLayout(
            facecam_crop=CropBox(x=0, y=0, width=320, height=240),
            gameplay_crop=CropBox(x=420, y=0, width=608, height=1080),
            facecam_corner="top_left",
            facecam_ratio=0.35,
            gameplay_ratio=0.65,
        )

        for idx in range(num_segments):
            s = 10.0 * (idx + 1)
            e = s + 2.4
            w1 = WordTimestamp(word="Whoa", start=s + 0.1, end=s + 0.45, speaker="SPEAKER_00")
            w2 = WordTimestamp(word="anjing!", start=s + 0.6, end=s + 1.0, speaker="SPEAKER_00")
            w3 = WordTimestamp(word="parah", start=s + 1.1, end=s + 1.6, speaker="SPEAKER_00")
            words.extend([w1, w2, w3])
            seg_id = f"seg_{idx + 1:03d}"
            segments.append(
                CompilationSegment(
                    segment_id=seg_id,
                    start_sec=s,
                    end_sec=e,
                    clip_source_path=vid,
                    vocals_path=voc,
                    accompaniment_path=acc,
                    matched_keywords=["anjing"],
                    hit_count=1,
                    censor_spans=[EditSegment(start_sec=s + 0.6, end_sec=s + 1.0)],
                )
            )
            tracked_clips.append(
                ClipTracking(
                    clip_id=seg_id,
                    start_sec=s,
                    end_sec=e,
                    crop_mode="split_facecam_gameplay" if idx == 0 else "vertical_9_16",
                    has_corner_webcam=True,
                    facecam_corner="top_left",
                    frames=[
                        FrameTracking(
                            frame_index=0,
                            timestamp_sec=s,
                            crop_mode="split_facecam_gameplay" if idx == 0 else "vertical_9_16",
                            primary_crop=CropBox(x=400, y=0, width=608, height=1080),
                            split_layout=split_layout if idx == 0 else None,
                        )
                    ],
                )
            )

        tr = TranscriptDocument.from_segments(
            backend="whisper_stable",
            audio_path=voc,
            segments=[],
        )
        tr.words = words
        tr_path = tmp_dir / "transcript.json"
        tr.save(tr_path)

        comp = CompilationSpec(
            compilation_id="sc_comp",
            mode="supercut_keywords",
            title="Kompilasi Ngomong Kasar",
            hook_text="Windah Ngomong Kasar",
            keywords=["anjing"],
            segments=segments,
            total_duration_sec=round(num_segments * 2.4, 3),
        )
        manifest = JobManifest(
            job_id="sc_render_job",
            source_path=vid,
            vocals_path=voc,
            accompaniment_path=acc,
            transcript_path=tr_path,
            clip_mode="supercut_keywords",
            compilation=comp,
        )
        tracking = TrackingDocument(
            source_path=vid,
            frame_width=1920,
            frame_height=1080,
            fps=30.0,
            clips=tracked_clips,
        )
        return manifest, comp, tr, tracking

    def test_ass_layers_0_1_2_non_overlap_and_safe_zone_separation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.supercut.counter_format = "#{index}/{total}"
            manifest, comp, tr, tracking = self._make_sample_compilation(tmp_dir, num_segments=3)

            ass_path = tmp_dir / "captions" / "sc_comp.ass"
            renderer = CompilationRenderer(cfg)
            renderer.generate_compilation_subtitles(
                manifest, comp, tr, ass_path, tracking_doc=tracking
            )
            self.assertTrue(ass_path.is_file())

            subs = pysubs2.load(str(ass_path), encoding="utf-8")
            self.assertEqual(subs.info["PlayResX"], "1080")
            self.assertEqual(subs.info["PlayResY"], "1920")

            layer0 = [ev for ev in subs.events if ev.layer == 0]
            layer1 = [ev for ev in subs.events if ev.layer == 1]
            layer2 = [ev for ev in subs.events if ev.layer == 2]

            self.assertGreaterEqual(len(layer0), 6)
            self.assertEqual(len(layer1), 1)
            self.assertEqual(layer1[0].style, "HookTitle")
            self.assertEqual(layer1[0].start, 0)
            self.assertLessEqual(layer1[0].end, 2800)

            self.assertEqual(len(layer2), 3)
            self.assertEqual([ev.text for ev in layer2], ["#1/3", "#2/3", "#3/3"])
            self.assertTrue(all(ev.style == "CounterBadge" for ev in layer2))

            for idx in range(1, len(layer0)):
                self.assertLessEqual(layer0[idx - 1].end, layer0[idx].start)
            for idx in range(1, len(layer2)):
                self.assertLessEqual(layer2[idx - 1].end, layer2[idx].start)

            counter_style = subs.styles["CounterBadge"]
            hook_style = subs.styles["HookTitle"]
            self.assertEqual(int(counter_style.alignment), 9)
            self.assertLess(counter_style.marginv + 80, hook_style.marginv)

            cfg.supercut.show_counter = False
            ass_no_cnt = tmp_dir / "captions" / "sc_nocnt.ass"
            CompilationRenderer(cfg).generate_compilation_subtitles(
                manifest, comp, tr, ass_no_cnt, tracking_doc=tracking
            )
            subs_nc = pysubs2.load(str(ass_no_cnt), encoding="utf-8")
            self.assertEqual([ev for ev in subs_nc.events if ev.layer == 2], [])

    def test_single_command_filtergraph_bleep_demucs_acrossfade_and_loudnorm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.supercut.censor_bleep = True
            cfg.supercut.bleep_freq_hz = 1000
            cfg.supercut.bleep_gain_db = -16.0
            fonts_dir = tmp_dir / "fonts"
            fonts_dir.mkdir(parents=True, exist_ok=True)
            cfg.assembly.captions.fonts_dir = fonts_dir

            manifest, comp, tr, tracking = self._make_sample_compilation(tmp_dir, num_segments=3)
            renderer = CompilationRenderer(cfg)

            bleep_expr, bleep_pad = build_censor_bleep_filter(
                "[acond]",
                [(0.6, 1.0), (3.0, 3.4)],
                7.2,
                bleep_freq_hz=1000,
                bleep_gain_db=-16.0,
            )
            self.assertIn("sine=frequency=1000:sample_rate=48000:duration=7.200", bleep_expr)
            self.assertIn("volume=-16.0dB", bleep_expr)
            self.assertIn("between(t,0.600,1.000)+between(t,3.000,3.400)", bleep_expr)
            self.assertIn("amix=inputs=2:duration=first:normalize=0:dropout_transition=0", bleep_expr)
            self.assertEqual(bleep_pad, "[ableeped]")

            pass1_json = json.dumps(
                {
                    "input_i": "-18.2",
                    "input_tp": "-2.1",
                    "input_lra": "6.5",
                    "input_thresh": "-28.4",
                    "target_offset": "4.2",
                }
            )
            recorded_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                recorded_cmds.append(list(cmd))
                if "-f" in cmd and "null" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=pass1_json)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                patch.object(renderer._caption_renderer, "_resolve_ffmpeg", return_value="ffmpeg"),
                patch("assembly.compilation_renderer.subprocess.run", side_effect=fake_run),
            ):
                out_mp4 = renderer.render_compilation(
                    manifest,
                    comp,
                    tracking,
                    cfg,
                    transcript=tr,
                )

            self.assertIsNotNone(out_mp4)
            self.assertEqual(len(recorded_cmds), 2)
            p2_cmd = recorded_cmds[1]
            self.assertIn("-ss", p2_cmd)
            fc_idx = p2_cmd.index("-filter_complex")
            fc = p2_cmd[fc_idx + 1]
            self.assertIn("amix=inputs=2:duration=shortest:normalize=0:dropout_transition=0", fc)
            self.assertIn("acrossfade=d=0.015:c1=qsin:c2=qsin", fc)
            self.assertIn("sine=frequency=1000", fc)
            self.assertIn("linear=true", fc)
            self.assertIn("aresample=48000,afade=t=in", fc)
            self.assertIn("fontsdir=", fc)
            self.assertIn("vstack=inputs=2", fc)

            self.assertIsNotNone(comp.audio_stats)
            assert comp.audio_stats is not None
            self.assertEqual(comp.audio_stats.input_lufs, -18.2)
            self.assertEqual(manifest.exports.get("compilation"), out_mp4)

    def test_chunked_fallback_over_12_segments_prevents_windows_cli_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.supercut.censor_bleep = True
            manifest, comp, tr, tracking = self._make_sample_compilation(tmp_dir, num_segments=16)
            renderer = CompilationRenderer(cfg)

            pass1_json = json.dumps(
                {
                    "input_i": "-16.5",
                    "input_tp": "-1.8",
                    "input_lra": "5.0",
                    "input_thresh": "-26.5",
                    "target_offset": "2.5",
                }
            )
            recorded_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                recorded_cmds.append(list(cmd))
                if "-f" in cmd and "null" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=pass1_json)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                patch.object(renderer._caption_renderer, "_resolve_ffmpeg", return_value="ffmpeg"),
                patch("assembly.compilation_renderer.subprocess.run", side_effect=fake_run),
            ):
                out_mp4 = renderer.render_compilation(
                    manifest,
                    comp,
                    tracking,
                    cfg,
                    transcript=tr,
                )

            self.assertIsNotNone(out_mp4)
            self.assertEqual(len(recorded_cmds), 18)

            concat_list = cfg.paths.work_dir / manifest.job_id / "comp_chunks" / "concat_list.txt"
            self.assertTrue(concat_list.is_file())
            concat_lines = concat_list.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(concat_lines), 16)

            final_cmd = recorded_cmds[-1]
            self.assertIn("concat", final_cmd)
            self.assertIn(str(concat_list), final_cmd)
            fc_final = final_cmd[final_cmd.index("-filter_complex") + 1]
            self.assertIn("sine=frequency=1000", fc_final)
            self.assertIn("linear=true", fc_final)

            for cmd in recorded_cmds:
                joined_len = sum(len(tok) + 1 for tok in cmd)
                self.assertLess(joined_len, 4000)


class TestSupercutOrchestrationZeroCostE2E(unittest.TestCase):
    def test_cli_flags_and_two_pass_supercut_e2e_zero_api_cost(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--url",
                "https://www.youtube.com/watch?v=sc123",
                "--clip-mode",
                "supercut_keywords",
                "--keywords",
                "anjing,no way",
                "--lexicon",
                "id_profanity",
                "--censor-bleep",
                "--supercut-sort",
                "build_up",
                "--no-counter",
            ]
        )
        self.assertEqual(args.clip_mode, "supercut_keywords")
        self.assertEqual(args.keywords, "anjing,no way")
        self.assertEqual(args.lexicon, "id_profanity")
        self.assertTrue(args.censor_bleep)
        self.assertEqual(args.supercut_sort, "build_up")
        self.assertTrue(args.no_counter)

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

            job_id = "sc_e2e"
            job_work = cfg.paths.work_dir / job_id
            pass1_audio = job_work / "pass1_audio.m4a"
            pass1_audio.parent.mkdir(parents=True, exist_ok=True)
            pass1_audio.write_bytes(b"stub-pass1")

            sec1_path = job_work / "sections" / "section_001.mp4"
            sec2_path = job_work / "sections" / "section_002.mp4"
            sec1_path.parent.mkdir(parents=True, exist_ok=True)
            sec1_path.write_bytes(b"stub-sec1")
            sec2_path.write_bytes(b"stub-sec2")

            meta = VodMetadata(
                video_id="sc123",
                extractor="youtube",
                title="Long Stream Supercut",
                duration_sec=3600.0,
                is_live=False,
                estimated_filesize_bytes=2_000_000_000,
                heatmap=[],
            )
            downloaded = [
                DownloadedSection(
                    section_id="section_001",
                    vod_start_sec=95.0,
                    vod_end_sec=110.0,
                    file_path=sec1_path,
                    actual_duration_sec=15.0,
                    filesize_bytes=12_000_000,
                ),
                DownloadedSection(
                    section_id="section_002",
                    vod_start_sec=595.0,
                    vod_end_sec=610.0,
                    file_path=sec2_path,
                    actual_duration_sec=15.0,
                    filesize_bytes=12_000_000,
                ),
            ]
            dl_windows_seen: list[list[tuple[float, float]]] = []

            def fake_dl_sections(self_f, url, windows, output_dir, **kw):
                dl_windows_seen.append(list(windows))
                return downloaded

            def fake_stem_clean(self_sc, m: JobManifest, **kw):
                stems_dir = kw["output_dir"] / "htdemucs" / m.source_path.stem
                stems_dir.mkdir(parents=True, exist_ok=True)
                v = stems_dir / "vocals.wav"
                a = stems_dir / "no_vocals.wav"
                v.write_bytes(b"RIFFstub")
                a.write_bytes(b"RIFFstub")
                m.vocals_path = v
                m.accompaniment_path = a

            def fake_transcribe(self_tr, m: JobManifest, **kw):
                if m.source_path == pass1_audio:
                    toks = _words(
                        [
                            ("halo", 10.0, 10.4),
                            ("Anjing!", 100.0, 100.4),
                            ("gila", 101.0, 101.4),
                            ("Goblok!", 600.0, 600.4),
                            ("parah", 601.0, 601.4),
                        ]
                    )
                else:
                    hit_word = "Anjing!" if m.source_path == sec1_path else "Goblok!"
                    toks = _words(
                        [
                            ("intro", 1.0, 1.3),
                            (hit_word, 5.0, 5.4),
                            ("parah", 6.0, 6.4),
                        ]
                    )
                doc = TranscriptDocument.from_segments(
                    backend="whisper_cpp",
                    audio_path=m.source_path,
                    segments=[],
                    language="id",
                )
                doc.words = toks
                doc.save(kw["output_path"])
                m.transcript_path = kw["output_path"]
                return doc

            rendered_calls: list[CompilationSpec] = []

            def fake_render_comp(self_r, m, comp, tracking_doc, config, **kw):
                rendered_calls.append(comp)
                out_mp4 = cfg.paths.exports_dir / m.job_id / f"{comp.compilation_id}.mp4"
                out_mp4.parent.mkdir(parents=True, exist_ok=True)
                out_mp4.write_bytes(b"mp4-stub")
                comp.output_path = out_mp4
                m.exports["compilation"] = out_mp4
                return out_mp4

            manifest = JobManifest(
                job_id=job_id,
                source_path=cfg.paths.raw_dir / f"{job_id}.mp4",
                clip_mode="supercut_keywords",
            )
            orch = OmniClipsOrchestrator(cfg)

            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": ""}),
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata", return_value=meta),
                patch(
                    "ingest.ytdlp_fetcher.YtdlpFetcher.download_audio_only",
                    return_value=(pass1_audio, 25_000_000),
                ),
                patch(
                    "ingest.ytdlp_fetcher.YtdlpFetcher.download_sections",
                    autospec=True,
                    side_effect=fake_dl_sections,
                ),
                patch(
                    "vision.highlight_finder.extract_heatmap_sections",
                    side_effect=AssertionError("Supercut mode must bypass heatmap path"),
                ),
                patch("audio.stem_cleaner.StemCleaner.clean", autospec=True, side_effect=fake_stem_clean),
                patch("audio.transcriber.Transcriber.transcribe", autospec=True, side_effect=fake_transcribe),
                patch("audio.diarizer.Diarizer.diarize", return_value=None),
                patch("vision.tracker.VisionTracker.track", return_value=None) as mock_track,
                patch(
                    "assembly.compilation_renderer.CompilationRenderer.render_compilation",
                    autospec=True,
                    side_effect=fake_render_comp,
                ),
                patch(
                    "assembly.editly_builder.EditlyCompilationBuilder.build_compilation",
                    side_effect=AssertionError("Supercut mode must NOT invoke Editly/Node"),
                ),
                patch("post.enhancer.VideoEnhancer.enhance_manifest"),
                patch("post.project_exporters.ProjectExporter.export_all"),
            ):
                res = orch.run(
                    manifest,
                    source_url="https://www.youtube.com/watch?v=sc123",
                    clip_mode="supercut_keywords",
                    lexicon="id_profanity",
                    censor_bleep=True,
                )

            self.assertEqual(res.status, JobStatus.COMPLETED)
            self.assertEqual(res.ingest_mode, "two_pass_audio")
            self.assertEqual(len(dl_windows_seen), 1)
            self.assertEqual(len(dl_windows_seen[0]), 2)
            mock_track.assert_called_once()
            self.assertEqual(len(rendered_calls), 1)
            self.assertIsNotNone(res.compilation)
            assert res.compilation is not None
            self.assertEqual(len(res.compilation.segments), 2)
            for seg in res.compilation.segments:
                self.assertLess(seg.end_sec, 15.0)
                self.assertIsNotNone(seg.clip_vocals_path if hasattr(seg, "clip_vocals_path") else seg.vocals_path)
                self.assertTrue(seg.censor_spans)
            self.assertIn("compilation", res.exports)

    def test_supercut_dry_run_via_cli_zero_api_cost(self) -> None:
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
            raw["supercut"]["lexicon_dir"] = str(PROJECT_ROOT / "lexicons")
            cfg_path = tmp_dir / "config.yaml"
            cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

            src = tmp_dir / "local_stream.mp4"
            src.write_bytes(b"stub")

            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
                rc = orchestrator.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--local",
                        str(src),
                        "--clip-mode",
                        "supercut_keywords",
                        "--lexicon",
                        "gaming_hype",
                        "--supercut-sort",
                        "build_up",
                        "--censor-bleep",
                        "--no-counter",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
