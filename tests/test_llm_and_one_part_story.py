"""Unit tests for RFC-005 Checkpoint 5A: Unified LLM Client & One-Part Story Clip Mode."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from pydantic import BaseModel, ValidationError

import orchestrator
from assembly.translator import GeminiCaptionTranslator, LocalGlossaryTranslator, build_caption_translator
from ingest.ytdlp_fetcher import DownloadedSection
from orchestrator import OmniClipsOrchestrator, build_arg_parser
from schemas import (
    AppConfig,
    ClipSpec,
    CompilationSegment,
    CompilationSpec,
    JobManifest,
    JobStatus,
    LlmConfig,
    SourceAsset,
    TranscriptDocument,
    TranscriptSegment,
    WordTimestamp,
)
from vision.curation_modes import (
    build_one_part_story_clip,
    parse_time_range,
    parse_timestamp_sec,
    snap_story_edit_segments,
)
from vision.highlight_finder import AudioRmsEnvelope, HighlightFinder
from vision.llm_client import (
    LlmClient,
    LlmUnavailableError,
    serialize_compact_transcript,
    strip_json_fences,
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


def _make_word_stream(
    specs: list[tuple[str, float, float]],
    *,
    speaker: str | None = "SPEAKER_00",
) -> list[WordTimestamp]:
    return [
        WordTimestamp(word=w, start=round(s, 3), end=round(e, 3), probability=0.95, speaker=speaker)
        for w, s, e in specs
    ]


class _SampleJsonModel(BaseModel):
    answer: str
    score: int


class TestAdditiveSchemasAndConfig(unittest.TestCase):
    def test_backward_compatible_config_and_manifest_loading_and_new_contracts(self) -> None:
        raw_full = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
        cfg_full = AppConfig.model_validate(raw_full)
        self.assertEqual(cfg_full.llm.provider, "gemini")
        self.assertEqual(cfg_full.llm.model, "gemini-4-hydrogen")
        self.assertEqual(cfg_full.llm.fallback_models, ["gemini-3.8-flash", "gemini-2.5-flash"])
        self.assertIsNone(cfg_full.llm.thinking_level)
        self.assertEqual(cfg_full.story.condense_mode, "local_dead_air")
        self.assertEqual(cfg_full.story.min_duration_sec, 15.0)
        self.assertEqual(cfg_full.story.max_duration_sec, 120.0)
        self.assertEqual(cfg_full.supercut.sort_order, "chronological")
        self.assertTrue(cfg_full.thematic.per_segment_loudnorm)

        raw_legacy = dict(raw_full)
        for key in ("llm", "story", "supercut", "thematic"):
            raw_legacy.pop(key, None)
        cfg_legacy = AppConfig.model_validate(raw_legacy)
        self.assertEqual(cfg_legacy.llm, LlmConfig())
        self.assertEqual(cfg_legacy.story.condense_mode, "local_dead_air")
        self.assertEqual(cfg_legacy.supercut.max_hits, 25)
        self.assertEqual(cfg_legacy.thematic.max_segments, 8)

        legacy_manifest_json = json.dumps(
            {
                "job_id": "legacy_job",
                "source_path": "data/raw/legacy.mp4",
                "clips": [
                    {
                        "clip_id": "clip_001",
                        "start_sec": 10.0,
                        "end_sec": 45.0,
                        "title": "Legacy Highlight",
                    }
                ],
            }
        )
        manifest = JobManifest.model_validate_json(legacy_manifest_json)
        self.assertEqual(manifest.clip_mode, "highlights")
        self.assertEqual(manifest.extra_sources, [])
        self.assertIsNone(manifest.compilation)
        self.assertEqual(manifest.clips[0].clip_mode, "highlights")
        self.assertEqual(manifest.clips[0].matched_keywords, [])
        self.assertEqual(manifest.clips[0].censor_spans, [])

        src_asset = SourceAsset(source_id="src_01", url="https://youtu.be/abc", creator_name="@Creator")
        comp_seg = CompilationSegment(
            segment_id="seg_001",
            source_id="src_01",
            start_sec=12.0,
            end_sec=24.0,
            chapter_label="Teori #1",
            creator_credit="@Creator",
        )
        comp = CompilationSpec(
            compilation_id="comp_001",
            mode="thematic_compilation",
            title="GTA 6 Theories",
            segments=[comp_seg],
            total_duration_sec=12.0,
        )
        self.assertEqual(src_asset.source_id, "src_01")
        self.assertEqual(comp.segments[0].chapter_label, "Teori #1")
        with self.assertRaises(ValidationError):
            SourceAsset(source_id="src_01", unknown_field="nope")
        with self.assertRaises(ValidationError):
            CompilationSegment(segment_id="seg_bad", start_sec=20.0, end_sec=10.0)


class TestUnifiedLlmClientAndCompactTranscript(unittest.TestCase):
    def test_model_override_precedence_and_fallback_chain_on_404_429(self) -> None:
        cfg = LlmConfig(
            provider="gemini",
            model="gemini-3.8-flash",
            fallback_models=["gemini-2.5-flash", "gemini-2.0-flash"],
            api_key_env="GEMINI_API_KEY",
        )

        with patch.dict(os.environ, {"OMNICLIPS_LLM_MODEL": "gemini-4.0-hydrogen"}):
            client_env = LlmClient(cfg)
            self.assertEqual(
                client_env.resolve_model_chain(),
                ["gemini-4.0-hydrogen", "gemini-2.5-flash", "gemini-2.0-flash"],
            )
            client_cli = LlmClient(cfg, model_override="cli-hydrogen-preview")
            self.assertEqual(
                client_cli.resolve_model_chain(),
                ["cli-hydrogen-preview", "gemini-2.5-flash", "gemini-2.0-flash"],
            )
            self.assertEqual(
                client_cli.resolve_model_chain("call-override")[0],
                "call-override",
            )

        seen_models: list[str] = []

        class _FallbackModels:
            def generate_content(self, **kwargs):
                m = kwargs["model"]
                seen_models.append(m)
                if m == "gemini-3.8-flash":
                    raise RuntimeError("404 NOT_FOUND: model not found")
                if m == "gemini-2.5-flash":
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")
                return SimpleNamespace(
                    parsed=None,
                    text="Here is the result:\n```json\n{\"answer\": \"ok\", \"score\": 91}\n```",
                )

        with patch.dict(os.environ, {"OMNICLIPS_LLM_MODEL": ""}):
            client = LlmClient(cfg, client=SimpleNamespace(models=_FallbackModels()))
            res = client.generate_json("Return JSON", _SampleJsonModel)

        self.assertEqual(seen_models, ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.0-flash"])
        self.assertEqual(client.last_used_model, "gemini-2.0-flash")
        self.assertEqual(res.answer, "ok")
        self.assertEqual(res.score, 91)

        class _AlwaysFailModels:
            def generate_content(self, **kwargs):
                raise RuntimeError("429 Too Many Requests")

        with patch.dict(os.environ, {"OMNICLIPS_LLM_MODEL": ""}):
            fail_client = LlmClient(cfg, client=SimpleNamespace(models=_AlwaysFailModels()))
            with self.assertRaises(LlmUnavailableError):
                fail_client.generate_json("Return JSON", _SampleJsonModel)

    def test_openai_compatible_and_strip_json_fences(self) -> None:
        self.assertEqual(
            json.loads(strip_json_fences("```json\n{\"a\": 1}\n```")),
            {"a": 1},
        )
        captured_calls: list[tuple[str, dict]] = []

        def fake_post(url: str, *, json: dict, headers: dict, timeout: float):
            captured_calls.append((url, json))
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "choices": [
                        {"message": {"content": "```json\n{\"answer\": \"ollama\", \"score\": 88}\n```"}}
                    ]
                },
            )

        ollama_cfg = LlmConfig(
            provider="openai_compatible",
            model="qwen2.5:14b",
            fallback_models=[],
            base_url="http://127.0.0.1:11434/v1",
        )
        client = LlmClient(ollama_cfg, http_post=fake_post)
        out = client.generate_json("Test prompt", _SampleJsonModel, system_instruction="Be JSON.")
        self.assertEqual(out.answer, "ollama")
        self.assertEqual(out.score, 88)
        self.assertEqual(captured_calls[0][0], "http://127.0.0.1:11434/v1/chat/completions")
        self.assertEqual(captured_calls[0][1]["model"], "qwen2.5:14b")

    def test_thinking_level_forwarded_for_hydrogen_and_omitted_when_none(self) -> None:
        recorded_configs: list[tuple[str, object]] = []

        class _CaptureModels:
            def generate_content(self, **kwargs):
                recorded_configs.append((kwargs["model"], kwargs["config"]))
                return SimpleNamespace(
                    parsed=None,
                    text='{"answer": "hydrogen-ok", "score": 99}',
                )

        def _extract_thinking_level(cfg_obj: object) -> str | None:
            tc = cfg_obj.get("thinking_config") if isinstance(cfg_obj, dict) else getattr(cfg_obj, "thinking_config", None)
            if tc is None:
                return None
            lvl = tc.get("thinking_level") if isinstance(tc, dict) else getattr(tc, "thinking_level", None)
            return getattr(lvl, "value", lvl)

        with patch.dict(os.environ, {"OMNICLIPS_LLM_MODEL": ""}):
            cfg_with_thinking = LlmConfig(
                provider="gemini",
                model="gemini-4-hydrogen",
                thinking_level="medium",
            )
            c1 = LlmClient(cfg_with_thinking, client=SimpleNamespace(models=_CaptureModels()))
            res1 = c1.generate_json("Test Hydrogen thinking", _SampleJsonModel)
            self.assertEqual(res1.answer, "hydrogen-ok")
            self.assertEqual(recorded_configs[0][0], "gemini-4-hydrogen")
            level_val = _extract_thinking_level(recorded_configs[0][1])
            self.assertIsNotNone(level_val)
            self.assertEqual(str(level_val).lower(), "medium")

            cfg_default = LlmConfig(provider="gemini", model="gemini-4-hydrogen", thinking_level=None)
            c2 = LlmClient(cfg_default, client=SimpleNamespace(models=_CaptureModels()))
            res2 = c2.generate_json("Test Hydrogen default", _SampleJsonModel)
            self.assertEqual(res2.score, 99)
            self.assertIsNone(_extract_thinking_level(recorded_configs[1][1]))

    def test_serialize_compact_transcript_format_and_token_efficiency(self) -> None:
        words: list[WordTimestamp] = []
        t = 10.0
        for idx in range(40):
            if idx == 15:
                t += 0.8
            tok = f"token{idx}." if idx in (14, 39) else f"token{idx}"
            words.append(
                WordTimestamp(
                    word=tok,
                    start=round(t, 3),
                    end=round(t + 0.25, 3),
                    probability=0.96,
                    speaker="SPEAKER_00",
                )
            )
            t += 0.30

        doc = TranscriptDocument.from_segments(
            backend="whisper_stable",
            audio_path=Path("vocals.wav"),
            segments=[],
            language="en",
        )
        doc.words = words
        rms = AudioRmsEnvelope(hop_sec=0.10, rms_db=[-15.0] * 400, duration_sec=40.0)

        compact = serialize_compact_transcript(
            doc,
            rms_envelope=rms,
            source_tag="SRC:src_01",
            max_words_per_line=20,
            pause_split_sec=0.45,
        )
        lines = compact.splitlines()
        self.assertGreaterEqual(len(lines), 2)
        self.assertIn("[SRC:src_01] [00:10.0-", lines[0])
        self.assertIn("[rms:-15dB]", lines[0])

        compact_plain = serialize_compact_transcript(doc)
        raw_word_json = json.dumps([w.model_dump() for w in words])
        reduction = 1.0 - (len(compact_plain) / float(len(raw_word_json)))
        self.assertGreaterEqual(reduction, 0.65)

    def test_highlight_finder_and_translator_use_llm_client_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.llm.model = "gemini-custom-test"
            cfg.assembly.captions.multilang.backend = "gemini"

            translator = build_caption_translator(cfg)
            self.assertIsInstance(translator, GeminiCaptionTranslator)
            self.assertEqual(translator.llm_client.resolve_model_chain()[0], "gemini-custom-test")

            seen_tr_models: list[str] = []

            class _TrModels:
                def generate_content(self, **kwargs):
                    seen_tr_models.append(kwargs["model"])
                    return SimpleNamespace(
                        parsed=None,
                        text=json.dumps({"translations": ["Tonton sekarang"]}),
                    )

            with patch.dict(os.environ, {"GEMINI_API_KEY": "fake"}):
                tr_ok = GeminiCaptionTranslator(
                    config=cfg,
                    client=SimpleNamespace(models=_TrModels()),
                    fallback=LocalGlossaryTranslator(),
                )
                self.assertEqual(tr_ok.translate_batch(["Watch now"], "id"), ["Tonton sekarang"])
            self.assertEqual(seen_tr_models, ["gemini-custom-test"])

            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
                tr_no_key = GeminiCaptionTranslator(
                    config=cfg,
                    fallback=LocalGlossaryTranslator(glossary={"id": {"Watch now": "Tonton ini"}}),
                )
                self.assertEqual(tr_no_key.translate_batch(["Watch now"], "id"), ["Tonton ini"])

            words = _make_word_stream(
                [(f"word{i}!" if i % 10 == 9 else f"word{i}", i * 0.5, i * 0.5 + 0.4) for i in range(90)]
            )
            transcript = TranscriptDocument.from_segments(
                backend="whisper_stable",
                audio_path=tmp_dir / "vocals.wav",
                segments=[],
            )
            transcript.words = words
            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"stub")
            manifest = JobManifest(job_id="hl_llm", source_path=src)

            seen_hf_models: list[str] = []

            class _HfModels:
                def generate_content(self, **kwargs):
                    seen_hf_models.append(kwargs["model"])
                    return SimpleNamespace(
                        parsed=None,
                        text=json.dumps(
                            {
                                "clips": [
                                    {
                                        "start_sec": 0.0,
                                        "end_sec": 35.0,
                                        "title": "Custom Model Hit",
                                        "virality_score": 90.0,
                                        "rationale": "Strong hook",
                                        "suggested_crop_mode": "split_facecam_gameplay",
                                    }
                                ]
                            }
                        ),
                    )

            with patch.dict(os.environ, {"GEMINI_API_KEY": "fake"}):
                clips = HighlightFinder(
                    cfg,
                    client_factory=lambda _k: SimpleNamespace(models=_HfModels()),
                ).find_highlights(manifest, transcript=transcript)
            self.assertEqual(seen_hf_models, ["gemini-custom-test"])
            self.assertEqual(len(clips), 1)
            self.assertEqual(clips[0].title, "Custom Model Hit")


class TestTimeRangeAndOnePartStoryMode(unittest.TestCase):
    def test_parse_timestamp_and_time_range(self) -> None:
        self.assertEqual(parse_timestamp_sec("01:12:00"), 4320.0)
        self.assertEqual(parse_timestamp_sec("05:30.5"), 330.5)
        self.assertEqual(parse_timestamp_sec("125.25"), 125.25)

        self.assertEqual(parse_time_range("01:12:00-01:15:30"), (4320.0, 4530.0))
        self.assertEqual(parse_time_range("05:00 - 07:30"), (300.0, 450.0))
        self.assertEqual(parse_time_range("12.5-85.25"), (12.5, 85.25))
        self.assertEqual(parse_time_range("01:00 to 02:15"), (60.0, 135.0))

        for bad in ("", "05:00", "10:00-05:00", "00:75-02:00", "-5-10", "10-20-30"):
            with self.assertRaises(ValueError):
                parse_time_range(bad)

    def _build_story_transcript_and_rms(
        self,
        tmp_dir: Path,
    ) -> tuple[TranscriptDocument, AudioRmsEnvelope]:
        tokens: list[tuple[str, float, float]] = []
        t = 0.2
        for i in range(20):
            tok = "Wait" if i == 0 else ("now." if i == 19 else f"setup{i}")
            tokens.append((tok, t, t + 0.35))
            t += 0.55
        t = 18.2
        for i in range(10):
            tok = "Then" if i == 0 else ("explosion!" if i == 9 else f"core{i}")
            tokens.append((tok, t, t + 0.35))
            t += 0.55
        t = 28.2
        for i in range(28):
            tok = "Whoa!" if i == 0 else ("payoff!" if i == 27 else f"end{i}")
            tokens.append((tok, t, t + 0.35))
            t += 0.58

        words = _make_word_stream(tokens)
        doc = TranscriptDocument.from_segments(
            backend="whisper_stable",
            audio_path=tmp_dir / "vocals.wav",
            segments=[],
            language="en",
        )
        doc.words = words

        bins = [-20.0] * 480
        for b in range(111, 181):
            bins[b] = -48.0
        for b in range(236, 281):
            bins[b] = -12.0
        rms = AudioRmsEnvelope(hop_sec=0.10, rms_db=bins, duration_sec=48.0)
        return doc, rms

    def test_one_part_story_none_local_dead_air_and_llm_narrative_with_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            src = tmp_dir / "vod.mp4"
            src.write_bytes(b"stub")
            manifest = JobManifest(job_id="story_job", source_path=src, clip_mode="one_part_story")
            transcript, rms = self._build_story_transcript_and_rms(tmp_dir)

            clip_none = build_one_part_story_clip(
                manifest,
                transcript,
                cfg,
                range_spec="00:00-00:45",
                rms_envelope=rms,
                condense_mode="none",
            )
            self.assertEqual(clip_none.clip_mode, "one_part_story")
            self.assertEqual(clip_none.edit_segments, [])
            self.assertGreaterEqual(clip_none.duration_sec, 15.0)

            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
                clip_dead_air = build_one_part_story_clip(
                    manifest,
                    transcript,
                    cfg,
                    range_spec="00:00-00:45",
                    rms_envelope=rms,
                    condense_mode="local_dead_air",
                )
            self.assertGreaterEqual(len(clip_dead_air.edit_segments), 2)
            self.assertTrue(
                any(seg.start_sec <= 23.0 and seg.end_sec >= 28.5 for seg in clip_dead_air.edit_segments)
            )

            class _StoryModels:
                def generate_content(self, **kwargs):
                    return SimpleNamespace(
                        parsed=None,
                        text=json.dumps(
                            {
                                "title": "The Craziest Explosion Story",
                                "hook_text": "Wait for the explosion!",
                                "rationale": "Setup -> explosion -> payoff",
                                "segments": [
                                    {"start_sec": 0.15, "end_sec": 6.50, "role": "setup"},
                                    {"start_sec": 28.15, "end_sec": 44.30, "role": "payoff"},
                                ],
                            }
                        ),
                    )

            llm_ok = LlmClient(cfg, client=SimpleNamespace(models=_StoryModels()))
            clip_llm = build_one_part_story_clip(
                manifest,
                transcript,
                cfg,
                range_spec="00:00-00:45",
                llm_client=llm_ok,
                rms_envelope=rms,
                condense_mode="llm_narrative",
            )
            self.assertEqual(clip_llm.title, "The Craziest Explosion Story")
            self.assertEqual(clip_llm.hook_text, "Wait for the explosion!")
            self.assertEqual(len(clip_llm.edit_segments), 2)
            for seg in clip_llm.edit_segments:
                self.assertGreaterEqual(seg.start_sec, clip_llm.start_sec)
                self.assertLessEqual(seg.end_sec, clip_llm.end_sec)
                for w in transcript.words:
                    self.assertFalse(w.start + 1e-3 < seg.start_sec < w.end - 1e-3)
                    self.assertFalse(w.start + 1e-3 < seg.end_sec < w.end - 1e-3)

            class _BrokenModels:
                def generate_content(self, **kwargs):
                    raise RuntimeError("429 Quota Exceeded")

            llm_bad = LlmClient(cfg, client=SimpleNamespace(models=_BrokenModels()))
            clip_fb = build_one_part_story_clip(
                manifest,
                transcript,
                cfg,
                range_spec="00:00-00:45",
                llm_client=llm_bad,
                rms_envelope=rms,
                condense_mode="llm_narrative",
            )
            self.assertEqual(clip_fb.edit_segments, clip_dead_air.edit_segments)

            class _LocateModels:
                def generate_content(self, **kwargs):
                    return SimpleNamespace(
                        parsed=None,
                        text=json.dumps(
                            {
                                "start_sec": 18.0,
                                "end_sec": 44.3,
                                "title": "Explosion Payoff Arc",
                                "hook_text": "Watch this payoff",
                                "rationale": "Matches explosion topic",
                                "relevance_score": 94.0,
                            }
                        ),
                    )

            llm_loc = LlmClient(cfg, client=SimpleNamespace(models=_LocateModels()))
            clip_topic = build_one_part_story_clip(
                manifest,
                transcript,
                cfg,
                topic_prompt="the explosion payoff",
                llm_client=llm_loc,
                rms_envelope=rms,
                condense_mode="none",
            )
            self.assertEqual(clip_topic.title, "Explosion Payoff Arc")
            self.assertGreaterEqual(clip_topic.start_sec, 17.5)
            self.assertLessEqual(clip_topic.end_sec, 45.5)

    def test_snap_story_edit_segments_enforces_word_clearance(self) -> None:
        words = _make_word_stream(
            [
                ("Start", 0.0, 0.4),
                ("word", 0.5, 0.9),
                ("excluded", 1.0, 1.5),
                ("Next", 1.8, 2.2),
                ("beat", 2.3, 2.7),
            ]
        )
        segs = snap_story_edit_segments(
            [(0.1, 0.85), (1.75, 2.65)],
            words,
            0.0,
            3.0,
            boundary_word_clearance_sec=0.08,
        )
        self.assertEqual(len(segs), 2)
        self.assertLessEqual(segs[0].end_sec, 1.0 - 0.08 + 1e-6)
        self.assertGreaterEqual(segs[1].start_sec, 1.5 + 0.08 - 1e-6)


class TestDirectRangeFastPathRouting(unittest.TestCase):
    def test_cli_flags_and_rfc003_direct_section_fast_path(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--url",
                "https://www.youtube.com/watch?v=story123",
                "--clip-mode",
                "one_part_story",
                "--range",
                "01:12:00-01:15:30",
                "--condense-mode",
                "local_dead_air",
                "--llm-model",
                "gemini-hydrogen-test",
            ]
        )
        self.assertEqual(args.clip_mode, "one_part_story")
        self.assertEqual(args.range_spec, "01:12:00-01:15:30")
        self.assertEqual(args.condense_mode, "local_dead_air")
        self.assertEqual(args.llm_model, "gemini-hydrogen-test")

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

            job_id = "story_fastpath"
            sec_path = cfg.paths.work_dir / job_id / "sections" / "section_001.mp4"
            sec_path.parent.mkdir(parents=True, exist_ok=True)
            sec_path.write_bytes(b"stub-section-mp4")

            download_calls: list[list[tuple[float, float]]] = []

            def fake_download_sections(self_f, url, windows, output_dir, **kwargs):
                download_calls.append(list(windows))
                return [
                    DownloadedSection(
                        section_id="section_001",
                        vod_start_sec=float(windows[0][0]),
                        vod_end_sec=float(windows[0][1]),
                        file_path=sec_path,
                        actual_duration_sec=216.0,
                        filesize_bytes=12_000_000,
                    )
                ]

            def fake_stem_clean(self_sc, m: JobManifest, **kw):
                stems_dir = kw["output_dir"] / "htdemucs" / m.source_path.stem
                stems_dir.mkdir(parents=True, exist_ok=True)
                v_path = stems_dir / "vocals.wav"
                a_path = stems_dir / "no_vocals.wav"
                v_path.write_bytes(b"RIFFstub")
                a_path.write_bytes(b"RIFFstub")
                m.vocals_path = v_path
                m.accompaniment_path = a_path

            def fake_transcribe(self_tr, m: JobManifest, **kw):
                words = _make_word_stream(
                    [
                        ("Story" if i == 0 else ("done!" if i == 79 else f"w{i}"), 1.0 + i * 1.2, 1.4 + i * 1.2)
                        for i in range(80)
                    ]
                )
                doc = TranscriptDocument.from_segments(
                    backend="whisper_cpp",
                    audio_path=m.source_path,
                    segments=[],
                    language="en",
                )
                doc.words = words
                doc.save(kw["output_path"])
                m.transcript_path = kw["output_path"]
                return doc

            manifest = JobManifest(
                job_id=job_id,
                source_path=cfg.paths.raw_dir / f"{job_id}.mp4",
                clip_mode="one_part_story",
            )
            orch = OmniClipsOrchestrator(cfg)

            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": ""}),
                patch("ingest.ytdlp_fetcher.YtdlpFetcher.download_sections", autospec=True, side_effect=fake_download_sections),
                patch(
                    "ingest.ytdlp_fetcher.YtdlpFetcher.fetch",
                    side_effect=AssertionError("Direct Section Fast-Path must bypass full-VOD fetch()"),
                ),
                patch(
                    "ingest.ytdlp_fetcher.YtdlpFetcher.probe_vod_metadata",
                    side_effect=AssertionError("Direct Section Fast-Path must bypass probe_vod_metadata()"),
                ),
                patch(
                    "ingest.ytdlp_fetcher.YtdlpFetcher.download_audio_only",
                    side_effect=AssertionError("Direct Section Fast-Path must bypass download_audio_only()"),
                ),
                patch("audio.stem_cleaner.StemCleaner.clean", autospec=True, side_effect=fake_stem_clean),
                patch("audio.transcriber.Transcriber.transcribe", autospec=True, side_effect=fake_transcribe),
                patch("audio.diarizer.Diarizer.diarize", return_value=None),
                patch("vision.tracker.VisionTracker.track", return_value=None),
                patch("assembly.captions.CaptionRenderer.generate_clip_subtitles"),
                patch("assembly.captions.CaptionRenderer.render_clip"),
                patch("assembly.editly_builder.EditlyCompilationBuilder.build_compilation"),
                patch("post.enhancer.VideoEnhancer.enhance_manifest"),
                patch("post.project_exporters.ProjectExporter.export_all"),
            ):
                res = orch.run(
                    manifest,
                    source_url="https://www.youtube.com/watch?v=story123",
                    clip_mode="one_part_story",
                    range_spec="01:12:00-01:15:30",
                    condense_mode="local_dead_air",
                )

            self.assertEqual(res.status, JobStatus.COMPLETED)
            self.assertEqual(download_calls, [[(4317.0, 4533.0)]])
            self.assertEqual(len(res.clips), 1)
            clip = res.clips[0]
            self.assertEqual(clip.clip_mode, "one_part_story")
            self.assertEqual(clip.clip_source_path, sec_path)
            self.assertEqual(clip.section_offset_sec, 4317.0)
            self.assertIsNotNone(clip.clip_vocals_path)
            self.assertIsNotNone(clip.clip_accompaniment_path)
            self.assertTrue(
                (cfg.paths.work_dir / job_id / "transcripts" / f"{clip.clip_id}.json").is_file()
            )


if __name__ == "__main__":
    unittest.main()
