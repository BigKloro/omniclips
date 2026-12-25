"""Unit tests for Stage 2 ASR accuracy, stem separation, diarization, and caption normalization."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from assembly.captions import CaptionRenderer, normalize_transcript_words
from audio.diarizer import Diarizer
from audio.stem_cleaner import StemCleaner
from audio.transcriber import (
    DEFAULT_INITIAL_PROMPT_MAX_CHARS,
    Transcriber,
    count_whisper_cpp_prompt_tokens,
    normalize_whisper_cpp,
    normalize_whisper_stable,
    truncate_initial_prompt,
)
from orchestrator import OmniClipsOrchestrator, load_config
from schemas import AppConfig, ClipSpec, JobManifest, TranscriptDocument
from vision.curation_modes import _match_lexicon_hits, load_supercut_lexicon


def _write_pcm_wav(path: Path, *, sample_rate: int = 16000, channels: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * channels * max(1, sample_rate // 100))
    return path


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


class TestConfigAndSchemas(unittest.TestCase):
    def test_repo_config_loads_with_rfc001_defaults(self) -> None:
        cfg = load_config(PROJECT_ROOT / "config.yaml")
        self.assertTrue(cfg.resolve_enable_demucs())
        self.assertFalse(cfg.resolve_enable_deepfilternet())
        self.assertFalse(cfg.resolve_enable_diarization())
        self.assertEqual(cfg.audio.language, "auto")
        self.assertEqual(cfg.audio.initial_prompt_max_chars, 180)
        self.assertEqual(cfg.audio.whisper_cpp.beam_size, 5)
        self.assertEqual(cfg.audio.whisper_cpp.temperature, 0.0)
        self.assertFalse(cfg.audio.whisper_cpp.condition_on_previous_text)
        self.assertTrue(cfg.audio.whisper_cpp.vad_filter)
        self.assertEqual(cfg.audio.whisper_stable.model_size, "large-v3-turbo")
        self.assertEqual(cfg.audio.whisper_stable.beam_size, 5)
        self.assertEqual(cfg.audio.whisper_stable.temperature, 0.0)
        self.assertFalse(cfg.audio.whisper_stable.condition_on_previous_text)
        self.assertTrue(cfg.audio.whisper_stable.vad_filter)
        self.assertEqual(
            cfg.resolve_whisper_cpp_model().as_posix(),
            "bin/models/ggml-large-v3-turbo-q8_0.bin",
        )
        self.assertEqual(
            cfg.resolve_whisper_cpp_vad_model().as_posix(),
            "bin/models/ggml-silero-v5.1.2.bin",
        )

    def test_backward_compatible_config_without_audio_block(self) -> None:
        raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
        raw.pop("audio", None)
        cfg = AppConfig.model_validate(raw)
        self.assertEqual(cfg.resolve_asr_backend(), cfg.pipeline.asr_backend)
        self.assertEqual(cfg.resolve_demucs_python(), cfg.venvs.demucs_python)
        self.assertEqual(cfg.resolve_whisper_cpp_binary(), cfg.binaries.whisper_cpp)


class TestStemCleaner(unittest.TestCase):
    def test_demucs_runs_and_deepfilter_only_runs_when_explicitly_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            demucs_py = tmp_dir / "venvs" / "demucs" / "python.exe"
            deep_filter_bin = tmp_dir / "bin" / "deep-filter.exe"
            demucs_py.parent.mkdir(parents=True, exist_ok=True)
            deep_filter_bin.parent.mkdir(parents=True, exist_ok=True)
            demucs_py.write_text("", encoding="utf-8")
            deep_filter_bin.write_text("", encoding="utf-8")

            cfg.venvs.demucs_python = demucs_py
            cfg.binaries.deep_filter = deep_filter_bin
            cfg.pipeline.enable_demucs = True
            cfg.pipeline.enable_deepfilternet = False

            source_mp4 = tmp_dir / "clip.mp4"
            source_mp4.write_bytes(b"fake-mp4")
            manifest = JobManifest(job_id="job1", source_path=source_mp4)
            stems_dir = tmp_dir / "stems"

            recorded_cmds: list[list[str]] = []

            def fake_extract(
                ffmpeg_bin: str,
                media_path: Path,
                output_wav: Path,
                *,
                sample_rate: int = 48000,
                channels: int = 2,
            ) -> Path:
                return _write_pcm_wav(output_wav, sample_rate=sample_rate, channels=channels)

            def fake_run(cmd: list[str], stage_label: str) -> None:
                recorded_cmds.append(cmd)
                self.assertEqual(stage_label, "demucs-infer")
                stem_out = stems_dir / "htdemucs" / "clip"
                _write_pcm_wav(stem_out / "vocals.wav", sample_rate=44100, channels=2)
                _write_pcm_wav(stem_out / "no_vocals.wav", sample_rate=44100, channels=2)

            cleaner = StemCleaner(cfg)
            with (
                patch("audio.stem_cleaner.extract_pcm_wav", side_effect=fake_extract),
                patch.object(cleaner, "_run_subprocess", side_effect=fake_run),
            ):
                result = cleaner.clean(manifest, output_dir=stems_dir, allow_fallback=False)

            self.assertTrue(result.demucs_ran)
            self.assertFalse(result.deepfilternet_ran)
            self.assertEqual(len(recorded_cmds), 1)
            cmd = recorded_cmds[0]
            self.assertEqual(cmd[:5], [str(demucs_py), "-m", "demucs_infer.separate", "--two-stems=vocals", "-n"])
            self.assertEqual(cmd[5], "htdemucs")
            self.assertEqual(manifest.vocals_path, stems_dir / "htdemucs" / "clip" / "vocals.wav")
            self.assertEqual(
                manifest.accompaniment_path, stems_dir / "htdemucs" / "clip" / "no_vocals.wav"
            )
            self.assertIn("deepfilternet", manifest.skipped_modules)

    def test_demucs_disabled_leaves_vocals_path_none_and_deepfilter_runs_only_when_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            deep_filter_bin = tmp_dir / "bin" / "deep-filter.exe"
            deep_filter_bin.parent.mkdir(parents=True, exist_ok=True)
            deep_filter_bin.write_text("", encoding="utf-8")

            cfg.binaries.deep_filter = deep_filter_bin
            cfg.pipeline.enable_demucs = False
            cfg.pipeline.enable_deepfilternet = True

            source_mp4 = tmp_dir / "clip.mp4"
            source_mp4.write_bytes(b"fake-mp4")
            manifest = JobManifest(job_id="job2", source_path=source_mp4)
            stems_dir = tmp_dir / "stems"

            def fake_extract(
                ffmpeg_bin: str,
                media_path: Path,
                output_wav: Path,
                *,
                sample_rate: int = 48000,
                channels: int = 2,
            ) -> Path:
                return _write_pcm_wav(output_wav, sample_rate=sample_rate, channels=channels)

            def fake_run(cmd: list[str], stage_label: str) -> None:
                self.assertEqual(stage_label, "deep-filter")
                out_dir = Path(cmd[cmd.index("-o") + 1])
                _write_pcm_wav(out_dir / Path(cmd[-1]).name, sample_rate=48000, channels=2)

            cleaner = StemCleaner(cfg)
            with (
                patch("audio.stem_cleaner.extract_pcm_wav", side_effect=fake_extract),
                patch.object(cleaner, "_run_subprocess", side_effect=fake_run),
            ):
                result = cleaner.clean(manifest, output_dir=stems_dir, allow_fallback=False)

            self.assertFalse(result.demucs_ran)
            self.assertTrue(result.deepfilternet_ran)
            self.assertIn("demucs", manifest.skipped_modules)
            self.assertIsNotNone(manifest.vocals_path)
            self.assertEqual(manifest.vocals_path.parent, stems_dir / "denoised")

    def test_both_disabled_leaves_vocals_path_unset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.pipeline.enable_demucs = False
            cfg.pipeline.enable_deepfilternet = False
            source_mp4 = tmp_dir / "clip.mp4"
            source_mp4.write_bytes(b"fake-mp4")
            manifest = JobManifest(job_id="job3", source_path=source_mp4)

            result = StemCleaner(cfg).clean(manifest)
            self.assertFalse(result.demucs_ran)
            self.assertFalse(result.deepfilternet_ran)
            self.assertIsNone(manifest.vocals_path)
            self.assertIsNone(manifest.accompaniment_path)
            self.assertEqual(manifest.skipped_modules, ["demucs", "deepfilternet"])


class TestTranscriber(unittest.TestCase):
    def test_truncate_initial_prompt_enforces_180_char_cap(self) -> None:
        self.assertIsNone(truncate_initial_prompt("   "))
        short = "GTA 6, Vice City, Jason, Lucia."
        self.assertEqual(truncate_initial_prompt(short), short)

        long_prompt = (
            "GTA 6, Vice City, Jason, Lucia, Leonida, Rockstar Games, "
            "stream clip, clutch moment, bro, chat, helicopter, jet ski, "
            "train heist, police chase, six star wanted level, speedrun, highlight"
        )
        truncated = truncate_initial_prompt(long_prompt)
        self.assertIsNotNone(truncated)
        self.assertLessEqual(len(truncated), DEFAULT_INITIAL_PROMPT_MAX_CHARS)
        self.assertFalse(truncated.endswith(","))
        self.assertTrue(long_prompt.startswith(truncated))

    def test_whisper_cpp_uses_vocals_resamples_non_16k_and_normalizes_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.pipeline.asr_backend = "whisper_cpp"
            whisper_bin = tmp_dir / "bin" / "whisper-cli.exe"
            whisper_model = tmp_dir / "bin" / "models" / "ggml-large-v3-turbo-q8_0.bin"
            vad_model = tmp_dir / "bin" / "models" / "ggml-silero-v5.1.2.bin"
            for p in (whisper_bin, whisper_model, vad_model):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"stub")
            cfg.binaries.whisper_cpp = whisper_bin
            cfg.binaries.whisper_cpp_model = whisper_model
            cfg.binaries.whisper_cpp_vad_model = vad_model

            vocals_wav = _write_pcm_wav(
                tmp_dir / "vocals.wav", sample_rate=44100, channels=2
            )
            source_mp4 = tmp_dir / "video.mp4"
            source_mp4.write_bytes(b"mp4")
            manifest = JobManifest(
                job_id="cpp_job",
                source_path=source_mp4,
                vocals_path=vocals_wav,
            )

            extract_calls: list[tuple[Path, int, int]] = []
            captured_cmds: list[list[str]] = []

            def fake_extract(
                ffmpeg_bin: str,
                media_path: Path,
                output_wav: Path,
                *,
                sample_rate: int = 48000,
                channels: int = 2,
            ) -> Path:
                extract_calls.append((media_path, sample_rate, channels))
                return _write_pcm_wav(output_wav, sample_rate=sample_rate, channels=channels)

            def fake_run(cmd: list[str], backend_label: str) -> None:
                captured_cmds.append(cmd)
                self.assertEqual(backend_label, "whisper.cpp")
                of_prefix = Path(cmd[cmd.index("-of") + 1])
                raw_json = Path(f"{of_prefix}.json")
                raw_json.write_text(
                    json.dumps(
                        {
                            "result": {"language": "en"},
                            "transcription": [
                                {
                                    "offsets": {"from": 100, "to": 1400},
                                    "text": "Welcome to Vice",
                                    "tokens": [
                                        {"text": "[_BEG_]", "offsets": {"from": 100, "to": 100}, "p": 1.0},
                                        {"text": " Wel", "offsets": {"from": 100, "to": 280}, "p": 0.9},
                                        {"text": "come", "offsets": {"from": 280, "to": 500}, "p": 0.95},
                                        {"text": " to", "offsets": {"from": 500, "to": 700}, "p": 0.99},
                                        {"text": " Vice", "offsets": {"from": 700, "to": 1400}, "p": 0.92},
                                        {"text": "[_TT_100]", "offsets": {"from": 1400, "to": 1400}, "p": 1.0},
                                    ],
                                },
                                {
                                    "offsets": {"from": 2000, "to": 3000},
                                    "text": "[BLANK_AUDIO]",
                                    "tokens": [],
                                },
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

            transcriber = Transcriber(cfg)
            with (
                patch("audio.transcriber.extract_pcm_wav", side_effect=fake_extract),
                patch.object(transcriber, "_run_subprocess", side_effect=fake_run),
            ):
                doc = transcriber.transcribe(manifest)

            self.assertEqual(extract_calls, [(vocals_wav, 16000, 1)])
            self.assertEqual(len(captured_cmds), 1)
            cmd = captured_cmds[0]
            self.assertIn("-m", cmd)
            self.assertEqual(cmd[cmd.index("-m") + 1], str(whisper_model))
            self.assertIn("--vad", cmd)
            self.assertIn("-vm", cmd)
            self.assertEqual(cmd[cmd.index("-vm") + 1], str(vad_model))
            self.assertEqual(cmd[cmd.index("--max-context") + 1], "0")
            self.assertEqual(cmd[cmd.index("--temperature") + 1], "0")
            self.assertEqual(cmd[cmd.index("--beam-size") + 1], "5")
            self.assertEqual(cmd[cmd.index("-l") + 1], "auto")
            self.assertIn("--prompt", cmd)
            self.assertLessEqual(len(cmd[cmd.index("--prompt") + 1]), 180)
            self.assertIn("--output-json-full", cmd)

            self.assertEqual(doc.backend, "whisper_cpp")
            self.assertEqual(doc.audio_path, vocals_wav)
            self.assertEqual([w.word for w in doc.words], ["Welcome", "to", "Vice"])
            self.assertTrue(all(w.speaker is None for w in doc.words))
            self.assertIsNotNone(manifest.transcript_path)
            loaded = TranscriptDocument.load(manifest.transcript_path)
            self.assertEqual(len(loaded.words), 3)

    def test_whisper_stable_extracts_16k_mono_when_no_vocals_and_enforces_decoding_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.pipeline.asr_backend = "whisper_stable"
            stable_py = tmp_dir / "venvs" / "whisper_stable" / "python.exe"
            stable_py.parent.mkdir(parents=True, exist_ok=True)
            stable_py.write_text("", encoding="utf-8")
            cfg.venvs.whisper_stable_python = stable_py
            cfg.audio.initial_prompt = " ".join(["keyword"] * 60)

            source_mp4 = tmp_dir / "raw_stream.mp4"
            source_mp4.write_bytes(b"mp4")
            manifest = JobManifest(job_id="stable_job", source_path=source_mp4, vocals_path=None)

            extract_calls: list[tuple[Path, int, int]] = []
            captured_payloads: list[dict] = []

            def fake_extract(
                ffmpeg_bin: str,
                media_path: Path,
                output_wav: Path,
                *,
                sample_rate: int = 48000,
                channels: int = 2,
            ) -> Path:
                extract_calls.append((media_path, sample_rate, channels))
                return _write_pcm_wav(output_wav, sample_rate=sample_rate, channels=channels)

            def fake_run(cmd: list[str], backend_label: str) -> None:
                self.assertEqual(backend_label, "whisper_stable")
                payload = json.loads(cmd[3])
                captured_payloads.append(payload)
                Path(payload["out_json"]).write_text(
                    json.dumps(
                        {
                            "language": "en",
                            "segments": [
                                {
                                    "id": 0,
                                    "start": 0.5,
                                    "end": 1.6,
                                    "text": "Yo chat",
                                    "words": [
                                        {"word": "Yo", "start": 0.5, "end": 0.9, "probability": 0.95},
                                        {"word": "chat", "start": 0.9, "end": 1.6, "probability": 0.91},
                                    ],
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

            transcriber = Transcriber(cfg)
            with (
                patch("audio.transcriber.extract_pcm_wav", side_effect=fake_extract),
                patch.object(transcriber, "_run_subprocess", side_effect=fake_run),
            ):
                doc = transcriber.transcribe(manifest)

            self.assertEqual(extract_calls, [(source_mp4, 16000, 1)])
            self.assertEqual(len(captured_payloads), 1)
            payload = captured_payloads[0]
            self.assertEqual(payload["model_size"], "large-v3-turbo")
            self.assertTrue(payload["vad_filter"])
            self.assertFalse(payload["condition_on_previous_text"])
            self.assertEqual(payload["temperature"], 0.0)
            self.assertEqual(payload["beam_size"], 5)
            self.assertLessEqual(len(payload["initial_prompt"]), 180)
            self.assertTrue(payload["audio_path"].endswith("asr_input_16k.wav"))
            self.assertEqual(doc.backend, "whisper_stable")
            self.assertEqual([w.word for w in doc.words], ["Yo", "chat"])

    def test_whisper_cpp_context_fits_only_the_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model = tmp_dir / "ggml.bin"
            vocab = [b"G", b"TA", b" ", b" 6", b",", b" L", b"uc", b"ia", b""]
            model.write_bytes(
                b"lmgg" + bytes(44) + struct.pack("<2i", 2, 3) + bytes(24)
                + struct.pack("<i", len(vocab))
                + b"".join(struct.pack("<I", len(t)) + t for t in vocab)
            )
            self.assertEqual(count_whisper_cpp_prompt_tokens(model, "GTA 6, Lucia"), 7)

            transcriber = Transcriber(_make_test_config(tmp_dir))

            def build(**kwargs) -> list[str]:
                return transcriber.build_whisper_cpp_command(
                    tmp_dir / "a.wav", tmp_dir / "out", model_path=model, **kwargs
                )

            cmd = build(initial_prompt="GTA 6, Lucia")
            self.assertIn("--carry-initial-prompt", cmd)
            self.assertEqual(cmd[cmd.index("--max-context") + 1], "8")

            cmd = build(initial_prompt="")
            self.assertNotIn("--carry-initial-prompt", cmd)
            self.assertEqual(cmd[cmd.index("--max-context") + 1], "0")

            cmd = build(initial_prompt="GTA 6, Lucia", condition_on_previous_text=True)
            self.assertNotIn("--max-context", cmd)

    def test_transcribe_saves_vocab_overrides_and_keywords_still_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.venvs.whisper_stable_python = Path(sys.executable)
            cfg.audio.vocab_overrides_path.write_text(
                json.dumps({"gtav": "GTA 6", "lusia": "Lucia"}), encoding="utf-8"
            )
            vocals = _write_pcm_wav(tmp_dir / "vocals.wav", sample_rate=16000, channels=1)
            manifest = JobManifest(
                job_id="vocab", source_path=tmp_dir / "vid.mp4", vocals_path=vocals
            )
            tokens = ["play", "gtav,", "lusia"]
            words = [{"word": t, "start": i, "end": i + 0.9} for i, t in enumerate(tokens)]
            segment = {"id": 0, "start": 0, "end": 3, "text": " ".join(tokens), "words": words}

            def fake_run(cmd: list[str], backend_label: str) -> None:
                Path(json.loads(cmd[3])["out_json"]).write_text(
                    json.dumps({"language": "en", "segments": [segment]}), encoding="utf-8"
                )

            transcriber = Transcriber(cfg)
            with patch.object(transcriber, "_run_subprocess", side_effect=fake_run):
                transcriber.transcribe(manifest, backend="whisper_stable")

            doc = TranscriptDocument.load(manifest.transcript_path)
            self.assertEqual([w.word for w in doc.words], ["play", "GTA 6,", "Lucia"])
            self.assertEqual(doc.segments[0].words, doc.words)
            self.assertEqual(doc.segments[0].text, "play GTA 6, Lucia")
            self.assertEqual((doc.words[1].start, doc.words[1].end), (1.0, 1.9))
            for keyword in ("gta", "gta 6"):
                lexicon = load_supercut_lexicon(None, [keyword])
                self.assertEqual(_match_lexicon_hits(doc.words, lexicon), [(1, 1, keyword)])

    def test_both_backends_produce_identical_word_schema(self) -> None:
        audio_path = Path("vocals.wav")
        cpp_doc = normalize_whisper_cpp(
            {
                "result": {"language": "en"},
                "transcription": [
                    {
                        "offsets": {"from": 0, "to": 1000},
                        "text": "Hello world",
                        "tokens": [
                            {"text": " Hello", "offsets": {"from": 0, "to": 450}, "p": 0.9},
                            {"text": " world", "offsets": {"from": 450, "to": 1000}, "p": 0.95},
                        ],
                    }
                ],
            },
            audio_path=audio_path,
        )
        stable_doc = normalize_whisper_stable(
            {
                "language": "en",
                "segments": [
                    {
                        "id": 0,
                        "start": 0.0,
                        "end": 1.0,
                        "text": "Hello world",
                        "words": [
                            {"word": "Hello", "start": 0.0, "end": 0.45, "probability": 0.9},
                            {"word": "world", "start": 0.45, "end": 1.0, "probability": 0.95},
                        ],
                    }
                ],
            },
            audio_path=audio_path,
        )
        self.assertEqual(
            [w.model_dump() for w in cpp_doc.words],
            [w.model_dump() for w in stable_doc.words],
        )

    def test_run_subprocess_sets_utf8_env(self) -> None:
        completed = subprocess.CompletedProcess(["dummy"], 0, "", "")
        with (
            patch("web.task_runtime.get_current_task_id", return_value=None),
            patch("audio.transcriber.subprocess.run", return_value=completed) as mock_run,
        ):
            Transcriber._run_subprocess(["dummy"], "whisper_stable")

        mock_run.assert_called_once()
        env = mock_run.call_args.kwargs["env"]
        self.assertEqual(env["PYTHONUTF8"], "1")
        self.assertEqual(env["PYTHONIOENCODING"], "utf-8")


class TestDiarizer(unittest.TestCase):
    def test_diarizer_runs_on_vocals_wav_and_maps_speakers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.pipeline.enable_diarization = True
            diar_py = tmp_dir / "venvs" / "pyannote" / "python.exe"
            diar_py.parent.mkdir(parents=True, exist_ok=True)
            diar_py.write_text("", encoding="utf-8")
            cfg.venvs.diarization_python = diar_py

            vocals_wav = _write_pcm_wav(tmp_dir / "vocals.wav", sample_rate=44100, channels=2)
            source_mp4 = tmp_dir / "source.mp4"
            source_mp4.write_bytes(b"mp4")
            transcript_path = tmp_dir / "work" / "transcript.json"
            raw_doc = normalize_whisper_stable(
                {
                    "language": "en",
                    "segments": [
                        {
                            "id": 0,
                            "start": 0.1,
                            "end": 2.4,
                            "text": "Hey bro",
                            "words": [
                                {"word": "Hey", "start": 0.1, "end": 0.5, "probability": 0.9},
                                {"word": "bro", "start": 1.6, "end": 2.4, "probability": 0.92},
                            ],
                        }
                    ],
                },
                audio_path=vocals_wav,
            )
            raw_doc.save(transcript_path)

            manifest = JobManifest(
                job_id="diar_job",
                source_path=source_mp4,
                vocals_path=vocals_wav,
                transcript_path=transcript_path,
            )

            captured_cmds: list[list[str]] = []

            def fake_subprocess_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                captured_cmds.append(cmd)
                turns_json = Path(cmd[4])
                turns_json.write_text(
                    json.dumps(
                        [
                            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
                            {"start": 1.4, "end": 2.6, "speaker": "SPEAKER_01"},
                        ]
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}),
                patch("audio.diarizer.subprocess.run", side_effect=fake_subprocess_run),
            ):
                updated = Diarizer(cfg).diarize(manifest)

            self.assertIsNotNone(updated)
            self.assertEqual(len(captured_cmds), 1)
            cmd = captured_cmds[0]
            self.assertEqual(cmd[0], str(diar_py))
            self.assertEqual(cmd[3], str(vocals_wav))
            self.assertEqual(cmd[5], "pyannote/speaker-diarization-3.1")
            reloaded = TranscriptDocument.load(transcript_path)
            self.assertTrue(reloaded.diarized)
            self.assertEqual(reloaded.words[0].speaker, "SPEAKER_00")
            self.assertEqual(reloaded.words[1].speaker, "SPEAKER_01")


class TestCaptionNormalization(unittest.TestCase):
    def test_missing_overrides_file_is_clean_noop(self) -> None:
        words = [{"word": "gtav", "start": 1.23, "end": 1.67, "speaker": "SPEAKER_00"}]
        out = normalize_transcript_words(words, "does_not_exist.json")
        self.assertEqual(out, words)
        self.assertIsNot(out[0], words[0])

    def test_case_insensitive_single_and_multi_word_replacement_preserves_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            overrides_file = tmp_dir / "vocab_overrides.json"
            overrides_file.write_text(
                json.dumps(
                    {
                        "gtav": "GTA 6",
                        "vice city": "Vice City",
                        "grand theft auto": "GTA 6",
                    }
                ),
                encoding="utf-8",
            )
            words = [
                {"word": "Playing", "start": 0.1, "end": 0.4, "speaker": "SPEAKER_00"},
                {"word": "GTAV!", "start": 0.45, "end": 0.95, "speaker": "SPEAKER_00"},
                {"word": "in", "start": 1.0, "end": 1.15, "speaker": "SPEAKER_00"},
                {"word": "vice", "start": 1.2, "end": 1.5, "speaker": "SPEAKER_00"},
                {"word": "city,", "start": 1.5, "end": 1.9, "speaker": "SPEAKER_00"},
                {"word": "vice.", "start": 2.0, "end": 2.3, "speaker": "SPEAKER_00"},
                {"word": "city", "start": 2.4, "end": 2.7, "speaker": "SPEAKER_00"},
                {"word": "grand", "start": 3.0, "end": 3.2, "speaker": "SPEAKER_00"},
                {"word": "theft", "start": 3.2, "end": 3.4, "speaker": "SPEAKER_00"},
                {"word": "auto", "start": 3.4, "end": 3.8, "speaker": "SPEAKER_00"},
            ]
            snapshot = [dict(w) for w in words]

            out = normalize_transcript_words(words, str(overrides_file))
            self.assertEqual(words, snapshot)

            self.assertEqual([w["word"] for w in out], [
                "Playing",
                "GTA 6!",
                "in",
                "Vice",
                "City,",
                "vice.",
                "city",
                "GTA 6",
            ])
            self.assertEqual((out[1]["start"], out[1]["end"]), (0.45, 0.95))
            self.assertEqual((out[3]["start"], out[3]["end"]), (1.2, 1.5))
            self.assertEqual((out[4]["start"], out[4]["end"]), (1.5, 1.9))
            self.assertEqual((out[7]["start"], out[7]["end"]), (3.0, 3.8))

    def test_caption_renderer_applies_overrides_before_ass_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            overrides_file = tmp_dir / "vocab_overrides.json"
            overrides_file.write_text(
                json.dumps({"gtav": "GTA 6", "vice city": "Vice City"}),
                encoding="utf-8",
            )
            transcript = normalize_whisper_stable(
                {
                    "language": "en",
                    "segments": [
                        {
                            "id": 0,
                            "start": 0.2,
                            "end": 1.8,
                            "text": "gtav vice city",
                            "words": [
                                {"word": "gtav", "start": 0.2, "end": 0.8, "probability": 0.9},
                                {"word": "vice", "start": 0.9, "end": 1.3, "probability": 0.91},
                                {"word": "city", "start": 1.3, "end": 1.8, "probability": 0.93},
                            ],
                        }
                    ],
                },
                audio_path=tmp_dir / "vocals.wav",
            )
            clip = ClipSpec(
                clip_id="clip_001",
                start_sec=0.0,
                end_sec=2.5,
                title="Test Clip",
            )
            ass_path = tmp_dir / "clip_001.ass"
            CaptionRenderer(cfg).generate_clip_subtitles(clip, transcript, ass_path)

            ass_text = ass_path.read_text(encoding="utf-8")
            self.assertIn("GTA 6", ass_text)
            self.assertIn("Vice", ass_text)
            self.assertIn("City", ass_text)
            self.assertNotIn("gtav", ass_text)
            self.assertIn("0:00:00.20", ass_text)
            self.assertIn("0:00:01.80", ass_text)


class TestOrchestratorDryRun(unittest.TestCase):
    def test_stage_2_dry_run_whisper_cpp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.pipeline.asr_backend = "whisper_cpp"
            manifest = JobManifest(job_id="dry_cpp", source_path=tmp_dir / "vid.mp4")
            out = OmniClipsOrchestrator(cfg).stage_2_audio_asr(manifest, dry_run=True)
            self.assertIsNotNone(out.vocals_path)
            self.assertIsNotNone(out.accompaniment_path)
            self.assertIsNotNone(out.transcript_path)


if __name__ == "__main__":
    unittest.main()
