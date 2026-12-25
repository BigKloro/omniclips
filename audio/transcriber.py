"""Stage 2 ASR transcription supporting `whisper_stable` and `whisper_cpp` backends."""

import argparse
import json
import logging
import os
import re
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from audio.stem_cleaner import AudioSubprocessError, extract_pcm_wav, resolve_executable_path
from schemas import (
    ASRBackend,
    AppConfig,
    JobManifest,
    TranscriptDocument,
    TranscriptSegment,
    WordTimestamp,
)

logger = logging.getLogger("omniclips.audio.transcriber")

DEFAULT_INITIAL_PROMPT_MAX_CHARS = 180
_SPECIAL_TOKEN_RE = re.compile(r"^(?:\[_[^\]]+\]|<\|[^|]+\|>|\[BLANK_AUDIO\])$", re.IGNORECASE)
_TIMESTAMP_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})[,.](\d{3})$")

_STABLE_TS_RUNNER_SCRIPT = """
import json
import os
import site
import sys
from pathlib import Path

if os.name == "nt":
    dll_dirs = []
    candidate_sps = list(site.getsitepackages())
    user_sp = site.getusersitepackages()
    if user_sp:
        candidate_sps.append(user_sp)
    for sp in candidate_sps:
        nvidia_root = Path(sp) / "nvidia"
        if nvidia_root.is_dir():
            for bin_dir in nvidia_root.glob("*/bin"):
                if bin_dir.is_dir():
                    dll_dirs.append(str(bin_dir))
                    if hasattr(os, "add_dll_directory"):
                        os.add_dll_directory(str(bin_dir))
    if dll_dirs:
        os.environ["PATH"] = os.pathsep.join(dll_dirs) + os.pathsep + os.environ.get("PATH", "")

import stable_whisper

cfg = json.loads(sys.argv[1])
audio_path = cfg["audio_path"]
out_json = cfg["out_json"]
model_size = cfg["model_size"]
device = cfg["device"]
compute_type = cfg["compute_type"]

kwargs = {
    "vad_filter": bool(cfg.get("vad_filter", True)),
    "condition_on_previous_text": bool(cfg.get("condition_on_previous_text", False)),
    "temperature": float(cfg.get("temperature", 0.0)),
    "beam_size": int(cfg.get("beam_size", 5)),
}
language = cfg.get("language")
if language and language != "auto":
    kwargs["language"] = language
initial_prompt = cfg.get("initial_prompt")
if initial_prompt:
    kwargs["initial_prompt"] = initial_prompt

def run_with(dev, ctype):
    model = stable_whisper.load_faster_whisper(
        model_size,
        device=dev,
        compute_type=ctype,
    )
    return model.transcribe(audio_path, **kwargs)

try:
    result = run_with(device, compute_type)
except (RuntimeError, ValueError, OSError) as exc:
    msg = str(exc).lower()
    if device == "auto" and any(k in msg for k in ("cublas", "cudnn", "cuda", "float16")):
        print(f"CUDA runtime unavailable ({exc}); falling back to CPU.", file=sys.stderr)
        fallback_ctype = "int8" if compute_type in ("default", "float16", "int8_float16") else compute_type
        result = run_with("cpu", fallback_ctype)
    else:
        raise

with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(result.to_dict(), fh, ensure_ascii=False)
""".strip()


def truncate_initial_prompt(
    prompt: str | None,
    max_chars: int = DEFAULT_INITIAL_PROMPT_MAX_CHARS,
) -> str | None:
    """Normalize whitespace and safely cap `initial_prompt` at <= `max_chars` characters."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")
    if prompt is None:
        return None
    cleaned = " ".join(prompt.split())
    if not cleaned:
        return None
    if len(cleaned) <= max_chars:
        return cleaned

    prefix = cleaned[:max_chars]
    next_char = cleaned[max_chars]
    if not next_char.isspace() and next_char not in ",.;:!?":
        last_space = prefix.rfind(" ")
        candidate = prefix[:last_space] if last_space > 0 else prefix
    else:
        candidate = prefix

    result = candidate.rstrip(" ,;")
    if not result:
        result = prefix.rstrip(" ,;") or prefix
    return result


# Same word split as `tokenize()` in whisper.cpp, on UTF-8 bytes.
_CPP_WORD_RE = re.compile(
    rb"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


def count_whisper_cpp_prompt_tokens(model_path: Path, prompt: str) -> int:
    """Count `prompt` tokens as whisper.cpp does, using the vocabulary inside the ggml model file."""
    with model_path.open("rb") as fh:
        header = fh.read(56)  # magic, 11 hyperparameters, then the mel filter shape
        if len(header) < 56 or header[:4] != b"lmgg":
            raise ValueError(f"Not a ggml whisper model: '{model_path}'")
        n_mel, n_fft = struct.unpack("<2i", header[48:])
        fh.seek(n_mel * n_fft * 4, 1)
        (n_vocab,) = struct.unpack("<i", fh.read(4))
        vocab = {fh.read(struct.unpack("<I", fh.read(4))[0]) for _ in range(n_vocab)}

    count = 0
    for word in _CPP_WORD_RE.findall(prompt.encode("utf-8")):
        pos = 0
        while pos < len(word):
            end = next((e for e in range(len(word), pos, -1) if word[pos:e] in vocab), None)
            count += end is not None
            pos = end or pos + 1
    return count


def _is_16k_mono_pcm_wav(path: Path) -> bool:
    """Return True if `path` is an existing 16kHz mono 16-bit PCM WAV file."""
    if path.suffix.lower() != ".wav" or not path.is_file():
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return (
                wf.getframerate() == 16000
                and wf.getnchannels() == 1
                and wf.getsampwidth() == 2
            )
    except (wave.Error, OSError):
        return False


def _clamp_prob(value: Any) -> float | None:
    if value is None:
        return None
    return round(max(0.0, min(1.0, float(value))), 4)


def _split_segment_text_into_words(
    text: str,
    start_sec: float,
    end_sec: float,
) -> list[WordTimestamp]:
    """Synthesize evenly spaced word timestamps when a backend omits token/word timing."""
    tokens = [tok for tok in text.strip().split() if tok]
    if not tokens:
        return []
    safe_start = max(0.0, start_sec)
    safe_end = max(safe_start, end_sec)
    step = (safe_end - safe_start) / len(tokens)
    words: list[WordTimestamp] = []
    for idx, token in enumerate(tokens):
        w_start = round(safe_start + idx * step, 3)
        w_end = round(max(w_start, safe_start + (idx + 1) * step), 3)
        words.append(WordTimestamp(word=token, start=w_start, end=w_end))
    return words


def _parse_cpp_timestamp_str(raw: str | None) -> float | None:
    if not raw:
        return None
    match = _TIMESTAMP_RE.match(raw.strip())
    if match is None:
        return None
    hours, minutes, seconds, millis = (int(part) for part in match.groups())
    return hours * 3600.0 + minutes * 60.0 + seconds + millis / 1000.0


def _parse_cpp_time(
    offsets: dict[str, Any] | None,
    timestamps: dict[str, Any] | None,
) -> tuple[float, float]:
    """Extract `(start_sec, end_sec)` from whisper.cpp millisecond offsets or HH:MM:SS strings."""
    if isinstance(offsets, dict) and "from" in offsets and "to" in offsets:
        start_sec = max(0.0, float(offsets["from"]) / 1000.0)
        end_sec = max(start_sec, float(offsets["to"]) / 1000.0)
        return round(start_sec, 3), round(end_sec, 3)

    if isinstance(timestamps, dict):
        parsed_from = _parse_cpp_timestamp_str(timestamps.get("from"))
        parsed_to = _parse_cpp_timestamp_str(timestamps.get("to"))
        if parsed_from is not None and parsed_to is not None:
            start_sec = max(0.0, parsed_from)
            end_sec = max(start_sec, parsed_to)
            return round(start_sec, 3), round(end_sec, 3)

    return 0.0, 0.0


def normalize_whisper_stable(
    raw_payload: dict[str, Any],
    *,
    audio_path: Path,
) -> TranscriptDocument:
    """Normalize `stable-ts` `result.to_dict()` JSON into `TranscriptDocument`."""
    raw_segments = raw_payload.get("segments") or []
    segments: list[TranscriptSegment] = []

    for idx, seg in enumerate(raw_segments):
        if not isinstance(seg, dict):
            continue
        raw_seg_start = seg.get("start")
        raw_seg_end = seg.get("end")
        seg_start = max(0.0, float(raw_seg_start if raw_seg_start is not None else 0.0))
        seg_end = max(seg_start, float(raw_seg_end if raw_seg_end is not None else seg_start))
        seg_text = str(seg.get("text") or "").strip()

        words: list[WordTimestamp] = []
        for raw_word in seg.get("words") or []:
            if not isinstance(raw_word, dict):
                continue
            token = str(raw_word.get("word") or raw_word.get("text") or "").strip()
            if not token or _SPECIAL_TOKEN_RE.match(token):
                continue
            raw_ws = raw_word.get("start")
            raw_we = raw_word.get("end")
            w_start = round(max(0.0, float(raw_ws if raw_ws is not None else seg_start)), 3)
            w_end = round(max(w_start, float(raw_we if raw_we is not None else w_start)), 3)
            prob = _clamp_prob(raw_word.get("probability", raw_word.get("p")))
            words.append(
                WordTimestamp(word=token, start=w_start, end=w_end, probability=prob)
            )

        if not words and seg_text:
            words = _split_segment_text_into_words(seg_text, seg_start, seg_end)
        if not words and not seg_text:
            continue

        if words:
            seg_start = min(seg_start, words[0].start)
            seg_end = max(seg_end, words[-1].end)

        raw_seg_id = seg.get("id")
        seg_id = int(raw_seg_id if raw_seg_id is not None else idx)
        segments.append(
            TranscriptSegment(
                segment_id=seg_id,
                start=round(seg_start, 3),
                end=round(max(seg_start, seg_end), 3),
                text=seg_text,
                words=words,
            )
        )

    language = raw_payload.get("language")
    return TranscriptDocument.from_segments(
        backend="whisper_stable",
        audio_path=audio_path,
        segments=segments,
        language=str(language) if language else None,
        diarized=False,
    )


def _merge_cpp_tokens_into_words(tokens: Sequence[Any]) -> list[WordTimestamp]:
    """Merge whisper.cpp BPE subword tokens into whole-word `WordTimestamp` entries."""
    words: list[WordTimestamp] = []
    curr_text = ""
    curr_start = 0.0
    curr_end = 0.0
    curr_probs: list[float] = []
    force_new_word = True

    def flush() -> None:
        nonlocal curr_text, curr_probs
        cleaned = curr_text.strip()
        if cleaned:
            avg_prob = (
                round(sum(curr_probs) / len(curr_probs), 4) if curr_probs else None
            )
            words.append(
                WordTimestamp(
                    word=cleaned,
                    start=round(max(0.0, curr_start), 3),
                    end=round(max(curr_start, curr_end), 3),
                    probability=avg_prob,
                )
            )
        curr_text = ""
        curr_probs = []

    for tok in tokens:
        if not isinstance(tok, dict):
            continue
        raw_text = str(tok.get("text", ""))
        stripped = raw_text.strip()
        if not raw_text:
            continue
        if _SPECIAL_TOKEN_RE.match(stripped):
            continue
        if not stripped:
            force_new_word = True
            continue

        tok_start, tok_end = _parse_cpp_time(tok.get("offsets"), tok.get("timestamps"))
        prob = _clamp_prob(tok.get("p"))

        starts_new_word = force_new_word or raw_text[0].isspace() or not curr_text
        if starts_new_word:
            flush()
            curr_text = stripped
            curr_start = tok_start
            curr_end = max(tok_start, tok_end)
            curr_probs = [prob] if prob is not None else []
        else:
            curr_text += stripped
            curr_end = max(curr_end, tok_end)
            if prob is not None:
                curr_probs.append(prob)

        force_new_word = False

    flush()
    return words


def normalize_whisper_cpp(
    raw_payload: dict[str, Any] | list[dict[str, Any]],
    *,
    audio_path: Path,
) -> TranscriptDocument:
    """Normalize `whisper.cpp --output-json-full` JSON into `TranscriptDocument`."""
    if isinstance(raw_payload, list):
        raw_segments = raw_payload
        language = None
    else:
        raw_segments = raw_payload.get("transcription") or []
        result_meta = raw_payload.get("result")
        language = (
            str(result_meta.get("language"))
            if isinstance(result_meta, dict) and result_meta.get("language")
            else None
        )

    segments: list[TranscriptSegment] = []
    for idx, seg in enumerate(raw_segments):
        if not isinstance(seg, dict):
            continue
        seg_start, seg_end = _parse_cpp_time(seg.get("offsets"), seg.get("timestamps"))
        seg_text = str(seg.get("text", "")).strip()

        words = _merge_cpp_tokens_into_words(seg.get("tokens") or [])
        if not words and seg_text:
            if _SPECIAL_TOKEN_RE.match(seg_text):
                continue
            words = _split_segment_text_into_words(seg_text, seg_start, seg_end)
        if not words and not seg_text:
            continue

        if words:
            seg_start = min(seg_start, words[0].start) if seg_start > 0 else words[0].start
            seg_end = max(seg_end, words[-1].end)

        segments.append(
            TranscriptSegment(
                segment_id=idx,
                start=round(max(0.0, seg_start), 3),
                end=round(max(seg_start, seg_end), 3),
                text=seg_text,
                words=words,
            )
        )

    return TranscriptDocument.from_segments(
        backend="whisper_cpp",
        audio_path=audio_path,
        segments=segments,
        language=language,
        diarized=False,
    )


def _apply_vocab_overrides(transcript: TranscriptDocument, path: Path) -> TranscriptDocument:
    """Return `transcript` with vocab overrides applied to segment words, segment text and flat words."""
    from assembly.captions import normalize_transcript_words

    segments: list[TranscriptSegment] = []
    for seg in transcript.segments:
        words = [
            WordTimestamp.model_validate(w)
            for w in normalize_transcript_words([w.model_dump() for w in seg.words], path)
        ]
        if words != seg.words:
            text = " ".join(w.word for w in words)
            seg = seg.model_copy(update={"words": words, "text": text})
        segments.append(seg)
    return TranscriptDocument.from_segments(
        backend=transcript.backend,
        audio_path=transcript.audio_path,
        segments=segments,
        language=transcript.language,
        diarized=transcript.diarized,
    )


class Transcriber:
    """Runs isolated `whisper_cpp` or `whisper_stable` ASR and emits `transcript.json`."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def _effective_prompt(self, initial_prompt: str | None = None) -> str | None:
        raw_prompt = (
            initial_prompt if initial_prompt is not None else self.config.audio.initial_prompt
        )
        return truncate_initial_prompt(
            raw_prompt,
            max_chars=self.config.audio.initial_prompt_max_chars,
        )

    def build_whisper_cpp_command(
        self,
        audio_wav: Path,
        output_prefix: Path,
        *,
        language: str | None = None,
        threads: int | None = None,
        beam_size: int | None = None,
        temperature: float | None = None,
        condition_on_previous_text: bool | None = None,
        vad_filter: bool | None = None,
        initial_prompt: str | None = None,
        binary_path: Path | None = None,
        model_path: Path | None = None,
        vad_model_path: Path | None = None,
    ) -> list[str]:
        """Build the `whisper.cpp` CLI command with Silero VAD and anti-hallucination flags."""
        cpp_cfg = self.config.audio.whisper_cpp
        resolved_bin = binary_path or self.config.resolve_whisper_cpp_binary()
        resolved_model = model_path or self.config.resolve_whisper_cpp_model()
        resolved_vad_model = vad_model_path or self.config.resolve_whisper_cpp_vad_model()
        resolved_language = (language or self.config.audio.language or "auto").strip() or "auto"
        resolved_threads = threads if threads is not None else cpp_cfg.threads
        resolved_beam_size = beam_size if beam_size is not None else cpp_cfg.beam_size
        resolved_temp = temperature if temperature is not None else cpp_cfg.temperature
        resolved_cond_prev = (
            condition_on_previous_text
            if condition_on_previous_text is not None
            else cpp_cfg.condition_on_previous_text
        )
        resolved_vad = vad_filter if vad_filter is not None else cpp_cfg.vad_filter
        safe_prompt = self._effective_prompt(initial_prompt)

        cmd = [
            str(resolved_bin),
            "-m",
            str(resolved_model),
            "-f",
            str(audio_wav),
        ]
        if resolved_vad:
            cmd.extend(["--vad", "-vm", str(resolved_vad_model)])
        if not resolved_cond_prev:
            # whisper-cli has no --no-context flag, and a zero context also disables `--prompt`.
            # Leave room for exactly the prompt (plus one marker token) and re-send it for every
            # window, so no earlier text fits in the context.
            max_context = 0
            if safe_prompt:
                try:
                    max_context = count_whisper_cpp_prompt_tokens(resolved_model, safe_prompt) + 1
                    cmd.append("--carry-initial-prompt")
                except (OSError, ValueError, struct.error) as exc:
                    logger.warning("[Stage 2] Ignoring initial_prompt for whisper.cpp: %s", exc)
            cmd.extend(["--max-context", str(max_context)])
        cmd.extend(
            [
                "--temperature",
                f"{resolved_temp:g}",
                "--beam-size",
                str(resolved_beam_size),
                "-l",
                resolved_language,
            ]
        )
        if safe_prompt:
            cmd.extend(["--prompt", safe_prompt])
        if resolved_threads is not None:
            # More threads than CPUs makes ggml spin-wait: minutes instead of seconds.
            cmd.extend(["-t", str(min(resolved_threads, os.cpu_count() or 1))])
        cmd.extend(["--output-json-full", "-of", str(output_prefix)])
        return cmd

    def build_whisper_stable_command(
        self,
        audio_path: Path,
        raw_json_path: Path,
        *,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        language: str | None = None,
        beam_size: int | None = None,
        temperature: float | None = None,
        condition_on_previous_text: bool | None = None,
        vad_filter: bool | None = None,
        initial_prompt: str | None = None,
        python_bin: Path | None = None,
    ) -> list[str]:
        """Build the isolated `stable-ts` (`load_faster_whisper`) Python subprocess command."""
        st_cfg = self.config.audio.whisper_stable
        resolved_language = (language or self.config.audio.language or "auto").strip() or "auto"
        payload = {
            "audio_path": str(audio_path),
            "out_json": str(raw_json_path),
            "model_size": model_size or st_cfg.model_size,
            "device": device or st_cfg.device,
            "compute_type": compute_type or st_cfg.compute_type,
            "language": resolved_language,
            "beam_size": beam_size if beam_size is not None else st_cfg.beam_size,
            "temperature": temperature if temperature is not None else st_cfg.temperature,
            "condition_on_previous_text": (
                condition_on_previous_text
                if condition_on_previous_text is not None
                else st_cfg.condition_on_previous_text
            ),
            "vad_filter": vad_filter if vad_filter is not None else st_cfg.vad_filter,
            "initial_prompt": self._effective_prompt(initial_prompt),
        }
        return [
            str(python_bin or self.config.venvs.whisper_stable_python),
            "-c",
            _STABLE_TS_RUNNER_SCRIPT,
            json.dumps(payload, ensure_ascii=False),
        ]

    @staticmethod
    def _run_subprocess(cmd: list[str], backend_label: str) -> None:
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        from web.task_runtime import get_current_task_id, run_tracked_subprocess

        if get_current_task_id() is not None:
            proc = run_tracked_subprocess(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=3600.0,
                check=False,
            )
        else:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=3600.0,
                check=False,
            )
        if proc.returncode != 0:
            raise AudioSubprocessError(
                f"{backend_label} failed (exit={proc.returncode}): {proc.stderr.strip()}",
                returncode=proc.returncode,
                stderr=proc.stderr,
                command=cmd,
            )

    def _prepare_audio_input(
        self,
        manifest: JobManifest,
        work_dir: Path,
        *,
        backend: ASRBackend,
    ) -> tuple[Path, Path]:
        """Use `manifest.vocals_path` when available, else extract a 16kHz mono WAV via FFmpeg."""
        if manifest.vocals_path is not None and manifest.vocals_path.is_file():
            vocals_path = manifest.vocals_path
            if backend == "whisper_cpp" and not _is_16k_mono_pcm_wav(vocals_path):
                resampled_wav = extract_pcm_wav(
                    self.config.binaries.ffmpeg,
                    vocals_path,
                    work_dir / "asr_input_16k.wav",
                    sample_rate=16000,
                    channels=1,
                )
                return vocals_path, resampled_wav
            return vocals_path, vocals_path

        target_wav = work_dir / "asr_input_16k.wav"
        try:
            same_file = manifest.source_path.resolve() == target_wav.resolve()
        except OSError:
            same_file = False
        if same_file and _is_16k_mono_pcm_wav(manifest.source_path):
            return manifest.source_path, manifest.source_path
        if same_file:
            target_wav = work_dir / "asr_input_16k_resampled.wav"

        extracted_wav = extract_pcm_wav(
            self.config.binaries.ffmpeg,
            manifest.source_path,
            target_wav,
            sample_rate=16000,
            channels=1,
        )
        return extracted_wav, extracted_wav

    def transcribe(
        self,
        manifest: JobManifest,
        *,
        output_path: Path | None = None,
        backend: ASRBackend | None = None,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        language: str | None = None,
        threads: int | None = None,
        beam_size: int | None = None,
        temperature: float | None = None,
        condition_on_previous_text: bool | None = None,
        vad_filter: bool | None = None,
        initial_prompt: str | None = None,
    ) -> TranscriptDocument:
        """Transcribe `manifest.vocals_path` (or extracted 16kHz mono WAV) into `transcript.json`."""
        selected_backend = backend or self.config.resolve_asr_backend()
        target_json = (
            output_path
            or manifest.transcript_path
            or (self.config.paths.work_dir / manifest.job_id / "transcript.json")
        )
        target_json.parent.mkdir(parents=True, exist_ok=True)

        if selected_backend == "whisper_cpp":
            configured_bin = self.config.resolve_whisper_cpp_binary()
            resolved_bin = resolve_executable_path(configured_bin)
            cpp_model = self.config.resolve_whisper_cpp_model()
            vad_model = self.config.resolve_whisper_cpp_vad_model()
            effective_vad = (
                vad_filter if vad_filter is not None else self.config.audio.whisper_cpp.vad_filter
            )
            if resolved_bin is None:
                raise FileNotFoundError(f"whisper.cpp binary not found: '{configured_bin}'")
            if not cpp_model.exists():
                raise FileNotFoundError(f"whisper.cpp model not found: '{cpp_model}'")
            if effective_vad and not vad_model.exists():
                raise FileNotFoundError(
                    f"whisper.cpp Silero VAD model not found: '{vad_model}'. "
                    "Download ggml-silero-v5.1.2.bin from "
                    "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin"
                )

            logical_audio, decoder_wav = self._prepare_audio_input(
                manifest,
                target_json.parent,
                backend="whisper_cpp",
            )
            raw_prefix = target_json.with_name(f"{target_json.stem}.whisper_cpp_raw")
            raw_json = Path(f"{raw_prefix}.json")
            if raw_json.exists():
                raw_json.unlink()
            cmd = self.build_whisper_cpp_command(
                decoder_wav,
                raw_prefix,
                language=language,
                threads=threads,
                beam_size=beam_size,
                temperature=temperature,
                condition_on_previous_text=condition_on_previous_text,
                vad_filter=vad_filter,
                initial_prompt=initial_prompt,
                binary_path=resolved_bin,
                model_path=cpp_model,
                vad_model_path=vad_model,
            )
            logger.info("[Stage 2] Running whisper.cpp ASR on '%s'", decoder_wav)
            self._run_subprocess(cmd, "whisper.cpp")
            if not raw_json.is_file():
                raise FileNotFoundError(
                    f"whisper.cpp did not emit expected JSON file: '{raw_json}'"
                )
            raw_payload = json.loads(raw_json.read_text(encoding="utf-8"))
            transcript = normalize_whisper_cpp(raw_payload, audio_path=logical_audio)
        else:
            configured_python = self.config.venvs.whisper_stable_python
            resolved_python = resolve_executable_path(configured_python)
            if resolved_python is None:
                raise FileNotFoundError(
                    f"whisper_stable Python interpreter not found: '{configured_python}'"
                )
            logical_audio, decoder_audio = self._prepare_audio_input(
                manifest,
                target_json.parent,
                backend="whisper_stable",
            )
            raw_json = target_json.with_name(f"{target_json.stem}.whisper_stable_raw.json")
            if raw_json.exists():
                raw_json.unlink()
            cmd = self.build_whisper_stable_command(
                decoder_audio,
                raw_json,
                model_size=model_size,
                device=device,
                compute_type=compute_type,
                language=language,
                beam_size=beam_size,
                temperature=temperature,
                condition_on_previous_text=condition_on_previous_text,
                vad_filter=vad_filter,
                initial_prompt=initial_prompt,
                python_bin=resolved_python,
            )
            logger.info("[Stage 2] Running stable-ts ASR on '%s'", decoder_audio)
            self._run_subprocess(cmd, "whisper_stable")
            if not raw_json.is_file():
                raise FileNotFoundError(
                    f"stable-ts did not emit expected JSON file: '{raw_json}'"
                )
            raw_payload = json.loads(raw_json.read_text(encoding="utf-8"))
            transcript = normalize_whisper_stable(raw_payload, audio_path=logical_audio)

        vocab_path = self.config.audio.vocab_overrides_path
        if vocab_path is not None and vocab_path.is_file():
            try:
                transcript = _apply_vocab_overrides(transcript, vocab_path)
            except Exception as exc:
                logger.warning("[Stage 2] Failed applying vocab overrides '%s': %s", vocab_path, exc)

        transcript.save(target_json)
        manifest.transcript_path = target_json
        logger.info(
            "[Stage 2] Saved normalized transcript (%s, %d words) -> '%s'",
            selected_backend,
            len(transcript.words),
            target_json,
        )
        return transcript


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 2 ASR transcription."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 2 ASR transcriber")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--manifest", type=Path, help="Existing JobManifest JSON file")
    parser.add_argument("--source", type=Path, help="Input media/audio path if --manifest is omitted")
    parser.add_argument("--job-id", type=str, help="Job identifier override")
    parser.add_argument(
        "--backend",
        choices=("whisper_cpp", "whisper_stable"),
        help="ASR backend override",
    )
    parser.add_argument("--model-size", type=str, default=None, help="Model size for whisper_stable")
    parser.add_argument("--language", type=str, help="Spoken language code (e.g. auto, en, id)")
    parser.add_argument("--device", type=str, default=None, help="Execution device for whisper_stable")
    parser.add_argument("--compute-type", type=str, default=None, help="CTranslate2 compute type")
    parser.add_argument("--threads", type=int, help="CPU threads for whisper.cpp")
    parser.add_argument("--beam-size", type=int, help="Beam search width override")
    parser.add_argument("--initial-prompt", type=str, help="Domain bias prompt (capped at <= 180 chars)")
    parser.add_argument("--output", type=Path, help="Override output transcript JSON path")
    parser.add_argument("--dry-run", action="store_true", help="Print ASR command without executing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone Stage 2 ASR transcription."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from orchestrator import load_config

    config = load_config(args.config)
    if args.manifest:
        manifest = JobManifest.load(args.manifest)
        if args.job_id:
            manifest.job_id = args.job_id
    elif args.source:
        manifest = JobManifest(job_id=args.job_id or args.source.stem, source_path=args.source)
    else:
        parser.error("Provide either --manifest or --source.")

    transcriber = Transcriber(config)
    selected_backend = args.backend or config.resolve_asr_backend()
    target_json = (
        args.output
        or manifest.transcript_path
        or (config.paths.work_dir / manifest.job_id / "transcript.json")
    )

    if args.dry_run:
        audio_input = manifest.vocals_path or (target_json.parent / "asr_input_16k.wav")
        if selected_backend == "whisper_cpp":
            cmd = transcriber.build_whisper_cpp_command(
                audio_input,
                target_json.with_name(f"{target_json.stem}.whisper_cpp_raw"),
                language=args.language,
                threads=args.threads,
                beam_size=args.beam_size,
                initial_prompt=args.initial_prompt,
            )
        else:
            cmd = transcriber.build_whisper_stable_command(
                audio_input,
                target_json.with_name(f"{target_json.stem}.whisper_stable_raw.json"),
                model_size=args.model_size,
                device=args.device,
                compute_type=args.compute_type,
                language=args.language,
                beam_size=args.beam_size,
                initial_prompt=args.initial_prompt,
            )
        logger.info("Dry-run ASR command (%s): %s", selected_backend, cmd)
        return 0

    transcript = transcriber.transcribe(
        manifest,
        output_path=target_json,
        backend=selected_backend,
        model_size=args.model_size,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
        threads=args.threads,
        beam_size=args.beam_size,
        initial_prompt=args.initial_prompt,
    )
    if args.manifest:
        manifest.save(args.manifest)

    logger.info("Transcription finished: %d words -> '%s'", len(transcript.words), target_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
