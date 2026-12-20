"""Stage 2 speaker diarization via `pyannote.audio` (`pyannote/speaker-diarization-3.1`)."""

import argparse
import json
import logging
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from pydantic import Field, model_validator

from audio.stem_cleaner import AudioSubprocessError, extract_pcm_wav, resolve_executable_path
from schemas import (
    AppConfig,
    JobManifest,
    StrictBaseModel,
    TranscriptDocument,
    TranscriptSegment,
    WordTimestamp,
)

logger = logging.getLogger("omniclips.audio.diarizer")

DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
UNKNOWN_SPEAKER = "SPEAKER_UNKNOWN"

_PYANNOTE_RUNNER_SCRIPT = """
import inspect
import json
import os
import sys
import torch
from pyannote.audio import Pipeline

audio_path, out_json, model_id, token_env, min_speakers, max_speakers = sys.argv[1:7]
hf_token = os.environ.get(token_env, "")

sig = inspect.signature(Pipeline.from_pretrained)
auth_kwarg = "token" if "token" in sig.parameters else "use_auth_token"
pipeline = Pipeline.from_pretrained(model_id, **{auth_kwarg: hf_token})
if pipeline is None:
    raise RuntimeError(f"pyannote Pipeline.from_pretrained('{model_id}') returned None; check HF token and gated model access.")

if torch.cuda.is_available():
    pipeline.to(torch.device("cuda"))

kwargs = {}
if min_speakers:
    kwargs["min_speakers"] = int(min_speakers)
if max_speakers:
    kwargs["max_speakers"] = int(max_speakers)

output = pipeline(audio_path, **kwargs)
annotation = getattr(output, "speaker_diarization", output)

turns = [
    {
        "start": round(float(turn.start), 3),
        "end": round(float(turn.end), 3),
        "speaker": str(speaker),
    }
    for turn, _, speaker in annotation.itertracks(yield_label=True)
]

with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(turns, fh, ensure_ascii=False)
""".strip()


class SpeakerTurn(StrictBaseModel):
    """Single diarized speaker segment emitted by `pyannote.audio`."""

    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    speaker: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "SpeakerTurn":
        if self.end < self.start:
            raise ValueError(
                f"SpeakerTurn '{self.speaker}' must have end ({self.end}) >= start ({self.start})"
            )
        return self


def _pick_speaker_for_span(
    start: float,
    end: float,
    turns: Sequence[SpeakerTurn],
    *,
    nearest_turn_tolerance_sec: float,
    unknown_label: str,
) -> str:
    """Assign the best speaker label for `[start, end]` using overlap then midpoint proximity."""
    if not turns:
        return unknown_label

    overlap_by_speaker: dict[str, float] = {}
    for turn in turns:
        overlap = min(end, turn.end) - max(start, turn.start)
        if overlap > 0.0:
            overlap_by_speaker[turn.speaker] = overlap_by_speaker.get(turn.speaker, 0.0) + overlap

    if overlap_by_speaker:
        return max(overlap_by_speaker.items(), key=lambda item: item[1])[0]

    midpoint = 0.5 * (start + end)
    best_speaker: str | None = None
    best_distance = float("inf")
    for turn in turns:
        if turn.start <= midpoint <= turn.end:
            distance = 0.0
        else:
            distance = min(abs(midpoint - turn.start), abs(midpoint - turn.end))
        if distance < best_distance:
            best_distance = distance
            best_speaker = turn.speaker

    if best_speaker is not None and best_distance <= nearest_turn_tolerance_sec:
        return best_speaker

    return unknown_label


def _dominant_segment_speaker(
    words: Sequence[WordTimestamp],
    fallback_start: float,
    fallback_end: float,
    turns: Sequence[SpeakerTurn],
    *,
    nearest_turn_tolerance_sec: float,
    unknown_label: str,
) -> str:
    counts = Counter(w.speaker for w in words if w.speaker)
    if counts:
        return counts.most_common(1)[0][0]
    return _pick_speaker_for_span(
        fallback_start,
        fallback_end,
        turns,
        nearest_turn_tolerance_sec=nearest_turn_tolerance_sec,
        unknown_label=unknown_label,
    )


def assign_speakers_to_transcript(
    transcript: TranscriptDocument,
    turns: Sequence[SpeakerTurn],
    *,
    nearest_turn_tolerance_sec: float = 1.0,
    unknown_label: str = UNKNOWN_SPEAKER,
) -> TranscriptDocument:
    """Assign a `speaker` label to every word timestamp in `transcript`."""
    if transcript.segments:
        updated_segments: list[TranscriptSegment] = []
        for seg in transcript.segments:
            updated_seg_words = [
                word.model_copy(
                    update={
                        "speaker": _pick_speaker_for_span(
                            word.start,
                            word.end,
                            turns,
                            nearest_turn_tolerance_sec=nearest_turn_tolerance_sec,
                            unknown_label=unknown_label,
                        )
                    }
                )
                for word in seg.words
            ]
            seg_speaker = _dominant_segment_speaker(
                updated_seg_words,
                seg.start,
                seg.end,
                turns,
                nearest_turn_tolerance_sec=nearest_turn_tolerance_sec,
                unknown_label=unknown_label,
            )
            updated_segments.append(
                seg.model_copy(update={"speaker": seg_speaker, "words": updated_seg_words})
            )
        return TranscriptDocument.from_segments(
            backend=transcript.backend,
            audio_path=transcript.audio_path,
            segments=updated_segments,
            language=transcript.language,
            diarized=True,
        )

    updated_words = [
        word.model_copy(
            update={
                "speaker": _pick_speaker_for_span(
                    word.start,
                    word.end,
                    turns,
                    nearest_turn_tolerance_sec=nearest_turn_tolerance_sec,
                    unknown_label=unknown_label,
                )
            }
        )
        for word in transcript.words
    ]
    speakers = sorted({w.speaker for w in updated_words if w.speaker})
    return TranscriptDocument(
        backend=transcript.backend,
        audio_path=transcript.audio_path,
        language=transcript.language,
        diarized=True,
        speakers=speakers,
        segments=[],
        words=updated_words,
    )


class Diarizer:
    """Runs `pyannote/speaker-diarization-3.1` in an isolated venv and updates `transcript.json`."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    @staticmethod
    def _record_skipped(manifest: JobManifest, entry: str) -> None:
        if entry not in manifest.skipped_modules:
            manifest.skipped_modules.append(entry)

    def build_command(
        self,
        audio_wav: Path,
        turns_json: Path,
        *,
        model_id: str | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        python_bin: Path | None = None,
    ) -> list[str]:
        """Build the isolated `pyannote.audio` subprocess command."""
        resolved_python = python_bin or self.config.resolve_diarization_python()
        resolved_model = model_id or self.config.audio.diarization.pipeline or DEFAULT_DIARIZATION_MODEL
        return [
            str(resolved_python),
            "-c",
            _PYANNOTE_RUNNER_SCRIPT,
            str(audio_wav),
            str(turns_json),
            resolved_model,
            self.config.resolve_pyannote_token_env(),
            str(min_speakers) if min_speakers is not None else "",
            str(max_speakers) if max_speakers is not None else "",
        ]

    def diarize(
        self,
        manifest: JobManifest,
        *,
        model_id: str | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        nearest_turn_tolerance_sec: float = 1.0,
        allow_fallback: bool = True,
        dry_run: bool = False,
    ) -> TranscriptDocument | None:
        """Diarize `manifest.vocals_path` and label every word in `manifest.transcript_path`."""
        if manifest.transcript_path is None:
            raise ValueError("JobManifest.transcript_path must be set before running diarization.")
        if not dry_run and not manifest.transcript_path.is_file():
            raise FileNotFoundError(
                f"Transcript file not found for diarization: '{manifest.transcript_path}'"
            )

        resolved_model = model_id or self.config.audio.diarization.pipeline or DEFAULT_DIARIZATION_MODEL
        diarization_python = self.config.resolve_diarization_python()
        if not self.config.resolve_enable_diarization():
            logger.info("[SKIP] diarization disabled in config (falling back to single-speaker transcript)")
            self._record_skipped(manifest, "diarization")
            return None if dry_run else TranscriptDocument.load(manifest.transcript_path)

        resolved_python = resolve_executable_path(diarization_python) if not dry_run else diarization_python
        if not dry_run and resolved_python is None:
            if not allow_fallback:
                raise FileNotFoundError(
                    f"Diarization Python interpreter not found: '{diarization_python}'"
                )
            logger.warning(
                "[FALLBACK] diarization enabled but executable '%s' not found; keeping single-speaker transcript",
                diarization_python,
            )
            self._record_skipped(manifest, "diarization:missing_executable")
            return TranscriptDocument.load(manifest.transcript_path)

        if manifest.vocals_path is not None and (dry_run or manifest.vocals_path.is_file()):
            audio_input = manifest.vocals_path
        else:
            audio_input = manifest.source_path
        work_dir = manifest.transcript_path.parent
        turns_json = work_dir / "diarization_turns.json"

        if dry_run:
            planned_wav = (
                audio_input
                if audio_input.suffix.lower() == ".wav"
                else work_dir / "diarization_input_16k.wav"
            )
            cmd = self.build_command(
                planned_wav,
                turns_json,
                model_id=resolved_model,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                python_bin=diarization_python,
            )
            logger.info("[Stage 2] Dry-run pyannote diarization command: %s", cmd)
            return None

        token_env = self.config.resolve_pyannote_token_env()
        hf_token = os.environ.get(token_env, "").strip()
        if not hf_token:
            if allow_fallback:
                logger.warning(
                    "[FALLBACK] Environment variable '%s' not set; skipping diarization.",
                    token_env,
                )
                self._record_skipped(manifest, "diarization:missing_token")
                return transcript
            raise RuntimeError(
                f"Environment variable '{token_env}' must be set with a Hugging Face token "
                f"having access to '{resolved_model}'."
            )

        if turns_json.exists():
            turns_json.unlink()

        audio_wav = audio_input
        if audio_wav.suffix.lower() != ".wav":
            audio_wav = extract_pcm_wav(
                self.config.binaries.ffmpeg,
                audio_input,
                work_dir / "diarization_input_16k.wav",
                sample_rate=16000,
                channels=1,
            )

        cmd = self.build_command(
            audio_wav,
            turns_json,
            model_id=resolved_model,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            python_bin=resolved_python,
        )
        env = os.environ.copy()
        env[token_env] = hf_token
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        logger.info("[Stage 2] Running pyannote.audio diarization (%s) on '%s'", resolved_model, audio_wav)
        from web.task_runtime import get_current_task_id, run_tracked_subprocess

        if get_current_task_id() is not None:
            proc = run_tracked_subprocess(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3600.0,
                check=False,
            )
        else:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3600.0,
                check=False,
            )
        if proc.returncode != 0:
            raise AudioSubprocessError(
                f"pyannote diarization failed (exit={proc.returncode}): {proc.stderr.strip()}",
                returncode=proc.returncode,
                stderr=proc.stderr,
                command=cmd,
            )
        if not turns_json.is_file():
            raise FileNotFoundError(
                f"pyannote diarization did not produce turns JSON: '{turns_json}'"
            )

        raw_turns = json.loads(turns_json.read_text(encoding="utf-8"))
        turns = [SpeakerTurn.model_validate(item) for item in raw_turns]

        transcript = TranscriptDocument.load(manifest.transcript_path)
        updated = assign_speakers_to_transcript(
            transcript,
            turns,
            nearest_turn_tolerance_sec=nearest_turn_tolerance_sec,
        )
        updated.save(manifest.transcript_path)
        logger.info(
            "[Stage 2] Applied speaker diarization (%d speaker(s)) to '%s'",
            len(updated.speakers),
            manifest.transcript_path,
        )
        return updated


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 2 speaker diarization."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 2 speaker diarizer")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--manifest", type=Path, required=True, help="JobManifest JSON with transcript_path")
    parser.add_argument("--model-id", type=str, default=None, help="Hugging Face pipeline ID override")
    parser.add_argument("--min-speakers", type=int, help="Minimum expected speakers")
    parser.add_argument("--max-speakers", type=int, help="Maximum expected speakers")
    parser.add_argument("--dry-run", action="store_true", help="Print diarization command without executing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone Stage 2 speaker diarization."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from orchestrator import load_config

    config = load_config(args.config)
    manifest = JobManifest.load(args.manifest)

    updated = Diarizer(config).diarize(
        manifest,
        model_id=args.model_id,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        manifest.save(args.manifest)
        if updated is not None:
            logger.info("Diarization finished: speakers=%s", updated.speakers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
