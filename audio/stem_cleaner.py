"""Stage 2 stem separation (demucs-infer) and speech denoising (DeepFilterNet)."""

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from pydantic import Field

from schemas import AppConfig, JobManifest, StrictBaseModel

logger = logging.getLogger("omniclips.audio.stem_cleaner")


class AudioSubprocessError(RuntimeError):
    """Raised when an isolated Stage 2 audio/ASR subprocess exits non-zero."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        stderr: str,
        command: list[str],
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr
        self.command = command


class StemCleanResult(StrictBaseModel):
    """Paths and execution metadata returned by `StemCleaner.clean`."""

    vocals_path: Path | None = None
    accompaniment_path: Path | None = None
    demucs_ran: bool = False
    deepfilternet_ran: bool = False
    commands: list[list[str]] = Field(default_factory=list)


def _is_valid_executable_file(path: Path) -> bool:
    """Verify `path` is a regular file."""
    return path.is_file()


def resolve_executable_path(executable: Path | str) -> Path | None:
    """Resolve an executable path on disk (including `.exe` on Windows) or on PATH."""
    candidate = Path(executable)
    if os.name == "nt" and not candidate.suffix:
        for ext in (".exe", ".bat", ".cmd"):
            exe_candidate = candidate.with_suffix(ext)
            if _is_valid_executable_file(exe_candidate):
                return exe_candidate
    if _is_valid_executable_file(candidate):
        return candidate
    resolved = shutil.which(str(executable))
    if resolved is not None:
        res_path = Path(resolved)
        if _is_valid_executable_file(res_path):
            return res_path
    return None


def _resolve_command_path(executable: str) -> str:
    resolved = resolve_executable_path(executable)
    if resolved is not None:
        return str(resolved)
    raise FileNotFoundError(f"Executable '{executable}' not found on disk or PATH.")


def extract_pcm_wav(
    ffmpeg_bin: str,
    media_path: Path,
    output_wav: Path,
    *,
    sample_rate: int = 48000,
    channels: int = 2,
) -> Path:
    """Extract a PCM s16le WAV file from `media_path` using FFmpeg without shell=True."""
    resolved_ffmpeg = _resolve_command_path(ffmpeg_bin)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        resolved_ffmpeg,
        "-y",
        "-i",
        str(media_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_wav),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise AudioSubprocessError(
            f"FFmpeg WAV extraction failed (exit={proc.returncode}) for '{media_path}': {proc.stderr.strip()}",
            returncode=proc.returncode,
            stderr=proc.stderr,
            command=cmd,
        )
    return output_wav


class StemCleaner:
    """Runs isolated `demucs-infer` and precompiled `deep-filter` subprocesses."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    @staticmethod
    def _record_skipped(manifest: JobManifest, entry: str) -> None:
        if entry not in manifest.skipped_modules:
            manifest.skipped_modules.append(entry)

    def build_demucs_command(
        self,
        input_audio: Path,
        output_dir: Path,
        *,
        model: str | None = None,
        two_stems: str | None = None,
        device: str | None = None,
        python_bin: Path | None = None,
    ) -> list[str]:
        """Build the `demucs-infer` two-stem separation CLI command."""
        resolved_python = python_bin or self.config.resolve_demucs_python()
        resolved_model = model or self.config.audio.demucs.model
        resolved_two_stems = two_stems or self.config.audio.demucs.two_stems
        cmd = [
            str(resolved_python),
            "-m",
            "demucs_infer.separate",
            f"--two-stems={resolved_two_stems}",
            "-n",
            resolved_model,
            "-o",
            str(output_dir),
        ]
        if device:
            cmd.extend(["-d", device])
        cmd.append(str(input_audio))
        return cmd

    def build_deepfilter_command(
        self,
        input_wav: Path,
        output_dir: Path,
        *,
        post_filter: bool = False,
        binary_path: Path | None = None,
    ) -> list[str]:
        """Build the precompiled DeepFilterNet Rust `deep-filter` CLI command."""
        resolved_bin = binary_path or self.config.resolve_deep_filter_binary()
        cmd = [str(resolved_bin), "-o", str(output_dir)]
        if post_filter:
            cmd.append("--pf")
        cmd.append(str(input_wav))
        return cmd

    @staticmethod
    def _resolve_demucs_stems(
        output_dir: Path,
        model: str,
        input_stem: str,
        two_stems: str = "vocals",
    ) -> tuple[Path, Path]:
        """Locate `<two_stems>.wav` and `no_<two_stems>.wav` emitted by `demucs_infer.separate`."""
        stem_name = f"{two_stems}.wav"
        other_name = f"no_{two_stems}.wav"
        model_dir = output_dir / model
        exact_dir = model_dir / input_stem
        if (exact_dir / stem_name).is_file() and (exact_dir / other_name).is_file():
            return exact_dir / stem_name, exact_dir / other_name

        if model_dir.is_dir():
            for subdir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
                vocals = subdir / stem_name
                no_vocals = subdir / other_name
                if vocals.is_file() and no_vocals.is_file():
                    return vocals, no_vocals

        raise FileNotFoundError(
            f"Demucs did not produce {stem_name} and {other_name} under '{model_dir}'"
        )

    @staticmethod
    def _resolve_deepfilter_output(output_dir: Path, input_wav: Path) -> Path:
        """Locate the denoised WAV file written by `deep-filter`."""
        candidates = [
            output_dir / input_wav.name,
            output_dir / f"{input_wav.stem}_DeepFilterNet3.wav",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate

        if output_dir.is_dir():
            wav_files = sorted(p for p in output_dir.glob("*.wav") if p.is_file())
            if wav_files:
                return wav_files[0]

        raise FileNotFoundError(
            f"DeepFilterNet did not produce a denoised WAV inside '{output_dir}'"
        )

    def _run_subprocess(self, cmd: list[str], stage_label: str) -> None:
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
                f"{stage_label} failed (exit={proc.returncode}): {proc.stderr.strip()}",
                returncode=proc.returncode,
                stderr=proc.stderr,
                command=cmd,
            )

    def clean(
        self,
        manifest: JobManifest,
        *,
        output_dir: Path | None = None,
        model: str | None = None,
        two_stems: str | None = None,
        device: str | None = None,
        post_filter: bool = False,
        allow_fallback: bool = True,
        dry_run: bool = False,
    ) -> StemCleanResult:
        """Execute enabled Stage 2 stem separation and denoising subprocesses."""
        stems_dir = output_dir or (self.config.paths.work_dir / manifest.job_id / "stems")
        commands: list[list[str]] = []
        demucs_ran = False
        deepfilternet_ran = False
        resolved_model = model or self.config.audio.demucs.model
        resolved_two_stems = two_stems or self.config.audio.demucs.two_stems

        demucs_enabled = self.config.resolve_enable_demucs()
        demucs_python = self.config.resolve_demucs_python()
        resolved_demucs_python = resolve_executable_path(demucs_python) if not dry_run else demucs_python
        if not demucs_enabled:
            logger.info("[SKIP] demucs disabled in config (leaving vocals_path unset for 16kHz ASR extraction)")
            self._record_skipped(manifest, "demucs")
            manifest.vocals_path = None
            manifest.accompaniment_path = None
        elif not dry_run and resolved_demucs_python is None:
            if not allow_fallback:
                raise FileNotFoundError(f"Demucs interpreter not found: '{demucs_python}'")
            logger.warning(
                "[FALLBACK] demucs enabled but executable '%s' not found; skipping stem separation",
                demucs_python,
            )
            self._record_skipped(manifest, "demucs:missing_executable")
            manifest.vocals_path = None
            manifest.accompaniment_path = None
        else:
            demucs_input = manifest.source_path
            if dry_run:
                cmd = self.build_demucs_command(
                    demucs_input,
                    stems_dir,
                    model=resolved_model,
                    two_stems=resolved_two_stems,
                    device=device,
                    python_bin=demucs_python,
                )
                commands.append(cmd)
                manifest.vocals_path = stems_dir / resolved_model / demucs_input.stem / "vocals.wav"
                manifest.accompaniment_path = (
                    stems_dir / resolved_model / demucs_input.stem / "no_vocals.wav"
                )
                demucs_ran = True
                logger.info("[Stage 2] Dry-run Demucs command: %s", cmd)
            else:
                stems_dir.mkdir(parents=True, exist_ok=True)
                if demucs_input.suffix.lower() != ".wav":
                    demucs_input = extract_pcm_wav(
                        self.config.binaries.ffmpeg,
                        demucs_input,
                        stems_dir / f"{demucs_input.stem}.wav",
                        sample_rate=44100,
                        channels=2,
                    )
                cmd = self.build_demucs_command(
                    demucs_input,
                    stems_dir,
                    model=resolved_model,
                    two_stems=resolved_two_stems,
                    device=device,
                    python_bin=resolved_demucs_python,
                )
                commands.append(cmd)
                self._run_subprocess(cmd, "demucs-infer")
                vocals_wav, no_vocals_wav = self._resolve_demucs_stems(
                    stems_dir,
                    resolved_model,
                    demucs_input.stem,
                    two_stems=resolved_two_stems,
                )
                manifest.vocals_path = vocals_wav
                manifest.accompaniment_path = no_vocals_wav
                demucs_ran = True
                logger.info(
                    "[Stage 2] Demucs stems ready: vocals='%s', accompaniment='%s'",
                    vocals_wav,
                    no_vocals_wav,
                )

        deepfilter_enabled = self.config.resolve_enable_deepfilternet() is True
        deep_filter_bin = self.config.resolve_deep_filter_binary()
        resolved_deep_filter = (
            resolve_executable_path(deep_filter_bin) if (deepfilter_enabled and not dry_run) else deep_filter_bin
        )
        if not deepfilter_enabled:
            logger.info("[SKIP] deepfilternet disabled in config (keeping current vocals/audio)")
            self._record_skipped(manifest, "deepfilternet")
        elif not dry_run and resolved_deep_filter is None:
            if not allow_fallback:
                raise FileNotFoundError(f"DeepFilterNet binary not found: '{deep_filter_bin}'")
            logger.warning(
                "[FALLBACK] deepfilternet enabled but executable '%s' not found; keeping current vocals/audio",
                deep_filter_bin,
            )
            self._record_skipped(manifest, "deepfilternet:missing_executable")
        else:
            current_vocals = manifest.vocals_path or manifest.source_path
            denoised_dir = stems_dir / "denoised"
            if dry_run:
                planned_wav = (
                    current_vocals
                    if current_vocals.suffix.lower() == ".wav"
                    else stems_dir / "source_48k.wav"
                )
                cmd = self.build_deepfilter_command(
                    planned_wav,
                    denoised_dir,
                    post_filter=post_filter,
                    binary_path=deep_filter_bin,
                )
                commands.append(cmd)
                manifest.vocals_path = denoised_dir / planned_wav.name
                deepfilternet_ran = True
                logger.info("[Stage 2] Dry-run DeepFilterNet command: %s", cmd)
            else:
                denoised_dir.mkdir(parents=True, exist_ok=True)
                wav_input = current_vocals
                if demucs_ran or wav_input.suffix.lower() != ".wav":
                    wav_input = extract_pcm_wav(
                        self.config.binaries.ffmpeg,
                        wav_input,
                        stems_dir / "source_48k.wav",
                        sample_rate=48000,
                        channels=2,
                    )
                cmd = self.build_deepfilter_command(
                    wav_input,
                    denoised_dir,
                    post_filter=post_filter,
                    binary_path=resolved_deep_filter,
                )
                commands.append(cmd)
                self._run_subprocess(cmd, "deep-filter")
                denoised_wav = self._resolve_deepfilter_output(denoised_dir, wav_input)
                manifest.vocals_path = denoised_wav
                deepfilternet_ran = True
                logger.info("[Stage 2] DeepFilterNet denoised vocals ready: '%s'", denoised_wav)

        return StemCleanResult(
            vocals_path=manifest.vocals_path,
            accompaniment_path=manifest.accompaniment_path,
            demucs_ran=demucs_ran,
            deepfilternet_ran=deepfilternet_ran,
            commands=commands,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 2 stem cleaning."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 2 audio stem cleaner")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--manifest", type=Path, help="Existing JobManifest JSON file")
    parser.add_argument("--source", type=Path, help="Input media file if --manifest is omitted")
    parser.add_argument("--job-id", type=str, help="Job identifier override")
    parser.add_argument("--model", type=str, default=None, help="Demucs model name override")
    parser.add_argument("--device", type=str, help="Demucs execution device (e.g. cuda, cpu)")
    parser.add_argument("--post-filter", action="store_true", help="Enable DeepFilterNet --pf")
    parser.add_argument("--dry-run", action="store_true", help="Log commands without running subprocesses")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone Stage 2 stem cleaning."""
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

    result = StemCleaner(config).clean(
        manifest,
        model=args.model,
        device=args.device,
        post_filter=args.post_filter,
        dry_run=args.dry_run,
    )
    if args.manifest and not args.dry_run:
        manifest.save(args.manifest)

    logger.info(
        "Stem cleaning finished: vocals='%s', accompaniment='%s'",
        result.vocals_path,
        result.accompaniment_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
