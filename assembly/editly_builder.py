"""Stage 4 compilation assembly via `editly@next` JSON specification and `npx editly`."""

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from pydantic import Field

from assembly.captions import AssemblySubprocessError
from post.enhancer import probe_video_fps
from schemas import AppConfig, ClipSpec, JobManifest, StrictBaseModel, TrackingDocument

logger = logging.getLogger("omniclips.assembly.editly")


class EditlyBuildResult(StrictBaseModel):
    """Summary metadata produced by `EditlyCompilationBuilder.build_compilation`."""

    spec_path: Path
    output_path: Path
    clip_count: int = Field(..., ge=0)
    background_audio_path: Path | None = None
    command: list[str] = Field(default_factory=list)
    ran: bool = False


def _format_editly_fps(fps_val: float) -> int | float:
    if abs(fps_val - round(fps_val)) < 1e-3:
        return int(round(fps_val))
    return round(float(fps_val), 3)


def build_editly_spec(
    clips: Sequence[ClipSpec],
    output_path: Path,
    *,
    background_audio_path: Path | None = None,
    width: int = 1080,
    height: int = 1920,
    fps: int | float | None = None,
    transition_name: str = "directionalleft",
    transition_duration: float = 0.5,
    clips_audio_volume: float = 1.0,
    background_mix_volume: float = 0.15,
    max_clips: int | None = None,
    audio_norm_enable: bool | None = None,
    audio_norm_max_gain: int = 12,
    ffprobe_bin: str = "ffprobe",
) -> dict[str, Any]:
    """Build an `editly@next` JSON specification stitching clips with probed FPS & bounded audio."""
    rendered = [c for c in clips if c.rendered_path is not None]
    if any(c.virality_score is not None for c in rendered):
        rendered.sort(
            key=lambda c: c.virality_score if c.virality_score is not None else -1.0,
            reverse=True,
        )
    if max_clips is not None:
        rendered = rendered[:max_clips]

    if not rendered:
        raise ValueError("At least one rendered ClipSpec is required to build an Editly spec.")

    resolved_fps_val: float | None = float(fps) if (fps is not None and float(fps) > 0.0) else None
    if resolved_fps_val is None:
        for clip in rendered:
            if clip.rendered_path is not None and clip.rendered_path.is_file():
                probed = probe_video_fps(
                    clip.rendered_path,
                    ffprobe_bin=ffprobe_bin,
                    default_fps=0.0,
                )
                if probed > 0.0:
                    resolved_fps_val = probed
                    break
    resolved_fps = _format_editly_fps(resolved_fps_val if resolved_fps_val is not None else 30.0)

    spec_clips: list[dict[str, Any]] = []
    clip_durations: list[float] = []
    for clip in rendered:
        dur = round(clip.effective_duration_sec, 3)
        if clip.rendered_path is not None and clip.rendered_path.is_file():
            try:
                from ingest.ytdlp_fetcher import probe_media_duration_sec

                probed_dur = probe_media_duration_sec(clip.rendered_path, ffprobe_bin=ffprobe_bin)
                if probed_dur is not None and probed_dur > 0.1:
                    dur = round(float(probed_dur), 3)
            except Exception:
                pass
        clip_durations.append(dur)

    safe_transition_dur = float(transition_duration)
    if clip_durations:
        min_dur = min(clip_durations)
        if min_dur > 0.0 and safe_transition_dur >= min_dur * 0.45:
            safe_transition_dur = round(max(0.05, min_dur * 0.4), 3)

    for idx, (clip, dur) in enumerate(zip(rendered, clip_durations)):
        entry: dict[str, Any] = {
            "duration": dur,
            "layers": [
                {
                    "type": "video",
                    "path": str(clip.rendered_path.resolve()),
                    "resizeMode": "cover",
                }
            ],
        }
        if idx < len(rendered) - 1:
            entry["transition"] = {
                "name": transition_name,
                "duration": safe_transition_dur,
            }
        spec_clips.append(entry)

    already_loudnormed = any(c.audio_stats is not None for c in rendered)
    norm_enabled = (
        bool(audio_norm_enable)
        if audio_norm_enable is not None
        else (not already_loudnormed)
    )
    bounded_max_gain = min(12, max(1, int(audio_norm_max_gain)))

    spec: dict[str, Any] = {
        "outPath": str(output_path.resolve()),
        "width": width,
        "height": height,
        "fps": resolved_fps,
        "keepSourceAudio": True,
        "clipsAudioVolume": clips_audio_volume,
        "audioNorm": {
            "enable": norm_enabled,
            "gaussSize": 5,
            "maxGain": bounded_max_gain,
        },
        "defaults": {
            "transition": {
                "name": transition_name,
                "duration": safe_transition_dur,
            }
        },
        "clips": spec_clips,
    }
    if background_audio_path is not None:
        spec["audioTracks"] = [
            {
                "path": str(background_audio_path.resolve()),
                "mixVolume": background_mix_volume,
                "start": 0,
            }
        ]
    return spec


class EditlyCompilationBuilder:
    """Generates `editly@next` JSON compilation specs and executes `npx editly`."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    @staticmethod
    def _record_skipped(manifest: JobManifest, entry: str) -> None:
        if entry not in manifest.skipped_modules:
            manifest.skipped_modules.append(entry)

    def _resolve_npx(self) -> str | None:
        configured = self.config.binaries.npx
        candidate = Path(configured)
        if candidate.exists():
            return str(candidate)
        return shutil.which(configured)

    def build_command(self, spec_path: Path, *, npx_bin: str | None = None) -> list[str]:
        """Construct the `npx editly <spec_path>` command list."""
        return [npx_bin or self.config.binaries.npx, "editly", str(spec_path)]

    def build_compilation(
        self,
        manifest: JobManifest,
        *,
        output_path: Path | None = None,
        spec_path: Path | None = None,
        background_audio_path: Path | None = None,
        fps: int | float | None = None,
        transition_name: str = "directionalleft",
        transition_duration: float = 0.5,
        background_mix_volume: float = 0.15,
        max_clips: int | None = None,
        audio_norm_enable: bool | None = None,
        audio_norm_max_gain: int = 12,
        allow_fallback: bool = True,
        dry_run: bool = False,
    ) -> EditlyBuildResult | None:
        """Write an Editly JSON spec and invoke `npx editly` when enabled in `config.yaml`."""
        if not self.config.pipeline.enable_editly_compilation:
            logger.info("[SKIP] editly_compilation disabled in config (skipping Editly compilation)")
            self._record_skipped(manifest, "editly_compilation")
            return None

        target_output = output_path or (
            self.config.paths.exports_dir / manifest.job_id / "compilation.mp4"
        )
        target_spec = spec_path or (
            self.config.paths.work_dir / manifest.job_id / "editly_spec.json"
        )

        bg_audio = background_audio_path

        if dry_run:
            eligible_clips = [c for c in manifest.clips if c.rendered_path is not None]
        else:
            eligible_clips = [
                c for c in manifest.clips if c.rendered_path is not None and c.rendered_path.is_file()
            ]

        if not eligible_clips:
            if not allow_fallback:
                raise ValueError("No rendered clips available for Editly compilation.")
            logger.warning(
                "[FALLBACK] editly_compilation enabled but no rendered clips are present; skipping compilation"
            )
            self._record_skipped(manifest, "editly_compilation:no_rendered_clips")
            return None

        npx_exec = self._resolve_npx() if not dry_run else self.config.binaries.npx
        if npx_exec is None:
            if not allow_fallback:
                raise FileNotFoundError(
                    f"npx executable '{self.config.binaries.npx}' not found on PATH."
                )
            logger.warning(
                "[FALLBACK] editly_compilation enabled but executable '%s' not found; skipping compilation",
                self.config.binaries.npx,
            )
            self._record_skipped(manifest, "editly_compilation:missing_executable")
            return None

        resolved_fps: float | None = float(fps) if (fps is not None and float(fps) > 0.0) else None
        if resolved_fps is None and self.config.assembly.slicing.target_fps is not None:
            resolved_fps = float(self.config.assembly.slicing.target_fps)
        if resolved_fps is None:
            for clip in eligible_clips:
                if clip.rendered_path is not None and clip.rendered_path.is_file():
                    probed = probe_video_fps(
                        clip.rendered_path,
                        ffprobe_bin=self.config.binaries.ffprobe,
                        default_fps=0.0,
                    )
                    if probed > 0.0:
                        resolved_fps = probed
                        break
        if (
            resolved_fps is None
            and manifest.tracking_data_path is not None
            and manifest.tracking_data_path.is_file()
        ):
            try:
                resolved_fps = TrackingDocument.load(manifest.tracking_data_path).fps
            except Exception as exc:
                logger.debug("[Stage 4] Tracking FPS fallback skipped: %s", exc)
        if resolved_fps is None or resolved_fps <= 0.0:
            resolved_fps = 30.0

        spec = build_editly_spec(
            eligible_clips,
            target_output,
            background_audio_path=bg_audio,
            fps=resolved_fps,
            transition_name=transition_name,
            transition_duration=transition_duration,
            background_mix_volume=background_mix_volume,
            max_clips=max_clips,
            audio_norm_enable=audio_norm_enable,
            audio_norm_max_gain=audio_norm_max_gain,
            ffprobe_bin=self.config.binaries.ffprobe,
        )
        target_spec = target_spec.resolve()
        target_output = target_output.resolve()
        cmd = self.build_command(target_spec, npx_bin=npx_exec)

        if dry_run:
            manifest.exports["compilation"] = target_output
            logger.info("[Stage 4] Dry-run Editly command: %s", cmd)
            return EditlyBuildResult(
                spec_path=target_spec,
                output_path=target_output,
                clip_count=len(spec["clips"]),
                background_audio_path=bg_audio,
                command=cmd,
                ran=False,
            )

        target_spec.parent.mkdir(parents=True, exist_ok=True)
        target_output.parent.mkdir(parents=True, exist_ok=True)
        target_spec.write_text(json.dumps(spec, indent=2), encoding="utf-8")

        editly_repo = self.config.vendor_repos.editly
        cwd = str(editly_repo) if editly_repo.is_dir() else None
        logger.info(
            "[Stage 4] Running Editly compilation (%d clips) -> '%s'",
            len(spec["clips"]),
            target_output,
        )
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise AssemblySubprocessError(
                f"npx editly failed (exit={proc.returncode}): {proc.stderr.strip()}",
                returncode=proc.returncode,
                stderr=proc.stderr,
                command=cmd,
            )

        manifest.exports["compilation"] = target_output
        return EditlyBuildResult(
            spec_path=target_spec,
            output_path=target_output,
            clip_count=len(spec["clips"]),
            background_audio_path=bg_audio,
            command=cmd,
            ran=True,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 4 Editly compilation builds."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 4 Editly compilation builder")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--manifest", type=Path, required=True, help="JobManifest JSON file")
    parser.add_argument("--output", type=Path, help="Override compilation output MP4 path")
    parser.add_argument("--spec-path", type=Path, help="Override Editly JSON spec path")
    parser.add_argument("--background-audio", type=Path, help="Optional ducked background audio file")
    parser.add_argument("--transition", type=str, default="directionalleft", help="Transition name")
    parser.add_argument("--bg-volume", type=float, default=0.15, help="Background audio mixVolume (0-1)")
    parser.add_argument("--dry-run", action="store_true", help="Print npx editly command without executing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone Stage 4 Editly compilation builds."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from orchestrator import load_config

    config = load_config(args.config)
    manifest = JobManifest.load(args.manifest)
    res = EditlyCompilationBuilder(config).build_compilation(
        manifest,
        output_path=args.output,
        spec_path=args.spec_path,
        background_audio_path=args.background_audio,
        transition_name=args.transition,
        background_mix_volume=args.bg_volume,
        dry_run=args.dry_run,
    )
    if not args.dry_run and res is not None:
        manifest.save(args.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
