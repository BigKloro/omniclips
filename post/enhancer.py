"""Stage 5 AI video enhancement via `realesrgan-ncnn-vulkan` and `Practical-RIFE` / `rife-ncnn-vulkan`."""

import argparse
import logging
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from pydantic import Field

from schemas import AppConfig, ClipSpec, JobManifest, RifeBackend, StrictBaseModel

logger = logging.getLogger("omniclips.post.enhancer")


class PostSubprocessError(RuntimeError):
    """Raised when Real-ESRGAN, RIFE, or FFmpeg frame muxing exits non-zero."""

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


class EnhanceResult(StrictBaseModel):
    """Execution metadata returned for an enhanced clip."""

    clip_id: str = Field(..., min_length=1)
    input_path: Path
    output_path: Path
    realesrgan_ran: bool = False
    rife_ran: bool = False
    rife_backend: RifeBackend | None = None
    commands: list[list[str]] = Field(default_factory=list)


def probe_video_fps(
    video_path: Path,
    *,
    ffprobe_bin: str = "ffprobe",
    default_fps: float = 30.0,
    av_module: Any = None,
) -> float:
    """Probe actual video FPS via PyAV with `ffprobe` rational fallback."""
    if not video_path.is_file():
        return float(default_fps)

    av = av_module
    if av is None:
        try:
            import av as _av

            av = _av
        except ImportError:
            av = None

    if av is not None:
        try:
            with av.open(str(video_path)) as container:
                if container.streams.video:
                    v_stream = container.streams.video[0]
                    rate = getattr(v_stream, "average_rate", None) or getattr(
                        v_stream, "base_rate", None
                    )
                    if rate is not None:
                        val = float(rate)
                        if val > 0.0:
                            return round(val, 3)
        except Exception as exc:
            logger.debug("[Stage 5] PyAV FPS probe skipped for '%s': %s", video_path, exc)

    probe_exec: str | None = None
    candidate = Path(ffprobe_bin)
    if candidate.exists():
        probe_exec = str(candidate)
    else:
        probe_exec = shutil.which(ffprobe_bin)

    if probe_exec is not None:
        try:
            proc = subprocess.run(
                [
                    probe_exec,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=avg_frame_rate,r_frame_rate",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(video_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    raw = line.strip()
                    if not raw or raw in ("0/0", "N/A"):
                        continue
                    try:
                        val = float(Fraction(raw))
                    except (ValueError, ZeroDivisionError):
                        continue
                    if val > 0.0:
                        return round(val, 3)
        except Exception as exc:
            logger.debug("[Stage 5] ffprobe FPS probe skipped for '%s': %s", video_path, exc)

    return float(default_fps)


class VideoEnhancer:
    """Invokes precompiled `realesrgan-ncnn-vulkan` and isolated Practical-RIFE / `rife-ncnn-vulkan`."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    @staticmethod
    def _record_skipped(manifest: JobManifest, entry: str) -> None:
        if entry not in manifest.skipped_modules:
            manifest.skipped_modules.append(entry)

    def probe_clip_fps(self, video_path: Path, *, fallback_fps: float = 30.0) -> float:
        """Probe actual source FPS of `video_path` using PyAV/`ffprobe`."""
        return probe_video_fps(
            video_path,
            ffprobe_bin=self.config.binaries.ffprobe,
            default_fps=fallback_fps,
        )

    def _resolve_ffmpeg(self) -> str:
        configured = self.config.binaries.ffmpeg
        candidate = Path(configured)
        if candidate.exists():
            return str(candidate)
        resolved = shutil.which(configured)
        if resolved is not None:
            return resolved
        raise FileNotFoundError(
            f"FFmpeg executable '{configured}' not found on PATH for frame extraction/muxing."
        )

    def build_realesrgan_command(
        self,
        input_dir: Path,
        output_dir: Path,
        *,
        model_name: str = "realesrgan-x4plus",
        scale: int = 2,
        image_format: str = "png",
        gpu_id: int | None = None,
    ) -> list[str]:
        """Build the precompiled `realesrgan-ncnn-vulkan` frame-directory upscaling command."""
        cmd = [
            str(self.config.binaries.realesrgan_ncnn_vulkan),
            "-i",
            str(input_dir),
            "-o",
            str(output_dir),
            "-n",
            model_name,
            "-s",
            str(scale),
            "-f",
            image_format,
        ]
        if gpu_id is not None:
            cmd.extend(["-g", str(gpu_id)])
        return cmd

    def build_practical_rife_command(
        self,
        input_video: Path,
        output_video: Path,
        *,
        target_fps: int = 60,
        multi: int = 2,
        model_dir: Path | None = None,
    ) -> list[str]:
        """Build the Practical-RIFE (`inference_video.py`) 60fps interpolation command."""
        script_path = (self.config.vendor_repos.practical_rife / "inference_video.py").resolve()
        cmd = [
            str(self.config.venvs.rife_python.resolve()),
            str(script_path),
            "--video",
            str(input_video.resolve()),
            "--output",
            str(output_video.resolve()),
            "--fps",
            str(target_fps),
            "--multi",
            str(multi),
        ]
        if model_dir is not None:
            cmd.extend(["--model", str(model_dir.resolve())])
        return cmd

    def build_rife_ncnn_command(
        self,
        input_dir: Path,
        output_dir: Path,
        *,
        model_name: str = "rife-v4.25",
        gpu_id: int | None = None,
    ) -> list[str]:
        """Build the precompiled `rife-ncnn-vulkan` frame-directory interpolation command."""
        cmd = [
            str(self.config.binaries.rife_ncnn_vulkan),
            "-i",
            str(input_dir),
            "-o",
            str(output_dir),
            "-m",
            model_name,
            "-f",
            "frame_%08d.png",
        ]
        if gpu_id is not None:
            cmd.extend(["-g", str(gpu_id)])
        return cmd

    def build_extract_frames_command(
        self,
        input_video: Path,
        frames_dir: Path,
        *,
        ffmpeg_bin: str | None = None,
    ) -> list[str]:
        """Build the FFmpeg video-to-PNG-frames extraction command."""
        return [
            ffmpeg_bin or self.config.binaries.ffmpeg,
            "-y",
            "-i",
            str(input_video),
            "-qscale:v",
            "2",
            str(frames_dir / "frame_%08d.png"),
        ]

    def build_reassemble_video_command(
        self,
        frames_dir: Path,
        audio_source: Path,
        output_video: Path,
        *,
        fps: float = 30.0,
        scale_wh: tuple[int, int] | None = None,
        ffmpeg_bin: str | None = None,
    ) -> list[str]:
        """Build the FFmpeg PNG-sequence + source-audio re-mux command."""
        cmd = [
            ffmpeg_bin or self.config.binaries.ffmpeg,
            "-y",
            "-framerate",
            f"{fps:.3f}".rstrip("0").rstrip("."),
            "-i",
            str(frames_dir / "frame_%08d.png"),
            "-i",
            str(audio_source),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
        ]
        if scale_wh is not None:
            cmd.extend(["-vf", f"scale={scale_wh[0]}:{scale_wh[1]}:flags=lanczos"])
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output_video),
            ]
        )
        return cmd

    @staticmethod
    def _run_subprocess(cmd: list[str], label: str, *, cwd: str | None = None) -> None:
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
            raise PostSubprocessError(
                f"{label} failed (exit={proc.returncode}): {proc.stderr.strip()}",
                returncode=proc.returncode,
                stderr=proc.stderr,
                command=cmd,
            )

    def _can_run_realesrgan(
        self,
        manifest: JobManifest,
        *,
        allow_fallback: bool,
        dry_run: bool,
    ) -> bool:
        if not self.config.pipeline.enable_realesrgan:
            self._record_skipped(manifest, "realesrgan")
            return False
        bin_path = self.config.binaries.realesrgan_ncnn_vulkan
        if not dry_run and not bin_path.exists():
            if not allow_fallback:
                raise FileNotFoundError(f"Real-ESRGAN binary not found: '{bin_path}'")
            logger.warning(
                "[FALLBACK] realesrgan enabled but executable '%s' not found; keeping clip resolution",
                bin_path,
            )
            self._record_skipped(manifest, "realesrgan:missing_executable")
            return False
        return True

    def _can_run_rife(
        self,
        manifest: JobManifest,
        *,
        rife_backend: RifeBackend,
        allow_fallback: bool,
        dry_run: bool,
    ) -> bool:
        if not self.config.pipeline.enable_rife:
            self._record_skipped(manifest, "rife")
            return False
        if rife_backend == "ncnn_vulkan":
            required = self.config.binaries.rife_ncnn_vulkan
            missing = not dry_run and not required.exists()
        else:
            rife_py = self.config.venvs.rife_python
            script_path = self.config.vendor_repos.practical_rife / "inference_video.py"
            required = rife_py if not rife_py.exists() else script_path
            missing = not dry_run and (not rife_py.exists() or not script_path.exists())

        if missing:
            if not allow_fallback:
                raise FileNotFoundError(f"RIFE dependency not found: '{required}'")
            logger.warning(
                "[FALLBACK] rife (%s) enabled but executable/script '%s' not found; keeping source fps",
                rife_backend,
                required,
            )
            self._record_skipped(manifest, "rife:missing_executable")
            return False
        return True

    def enhance_clip(
        self,
        clip: ClipSpec,
        manifest: JobManifest,
        *,
        output_path: Path | None = None,
        esrgan_model: str = "realesrgan-x4plus",
        esrgan_scale: int = 2,
        rife_backend: RifeBackend | None = None,
        rife_model: str = "rife-v4.25",
        target_fps: int = 60,
        source_fps: float | None = None,
        allow_fallback: bool = True,
        dry_run: bool = False,
    ) -> EnhanceResult:
        """Optionally upscale (`realesrgan-ncnn-vulkan`) and interpolate to 60fps (`Practical-RIFE`)."""
        if clip.rendered_path is None:
            raise ValueError(f"ClipSpec '{clip.clip_id}' requires `rendered_path` before enhancement.")

        input_path = clip.rendered_path
        selected_rife_backend = rife_backend or self.config.integrations.rife_backend
        final_output = output_path or (
            self.config.paths.work_dir / manifest.job_id / "enhanced" / f"{clip.clip_id}.mp4"
        )

        run_esrgan = self._can_run_realesrgan(
            manifest, allow_fallback=allow_fallback, dry_run=dry_run
        )
        run_rife = self._can_run_rife(
            manifest,
            rife_backend=selected_rife_backend,
            allow_fallback=allow_fallback,
            dry_run=dry_run,
        )

        if not run_esrgan and not run_rife:
            clip.enhanced_path = input_path
            return EnhanceResult(
                clip_id=clip.clip_id,
                input_path=input_path,
                output_path=input_path,
                realesrgan_ran=False,
                rife_ran=False,
                rife_backend=None,
                commands=[],
            )

        commands: list[list[str]] = []
        if dry_run:
            if run_esrgan:
                commands.append(
                    self.build_realesrgan_command(
                        Path("<tmp_frames_in>"),
                        Path("<tmp_frames_up>"),
                        model_name=esrgan_model,
                        scale=esrgan_scale,
                    )
                )
            if run_rife:
                if selected_rife_backend == "ncnn_vulkan":
                    commands.append(
                        self.build_rife_ncnn_command(
                            Path("<tmp_frames_rife_in>"),
                            Path("<tmp_frames_rife_out>"),
                            model_name=rife_model,
                        )
                    )
                else:
                    commands.append(
                        self.build_practical_rife_command(
                            input_path,
                            final_output,
                            target_fps=target_fps,
                        )
                    )
            clip.enhanced_path = final_output
            logger.info("[Stage 5] Dry-run enhance commands for '%s': %s", clip.clip_id, commands)
            return EnhanceResult(
                clip_id=clip.clip_id,
                input_path=input_path,
                output_path=final_output,
                realesrgan_ran=run_esrgan,
                rife_ran=run_rife,
                rife_backend=selected_rife_backend if run_rife else None,
                commands=commands,
            )

        if not input_path.is_file():
            raise FileNotFoundError(f"Rendered clip not found for enhancement: '{input_path}'")

        resolved_source_fps = (
            float(source_fps)
            if (source_fps is not None and source_fps > 0.0)
            else self.probe_clip_fps(input_path, fallback_fps=30.0)
        )

        final_output.parent.mkdir(parents=True, exist_ok=True)
        current_video = input_path

        with tempfile.TemporaryDirectory(prefix=f"omniclips_{clip.clip_id}_") as tmp:
            tmp_dir = Path(tmp)

            if run_esrgan:
                ffmpeg_bin = self._resolve_ffmpeg()
                in_frames = tmp_dir / "esrgan_in"
                up_frames = tmp_dir / "esrgan_out"
                in_frames.mkdir(parents=True, exist_ok=True)
                up_frames.mkdir(parents=True, exist_ok=True)

                esrgan_target = (tmp_dir / "upscaled.mp4") if run_rife else final_output
                ext_cmd = self.build_extract_frames_command(
                    current_video, in_frames, ffmpeg_bin=ffmpeg_bin
                )
                up_cmd = self.build_realesrgan_command(
                    in_frames,
                    up_frames,
                    model_name=esrgan_model,
                    scale=esrgan_scale,
                )
                mux_cmd = self.build_reassemble_video_command(
                    up_frames,
                    current_video,
                    esrgan_target,
                    fps=resolved_source_fps,
                    scale_wh=(1080, 1920),
                    ffmpeg_bin=ffmpeg_bin,
                )
                commands.extend([ext_cmd, up_cmd, mux_cmd])
                self._run_subprocess(ext_cmd, "ffmpeg extract frames")
                self._run_subprocess(up_cmd, "realesrgan-ncnn-vulkan")
                self._run_subprocess(mux_cmd, "ffmpeg reassemble upscaled")
                current_video = esrgan_target

            if run_rife:
                if selected_rife_backend == "ncnn_vulkan":
                    ffmpeg_bin = self._resolve_ffmpeg()
                    rife_in = tmp_dir / "rife_in"
                    rife_out = tmp_dir / "rife_out"
                    rife_in.mkdir(parents=True, exist_ok=True)
                    rife_out.mkdir(parents=True, exist_ok=True)

                    ext_cmd = self.build_extract_frames_command(
                        current_video, rife_in, ffmpeg_bin=ffmpeg_bin
                    )
                    rife_cmd = self.build_rife_ncnn_command(
                        rife_in, rife_out, model_name=rife_model
                    )
                    rife_out_fps = (
                        round(resolved_source_fps * 2.0, 3)
                        if resolved_source_fps > 0.0
                        else float(target_fps)
                    )
                    mux_cmd = self.build_reassemble_video_command(
                        rife_out,
                        current_video,
                        final_output,
                        fps=rife_out_fps,
                        ffmpeg_bin=ffmpeg_bin,
                    )
                    commands.extend([ext_cmd, rife_cmd, mux_cmd])
                    self._run_subprocess(ext_cmd, "ffmpeg extract frames for RIFE")
                    self._run_subprocess(rife_cmd, "rife-ncnn-vulkan")
                    self._run_subprocess(mux_cmd, "ffmpeg reassemble 60fps")
                else:
                    practical_dir = self.config.vendor_repos.practical_rife
                    rife_cmd = self.build_practical_rife_command(
                        current_video,
                        final_output,
                        target_fps=target_fps,
                    )
                    commands.append(rife_cmd)
                    self._run_subprocess(
                        rife_cmd,
                        "Practical-RIFE",
                        cwd=str(practical_dir) if practical_dir.is_dir() else None,
                    )

        clip.enhanced_path = final_output
        logger.info(
            "[Stage 5] Enhanced clip '%s' (realesrgan=%s, rife=%s) -> '%s'",
            clip.clip_id,
            run_esrgan,
            run_rife,
            final_output,
        )
        return EnhanceResult(
            clip_id=clip.clip_id,
            input_path=input_path,
            output_path=final_output,
            realesrgan_ran=run_esrgan,
            rife_ran=run_rife,
            rife_backend=selected_rife_backend if run_rife else None,
            commands=commands,
        )

    def enhance_manifest(
        self,
        manifest: JobManifest,
        *,
        rife_backend: RifeBackend | None = None,
        allow_fallback: bool = True,
        dry_run: bool = False,
    ) -> list[EnhanceResult]:
        """Run optional Stage 5 enhancement across all rendered clips in `manifest`."""
        selected_rife_backend = rife_backend or self.config.integrations.rife_backend
        if not manifest.clips:
            self._can_run_realesrgan(manifest, allow_fallback=allow_fallback, dry_run=dry_run)
            self._can_run_rife(
                manifest,
                rife_backend=selected_rife_backend,
                allow_fallback=allow_fallback,
                dry_run=dry_run,
            )
            return []

        results: list[EnhanceResult] = []
        for clip in manifest.clips:
            if clip.rendered_path is None:
                continue
            results.append(
                self.enhance_clip(
                    clip,
                    manifest,
                    rife_backend=selected_rife_backend,
                    allow_fallback=allow_fallback,
                    dry_run=dry_run,
                )
            )
        return results


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 5 AI video enhancement."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 5 AI video enhancer")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--manifest", type=Path, required=True, help="JobManifest JSON file")
    parser.add_argument("--upscale", action="store_true", help="Enable Real-ESRGAN upscaling")
    parser.add_argument("--fps60", action="store_true", help="Enable RIFE 60fps interpolation")
    parser.add_argument(
        "--rife-backend",
        choices=("ncnn_vulkan", "practical_rife"),
        help="Override RIFE backend",
    )
    parser.add_argument("--esrgan-model", type=str, default="realesrgan-x4plus", help="Real-ESRGAN model")
    parser.add_argument("--rife-model", type=str, default="rife-v4.25", help="rife-ncnn-vulkan model")
    parser.add_argument("--scale", type=int, default=2, help="Real-ESRGAN scale factor")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for standalone Stage 5 AI enhancement."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from orchestrator import load_config

    config = load_config(args.config)
    if args.upscale:
        config.pipeline.enable_realesrgan = True
    if args.fps60:
        config.pipeline.enable_rife = True
    if args.rife_backend:
        config.integrations.rife_backend = args.rife_backend

    manifest = JobManifest.load(args.manifest)
    enhancer = VideoEnhancer(config)
    results = []
    for clip in manifest.clips:
        if clip.rendered_path is None:
            continue
        results.append(
            enhancer.enhance_clip(
                clip,
                manifest,
                esrgan_model=args.esrgan_model,
                esrgan_scale=args.scale,
                rife_backend=args.rife_backend,
                rife_model=args.rife_model,
                dry_run=args.dry_run,
            )
        )

    if not args.dry_run:
        manifest.save(args.manifest)
    logger.info("Stage 5 enhancement completed for %d clip(s).", len(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
