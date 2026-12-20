"""Stage 4 branding helpers: optional full-video watermark overlay & outro concatenation."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

from schemas import AppConfig, ClipSpec, CompilationSpec, OutroConfig, WatermarkConfig

logger = logging.getLogger("omniclips.assembly.branding")

IMAGE_BRANDING_EXTENSIONS = {".png", ".webp", ".jpg", ".jpeg"}
VIDEO_BRANDING_EXTENSIONS = {".mov", ".mp4", ".mkv", ".webm"}


def resolve_branding_asset_path(
    raw_path: Path | str | None,
    assets_dir: Path,
    *,
    allow_missing: bool = False,
) -> Path | None:
    """Resolve a watermark/outro asset path directly or inside `assets_dir`."""
    if raw_path is None:
        return None
    cand = Path(str(raw_path).strip()) if str(raw_path).strip() else None
    if cand is None:
        return None
    if cand.is_file():
        return cand
    in_assets = assets_dir / cand.name
    if in_assets.is_file():
        return in_assets
    if allow_missing:
        return cand
    return None


def resolve_effective_branding(
    config: AppConfig,
    *,
    clip: ClipSpec | None = None,
    compilation: CompilationSpec | None = None,
) -> tuple[WatermarkConfig, OutroConfig]:
    """Return effective `(WatermarkConfig, OutroConfig)` merging item overrides over defaults."""
    branding = config.assembly.branding
    wm = clip.watermark if (clip is not None and clip.watermark is not None) else None
    if wm is None and compilation is not None and compilation.watermark is not None:
        wm = compilation.watermark
    if wm is None:
        wm = branding.watermark
    elif wm.image_path is None and branding.watermark.image_path is not None:
        wm = wm.model_copy(update={"image_path": branding.watermark.image_path})

    outro = clip.outro if (clip is not None and clip.outro is not None) else None
    if outro is None and compilation is not None and compilation.outro is not None:
        outro = compilation.outro
    if outro is None:
        outro = branding.outro
    elif outro.video_path is None and branding.outro.video_path is not None:
        outro = outro.model_copy(update={"video_path": branding.outro.video_path})

    return wm.model_copy(), outro.model_copy()


def probe_outro_media(
    outro_path: Path,
    *,
    ffprobe_bin: str = "ffprobe",
) -> tuple[bool, float]:
    """Return `(has_audio, duration_sec)` for an outro video file."""
    if not outro_path.is_file():
        return False, 4.0

    try:
        import av

        with av.open(str(outro_path)) as container:
            has_audio = len(container.streams.audio) > 0
            dur = (
                float(container.duration) / 1_000_000.0
                if container.duration is not None
                else 0.0
            )
            if dur <= 0.05 and container.streams.video:
                vs = container.streams.video[0]
                if vs.duration is not None and vs.time_base is not None:
                    dur = float(vs.duration * vs.time_base)
            if dur > 0.05:
                return has_audio, dur
    except Exception:
        pass

    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type",
                "-of",
                "json",
                str(outro_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30.0,
            check=False,
        )
        if proc.returncode == 0:
            data = json.loads(proc.stdout or "{}")
            streams = data.get("streams") or []
            has_audio = any(s.get("codec_type") == "audio" for s in streams)
            raw_dur = (data.get("format") or {}).get("duration")
            dur = float(raw_dur) if raw_dur is not None else 4.0
            return has_audio, max(0.1, dur)
    except Exception:
        pass

    return False, 4.0


def _even_dim(val: float, minimum: int = 2) -> int:
    rounded = max(minimum, int(round(val)))
    return rounded - (rounded % 2) if rounded >= 2 else minimum


def count_ffmpeg_inputs(args: list[str] | tuple[str, ...]) -> int:
    """Count `-i <path>` input flags already emitted in an FFmpeg CLI arg list."""
    return sum(1 for tok in args if tok == "-i")


def append_branding_filters(
    main_vpad: str,
    main_apad: str | None,
    *,
    next_input_idx: int,
    watermark: WatermarkConfig,
    outro: OutroConfig,
    assets_dir: Path,
    output_width: int = 1080,
    output_height: int = 1920,
    target_fps: float = 30.0,
    sample_rate: int = 48000,
    dry_run: bool = False,
    ffprobe_bin: str = "ffprobe",
) -> tuple[list[str], list[str], str, str | None]:
    """Build FFmpeg inputs and filtergraph stages for watermark overlay & outro concat.

    Watermark is always overlaid onto `main_vpad` BEFORE concatenating the outro so the
    watermark runs across the entire main clip and disappears cleanly right before the outro.
    """
    extra_input_args: list[str] = []
    extra_filter_parts: list[str] = []
    cur_v = main_vpad
    cur_a = main_apad
    idx = int(next_input_idx)
    fps = float(target_fps) if target_fps and target_fps > 0.0 else 30.0

    wm_path = (
        resolve_branding_asset_path(
            watermark.image_path,
            assets_dir,
            allow_missing=dry_run,
        )
        if watermark.enabled
        else None
    )
    if watermark.enabled and wm_path is None:
        logger.warning(
            "[Stage 4] Watermark enabled but image not found (%s); skipping watermark overlay.",
            watermark.image_path,
        )
    elif wm_path is not None:
        wm_idx = idx
        idx += 1
        extra_input_args.extend(["-i", str(wm_path)])
        wm_w = _even_dim(output_width * float(watermark.scale))
        wm_h = _even_dim(output_height * float(watermark.scale))
        wm_alpha = max(0.0, min(1.0, float(watermark.opacity)))
        wm_ox = int(watermark.offset_x)
        wm_oy = int(watermark.offset_y)
        extra_filter_parts.append(
            f"[{wm_idx}:v]format=rgba,"
            f"scale={wm_w}:{wm_h}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"colorchannelmixer=aa={wm_alpha:.4f},setpts=PTS-STARTPTS[wm];"
            f"{cur_v}[wm]overlay=x='(W-w)/2{wm_ox:+d}':y='(H-h)/2{wm_oy:+d}':"
            f"format=auto:eof_action=repeat,format=yuv420p,setsar=1[vmain_wm]"
        )
        cur_v = "[vmain_wm]"

    outro_path = (
        resolve_branding_asset_path(
            outro.video_path,
            assets_dir,
            allow_missing=dry_run,
        )
        if outro.enabled
        else None
    )
    if outro.enabled and outro_path is None:
        logger.warning(
            "[Stage 4] Outro enabled but video not found (%s); skipping outro concatenation.",
            outro.video_path,
        )
    elif outro_path is not None:
        outro_idx = idx
        idx += 1
        extra_input_args.extend(["-i", str(outro_path)])
        outro_has_audio, outro_dur = (
            (True, 4.0)
            if dry_run
            else probe_outro_media(outro_path, ffprobe_bin=ffprobe_bin)
        )
        outro_scale = max(0.1, min(2.0, float(outro.scale)))
        outro_alpha = max(0.0, min(1.0, float(outro.opacity)))

        extra_filter_parts.append(
            f"{cur_v}setpts=PTS-STARTPTS,fps={fps:g},format=yuv420p,setsar=1[vmain_cat]"
        )
        if abs(outro_scale - 1.0) < 1e-3 and outro_alpha >= 0.999:
            extra_filter_parts.append(
                f"[{outro_idx}:v]setpts=PTS-STARTPTS,fps={fps:g},"
                f"scale={output_width}:{output_height}:force_original_aspect_ratio=decrease,"
                f"pad={output_width}:{output_height}:(ow-iw)/2:(oh-ih)/2:black,"
                f"setsar=1,format=yuv420p[voutro]"
            )
        else:
            ow = _even_dim(output_width * outro_scale)
            oh = _even_dim(output_height * outro_scale)
            extra_filter_parts.append(
                f"color=c=black:s={output_width}x{output_height}:r={fps:g}[outro_bg];"
                f"[{outro_idx}:v]setpts=PTS-STARTPTS,fps={fps:g},"
                f"scale={ow}:{oh}:force_original_aspect_ratio=decrease:flags=lanczos,"
                f"format=rgba,colorchannelmixer=aa={outro_alpha:.4f}[outro_fg];"
                f"[outro_bg][outro_fg]overlay=x='(W-w)/2':y='(H-h)/2':shortest=1,"
                f"setsar=1,format=yuv420p,setpts=PTS-STARTPTS[voutro]"
            )

        if cur_a is not None:
            extra_filter_parts.append(
                f"{cur_a}aresample={sample_rate},"
                f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo,"
                f"asetpts=PTS-STARTPTS[amain_cat]"
            )
            if outro_has_audio:
                extra_filter_parts.append(
                    f"[{outro_idx}:a]asetpts=PTS-STARTPTS,aresample={sample_rate},"
                    f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo[aoutro]"
                )
            else:
                extra_filter_parts.append(
                    f"anullsrc=r={sample_rate}:cl=stereo,atrim=duration={outro_dur:.3f},"
                    f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo,"
                    f"asetpts=PTS-STARTPTS[aoutro]"
                )
            extra_filter_parts.append(
                "[vmain_cat][amain_cat][voutro][aoutro]concat=n=2:v=1:a=1[vout_brand][aout_brand]"
            )
            cur_v = "[vout_brand]"
            cur_a = "[aout_brand]"
        else:
            extra_filter_parts.append("[vmain_cat][voutro]concat=n=2:v=1:a=0[vout_brand]")
            cur_v = "[vout_brand]"

    return extra_input_args, extra_filter_parts, cur_v, cur_a
