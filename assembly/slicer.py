"""Stage 4 stream inspection and fast keyframe-aligned segment slicing via PyAV."""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from pydantic import Field, model_validator

from schemas import AppConfig, JobManifest, StrictBaseModel

logger = logging.getLogger("omniclips.assembly.slicer")


class MediaMetadata(StrictBaseModel):
    """Container and stream metadata inspected via PyAV."""

    path: Path
    duration_sec: float = Field(..., ge=0.0)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fps: float = Field(..., gt=0.0)
    video_codec: str | None = None
    audio_codec: str | None = None
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    video_time_base: str | None = None
    start_time_sec: float = 0.0
    audio_start_time_sec: float | None = None
    has_b_frames: bool = False
    is_vfr: bool = False
    r_frame_rate: float | None = Field(default=None, gt=0.0)


class SliceResult(StrictBaseModel):
    """Metadata produced by a keyframe-aligned PyAV segment extraction."""

    clip_id: str = Field(..., min_length=1)
    source_path: Path
    output_path: Path
    requested_start_sec: float = Field(..., ge=0.0)
    requested_end_sec: float = Field(..., gt=0.0)
    actual_start_sec: float = Field(..., ge=0.0)
    actual_end_sec: float = Field(..., ge=0.0)
    trim_lead_sec: float = Field(..., ge=0.0)
    packets_muxed: int = Field(..., ge=0)
    lead_error_sec: float = 0.0
    container_start_sec: float = 0.0
    audio_start_offset_sec: float = 0.0

    @model_validator(mode="after")
    def _validate_bounds(self) -> "SliceResult":
        if self.requested_end_sec <= self.requested_start_sec:
            raise ValueError(
                f"requested_end_sec ({self.requested_end_sec}) must exceed requested_start_sec ({self.requested_start_sec})"
            )
        return self


class VideoSlicer:
    """Uses PyAV (`av`) for stream inspection and keyframe-aligned remux slicing."""

    def __init__(self, config: AppConfig, *, av_module: Any = None) -> None:
        self.config = config
        self._av = av_module

    def _load_av(self) -> Any:
        if self._av is not None:
            return self._av
        try:
            import av
        except ImportError as exc:
            raise ImportError(
                "PyAV ('av') is required for VideoSlicer. Install it with: pip install av"
            ) from exc
        return av

    @staticmethod
    def _add_output_stream(output_container: Any, in_stream: Any) -> Any:
        if hasattr(output_container, "add_stream_from_template"):
            try:
                return output_container.add_stream_from_template(in_stream, opaque=True)
            except TypeError:
                return output_container.add_stream_from_template(in_stream)
        return output_container.add_stream(template=in_stream)

    @staticmethod
    def _stream_start_sec(stream: Any, default: float = 0.0) -> float:
        st = getattr(stream, "start_time", None)
        tb = getattr(stream, "time_base", None)
        if st is not None and tb is not None:
            return float(st * float(tb))
        return default

    def inspect_media(self, media_path: Path) -> MediaMetadata:
        """Inspect container, video, and audio stream properties with PyAV."""
        if not media_path.is_file():
            raise FileNotFoundError(f"Media file not found: '{media_path}'")

        av = self._load_av()
        with av.open(str(media_path)) as container:
            if not container.streams.video:
                raise RuntimeError(f"No video stream found in '{media_path}'")
            video_stream = container.streams.video[0]
            audio_stream = container.streams.audio[0] if container.streams.audio else None

            avg_rate = getattr(video_stream, "average_rate", None)
            base_rate = getattr(video_stream, "base_rate", None)
            fps_val = avg_rate or base_rate
            fps = float(fps_val) if fps_val else 30.0
            r_frame_rate = round(float(base_rate), 3) if (base_rate and float(base_rate) > 0.0) else None
            is_vfr = bool(
                avg_rate
                and base_rate
                and float(base_rate) > 0.0
                and abs(float(avg_rate) - float(base_rate)) / float(base_rate) > 0.01
            )

            raw_duration = getattr(container, "duration", None)
            if raw_duration is not None and raw_duration > 0:
                duration_sec = float(raw_duration / av.time_base)
            elif getattr(video_stream, "duration", None) and getattr(video_stream, "time_base", None):
                duration_sec = float(video_stream.duration * float(video_stream.time_base))
            else:
                duration_sec = 0.0

            raw_container_start = getattr(container, "start_time", None)
            container_start = (
                float(raw_container_start / av.time_base)
                if raw_container_start is not None
                else 0.0
            )
            video_start = self._stream_start_sec(video_stream, default=container_start)
            start_time_sec = round(
                container_start if raw_container_start is not None else video_start,
                6,
            )
            audio_start_time_sec = (
                round(self._stream_start_sec(audio_stream, default=container_start), 6)
                if audio_stream is not None
                else None
            )

            video_cc = getattr(video_stream, "codec_context", None)
            audio_cc = getattr(audio_stream, "codec_context", None) if audio_stream else None
            has_b_frames = bool(
                getattr(video_cc, "has_b_frames", 0) or getattr(video_stream, "has_b_frames", 0)
            )

            return MediaMetadata(
                path=media_path,
                duration_sec=round(max(0.0, duration_sec), 3),
                width=max(2, int(video_stream.width)),
                height=max(2, int(video_stream.height)),
                fps=round(fps, 3),
                video_codec=getattr(video_cc, "name", None),
                audio_codec=getattr(audio_cc, "name", None),
                audio_sample_rate=getattr(audio_stream, "rate", None) if audio_stream else None,
                audio_channels=getattr(audio_stream, "channels", None) if audio_stream else None,
                video_time_base=str(video_stream.time_base) if getattr(video_stream, "time_base", None) else None,
                start_time_sec=start_time_sec,
                audio_start_time_sec=audio_start_time_sec,
                has_b_frames=has_b_frames,
                is_vfr=is_vfr,
                r_frame_rate=r_frame_rate,
            )

    def slice_segment(
        self,
        source_path: Path,
        output_path: Path,
        start_sec: float,
        end_sec: float,
        *,
        clip_id: str = "segment",
        tail_pad_sec: float | None = None,
    ) -> SliceResult:
        """Extract a keyframe-aligned remuxed segment preserving B-frame DTS/CTTS and audio sync."""
        if end_sec <= start_sec:
            raise ValueError(f"end_sec ({end_sec}) must exceed start_sec ({start_sec})")
        if not source_path.is_file():
            raise FileNotFoundError(f"Source video not found for slicing: '{source_path}'")

        resolved_tail_pad = (
            tail_pad_sec
            if tail_pad_sec is not None
            else self.config.assembly.slicing.raw_slice_tail_pad_sec
        )

        av = self._load_av()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        actual_abs_start_sec: float | None = None
        actual_abs_end_sec = 0.0
        container_start_sec = 0.0
        first_audio_abs_sec: float | None = None
        packets_muxed = 0

        with av.open(str(source_path)) as in_container:
            if not in_container.streams.video:
                raise RuntimeError(f"No video stream found in '{source_path}'")

            raw_container_start = getattr(in_container, "start_time", None)
            container_start_sec = (
                float(raw_container_start / av.time_base)
                if raw_container_start is not None
                else 0.0
            )
            abs_start_sec = container_start_sec + max(0.0, start_sec)
            abs_end_sec = container_start_sec + end_sec
            stop_sec = abs_end_sec + max(0.0, resolved_tail_pad)

            video_stream = in_container.streams.video[0]
            has_audio = bool(in_container.streams.audio)
            selected_streams = [video_stream]
            if has_audio:
                selected_streams.append(in_container.streams.audio[0])

            with av.open(str(output_path), mode="w") as out_container:
                stream_map = {
                    in_stream.index: self._add_output_stream(out_container, in_stream)
                    for in_stream in selected_streams
                }

                seek_target = int(round(abs_start_sec * av.time_base))
                in_container.seek(seek_target, backward=True, any_frame=False)

                keyframe_pts: int | None = None
                rebase_origin_sec = abs_start_sec
                video_offset_ticks = 0
                last_dts: dict[int, int] = {}
                video_done = False
                audio_done = not has_audio

                pending_audio: list[Any] = []
                for packet in in_container.demux(*selected_streams):
                    if getattr(packet, "size", 1) == 0:
                        continue

                    in_stream = packet.stream
                    tb = float(in_stream.time_base)
                    pkt_ticks = packet.pts if packet.pts is not None else packet.dts
                    pkt_sec = (pkt_ticks * tb) if pkt_ticks is not None else None

                    if actual_abs_start_sec is None:
                        if in_stream.index == video_stream.index and getattr(packet, "is_keyframe", False):
                            keyframe_pts = packet.pts if packet.pts is not None else packet.dts
                            keyframe_dts = packet.dts if packet.dts is not None else keyframe_pts
                            actual_abs_start_sec = (
                                (keyframe_pts * tb) if keyframe_pts is not None else abs_start_sec
                            )
                            rebase_origin_sec = (
                                (keyframe_dts * tb)
                                if (
                                    keyframe_dts is not None
                                    and (keyframe_pts is None or keyframe_dts <= keyframe_pts)
                                )
                                else actual_abs_start_sec
                            )
                            video_offset_ticks = (
                                keyframe_dts
                                if keyframe_dts is not None
                                else int(round(rebase_origin_sec / tb))
                            )
                            actual_abs_end_sec = actual_abs_start_sec
                        else:
                            if in_stream.index != video_stream.index and len(pending_audio) < 512:
                                pending_audio.append(packet)
                            continue

                    if pending_audio:
                        buffered = pending_audio
                        pending_audio = []
                        for apkt in buffered:
                            a_tb = float(apkt.stream.time_base)
                            a_ticks = apkt.pts if apkt.pts is not None else apkt.dts
                            a_sec = (a_ticks * a_tb) if a_ticks is not None else None
                            if a_sec is not None and a_sec < actual_abs_start_sec - 1e-6:
                                continue
                            if a_sec is not None and a_sec > stop_sec:
                                continue
                            a_off = int(round(rebase_origin_sec / a_tb))
                            n_pts = (apkt.pts - a_off) if apkt.pts is not None else None
                            n_dts = (apkt.dts - a_off) if apkt.dts is not None else None
                            if n_dts is not None:
                                prev_a = last_dts.get(apkt.stream.index)
                                if prev_a is not None and n_dts <= prev_a:
                                    continue
                                last_dts[apkt.stream.index] = n_dts
                            if n_pts is not None:
                                apkt.pts = n_pts
                            if n_dts is not None:
                                apkt.dts = n_dts
                            if first_audio_abs_sec is None and a_sec is not None:
                                first_audio_abs_sec = a_sec
                            apkt.stream = stream_map[apkt.stream.index]
                            out_container.mux(apkt)
                            packets_muxed += 1

                    is_video = in_stream.index == video_stream.index
                    if is_video:
                        dts_sec = (packet.dts * tb) if packet.dts is not None else pkt_sec
                        if dts_sec is not None and dts_sec > stop_sec:
                            video_done = True
                            if audio_done or dts_sec > stop_sec + 2.0:
                                break
                            continue
                        if video_done:
                            continue
                        if packet.pts is not None and keyframe_pts is not None and packet.pts < keyframe_pts:
                            continue
                    else:
                        if pkt_sec is not None and pkt_sec < actual_abs_start_sec - 1e-6:
                            continue
                        if pkt_sec is not None and pkt_sec > stop_sec:
                            audio_done = True
                            if video_done or pkt_sec > stop_sec + 2.0:
                                break
                            continue
                        if audio_done:
                            continue

                    offset_ticks = video_offset_ticks if is_video else int(round(rebase_origin_sec / tb))
                    new_pts = (packet.pts - offset_ticks) if packet.pts is not None else None
                    new_dts = (packet.dts - offset_ticks) if packet.dts is not None else None

                    if new_dts is not None:
                        prev_dts = last_dts.get(in_stream.index)
                        if prev_dts is not None and new_dts <= prev_dts:
                            continue
                        last_dts[in_stream.index] = new_dts

                    if new_pts is not None:
                        packet.pts = new_pts
                    if new_dts is not None:
                        packet.dts = new_dts

                    if not is_video and first_audio_abs_sec is None and pkt_sec is not None:
                        first_audio_abs_sec = pkt_sec
                    if pkt_sec is not None and pkt_sec > actual_abs_end_sec:
                        actual_abs_end_sec = pkt_sec

                    packet.stream = stream_map[in_stream.index]
                    out_container.mux(packet)
                    packets_muxed += 1

        if packets_muxed == 0:
            if output_path.is_file():
                try:
                    output_path.unlink()
                except OSError:
                    pass
            raise RuntimeError(
                f"VideoSlicer muxed 0 packets for '{clip_id}' [{start_sec:.3f}s, {end_sec:.3f}s] from '{source_path}'."
            )

        if actual_abs_start_sec is None:
            actual_abs_start_sec = abs_start_sec
            actual_abs_end_sec = abs_start_sec

        actual_start_sec = max(0.0, actual_abs_start_sec - container_start_sec)
        actual_end_sec = max(actual_start_sec, actual_abs_end_sec - container_start_sec)
        trim_lead_sec = round(max(0.0, start_sec - actual_start_sec), 3)
        lead_error_sec = round(max(0.0, actual_start_sec - start_sec), 3)
        audio_start_offset_sec = (
            round(first_audio_abs_sec - actual_abs_start_sec, 6)
            if first_audio_abs_sec is not None
            else 0.0
        )

        return SliceResult(
            clip_id=clip_id,
            source_path=source_path,
            output_path=output_path,
            requested_start_sec=start_sec,
            requested_end_sec=end_sec,
            actual_start_sec=round(actual_start_sec, 3),
            actual_end_sec=round(actual_end_sec, 3),
            trim_lead_sec=trim_lead_sec,
            packets_muxed=packets_muxed,
            lead_error_sec=lead_error_sec,
            container_start_sec=round(container_start_sec, 6),
            audio_start_offset_sec=audio_start_offset_sec,
        )

    def slice_clips(
        self,
        manifest: JobManifest,
        *,
        output_dir: Path | None = None,
    ) -> dict[str, SliceResult]:
        """Extract keyframe-aligned intermediate slices for every `ClipSpec` in `manifest`."""
        target_dir = output_dir or (self.config.paths.work_dir / manifest.job_id / "raw_slices")
        results: dict[str, SliceResult] = {}
        for clip in manifest.clips:
            out_path = target_dir / f"{clip.clip_id}_raw.mp4"
            clip_source = clip.clip_source_path or manifest.source_path
            results[clip.clip_id] = self.slice_segment(
                clip_source,
                out_path,
                clip.start_sec,
                clip.end_sec,
                clip_id=clip.clip_id,
            )
        logger.info(
            "[Stage 4] Sliced %d keyframe-aligned segment(s) into '%s'",
            len(results),
            target_dir,
        )
        return results


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 4 PyAV slicing & media inspection."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 4 PyAV video slicer")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--manifest", type=Path, help="JobManifest JSON file to slice clips from")
    parser.add_argument("--inspect", type=Path, help="Inspect media stream metadata and print JSON")
    parser.add_argument("--output-dir", type=Path, help="Override directory for sliced intermediate MP4s")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Stage 4 PyAV stream inspection and slicing."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from orchestrator import load_config

    config = load_config(args.config)
    slicer = VideoSlicer(config)

    if args.inspect:
        meta = slicer.inspect_media(args.inspect)
        print(meta.model_dump_json(indent=2))
        return 0

    if args.manifest:
        manifest = JobManifest.load(args.manifest)
        results = slicer.slice_clips(manifest, output_dir=args.output_dir)
        logger.info("Sliced %d clip(s).", len(results))
        return 0

    parser.error("Provide either --inspect or --manifest.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
