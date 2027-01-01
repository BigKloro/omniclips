"""Sequential 5-stage pipeline orchestrator skeleton for OmniClips Studio."""

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import parse_qs, urlparse

import yaml

from ingest.ytdlp_fetcher import ingest_multi_source_audio_pass1
from schemas import (
    AppConfig,
    ClipMode,
    ClipSpec,
    CompilationSegment,
    CompilationSpec,
    CropMode,
    DownloadedSection,
    EditSegment,
    IngestStats,
    JobManifest,
    JobStatus,
    SourceAsset,
    StageName,
    StoryCondenseMode,
    SupercutSortOrder,
    TranscriptDocument,
    TranscriptSegment,
    VodMetadata,
    WordTimestamp,
)

logger = logging.getLogger("omniclips.orchestrator")


def load_config(config_path: Path = Path("config.yaml")) -> AppConfig:
    """Load `config.yaml` and validate it against `AppConfig`."""
    raw_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Configuration file '{config_path}' must contain a YAML mapping at root.")
    return AppConfig.model_validate(raw_data)


def _compute_bandwidth_saved_pct(
    total_downloaded_bytes: int,
    estimated_full_vod_bytes: int | None,
) -> float | None:
    if estimated_full_vod_bytes is None or estimated_full_vod_bytes <= 0:
        return None
    return round((1.0 - (total_downloaded_bytes / float(estimated_full_vod_bytes))) * 100.0, 2)


def _decode_audio_mono_float32(
    media_path: Path,
    *,
    sample_rate: int = 8000,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
) -> Any:
    """Decode mono float32 PCM samples from `[start_sec, start_sec + duration_sec]` via PyAV + NumPy."""
    if not media_path.is_file():
        return None
    try:
        import av
        import numpy as np
    except ImportError:
        return None

    t_start = max(0.0, float(start_sec))
    t_end = (t_start + float(duration_sec)) if duration_sec is not None else None
    chunks: list[Any] = []
    cursor_sec = 0.0

    try:
        with av.open(str(media_path)) as container:
            if not container.streams.audio:
                return None
            audio_stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=sample_rate)

            if t_start > 0.0 and audio_stream.time_base is not None:
                try:
                    seek_pts = int(round(t_start / float(audio_stream.time_base)))
                    container.seek(max(0, seek_pts), stream=audio_stream, backward=True)
                except Exception:
                    pass

            def _consume_resampled(rf_list: Any) -> bool:
                nonlocal cursor_sec
                if not isinstance(rf_list, (list, tuple)):
                    rf_list = [rf_list] if rf_list is not None else []
                for rf in rf_list:
                    samples = np.asarray(rf.to_ndarray(), dtype=np.float32).reshape(-1)
                    if samples.size == 0:
                        continue
                    rf_dur = float(samples.size) / float(sample_rate)
                    if rf.pts is not None and rf.time_base is not None:
                        rf_t = float(rf.pts * rf.time_base)
                    elif rf.pts is not None and audio_stream.time_base is not None:
                        rf_t = float(rf.pts * audio_stream.time_base)
                    else:
                        rf_t = cursor_sec
                    cursor_sec = max(cursor_sec + rf_dur, rf_t + rf_dur)

                    if rf_t + rf_dur <= t_start:
                        continue
                    if rf_t < t_start:
                        skip_n = int(round((t_start - rf_t) * sample_rate))
                        if skip_n >= samples.size:
                            continue
                        samples = samples[skip_n:]
                        eff_t = t_start
                    else:
                        eff_t = rf_t

                    if t_end is not None and eff_t >= t_end:
                        return False
                    if t_end is not None and (eff_t + (samples.size / float(sample_rate))) > t_end:
                        keep_n = max(0, int(round((t_end - eff_t) * sample_rate)))
                        if keep_n > 0:
                            chunks.append(samples[:keep_n])
                        return False
                    chunks.append(samples)
                return True

            keep_going = True
            for frame in container.decode(audio_stream):
                keep_going = _consume_resampled(resampler.resample(frame))
                if not keep_going:
                    break
            if keep_going:
                _consume_resampled(resampler.resample(None))
    except Exception as exc:
        logger.debug("[Stage 3] Failed decoding PCM window from '%s': %s", media_path, exc)
        return None

    if not chunks:
        return None
    return np.concatenate(chunks)


def estimate_section_audio_offset(
    pass1_audio_path: Path,
    section_media_path: Path,
    nominal_offset_sec: float,
    *,
    search_margin_sec: float = 2.0,
    sample_rate: int = 8000,
    max_compare_sec: float = 12.0,
) -> float:
    """Estimate exact VOD offset (seconds) of a downloaded section via FFT audio cross-correlation.

    Corrects small keyframe-cut drift (0.1-0.5s) from ``yt-dlp --download-sections`` when
    ``retranscribe_sections`` is False. Falls back to ``nominal_offset_sec`` on short, silent,
    or low-confidence inputs.
    """
    fallback = round(max(0.0, float(nominal_offset_sec)), 4)
    try:
        import numpy as np
    except ImportError:
        return fallback

    sec_sig = _decode_audio_mono_float32(
        section_media_path,
        sample_rate=sample_rate,
        start_sec=0.0,
        duration_sec=max_compare_sec,
    )
    if sec_sig is None or sec_sig.size < int(0.25 * sample_rate):
        return fallback

    sec_dur = float(sec_sig.size) / float(sample_rate)
    win_start = max(0.0, fallback - float(search_margin_sec))
    win_dur = (fallback - win_start) + sec_dur + float(search_margin_sec)
    ref_sig = _decode_audio_mono_float32(
        pass1_audio_path,
        sample_rate=sample_rate,
        start_sec=win_start,
        duration_sec=win_dur,
    )
    if ref_sig is None or ref_sig.size < sec_sig.size:
        return fallback

    sec_zero = sec_sig.astype(np.float64) - float(np.mean(sec_sig))
    ref_zero = ref_sig.astype(np.float64) - float(np.mean(ref_sig))
    if float(np.std(sec_zero)) < 1e-6 or float(np.std(ref_zero)) < 1e-6:
        return fallback

    n_fft = 1 << int(math.ceil(math.log2(max(2, ref_zero.size + sec_zero.size - 1))))
    corr = np.fft.irfft(
        np.fft.rfft(ref_zero, n=n_fft) * np.conj(np.fft.rfft(sec_zero, n=n_fft)),
        n=n_fft,
    )
    valid_len = ref_zero.size - sec_zero.size + 1
    if valid_len <= 0:
        return fallback
    corr_valid = corr[:valid_len]
    best_lag = int(np.argmax(corr_valid))

    ref_slice = ref_zero[best_lag : best_lag + sec_zero.size]
    denom = float(np.sqrt(np.sum(ref_slice * ref_slice) * np.sum(sec_zero * sec_zero)))
    norm_corr = (float(corr_valid[best_lag]) / denom) if denom > 1e-9 else 0.0
    if norm_corr < 0.15:
        return fallback

    measured = win_start + (best_lag / float(sample_rate))
    lo_bound = max(0.0, fallback - float(search_margin_sec))
    hi_bound = fallback + float(search_margin_sec)
    return round(max(lo_bound, min(hi_bound, measured)), 4)


def rebase_transcript_for_section(
    transcript: TranscriptDocument,
    *,
    section_offset_sec: float,
    section_duration_sec: float | None = None,
    section_audio_path: Path | None = None,
) -> TranscriptDocument:
    """Slice and shift a VOD-global ``TranscriptDocument`` into section-local ``0.0s`` coordinates."""
    win_start = max(0.0, float(section_offset_sec))
    win_end = (win_start + float(section_duration_sec)) if section_duration_sec is not None else float("inf")
    target_audio = section_audio_path or transcript.audio_path

    def _shift_word(word: WordTimestamp) -> WordTimestamp | None:
        if word.end <= win_start or word.start >= win_end:
            return None
        ws = round(max(0.0, word.start - win_start), 3)
        raw_we = word.end - win_start
        if section_duration_sec is not None:
            raw_we = min(float(section_duration_sec), raw_we)
        we = round(max(ws, raw_we), 3)
        return word.model_copy(update={"start": ws, "end": we})

    if transcript.segments:
        shifted_segments: list[TranscriptSegment] = []
        for seg in transcript.segments:
            if seg.end <= win_start or seg.start >= win_end:
                continue
            shifted_words = [sw for w in seg.words if (sw := _shift_word(w)) is not None]
            ss = round(max(0.0, seg.start - win_start), 3)
            raw_se = seg.end - win_start
            if section_duration_sec is not None:
                raw_se = min(float(section_duration_sec), raw_se)
            se = round(max(ss, raw_se), 3)
            if not shifted_words and se <= ss:
                continue
            seg_text = " ".join(w.word for w in shifted_words).strip() if shifted_words else seg.text
            shifted_segments.append(
                TranscriptSegment(
                    segment_id=len(shifted_segments),
                    start=shifted_words[0].start if shifted_words else ss,
                    end=shifted_words[-1].end if shifted_words else se,
                    text=seg_text,
                    speaker=seg.speaker,
                    words=shifted_words,
                )
            )
        return TranscriptDocument.from_segments(
            backend=transcript.backend,
            audio_path=target_audio,
            segments=shifted_segments,
            language=transcript.language,
            diarized=transcript.diarized,
        )

    shifted_flat = [sw for w in transcript.words if (sw := _shift_word(w)) is not None]
    speakers = sorted({w.speaker for w in shifted_flat if w.speaker})
    return TranscriptDocument(
        backend=transcript.backend,
        audio_path=target_audio,
        language=transcript.language,
        diarized=transcript.diarized,
        speakers=speakers,
        segments=[],
        words=shifted_flat,
    )


def _merge_section_transcripts_to_global(
    section_transcripts: Sequence[tuple[DownloadedSection, TranscriptDocument]],
    *,
    audio_path: Path,
    section_offsets: dict[str, float] | None = None,
) -> TranscriptDocument | None:
    """Shift section-local transcripts by cross-correlated offset (or ``vod_start_sec``) into one global transcript."""
    if not section_transcripts:
        return None
    first_doc = section_transcripts[0][1]
    global_segments: list[TranscriptSegment] = []
    global_words: list[WordTimestamp] = []
    any_diarized = any(doc.diarized for _, doc in section_transcripts)

    for section, doc in section_transcripts:
        offset = float(
            section_offsets.get(section.section_id, section.vod_start_sec)
            if section_offsets is not None
            else section.vod_start_sec
        )
        if doc.segments:
            for seg in doc.segments:
                shifted_words = [
                    w.model_copy(
                        update={
                            "start": round(offset + w.start, 3),
                            "end": round(offset + w.end, 3),
                        }
                    )
                    for w in seg.words
                ]
                global_segments.append(
                    TranscriptSegment(
                        segment_id=len(global_segments),
                        start=round(offset + seg.start, 3),
                        end=round(offset + seg.end, 3),
                        text=seg.text,
                        speaker=seg.speaker,
                        words=shifted_words,
                    )
                )
        else:
            for w in doc.words:
                global_words.append(
                    w.model_copy(
                        update={
                            "start": round(offset + w.start, 3),
                            "end": round(offset + w.end, 3),
                        }
                    )
                )

    if global_segments:
        global_segments.sort(key=lambda s: (s.start, s.end))
        reindexed = [
            seg.model_copy(update={"segment_id": idx}) for idx, seg in enumerate(global_segments)
        ]
        return TranscriptDocument.from_segments(
            backend=first_doc.backend,
            audio_path=audio_path,
            segments=reindexed,
            language=first_doc.language,
            diarized=any_diarized,
        )

    global_words.sort(key=lambda w: (w.start, w.end))
    speakers = sorted({w.speaker for w in global_words if w.speaker})
    return TranscriptDocument(
        backend=first_doc.backend,
        audio_path=audio_path,
        language=first_doc.language,
        diarized=any_diarized,
        speakers=speakers,
        segments=[],
        words=global_words,
    )


def _slice_wav_segment(
    ffmpeg_bin: str,
    source_wav: Path,
    output_wav: Path,
    *,
    start_sec: float,
    duration_sec: float | None,
) -> Path | None:
    """Slice a section-aligned WAV segment from a Pass 1 stem via FFmpeg."""
    if not source_wav.is_file():
        return None
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin, "-y", "-ss", f"{max(0.0, start_sec):.3f}", "-i", str(source_wav)]
    if duration_sec is not None and duration_sec > 0.0:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.extend(["-acodec", "pcm_s16le", str(output_wav)])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0 or not output_wav.is_file():
        return None
    return output_wav


class OmniClipsOrchestrator:
    """Coordinates Stage 1..5 entrypoints with graceful fallback for optional subprocesses."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._active_cookies_path: Path | None = None
        self._active_ignore_archive: bool = False

    def _job_work_dir(self, manifest: JobManifest) -> Path:
        return self.config.paths.work_dir / manifest.job_id

    def _job_exports_dir(self, manifest: JobManifest) -> Path:
        return self.config.paths.exports_dir / manifest.job_id

    @staticmethod
    def _per_clip_transcript_path(job_work: Path, clip_id: str) -> Path:
        return job_work / "transcripts" / f"{clip_id}.json"

    def _save_vod_metadata(self, job_work: Path, meta: VodMetadata) -> Path:
        target = job_work / "vod_metadata.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        return target

    @staticmethod
    def _load_vod_metadata(job_work: Path) -> VodMetadata | None:
        meta_path = job_work / "vod_metadata.json"
        if not meta_path.is_file():
            return None
        try:
            return VodMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("[Stage 3] Failed reading vod_metadata.json: %s", exc)
            return None

    @staticmethod
    def _load_source_vod_metadata(job_work: Path, source_id: str) -> VodMetadata | None:
        meta_path = job_work / "sources" / source_id / "vod_metadata.json"
        if not meta_path.is_file():
            return None
        try:
            return VodMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("[Stage 3] Failed reading source vod_metadata.json (%s): %s", source_id, exc)
            return None

    @staticmethod
    def _clean_stale_job_work(job_work: Path) -> None:
        """Remove cached sections, transcripts, and clips when a job_id is reused for a different VOD."""
        if not job_work.is_dir():
            return
        for subdir_name in (
            "sections",
            "transcripts",
            "captions",
            "clips",
            "raw_slices",
            "pass1_stems",
            "stems",
            "sources",
            "enhanced",
        ):
            subdir = job_work / subdir_name
            if subdir.is_dir():
                shutil.rmtree(subdir, ignore_errors=True)
        for stale_file in (
            "manifest.json",
            "transcript.json",
            "transcript.whisper_stable_raw.json",
            "transcript.whisper_cpp_raw.json",
            "pass1_transcript.json",
            "pass1_transcript.whisper_stable_raw.json",
            "pass1_transcript.whisper_cpp_raw.json",
            "tracking.json",
            "asr_input_16k.wav",
            "diarization_turns.json",
            "diarization_input_16k.wav",
        ):
            target = job_work / stale_file
            if target.is_file():
                target.unlink(missing_ok=True)
        for audio_file in job_work.glob("pass1_audio.*"):
            if audio_file.is_file():
                audio_file.unlink(missing_ok=True)

    @staticmethod
    def _section_dir(job_work: Path, section_id: str) -> Path:
        return job_work / "sections" / section_id

    def _save_section_state(
        self,
        job_work: Path,
        section_id: str,
        *,
        vocals_path: Path | None,
        accompaniment_path: Path | None,
    ) -> None:
        sec_dir = self._section_dir(job_work, section_id)
        sec_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocals_path": str(vocals_path) if vocals_path is not None else None,
            "accompaniment_path": str(accompaniment_path) if accompaniment_path is not None else None,
        }
        (sec_dir / "section_state.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_section_state(self, job_work: Path, section_id: str) -> tuple[Path | None, Path | None]:
        state_path = self._section_dir(job_work, section_id) / "section_state.json"
        if not state_path.is_file():
            return None, None
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            v = Path(raw["vocals_path"]) if raw.get("vocals_path") else None
            a = Path(raw["accompaniment_path"]) if raw.get("accompaniment_path") else None
            return v, a
        except Exception:
            return None, None

    @staticmethod
    def _record_stage(manifest: JobManifest, stage: StageName) -> None:
        if stage not in manifest.completed_stages:
            manifest.completed_stages.append(stage)

    @staticmethod
    def _record_skipped(manifest: JobManifest, entry: str) -> None:
        if entry not in manifest.skipped_modules:
            manifest.skipped_modules.append(entry)

    @staticmethod
    def _apply_clip_overrides(
        manifest: JobManifest,
        *,
        hook_text: str | None = None,
        crop_mode: CropMode | None = None,
    ) -> None:
        clean_hook = hook_text.strip() if hook_text and hook_text.strip() else None
        if clean_hook is None and crop_mode is None:
            return
        for clip in manifest.clips:
            if clean_hook is not None:
                clip.hook_text = clean_hook
            if crop_mode is not None:
                clip.crop_mode = crop_mode

    @staticmethod
    def _executable_exists(executable: Path | str) -> bool:
        from audio.stem_cleaner import resolve_executable_path

        return resolve_executable_path(executable) is not None

    @staticmethod
    def _module_installed(module_name: str) -> bool:
        parts = module_name.split(".")
        for idx in range(1, len(parts) + 1):
            if importlib.util.find_spec(".".join(parts[:idx])) is None:
                return False
        return True

    def _can_run_optional_module(
        self,
        enabled: bool,
        module_name: str,
        executable: Path | str | None,
        manifest: JobManifest,
        fallback_reason: str,
    ) -> bool:
        """Gate optional GPU/CLI subprocesses and record graceful fallback if disabled or absent."""
        if not enabled:
            logger.info("[SKIP] %s disabled in config (%s)", module_name, fallback_reason)
            self._record_skipped(manifest, module_name)
            return False

        if executable is not None and not self._executable_exists(executable):
            logger.warning(
                "[FALLBACK] %s enabled but executable '%s' not found; %s",
                module_name,
                executable,
                fallback_reason,
            )
            self._record_skipped(manifest, f"{module_name}:missing_executable")
            return False

        return True

    def _run_single_pass_ingest(
        self,
        manifest: JobManifest,
        *,
        source_url: str,
        live_from_start: bool = False,
        cookies_path: Path | None = None,
        use_archive: bool = True,
        estimated_full_vod_bytes: int | None = None,
    ) -> JobManifest:
        """Execute legacy single-pass `yt-dlp` download and populate telemetry."""
        from ingest.ytdlp_fetcher import DuplicateDownloadError, YtdlpFetcher

        fetcher = YtdlpFetcher(self.config)
        result = fetcher.fetch(
            source_url,
            live_from_start=live_from_start,
            cookies_path=cookies_path,
            use_archive=use_archive,
        )
        if result.output_path is not None:
            manifest.source_path = result.output_path
        elif result.skipped_duplicate:
            raise DuplicateDownloadError(
                f"URL '{source_url}' (video_id={result.video_id}) already recorded in archive "
                f"'{result.archive_path}' and no local video file was found."
            )

        manifest.ingest_mode = "single_pass"
        manifest.heatmap_used = False
        manifest.downloaded_sections = []
        downloaded_bytes = (
            manifest.source_path.stat().st_size if manifest.source_path.is_file() else 0
        )
        manifest.ingest_stats = IngestStats(
            resolved_mode="single_pass",
            pass1_bytes=downloaded_bytes,
            pass2_bytes=0,
            total_downloaded_bytes=downloaded_bytes,
            estimated_full_vod_bytes=estimated_full_vod_bytes,
            bandwidth_saved_pct=0.0 if downloaded_bytes > 0 else None,
            sections_downloaded=0,
        )
        logger.info(
            "[Stage 1] Ingested '%s' -> '%s' (duplicate=%s, mode=single_pass)",
            source_url,
            manifest.source_path,
            result.skipped_duplicate,
        )
        return manifest

    def stage_1_ingest(
        self,
        manifest: JobManifest,
        *,
        source_url: str | None = None,
        source_urls: Sequence[str] | None = None,
        discover_topic: str | None = None,
        discover_top: int = 4,
        live_from_start: bool = False,
        cookies_path: Path | None = None,
        ignore_archive: bool = False,
        dry_run: bool = False,
        range_spec: str | None = None,
        topic_prompt: str | None = None,
    ) -> JobManifest:
        """Stage 1: Hybrid Two-Pass / Single-Pass Ingestion (`yt-dlp`, Multi-Source & OBS WebSocket)."""
        self._active_cookies_path = cookies_path
        self._active_ignore_archive = ignore_archive

        explicit_urls = [u.strip() for u in (source_urls or []) if u and u.strip()]
        cand_by_url: dict[str, Any] = {}
        if discover_topic and discover_topic.strip() and not explicit_urls:
            disc_query = discover_topic.strip()
            if dry_run:
                logger.info(
                    "[Stage 1] Dry-run DiscoveryRadar thematic search: query=%r, top=%d",
                    disc_query,
                    discover_top,
                )
                self._record_stage(manifest, StageName.INGEST)
                return manifest

            from ingest.discovery import DiscoveryRadar

            top_n = max(1, int(discover_top))
            radar = DiscoveryRadar(self.config)
            candidates = radar.discover(
                disc_query,
                mode="vod",
                top=max(top_n * 3, self.config.discovery.top_results),
                cookies_path=cookies_path,
            )
            fresh_cands = [
                cand for cand in candidates if (ignore_archive or not cand.already_archived)
            ][:top_n]
            if not fresh_cands:
                raise RuntimeError(
                    f"DiscoveryRadar found no non-archived VOD candidates for topic '{disc_query}'."
                )
            explicit_urls = [cand.url for cand in fresh_cands]
            cand_by_url = {cand.url: cand for cand in fresh_cands}
            manifest.discovery_candidate = fresh_cands[0]

        if explicit_urls:
            job_work = self._job_work_dir(manifest)
            manifest.source_url = explicit_urls[0]
            if dry_run:
                manifest.extra_sources = [
                    SourceAsset(
                        source_id=f"src_{idx:02d}",
                        url=url_item if url_item.lower().startswith(("http://", "https://")) else None,
                        local_path=(
                            Path(url_item)
                            if not url_item.lower().startswith(("http://", "https://"))
                            else None
                        ),
                        title=url_item,
                    )
                    for idx, url_item in enumerate(explicit_urls, start=1)
                ]
                manifest.ingest_mode = "two_pass_audio"
                logger.info(
                    "[Stage 1] Dry-run Multi-Source Pass 1: prepared %d source(s)",
                    len(manifest.extra_sources),
                )
                self._record_stage(manifest, StageName.INGEST)
                return manifest

            assets = ingest_multi_source_audio_pass1(
                explicit_urls,
                job_work,
                self.config,
                cookies_path=cookies_path,
                ignore_archive=ignore_archive,
                manifest=manifest,
            )
            for asset in assets:
                cand = cand_by_url.get(asset.url or "")
                if cand is not None:
                    if (not asset.creator_name) and cand.channel:
                        asset.creator_name = cand.channel
                    if (not asset.title) and cand.title:
                        asset.title = cand.title
            manifest.extra_sources = assets
            manifest.ingest_mode = "two_pass_audio"
            manifest.heatmap_used = False
            manifest.audio_source_path = assets[0].audio_source_path
            if assets[0].local_path is not None:
                manifest.source_path = assets[0].local_path
            if (not manifest.creator_name) and assets[0].creator_name:
                manifest.creator_name = assets[0].creator_name

            pass1_bytes = sum(
                a.audio_source_path.stat().st_size
                for a in assets
                if a.local_path is None and a.audio_source_path is not None and a.audio_source_path.is_file()
            )
            est_list: list[int] = []
            for a in assets:
                s_meta = self._load_source_vod_metadata(job_work, a.source_id)
                if s_meta is not None and s_meta.estimated_filesize_bytes is not None:
                    est_list.append(s_meta.estimated_filesize_bytes)
            est_full_bytes = sum(est_list) if est_list else None
            manifest.ingest_stats = IngestStats(
                resolved_mode="two_pass_audio",
                pass1_bytes=pass1_bytes,
                pass2_bytes=0,
                total_downloaded_bytes=pass1_bytes,
                estimated_full_vod_bytes=est_full_bytes,
                bandwidth_saved_pct=None,
                sections_downloaded=0,
            )
            logger.info(
                "[Stage 1] Multi-Source Audio-First Pass 1 ingested %d source(s) (%d bytes); Pass 2 deferred to Stage 3.",
                len(assets),
                pass1_bytes,
            )
            self._record_stage(manifest, StageName.INGEST)
            return manifest

        if source_url:
            from ingest.ytdlp_fetcher import DuplicateDownloadError, YtdlpFetcher
            from vision.highlight_finder import extract_heatmap_sections

            manifest.source_url = source_url
            fetcher = YtdlpFetcher(self.config)
            if dry_run:
                cmd = fetcher.build_command(
                    source_url,
                    live_from_start=live_from_start,
                    cookies_path=cookies_path,
                )
                logger.info("[Stage 1] Dry-run yt-dlp command: %s", cmd)
                self._record_stage(manifest, StageName.INGEST)
                return manifest

            ingest_cfg = self.config.ingest
            if ingest_cfg.mode == "single_pass" or live_from_start:
                if ignore_archive:
                    self._clean_stale_job_work(self._job_work_dir(manifest))
                self._run_single_pass_ingest(
                    manifest,
                    source_url=source_url,
                    live_from_start=live_from_start,
                    cookies_path=cookies_path,
                    use_archive=not ignore_archive,
                )
                self._record_stage(manifest, StageName.INGEST)
                return manifest

            if (
                manifest.clip_mode == "one_part_story"
                and range_spec
                and range_spec.strip()
            ):
                from vision.curation_modes import parse_time_range

                req_start, req_end = parse_time_range(range_spec)
                pad_start = max(0.0, round(req_start - 3.0, 3))
                pad_end = round(req_end + 3.0, 3)
                job_work = self._job_work_dir(manifest)
                if ignore_archive:
                    self._clean_stale_job_work(job_work)
                sections = fetcher.download_sections(
                    source_url,
                    [(pad_start, pad_end)],
                    job_work / "sections",
                    config=ingest_cfg,
                    cookies_path=cookies_path,
                )
                if not sections:
                    raise RuntimeError(
                        f"Direct section download returned no files for range '{range_spec}'."
                    )
                manifest.ingest_mode = "auto"
                manifest.heatmap_used = False
                manifest.downloaded_sections = sections
                manifest.source_path = sections[0].file_path
                pass2_bytes = sum(s.filesize_bytes for s in sections)
                manifest.ingest_stats = IngestStats(
                    resolved_mode="auto",
                    pass1_bytes=0,
                    pass2_bytes=pass2_bytes,
                    total_downloaded_bytes=pass2_bytes,
                    estimated_full_vod_bytes=None,
                    bandwidth_saved_pct=None,
                    sections_downloaded=len(sections),
                )
                logger.info(
                    "[Stage 1] Direct Section Fast-Path (one_part_story): downloaded [%.3fs, %.3fs] -> '%s' (%d bytes)",
                    pad_start,
                    pad_end,
                    manifest.source_path,
                    pass2_bytes,
                )
                self._record_stage(manifest, StageName.INGEST)
                return manifest

            meta = fetcher.probe_vod_metadata(source_url, cookies_path=cookies_path)
            manifest.vod_duration_sec = meta.duration_sec
            if (not manifest.creator_name) and meta.uploader:
                manifest.creator_name = meta.uploader
            job_work = self._job_work_dir(manifest)
            prev_meta = self._load_vod_metadata(job_work)
            if ignore_archive or (prev_meta is not None and prev_meta.video_id != meta.video_id):
                if prev_meta is not None and prev_meta.video_id != meta.video_id:
                    logger.info(
                        "[Stage 1] Work dir '%s' contains artifacts from previous video_id='%s' (new='%s'); cleaning stale state.",
                        job_work,
                        prev_meta.video_id,
                        meta.video_id,
                    )
                self._clean_stale_job_work(job_work)
            self._save_vod_metadata(job_work, meta)

            route_single_pass = meta.is_live or (
                ingest_cfg.mode == "auto" and meta.duration_sec <= ingest_cfg.min_vod_duration_sec
            )
            if (not ignore_archive) and (not route_single_pass):
                if fetcher.is_in_archive(meta.extractor, meta.video_id):
                    existing_local = fetcher.find_local_file_for_video_id(meta.video_id)
                    if existing_local is not None:
                        manifest.source_path = existing_local
                        manifest.ingest_mode = "single_pass"
                        manifest.heatmap_used = False
                        est_bytes = meta.estimated_filesize_bytes
                        manifest.ingest_stats = IngestStats(
                            resolved_mode="single_pass",
                            pass1_bytes=0,
                            pass2_bytes=0,
                            total_downloaded_bytes=0,
                            estimated_full_vod_bytes=est_bytes,
                            bandwidth_saved_pct=100.0 if est_bytes else None,
                            sections_downloaded=0,
                        )
                        logger.info(
                            "[Stage 1] Reusing existing local file for archived video_id='%s': '%s'",
                            meta.video_id,
                            existing_local,
                        )
                        self._record_stage(manifest, StageName.INGEST)
                        return manifest
                    raise DuplicateDownloadError(
                        f"URL '{source_url}' ({meta.extractor} {meta.video_id}) already recorded in "
                        f"archive '{self.config.paths.ytdlp_archive}'."
                    )

            if route_single_pass:
                logger.info(
                    "[Stage 1] Routing '%s' to legacy single-pass (is_live=%s, duration=%.1fs <= %.1fs)",
                    source_url,
                    meta.is_live,
                    meta.duration_sec,
                    ingest_cfg.min_vod_duration_sec,
                )
                self._run_single_pass_ingest(
                    manifest,
                    source_url=source_url,
                    live_from_start=live_from_start,
                    cookies_path=cookies_path,
                    use_archive=not ignore_archive,
                    estimated_full_vod_bytes=meta.estimated_filesize_bytes,
                )
                self._record_stage(manifest, StageName.INGEST)
                return manifest

            try_heatmap = (ingest_cfg.mode == "two_pass_heatmap") or (
                ingest_cfg.mode == "auto" and ingest_cfg.prefer_heatmap
            )
            if (manifest.clip_mode == "one_part_story" and topic_prompt and not range_spec) or (
                manifest.clip_mode in ("supercut_keywords", "thematic_compilation")
            ):
                try_heatmap = False
            if try_heatmap:
                heatmap_windows = extract_heatmap_sections(
                    meta.heatmap,
                    meta.duration_sec,
                    ingest_cfg,
                )
                if heatmap_windows:
                    try:
                        sections = fetcher.download_sections(
                            source_url,
                            heatmap_windows,
                            job_work / "sections",
                            config=ingest_cfg,
                            cookies_path=cookies_path,
                            max_duration_sec=meta.duration_sec,
                        )
                    except Exception as exc:
                        if not ingest_cfg.fallback_to_single_pass_on_error:
                            raise
                        logger.warning(
                            "[Stage 1] Pass 2 section download failed (%s); falling back to single-pass.",
                            exc,
                        )
                        self._run_single_pass_ingest(
                            manifest,
                            source_url=source_url,
                            live_from_start=live_from_start,
                            cookies_path=cookies_path,
                            use_archive=not ignore_archive,
                            estimated_full_vod_bytes=meta.estimated_filesize_bytes,
                        )
                        self._record_stage(manifest, StageName.INGEST)
                        return manifest

                    manifest.ingest_mode = "two_pass_heatmap"
                    manifest.heatmap_used = True
                    manifest.downloaded_sections = sections
                    manifest.source_path = sections[0].file_path
                    pass2_bytes = sum(s.filesize_bytes for s in sections)
                    manifest.ingest_stats = IngestStats(
                        resolved_mode="two_pass_heatmap",
                        pass1_bytes=0,
                        pass2_bytes=pass2_bytes,
                        total_downloaded_bytes=pass2_bytes,
                        estimated_full_vod_bytes=meta.estimated_filesize_bytes,
                        bandwidth_saved_pct=_compute_bandwidth_saved_pct(
                            pass2_bytes, meta.estimated_filesize_bytes
                        ),
                        sections_downloaded=len(sections),
                    )
                    if not ignore_archive:
                        fetcher.record_in_archive(meta.extractor, meta.video_id)
                    logger.info(
                        "[Stage 1] Heatmap-First Pass 2 downloaded %d section(s) (%d bytes, saved=%s%%)",
                        len(sections),
                        pass2_bytes,
                        manifest.ingest_stats.bandwidth_saved_pct,
                    )
                    self._record_stage(manifest, StageName.INGEST)
                    return manifest

                logger.info(
                    "[Stage 1] Fewer than %d qualifying heatmap peaks; falling back to Audio-First.",
                    ingest_cfg.heatmap_min_peaks,
                )

            audio_path, pass1_bytes = fetcher.download_audio_only(
                source_url,
                job_work,
                cookies_path=cookies_path,
            )
            manifest.ingest_mode = "two_pass_audio"
            manifest.heatmap_used = False
            manifest.audio_source_path = audio_path
            manifest.ingest_stats = IngestStats(
                resolved_mode="two_pass_audio",
                pass1_bytes=pass1_bytes,
                pass2_bytes=0,
                total_downloaded_bytes=pass1_bytes,
                estimated_full_vod_bytes=meta.estimated_filesize_bytes,
                bandwidth_saved_pct=None,
                sections_downloaded=0,
            )
            logger.info(
                "[Stage 1] Audio-First Pass 1 saved '%s' (%d bytes); Pass 2 deferred to Stage 3.",
                audio_path,
                pass1_bytes,
            )
        else:
            if not dry_run and not manifest.source_path.is_file():
                raise FileNotFoundError(f"Local source file not found: '{manifest.source_path}'")
            if ignore_archive:
                self._clean_stale_job_work(self._job_work_dir(manifest))
            logger.info("[Stage 1] Ingest: using local source '%s'", manifest.source_path)

        self._record_stage(manifest, StageName.INGEST)
        return manifest

    def _run_asr_and_diarize_manifest(
        self,
        target_manifest: JobManifest,
        *,
        target_transcript: Path,
        run_diarization: bool = True,
        dry_run: bool = False,
    ) -> None:
        """Run Stage 2 ASR + optional speaker diarization on ``target_manifest``."""
        from audio.diarizer import Diarizer
        from audio.transcriber import Transcriber

        transcriber = Transcriber(self.config)
        diarizer = Diarizer(self.config)

        asr_backend = self.config.resolve_asr_backend()
        if asr_backend == "whisper_cpp":
            asr_exec = self.config.resolve_whisper_cpp_binary()
            cpp_model = self.config.resolve_whisper_cpp_model()
            vad_model = self.config.resolve_whisper_cpp_vad_model()
            vad_ready = (not self.config.audio.whisper_cpp.vad_filter) or vad_model.exists()
            asr_ready = (
                self._executable_exists(asr_exec)
                and cpp_model.exists()
                and vad_ready
            )
        else:
            asr_exec = self.config.venvs.whisper_stable_python
            asr_ready = self._executable_exists(asr_exec)

        if dry_run:
            audio_input = target_manifest.vocals_path or (
                target_transcript.parent / "asr_input_16k.wav"
            )
            if asr_backend == "whisper_cpp":
                planned_cmd = transcriber.build_whisper_cpp_command(
                    audio_input,
                    target_transcript.with_name(f"{target_transcript.stem}.whisper_cpp_raw"),
                )
            else:
                planned_cmd = transcriber.build_whisper_stable_command(
                    audio_input,
                    target_transcript.with_name(f"{target_transcript.stem}.whisper_stable_raw.json"),
                )
            logger.info("[Stage 2] Dry-run ASR (%s): %s", asr_backend, planned_cmd)
            if not self._executable_exists(asr_exec):
                logger.warning(
                    "[Stage 2] Configured ASR executable '%s' not found on disk yet (skeleton mode)",
                    asr_exec,
                )
            if asr_backend == "whisper_cpp" and self.config.audio.whisper_cpp.vad_filter and not vad_model.exists():
                logger.warning(
                    "[Stage 2] Configured whisper.cpp Silero VAD model '%s' not found on disk yet",
                    vad_model,
                )
            target_manifest.transcript_path = target_transcript
        elif asr_ready:
            transcriber.transcribe(target_manifest, output_path=target_transcript)
        else:
            logger.warning(
                "[Stage 2] Configured ASR executable/model ('%s') not found on disk yet (skeleton mode)",
                asr_exec,
            )
            if "asr:missing_executable" not in target_manifest.skipped_modules:
                target_manifest.skipped_modules.append("asr:missing_executable")
            target_manifest.transcript_path = target_transcript

        if (
            run_diarization
            and not dry_run
            and target_manifest.transcript_path is not None
            and target_manifest.transcript_path.is_file()
        ):
            diarizer.diarize(target_manifest, allow_fallback=True, dry_run=False)
        elif run_diarization:
            if self._can_run_optional_module(
                self.config.resolve_enable_diarization(),
                "diarization",
                self.config.resolve_diarization_python(),
                target_manifest,
                "falling back to single-speaker transcript",
            ):
                logger.info(
                    "[Stage 2] Diarization ready: pyannote.audio via '%s' (token_env=%s)",
                    self.config.resolve_diarization_python(),
                    self.config.resolve_pyannote_token_env(),
                )

    def _run_section_stage2(
        self,
        section: DownloadedSection,
        job_work: Path,
        parent_manifest: JobManifest,
    ) -> tuple[TranscriptDocument | None, Path | None, Path | None]:
        """Run RFC-001 Stage 2 (Demucs + DeepFilterNet + ASR + Diarizer) on one section file."""
        from audio.stem_cleaner import StemCleaner

        sec_dir = self._section_dir(job_work, section.section_id)
        sec_dir.mkdir(parents=True, exist_ok=True)
        sec_manifest = JobManifest(
            job_id=parent_manifest.job_id,
            source_path=section.file_path,
        )
        StemCleaner(self.config).clean(
            sec_manifest,
            output_dir=sec_dir / "stems",
            allow_fallback=True,
            dry_run=False,
        )
        sec_transcript_path = sec_dir / "transcript.json"
        self._run_asr_and_diarize_manifest(
            sec_manifest,
            target_transcript=sec_transcript_path,
            run_diarization=True,
            dry_run=False,
        )
        for skipped in sec_manifest.skipped_modules:
            self._record_skipped(parent_manifest, skipped)

        self._save_section_state(
            job_work,
            section.section_id,
            vocals_path=sec_manifest.vocals_path,
            accompaniment_path=sec_manifest.accompaniment_path,
        )
        loaded_doc: TranscriptDocument | None = None
        if sec_manifest.transcript_path is not None and sec_manifest.transcript_path.is_file():
            loaded_doc = TranscriptDocument.load(sec_manifest.transcript_path)
        return loaded_doc, sec_manifest.vocals_path, sec_manifest.accompaniment_path

    def stage_2_audio_asr(
        self,
        manifest: JobManifest,
        *,
        dry_run: bool = False,
    ) -> JobManifest:
        """Stage 2: Audio Cleanup & ASR (Demucs, DeepFilterNet, Whisper, pyannote)."""
        from audio.stem_cleaner import StemCleaner

        job_work = self._job_work_dir(manifest)

        if manifest.extra_sources:
            for asset in manifest.extra_sources:
                if asset.transcript_path is not None and asset.transcript_path.is_file():
                    continue
                src_audio = asset.audio_source_path or asset.local_path
                if src_audio is None:
                    continue
                src_dir = job_work / "sources" / asset.source_id
                src_dir.mkdir(parents=True, exist_ok=True)
                src_manifest = JobManifest(
                    job_id=f"{manifest.job_id}_{asset.source_id}",
                    source_path=src_audio,
                )
                if not dry_run and not self.config.ingest.pass1_skip_demucs:
                    StemCleaner(self.config).clean(
                        src_manifest,
                        output_dir=src_dir / "stems",
                        allow_fallback=True,
                        dry_run=False,
                    )
                    for skipped in src_manifest.skipped_modules:
                        self._record_skipped(manifest, skipped)

                src_transcript = src_dir / "pass1_transcript.json"
                run_diar = not self.config.ingest.retranscribe_sections
                self._run_asr_and_diarize_manifest(
                    src_manifest,
                    target_transcript=src_transcript,
                    run_diarization=run_diar,
                    dry_run=dry_run,
                )
                for skipped in src_manifest.skipped_modules:
                    self._record_skipped(manifest, skipped)
                asset.transcript_path = src_manifest.transcript_path or src_transcript

            if manifest.transcript_path is None:
                for asset in manifest.extra_sources:
                    if asset.transcript_path is not None:
                        manifest.transcript_path = asset.transcript_path
                        break
            self._record_stage(manifest, StageName.AUDIO_ASR)
            return manifest

        if (
            not dry_run
            and manifest.ingest_mode in ("two_pass_heatmap", "auto")
            and manifest.downloaded_sections
        ):
            section_docs: list[tuple[DownloadedSection, TranscriptDocument]] = []
            for section in manifest.downloaded_sections:
                doc, _, _ = self._run_section_stage2(section, job_work, manifest)
                if doc is not None:
                    section_docs.append((section, doc))

            global_transcript_path = job_work / "transcript.json"
            if section_docs:
                merged_doc = _merge_section_transcripts_to_global(
                    section_docs,
                    audio_path=manifest.downloaded_sections[0].file_path,
                )
                if merged_doc is not None:
                    merged_doc.save(global_transcript_path)
                    manifest.transcript_path = global_transcript_path
            else:
                manifest.transcript_path = manifest.transcript_path or global_transcript_path

            self._record_stage(manifest, StageName.AUDIO_ASR)
            return manifest

        if (
            not dry_run
            and manifest.ingest_mode == "two_pass_audio"
            and manifest.audio_source_path is not None
        ):
            pass1_manifest = JobManifest(
                job_id=manifest.job_id,
                source_path=manifest.audio_source_path,
            )
            if self.config.ingest.pass1_skip_demucs:
                logger.info(
                    "[Stage 2] Audio-First Pass 1: skipping Demucs on full VOD audio (pass1_skip_demucs=True)"
                )
            else:
                StemCleaner(self.config).clean(
                    pass1_manifest,
                    output_dir=job_work / "pass1_stems",
                    allow_fallback=True,
                    dry_run=False,
                )
                manifest.vocals_path = pass1_manifest.vocals_path
                manifest.accompaniment_path = pass1_manifest.accompaniment_path
                for skipped in pass1_manifest.skipped_modules:
                    self._record_skipped(manifest, skipped)

            pass1_transcript_path = job_work / "pass1_transcript.json"
            run_diar_pass1 = not self.config.ingest.retranscribe_sections
            self._run_asr_and_diarize_manifest(
                pass1_manifest,
                target_transcript=pass1_transcript_path,
                run_diarization=run_diar_pass1,
                dry_run=False,
            )
            for skipped in pass1_manifest.skipped_modules:
                self._record_skipped(manifest, skipped)
            manifest.transcript_path = pass1_manifest.transcript_path
            self._record_stage(manifest, StageName.AUDIO_ASR)
            return manifest

        StemCleaner(self.config).clean(manifest, allow_fallback=True, dry_run=dry_run)
        target_transcript = manifest.transcript_path or (job_work / "transcript.json")
        self._run_asr_and_diarize_manifest(
            manifest,
            target_transcript=target_transcript,
            run_diarization=True,
            dry_run=dry_run,
        )
        self._record_stage(manifest, StageName.AUDIO_ASR)
        return manifest

    @staticmethod
    def _match_clip_to_section(
        clip: ClipSpec,
        sections: Sequence[DownloadedSection],
    ) -> DownloadedSection:
        mid = 0.5 * (clip.start_sec + clip.end_sec)
        for sec in sections:
            if sec.vod_start_sec <= mid <= sec.vod_end_sec:
                return sec
        return max(
            sections,
            key=lambda s: max(0.0, min(clip.end_sec, s.vod_end_sec) - max(clip.start_sec, s.vod_start_sec)),
        )

    def _refine_audio_first_sections(
        self,
        manifest: JobManifest,
        pass1_clips: Sequence[ClipSpec],
        sections: Sequence[DownloadedSection],
        *,
        pass1_transcript: TranscriptDocument,
    ) -> list[ClipSpec]:
        """Re-snap or cross-correlate Pass 1 candidates against downloaded Pass 2 section files."""
        from audio.stem_cleaner import StemCleaner
        from vision.highlight_finder import (
            analyze_dead_air,
            apply_pre_post_roll,
            compute_dead_air_edit_segments,
            extract_audio_rms_envelope,
            score_candidate_window,
            score_hook_window,
            select_global_section_clips,
            snap_to_word_boundaries,
        )

        job_work = self._job_work_dir(manifest)
        h_cfg = self.config.highlights
        ingest_cfg = self.config.ingest

        grouped: dict[str, list[ClipSpec]] = {sec.section_id: [] for sec in sections}
        for cand in pass1_clips:
            sec = self._match_clip_to_section(cand, sections)
            grouped[sec.section_id].append(cand)

        section_transcripts_for_merge: list[tuple[DownloadedSection, TranscriptDocument]] = []
        per_section_docs: dict[str, TranscriptDocument] = {}
        refined_groups: list[list[ClipSpec]] = []

        for sec in sections:
            cands = grouped.get(sec.section_id, [])
            sec_dir = self._section_dir(job_work, sec.section_id)
            sec_vocals: Path | None = None
            sec_accomp: Path | None = None
            sec_doc: TranscriptDocument | None = None
            sec_offset = sec.vod_start_sec

            if ingest_cfg.retranscribe_sections:
                sec_doc, sec_vocals, sec_accomp = self._run_section_stage2(sec, job_work, manifest)
            else:
                if manifest.audio_source_path is not None and manifest.audio_source_path.is_file():
                    sec_offset = estimate_section_audio_offset(
                        manifest.audio_source_path,
                        sec.file_path,
                        sec.vod_start_sec,
                    )
                sec_dur = sec.actual_duration_sec or (sec.vod_end_sec - sec.vod_start_sec)
                sec_doc = rebase_transcript_for_section(
                    pass1_transcript,
                    section_offset_sec=sec_offset,
                    section_duration_sec=sec_dur,
                    section_audio_path=sec.file_path,
                )
                sec_transcript_path = sec_dir / "transcript.json"
                sec_doc.save(sec_transcript_path)

                if self.config.resolve_enable_demucs():
                    stems_dir = sec_dir / "stems"
                    if manifest.vocals_path is not None and manifest.vocals_path.is_file():
                        sec_vocals = _slice_wav_segment(
                            self.config.binaries.ffmpeg,
                            manifest.vocals_path,
                            stems_dir / "vocals.wav",
                            start_sec=sec_offset,
                            duration_sec=sec_dur,
                        )
                    if manifest.accompaniment_path is not None and manifest.accompaniment_path.is_file():
                        sec_accomp = _slice_wav_segment(
                            self.config.binaries.ffmpeg,
                            manifest.accompaniment_path,
                            stems_dir / "no_vocals.wav",
                            start_sec=sec_offset,
                            duration_sec=sec_dur,
                        )
                    if sec_vocals is None:
                        stem_manifest = JobManifest(job_id=manifest.job_id, source_path=sec.file_path)
                        StemCleaner(self.config).clean(
                            stem_manifest,
                            output_dir=stems_dir,
                            allow_fallback=True,
                            dry_run=False,
                        )
                        sec_vocals = stem_manifest.vocals_path
                        sec_accomp = stem_manifest.accompaniment_path
                        for skipped in stem_manifest.skipped_modules:
                            self._record_skipped(manifest, skipped)

            if sec_doc is not None:
                per_section_docs[sec.section_id] = sec_doc
                section_transcripts_for_merge.append((sec, sec_doc))

            if not cands:
                continue

            sec_rms = None
            if h_cfg.enable_audio_rms_scoring or h_cfg.enable_dead_air_jump_cuts:
                sec_rms = extract_audio_rms_envelope(sec.file_path, hop_sec=h_cfg.rms_hop_sec)
            global_med_db = sec_rms.global_median_db() if sec_rms is not None else None
            sec_dur_cap = sec.actual_duration_sec or (
                sec_rms.duration_sec if sec_rms is not None else max(0.1, sec.vod_end_sec - sec_offset)
            )
            sec_words = (
                (sec_doc.words or [w for seg in sec_doc.segments for w in seg.words])
                if sec_doc is not None
                else []
            )

            sec_clips: list[ClipSpec] = []
            for cand in cands:
                local_approx_s = max(0.0, cand.start_sec - sec_offset)
                local_approx_e = max(local_approx_s + 0.5, cand.end_sec - sec_offset)
                if sec_dur_cap > 0.0:
                    local_approx_e = min(sec_dur_cap, local_approx_e)

                if ingest_cfg.retranscribe_sections and sec_words:
                    snapped = snap_to_word_boundaries(
                        sec_words,
                        local_approx_s,
                        local_approx_e,
                        min_duration_sec=h_cfg.min_duration_sec,
                        max_duration_sec=h_cfg.max_duration_sec,
                        snap_window_sec=h_cfg.snap_window_sec,
                        pause_boundary_sec=h_cfg.pause_boundary_sec,
                    )
                    if snapped is not None:
                        s_sec, e_sec, seg_words = snapped
                        s_idx = 0
                        for idx_w, w in enumerate(sec_words):
                            if w.start >= seg_words[0].start - 1e-6:
                                s_idx = idx_w
                                break
                        e_idx = min(len(sec_words) - 1, s_idx + len(seg_words) - 1)
                        padded_s, padded_e, applied_pre, applied_post = apply_pre_post_roll(
                            sec_words,
                            s_idx,
                            e_idx,
                            pre_roll_sec=h_cfg.pre_roll_sec,
                            post_roll_sec=h_cfg.post_roll_sec,
                            post_roll_max_tail_sec=h_cfg.post_roll_max_tail_sec,
                            boundary_word_clearance_sec=h_cfg.boundary_word_clearance_sec,
                            max_duration_sec=h_cfg.max_duration_sec,
                            media_duration_sec=sec_dur_cap,
                            rms_envelope=sec_rms,
                        )
                        re_score = score_candidate_window(
                            seg_words,
                            padded_s,
                            padded_e,
                            min_duration_sec=h_cfg.min_duration_sec,
                            max_duration_sec=h_cfg.max_duration_sec,
                            rms_envelope=sec_rms,
                            hook_window_sec=h_cfg.hook_window_sec,
                            dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                            dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                            all_words=sec_words,
                            start_idx=s_idx,
                            global_median_db=global_med_db,
                        )
                        hook_val = score_hook_window(
                            seg_words,
                            padded_s,
                            padded_e,
                            all_words=sec_words,
                            start_idx=s_idx,
                            hook_window_sec=h_cfg.hook_window_sec,
                            pause_boundary_sec=h_cfg.pause_boundary_sec,
                            dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                            dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                            rms_envelope=sec_rms,
                            global_median_db=global_med_db,
                        )
                        da_ratio, _, _ = analyze_dead_air(
                            seg_words,
                            padded_s,
                            padded_e,
                            dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                            dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                            hook_window_sec=h_cfg.hook_window_sec,
                            rms_envelope=sec_rms,
                        )
                        edit_segs = (
                            compute_dead_air_edit_segments(
                                seg_words,
                                padded_s,
                                padded_e,
                                dead_air_min_gap_sec=h_cfg.dead_air_min_gap_sec,
                                dead_air_db_below_median=h_cfg.dead_air_db_below_median,
                                jump_cut_keep_pad_sec=h_cfg.jump_cut_keep_pad_sec,
                                rms_envelope=sec_rms,
                            )
                            if h_cfg.enable_dead_air_jump_cuts
                            else []
                        )
                        speakers = sorted({w.speaker for w in seg_words if w.speaker}) or cand.speakers
                    else:
                        padded_s = round(local_approx_s, 3)
                        padded_e = round(max(padded_s + 0.5, local_approx_e), 3)
                        applied_pre, applied_post = cand.pre_roll_sec, cand.post_roll_sec
                        re_score = cand.virality_score
                        hook_val = cand.hook_score
                        da_ratio = cand.dead_air_ratio
                        edit_segs = []
                        speakers = cand.speakers
                else:
                    padded_s = round(local_approx_s, 3)
                    padded_e = round(max(padded_s + 0.5, local_approx_e), 3)
                    applied_pre, applied_post = cand.pre_roll_sec, cand.post_roll_sec
                    re_score = cand.virality_score
                    hook_val = cand.hook_score
                    da_ratio = cand.dead_air_ratio
                    speakers = cand.speakers
                    edit_segs = []
                    for seg in cand.edit_segments:
                        if (seg.end_sec - sec_offset) > padded_s and (seg.start_sec - sec_offset) < padded_e:
                            es = round(max(padded_s, seg.start_sec - sec_offset), 3)
                            ee = round(min(padded_e, seg.end_sec - sec_offset), 3)
                            if ee > es:
                                edit_segs.append(EditSegment(start_sec=es, end_sec=ee))

                sec_clips.append(
                    ClipSpec(
                        clip_id=cand.clip_id,
                        start_sec=padded_s,
                        end_sec=padded_e,
                        title=cand.title,
                        virality_score=re_score,
                        rationale=cand.rationale,
                        speakers=speakers,
                        crop_mode=cand.crop_mode,
                        pre_roll_sec=applied_pre,
                        post_roll_sec=applied_post,
                        hook_score=hook_val,
                        dead_air_ratio=da_ratio,
                        edit_segments=edit_segs,
                        clip_source_path=sec.file_path,
                        clip_vocals_path=sec_vocals,
                        clip_accompaniment_path=sec_accomp,
                        section_offset_sec=round(sec_offset, 4),
                        vod_start_sec=round(sec_offset + padded_s, 3),
                        vod_end_sec=round(sec_offset + padded_e, 3),
                        heatmap_score=cand.heatmap_score,
                    )
                )
            refined_groups.append(sec_clips)

        selected = select_global_section_clips(
            refined_groups,
            max_clips=h_cfg.max_clips,
            max_overlap_ratio=h_cfg.max_overlap_ratio,
        )

        if section_transcripts_for_merge:
            merged_global = _merge_section_transcripts_to_global(
                section_transcripts_for_merge,
                audio_path=sections[0].file_path,
            )
            if merged_global is not None:
                global_path = job_work / "transcript.json"
                merged_global.save(global_path)
                manifest.transcript_path = global_path

        sec_by_path = {sec.file_path: sec.section_id for sec in sections}
        for clip in selected:
            sec_id = sec_by_path.get(clip.clip_source_path) if clip.clip_source_path else None
            sec_doc = per_section_docs.get(sec_id) if sec_id else None
            if sec_doc is not None:
                sec_doc.save(self._per_clip_transcript_path(job_work, clip.clip_id))

        return selected

    def _run_one_part_story_stage3(
        self,
        manifest: JobManifest,
        *,
        job_work: Path,
        cookies_path: Path | None,
        range_spec: str | None,
        topic_prompt: str | None,
        condense_mode: StoryCondenseMode | None,
        llm_client: Any,
    ) -> list[ClipSpec]:
        """Run Stage 3 `one_part_story` selection (Direct Section, Audio-First, or Local)."""
        from audio.stem_cleaner import StemCleaner
        from ingest.ytdlp_fetcher import YtdlpFetcher
        from vision.curation_modes import build_one_part_story_clip

        ingest_cfg = self.config.ingest

        if manifest.downloaded_sections and manifest.ingest_mode in ("two_pass_heatmap", "auto"):
            section = max(
                manifest.downloaded_sections,
                key=lambda s: float(s.peak_heatmap_value or 0.0),
            )
            sec_transcript_path = self._section_dir(job_work, section.section_id) / "transcript.json"
            if not sec_transcript_path.is_file():
                sec_transcript_path = manifest.transcript_path or sec_transcript_path
            if not sec_transcript_path.is_file():
                raise FileNotFoundError(
                    f"Transcript JSON missing for direct story section '{section.section_id}': '{sec_transcript_path}'"
                )
            sec_doc = TranscriptDocument.load(sec_transcript_path)
            sec_vocals, sec_accomp = self._load_section_state(job_work, section.section_id)
            sec_manifest = JobManifest(
                job_id=manifest.job_id,
                source_path=section.file_path,
                vocals_path=sec_vocals,
                accompaniment_path=sec_accomp,
                transcript_path=sec_transcript_path,
                clip_mode=manifest.clip_mode,
            )
            try:
                story_clip = build_one_part_story_clip(
                    sec_manifest,
                    sec_doc,
                    self.config,
                    range_spec=range_spec,
                    topic_prompt=topic_prompt,
                    llm_client=llm_client,
                    section_offset_sec=section.vod_start_sec,
                    condense_mode=condense_mode,
                )
            except ValueError as exc:
                logger.warning("[Stage 3] one_part_story skipped section '%s': %s", section.section_id, exc)
                return []
            tagged = story_clip.model_copy(
                update={
                    "clip_source_path": section.file_path,
                    "clip_vocals_path": sec_vocals,
                    "clip_accompaniment_path": sec_accomp,
                    "section_offset_sec": section.vod_start_sec,
                    "vod_start_sec": round(section.vod_start_sec + story_clip.start_sec, 3),
                    "vod_end_sec": round(section.vod_start_sec + story_clip.end_sec, 3),
                }
            )
            sec_doc.save(self._per_clip_transcript_path(job_work, tagged.clip_id))
            return [tagged]

        if (
            manifest.ingest_mode == "two_pass_audio"
            and manifest.source_url
            and manifest.transcript_path is not None
            and manifest.transcript_path.is_file()
        ):
            pass1_doc = TranscriptDocument.load(manifest.transcript_path)
            pass1_clip = build_one_part_story_clip(
                manifest,
                pass1_doc,
                self.config,
                range_spec=range_spec,
                topic_prompt=topic_prompt,
                llm_client=llm_client,
                condense_mode="none",
            )
            vod_meta = self._load_vod_metadata(job_work)
            vod_dur = manifest.vod_duration_sec or (
                vod_meta.duration_sec if vod_meta is not None and vod_meta.duration_sec > 0.0 else None
            )
            est_full_bytes = vod_meta.estimated_filesize_bytes if vod_meta is not None else None
            pad_start = max(0.0, round(pass1_clip.start_sec - 3.0, 3))
            pad_end = round(pass1_clip.end_sec + 3.0, 3)
            if vod_dur is not None and vod_dur > 0.0:
                pad_end = min(vod_dur, pad_end)
            resolved_cookies = cookies_path if cookies_path is not None else self._active_cookies_path
            fetcher = YtdlpFetcher(self.config)
            try:
                sections = fetcher.download_sections(
                    manifest.source_url,
                    [(pad_start, pad_end)],
                    job_work / "sections",
                    config=ingest_cfg,
                    cookies_path=resolved_cookies,
                    max_duration_sec=vod_dur,
                )
            except Exception as exc:
                if not ingest_cfg.fallback_to_single_pass_on_error:
                    raise
                logger.warning(
                    "[Stage 3] Story Pass 2 download_sections failed (%s); falling back to single-pass.",
                    exc,
                )
                pass1_bytes = manifest.ingest_stats.pass1_bytes if manifest.ingest_stats else 0
                self._run_single_pass_ingest(
                    manifest,
                    source_url=manifest.source_url,
                    cookies_path=resolved_cookies,
                    use_archive=not self._active_ignore_archive,
                    estimated_full_vod_bytes=est_full_bytes,
                )
                if ingest_cfg.pass1_skip_demucs and self.config.resolve_enable_demucs():
                    StemCleaner(self.config).clean(manifest, allow_fallback=True, dry_run=False)
                full_clip = build_one_part_story_clip(
                    manifest,
                    pass1_doc,
                    self.config,
                    range_spec=range_spec,
                    topic_prompt=topic_prompt,
                    llm_client=llm_client,
                    condense_mode=condense_mode,
                )
                if manifest.ingest_stats is not None:
                    full_dl = manifest.ingest_stats.total_downloaded_bytes
                    manifest.ingest_stats = IngestStats(
                        resolved_mode="single_pass",
                        pass1_bytes=pass1_bytes,
                        pass2_bytes=full_dl,
                        total_downloaded_bytes=pass1_bytes + full_dl,
                        estimated_full_vod_bytes=est_full_bytes,
                        bandwidth_saved_pct=_compute_bandwidth_saved_pct(
                            pass1_bytes + full_dl, est_full_bytes
                        ),
                        sections_downloaded=0,
                    )
                return [full_clip]

            section = sections[0]
            manifest.downloaded_sections = sections
            manifest.source_path = section.file_path
            if (not self._active_ignore_archive) and vod_meta is not None:
                fetcher.record_in_archive(vod_meta.extractor, vod_meta.video_id)

            pass1_bytes = manifest.ingest_stats.pass1_bytes if manifest.ingest_stats else 0
            pass2_bytes = sum(s.filesize_bytes for s in sections)
            total_bytes = pass1_bytes + pass2_bytes
            manifest.ingest_stats = IngestStats(
                resolved_mode="two_pass_audio",
                pass1_bytes=pass1_bytes,
                pass2_bytes=pass2_bytes,
                total_downloaded_bytes=total_bytes,
                estimated_full_vod_bytes=est_full_bytes,
                bandwidth_saved_pct=_compute_bandwidth_saved_pct(total_bytes, est_full_bytes),
                sections_downloaded=len(sections),
            )

            sec_dir = self._section_dir(job_work, section.section_id)
            sec_offset = section.vod_start_sec
            if ingest_cfg.retranscribe_sections:
                sec_doc, sec_vocals, sec_accomp = self._run_section_stage2(section, job_work, manifest)
            else:
                if manifest.audio_source_path is not None and manifest.audio_source_path.is_file():
                    sec_offset = estimate_section_audio_offset(
                        manifest.audio_source_path,
                        section.file_path,
                        section.vod_start_sec,
                    )
                sec_dur = section.actual_duration_sec or (section.vod_end_sec - section.vod_start_sec)
                sec_doc = rebase_transcript_for_section(
                    pass1_doc,
                    section_offset_sec=sec_offset,
                    section_duration_sec=sec_dur,
                    section_audio_path=section.file_path,
                )
                sec_doc.save(sec_dir / "transcript.json")
                sec_vocals, sec_accomp = None, None
                if self.config.resolve_enable_demucs():
                    stem_manifest = JobManifest(job_id=manifest.job_id, source_path=section.file_path)
                    StemCleaner(self.config).clean(
                        stem_manifest,
                        output_dir=sec_dir / "stems",
                        allow_fallback=True,
                        dry_run=False,
                    )
                    sec_vocals = stem_manifest.vocals_path
                    sec_accomp = stem_manifest.accompaniment_path

            effective_offset = sec_offset
            if sec_doc is None:
                sec_doc = pass1_doc
                effective_offset = 0.0
            else:
                manifest.transcript_path = sec_dir / "transcript.json"
            sec_manifest = JobManifest(
                job_id=manifest.job_id,
                source_path=section.file_path,
                vocals_path=sec_vocals,
                accompaniment_path=sec_accomp,
                clip_mode=manifest.clip_mode,
            )
            try:
                story_clip = build_one_part_story_clip(
                    sec_manifest,
                    sec_doc,
                    self.config,
                    range_spec=f"{pass1_clip.start_sec:.3f}-{pass1_clip.end_sec:.3f}",
                    topic_prompt=topic_prompt,
                    llm_client=llm_client,
                    section_offset_sec=effective_offset,
                    condense_mode=condense_mode,
                )
            except ValueError as exc:
                logger.warning("[Stage 3] one_part_story audio-first produced 0 clips: %s", exc)
                return []
            tagged = story_clip.model_copy(
                update={
                    "title": pass1_clip.title or story_clip.title,
                    "hook_text": pass1_clip.hook_text or story_clip.hook_text,
                    "clip_source_path": section.file_path,
                    "clip_vocals_path": sec_vocals,
                    "clip_accompaniment_path": sec_accomp,
                    "section_offset_sec": round(sec_offset, 4),
                    "vod_start_sec": round(sec_offset + story_clip.start_sec, 3),
                    "vod_end_sec": round(sec_offset + story_clip.end_sec, 3),
                }
            )
            sec_doc.save(self._per_clip_transcript_path(job_work, tagged.clip_id))
            if (
                ingest_cfg.cleanup_pass1_audio
                and manifest.audio_source_path is not None
                and manifest.audio_source_path.is_file()
            ):
                manifest.audio_source_path.unlink(missing_ok=True)
            return [tagged]

        if manifest.transcript_path is not None and manifest.transcript_path.is_file():
            doc = TranscriptDocument.load(manifest.transcript_path)
            story_clip = build_one_part_story_clip(
                manifest,
                doc,
                self.config,
                range_spec=range_spec,
                topic_prompt=topic_prompt,
                llm_client=llm_client,
                condense_mode=condense_mode,
            )
            return [story_clip]

        return []

    @staticmethod
    def _match_interval_to_section(
        start_sec: float,
        end_sec: float,
        sections: Sequence[DownloadedSection],
    ) -> DownloadedSection:
        mid = 0.5 * (start_sec + end_sec)
        for sec in sections:
            if sec.vod_start_sec <= mid <= sec.vod_end_sec:
                return sec
        return max(
            sections,
            key=lambda s: max(0.0, min(end_sec, s.vod_end_sec) - max(start_sec, s.vod_start_sec)),
        )

    def _run_supercut_stage3(
        self,
        manifest: JobManifest,
        *,
        job_work: Path,
        cookies_path: Path | None,
        keywords: str | Sequence[str] | None,
        lexicon: str | Path | None,
    ) -> CompilationSpec | None:
        """Run Stage 3 $0 `supercut_keywords` matching + Two-Pass Pass 2 section downloads."""
        from audio.stem_cleaner import StemCleaner
        from ingest.ytdlp_fetcher import YtdlpFetcher, merge_time_windows
        from vision.curation_modes import (
            _match_lexicon_hits,
            find_supercut_segments,
            load_supercut_lexicon,
        )

        ingest_cfg = self.config.ingest

        if (
            manifest.ingest_mode == "two_pass_audio"
            and manifest.source_url
            and manifest.transcript_path is not None
            and manifest.transcript_path.is_file()
        ):
            pass1_doc = TranscriptDocument.load(manifest.transcript_path)
            pass1_comp = find_supercut_segments(
                manifest,
                pass1_doc,
                self.config,
                keywords=keywords,
                lexicon=lexicon,
            )
            if not pass1_comp.segments:
                return pass1_comp

            vod_meta = self._load_vod_metadata(job_work)
            vod_dur = manifest.vod_duration_sec or (
                vod_meta.duration_sec if vod_meta is not None and vod_meta.duration_sec > 0.0 else None
            )
            est_full_bytes = vod_meta.estimated_filesize_bytes if vod_meta is not None else None
            raw_windows = [
                (
                    max(0.0, seg.start_sec - ingest_cfg.audio_first_section_pad_before_sec),
                    seg.end_sec + ingest_cfg.audio_first_section_pad_after_sec,
                )
                for seg in pass1_comp.segments
            ]
            merged_windows = merge_time_windows(
                raw_windows,
                merge_gap_sec=max(float(ingest_cfg.merge_gap_sec), 8.0),
                max_duration_sec=vod_dur,
            )
            resolved_cookies = cookies_path if cookies_path is not None else self._active_cookies_path
            fetcher = YtdlpFetcher(self.config)

            try:
                sections = fetcher.download_sections(
                    manifest.source_url,
                    merged_windows,
                    job_work / "sections",
                    config=ingest_cfg,
                    cookies_path=resolved_cookies,
                    max_duration_sec=vod_dur,
                )
            except Exception as exc:
                if not ingest_cfg.fallback_to_single_pass_on_error:
                    raise
                logger.warning(
                    "[Stage 3] Supercut Pass 2 download_sections failed (%s); falling back to single-pass.",
                    exc,
                )
                pass1_bytes = manifest.ingest_stats.pass1_bytes if manifest.ingest_stats else 0
                self._run_single_pass_ingest(
                    manifest,
                    source_url=manifest.source_url,
                    cookies_path=resolved_cookies,
                    use_archive=not self._active_ignore_archive,
                    estimated_full_vod_bytes=est_full_bytes,
                )
                if ingest_cfg.pass1_skip_demucs and self.config.resolve_enable_demucs():
                    StemCleaner(self.config).clean(manifest, allow_fallback=True, dry_run=False)
                if manifest.ingest_stats is not None:
                    full_dl = manifest.ingest_stats.total_downloaded_bytes
                    manifest.ingest_stats = IngestStats(
                        resolved_mode="single_pass",
                        pass1_bytes=pass1_bytes,
                        pass2_bytes=full_dl,
                        total_downloaded_bytes=pass1_bytes + full_dl,
                        estimated_full_vod_bytes=est_full_bytes,
                        bandwidth_saved_pct=_compute_bandwidth_saved_pct(
                            pass1_bytes + full_dl, est_full_bytes
                        ),
                        sections_downloaded=0,
                    )
                return find_supercut_segments(
                    manifest,
                    pass1_doc,
                    self.config,
                    keywords=keywords,
                    lexicon=lexicon,
                )

            manifest.downloaded_sections = sections
            manifest.source_path = sections[0].file_path
            if (not self._active_ignore_archive) and vod_meta is not None:
                fetcher.record_in_archive(vod_meta.extractor, vod_meta.video_id)

            pass1_bytes = manifest.ingest_stats.pass1_bytes if manifest.ingest_stats else 0
            pass2_bytes = sum(s.filesize_bytes for s in sections)
            total_bytes = pass1_bytes + pass2_bytes
            manifest.ingest_stats = IngestStats(
                resolved_mode="two_pass_audio",
                pass1_bytes=pass1_bytes,
                pass2_bytes=pass2_bytes,
                total_downloaded_bytes=total_bytes,
                estimated_full_vod_bytes=est_full_bytes,
                bandwidth_saved_pct=_compute_bandwidth_saved_pct(total_bytes, est_full_bytes),
                sections_downloaded=len(sections),
            )

            lex = load_supercut_lexicon(
                lexicon, keywords, lexicon_dir=self.config.supercut.lexicon_dir
            )
            sec_state: dict[
                str,
                tuple[DownloadedSection, float, TranscriptDocument | None, Path | None, Path | None, Path],
            ] = {}
            section_transcripts_for_merge: list[tuple[DownloadedSection, TranscriptDocument]] = []

            for sec in sections:
                sec_dir = self._section_dir(job_work, sec.section_id)
                sec_transcript_path = sec_dir / "transcript.json"
                sec_offset = sec.vod_start_sec
                if ingest_cfg.retranscribe_sections:
                    sec_doc, sec_vocals, sec_accomp = self._run_section_stage2(sec, job_work, manifest)
                else:
                    if manifest.audio_source_path is not None and manifest.audio_source_path.is_file():
                        sec_offset = estimate_section_audio_offset(
                            manifest.audio_source_path,
                            sec.file_path,
                            sec.vod_start_sec,
                        )
                    sec_dur = sec.actual_duration_sec or (sec.vod_end_sec - sec.vod_start_sec)
                    sec_doc = rebase_transcript_for_section(
                        pass1_doc,
                        section_offset_sec=sec_offset,
                        section_duration_sec=sec_dur,
                        section_audio_path=sec.file_path,
                    )
                    sec_doc.save(sec_transcript_path)
                    sec_vocals, sec_accomp = None, None
                    if self.config.resolve_enable_demucs():
                        stem_manifest = JobManifest(job_id=manifest.job_id, source_path=sec.file_path)
                        StemCleaner(self.config).clean(
                            stem_manifest,
                            output_dir=sec_dir / "stems",
                            allow_fallback=True,
                            dry_run=False,
                        )
                        sec_vocals = stem_manifest.vocals_path
                        sec_accomp = stem_manifest.accompaniment_path
                        for skipped in stem_manifest.skipped_modules:
                            self._record_skipped(manifest, skipped)

                if sec_doc is not None:
                    section_transcripts_for_merge.append((sec, sec_doc))
                sec_state[sec.section_id] = (
                    sec,
                    sec_offset,
                    sec_doc,
                    sec_vocals,
                    sec_accomp,
                    sec_transcript_path,
                )

            if section_transcripts_for_merge:
                merged_global = _merge_section_transcripts_to_global(
                    section_transcripts_for_merge,
                    audio_path=sections[0].file_path,
                )
                if merged_global is not None:
                    global_path = job_work / "transcript.json"
                    merged_global.save(global_path)
                    manifest.transcript_path = global_path

            updated_segments: list[CompilationSegment] = []
            for seg in pass1_comp.segments:
                matched_sec = self._match_interval_to_section(seg.start_sec, seg.end_sec, sections)
                sec, sec_offset, sec_doc, sec_vocals, sec_accomp, sec_tr_path = sec_state[
                    matched_sec.section_id
                ]
                sec_dur_cap = sec.actual_duration_sec or max(0.5, sec.vod_end_sec - sec_offset)
                local_s = round(max(0.0, seg.start_sec - sec_offset), 3)
                local_e = round(min(sec_dur_cap, max(local_s + 0.25, seg.end_sec - sec_offset)), 3)

                local_censors: list[EditSegment] = []
                if ingest_cfg.retranscribe_sections and sec_doc is not None:
                    sec_words = sec_doc.words or [w for s in sec_doc.segments for w in s.words]
                    local_words = [
                        w for w in sec_words if w.end > local_s and w.start < local_e
                    ]
                    for hs_i, he_i, _ in _match_lexicon_hits(local_words, lex):
                        ws = max(local_s, round(local_words[hs_i].start, 3))
                        we = min(local_e, round(local_words[he_i].end, 3))
                        if we > ws + 1e-3:
                            local_censors.append(EditSegment(start_sec=ws, end_sec=we))

                if not local_censors:
                    for sp in seg.censor_spans:
                        cs = round(max(local_s, sp.start_sec - sec_offset), 3)
                        ce = round(min(local_e, sp.end_sec - sec_offset), 3)
                        if ce > cs + 1e-3:
                            local_censors.append(EditSegment(start_sec=cs, end_sec=ce))

                updated_segments.append(
                    seg.model_copy(
                        update={
                            "start_sec": local_s,
                            "end_sec": local_e,
                            "clip_source_path": sec.file_path,
                            "vocals_path": sec_vocals,
                            "accompaniment_path": sec_accomp,
                            "transcript_path": sec_tr_path if sec_tr_path.is_file() else None,
                            "censor_spans": local_censors,
                        }
                    )
                )

            if (
                ingest_cfg.cleanup_pass1_audio
                and manifest.audio_source_path is not None
                and manifest.audio_source_path.is_file()
            ):
                manifest.audio_source_path.unlink(missing_ok=True)

            total_dur = round(sum(s.end_sec - s.start_sec for s in updated_segments), 3)
            return pass1_comp.model_copy(
                update={
                    "segments": updated_segments,
                    "total_duration_sec": total_dur,
                }
            )

        if manifest.transcript_path is not None and manifest.transcript_path.is_file():
            doc = TranscriptDocument.load(manifest.transcript_path)
            return find_supercut_segments(
                manifest,
                doc,
                self.config,
                keywords=keywords,
                lexicon=lexicon,
            )

        return None

    def _run_thematic_stage3(
        self,
        manifest: JobManifest,
        *,
        job_work: Path,
        cookies_path: Path | None,
        topic_prompt: str | None,
        llm_client: Any,
    ) -> CompilationSpec | None:
        """Run Stage 3 `thematic_compilation` retrieval + per-source Pass 2 section downloads."""
        from audio.stem_cleaner import StemCleaner
        from ingest.ytdlp_fetcher import YtdlpFetcher, merge_time_windows
        from vision.curation_modes import _snap_thematic_window, find_thematic_segments

        ingest_cfg = self.config.ingest
        th_cfg = self.config.thematic
        h_cfg = self.config.highlights
        effective_topic = (topic_prompt or "").strip() or manifest.job_id.replace("_", " ")

        if manifest.extra_sources:
            source_transcripts: dict[str, TranscriptDocument] = {}
            for asset in manifest.extra_sources:
                if asset.transcript_path is not None and asset.transcript_path.is_file():
                    source_transcripts[asset.source_id] = TranscriptDocument.load(asset.transcript_path)
            if (
                not source_transcripts
                and manifest.transcript_path is not None
                and manifest.transcript_path.is_file()
            ):
                source_transcripts[manifest.extra_sources[0].source_id] = TranscriptDocument.load(
                    manifest.transcript_path
                )
            if not source_transcripts:
                return None

            pass1_comp = find_thematic_segments(
                manifest,
                source_transcripts,
                effective_topic,
                self.config,
                llm_client,
            )
            if not pass1_comp.segments:
                return pass1_comp

            asset_by_id = {a.source_id: a for a in manifest.extra_sources}
            segs_by_source: dict[str, list[CompilationSegment]] = {}
            for seg in pass1_comp.segments:
                sid = seg.source_id or manifest.extra_sources[0].source_id
                segs_by_source.setdefault(sid, []).append(seg)

            resolved_cookies = cookies_path if cookies_path is not None else self._active_cookies_path
            fetcher = YtdlpFetcher(self.config)
            all_downloaded: list[DownloadedSection] = []
            resolved_seg_map: dict[str, CompilationSegment] = {}

            for sid, src_segs in segs_by_source.items():
                asset = asset_by_id.get(sid)
                if asset is None:
                    continue

                if asset.url and (asset.local_path is None or not asset.local_path.is_file()):
                    src_meta = self._load_source_vod_metadata(job_work, sid)
                    vod_dur = asset.duration_sec or (
                        src_meta.duration_sec
                        if src_meta is not None and src_meta.duration_sec > 0.0
                        else None
                    )
                    raw_windows = [
                        (
                            max(0.0, s.start_sec - ingest_cfg.audio_first_section_pad_before_sec),
                            s.end_sec + ingest_cfg.audio_first_section_pad_after_sec,
                        )
                        for s in src_segs
                    ]
                    merged_windows = merge_time_windows(
                        raw_windows,
                        merge_gap_sec=max(float(ingest_cfg.merge_gap_sec), 5.0),
                        max_duration_sec=vod_dur,
                    )
                    try:
                        raw_sections = fetcher.download_sections(
                            asset.url,
                            merged_windows,
                            job_work / "sources" / sid / "sections",
                            config=ingest_cfg,
                            cookies_path=resolved_cookies,
                            max_duration_sec=vod_dur,
                        )
                    except Exception as exc:
                        if not ingest_cfg.fallback_to_single_pass_on_error:
                            raise
                        logger.warning(
                            "[Stage 3] Thematic Pass 2 download_sections failed for '%s' (%s); falling back to single-pass.",
                            sid,
                            exc,
                        )
                        fb_res = fetcher.fetch(
                            asset.url,
                            cookies_path=resolved_cookies,
                            use_archive=not self._active_ignore_archive,
                        )
                        if fb_res.output_path is None:
                            raise
                        asset.local_path = fb_res.output_path
                        fb_voc, fb_acc = None, None
                        if self.config.resolve_enable_demucs():
                            fb_manifest = JobManifest(job_id=f"{manifest.job_id}_{sid}", source_path=fb_res.output_path)
                            StemCleaner(self.config).clean(
                                fb_manifest,
                                output_dir=job_work / "sources" / sid / "stems",
                                allow_fallback=True,
                                dry_run=False,
                            )
                            fb_voc = fb_manifest.vocals_path
                            fb_acc = fb_manifest.accompaniment_path
                        for seg in src_segs:
                            resolved_seg_map[seg.segment_id] = seg.model_copy(
                                update={
                                    "clip_source_path": fb_res.output_path,
                                    "vocals_path": fb_voc,
                                    "accompaniment_path": fb_acc,
                                }
                            )
                        continue

                    sections = [
                        sec.model_copy(update={"section_id": f"{sid}_{sec.section_id}"})
                        for sec in raw_sections
                    ]
                    asset.downloaded_sections = sections
                    all_downloaded.extend(sections)
                    if (not self._active_ignore_archive) and src_meta is not None:
                        fetcher.record_in_archive(src_meta.extractor, src_meta.video_id)

                    pass1_doc = source_transcripts.get(sid)
                    sec_state: dict[
                        str,
                        tuple[DownloadedSection, float, TranscriptDocument | None, Path | None, Path | None, Path],
                    ] = {}
                    for sec in sections:
                        sec_dir = self._section_dir(job_work, sec.section_id)
                        sec_tr_path = sec_dir / "transcript.json"
                        sec_offset = sec.vod_start_sec
                        if ingest_cfg.retranscribe_sections:
                            sec_doc, sec_voc, sec_acc = self._run_section_stage2(sec, job_work, manifest)
                        else:
                            if asset.audio_source_path is not None and asset.audio_source_path.is_file():
                                sec_offset = estimate_section_audio_offset(
                                    asset.audio_source_path,
                                    sec.file_path,
                                    sec.vod_start_sec,
                                )
                            sec_dur = sec.actual_duration_sec or (sec.vod_end_sec - sec.vod_start_sec)
                            sec_doc = (
                                rebase_transcript_for_section(
                                    pass1_doc,
                                    section_offset_sec=sec_offset,
                                    section_duration_sec=sec_dur,
                                    section_audio_path=sec.file_path,
                                )
                                if pass1_doc is not None
                                else None
                            )
                            if sec_doc is not None:
                                sec_doc.save(sec_tr_path)
                            sec_voc, sec_acc = None, None
                            if self.config.resolve_enable_demucs():
                                stem_m = JobManifest(job_id=manifest.job_id, source_path=sec.file_path)
                                StemCleaner(self.config).clean(
                                    stem_m,
                                    output_dir=sec_dir / "stems",
                                    allow_fallback=True,
                                    dry_run=False,
                                )
                                sec_voc = stem_m.vocals_path
                                sec_acc = stem_m.accompaniment_path
                                for skipped in stem_m.skipped_modules:
                                    self._record_skipped(manifest, skipped)

                        sec_state[sec.section_id] = (
                            sec,
                            sec_offset,
                            sec_doc,
                            sec_voc,
                            sec_acc,
                            sec_tr_path,
                        )

                    for seg in src_segs:
                        matched_sec = self._match_interval_to_section(seg.start_sec, seg.end_sec, sections)
                        sec, sec_offset, sec_doc, sec_voc, sec_acc, sec_tr_path = sec_state[
                            matched_sec.section_id
                        ]
                        sec_dur_cap = sec.actual_duration_sec or max(0.5, sec.vod_end_sec - sec_offset)
                        local_approx_s = max(0.0, seg.start_sec - sec_offset)
                        local_approx_e = min(sec_dur_cap, max(local_approx_s + 0.5, seg.end_sec - sec_offset))
                        local_s = round(local_approx_s, 3)
                        local_e = round(local_approx_e, 3)
                        if ingest_cfg.retranscribe_sections and sec_doc is not None:
                            sec_words = sec_doc.words or [w for s in sec_doc.segments for w in s.words]
                            if sec_words:
                                snapped = _snap_thematic_window(
                                    sec_words,
                                    local_approx_s,
                                    local_approx_e,
                                    source_dur=sec_dur_cap,
                                    min_segment_sec=min(
                                        th_cfg.min_segment_sec,
                                        max(0.5, local_approx_e - local_approx_s - 0.5),
                                    ),
                                    max_segment_sec=th_cfg.max_segment_sec,
                                    snap_window_sec=h_cfg.snap_window_sec,
                                    pause_boundary_sec=h_cfg.pause_boundary_sec,
                                    pre_roll_sec=h_cfg.pre_roll_sec,
                                    post_roll_sec=h_cfg.post_roll_sec,
                                    post_roll_max_tail_sec=h_cfg.post_roll_max_tail_sec,
                                    boundary_word_clearance_sec=h_cfg.boundary_word_clearance_sec,
                                    rms_envelope=None,
                                )
                                if snapped is not None:
                                    local_s, local_e, _ = snapped

                        resolved_seg_map[seg.segment_id] = seg.model_copy(
                            update={
                                "start_sec": local_s,
                                "end_sec": local_e,
                                "clip_source_path": sec.file_path,
                                "vocals_path": sec_voc,
                                "accompaniment_path": sec_acc,
                                "transcript_path": sec_tr_path if sec_tr_path.is_file() else None,
                            }
                        )
                else:
                    local_path = asset.local_path or (
                        manifest.source_path if manifest.source_path.is_file() else None
                    )
                    for seg in src_segs:
                        resolved_seg_map[seg.segment_id] = seg.model_copy(
                            update={"clip_source_path": seg.clip_source_path or local_path}
                        )

            updated_segments = [resolved_seg_map.get(seg.segment_id, seg) for seg in pass1_comp.segments]
            if all_downloaded:
                manifest.downloaded_sections = all_downloaded
                if not manifest.source_path.is_file():
                    manifest.source_path = all_downloaded[0].file_path
                pass1_bytes = manifest.ingest_stats.pass1_bytes if manifest.ingest_stats else 0
                pass2_bytes = sum(s.filesize_bytes for s in all_downloaded)
                total_bytes = pass1_bytes + pass2_bytes
                est_full = manifest.ingest_stats.estimated_full_vod_bytes if manifest.ingest_stats else None
                manifest.ingest_stats = IngestStats(
                    resolved_mode="two_pass_audio",
                    pass1_bytes=pass1_bytes,
                    pass2_bytes=pass2_bytes,
                    total_downloaded_bytes=total_bytes,
                    estimated_full_vod_bytes=est_full,
                    bandwidth_saved_pct=_compute_bandwidth_saved_pct(total_bytes, est_full),
                    sections_downloaded=len(all_downloaded),
                )

            if ingest_cfg.cleanup_pass1_audio:
                for asset in manifest.extra_sources:
                    if (
                        asset.local_path is None
                        and asset.audio_source_path is not None
                        and asset.audio_source_path.is_file()
                    ):
                        asset.audio_source_path.unlink(missing_ok=True)

            total_dur = round(sum(s.end_sec - s.start_sec for s in updated_segments), 3)
            return pass1_comp.model_copy(
                update={
                    "segments": updated_segments,
                    "total_duration_sec": total_dur,
                }
            )

        if (
            manifest.ingest_mode == "two_pass_audio"
            and manifest.source_url
            and manifest.transcript_path is not None
            and manifest.transcript_path.is_file()
        ):
            pass1_doc = TranscriptDocument.load(manifest.transcript_path)
            pass1_comp = find_thematic_segments(
                manifest,
                {"src_01": pass1_doc},
                effective_topic,
                self.config,
                llm_client,
            )
            if not pass1_comp.segments:
                return pass1_comp

            vod_meta = self._load_vod_metadata(job_work)
            vod_dur = manifest.vod_duration_sec or (
                vod_meta.duration_sec if vod_meta is not None and vod_meta.duration_sec > 0.0 else None
            )
            est_full_bytes = vod_meta.estimated_filesize_bytes if vod_meta is not None else None
            raw_windows = [
                (
                    max(0.0, seg.start_sec - ingest_cfg.audio_first_section_pad_before_sec),
                    seg.end_sec + ingest_cfg.audio_first_section_pad_after_sec,
                )
                for seg in pass1_comp.segments
            ]
            merged_windows = merge_time_windows(
                raw_windows,
                merge_gap_sec=max(float(ingest_cfg.merge_gap_sec), 5.0),
                max_duration_sec=vod_dur,
            )
            resolved_cookies = cookies_path if cookies_path is not None else self._active_cookies_path
            fetcher = YtdlpFetcher(self.config)

            try:
                sections = fetcher.download_sections(
                    manifest.source_url,
                    merged_windows,
                    job_work / "sections",
                    config=ingest_cfg,
                    cookies_path=resolved_cookies,
                    max_duration_sec=vod_dur,
                )
            except Exception as exc:
                if not ingest_cfg.fallback_to_single_pass_on_error:
                    raise
                logger.warning(
                    "[Stage 3] Thematic Pass 2 download_sections failed (%s); falling back to single-pass.",
                    exc,
                )
                pass1_bytes = manifest.ingest_stats.pass1_bytes if manifest.ingest_stats else 0
                self._run_single_pass_ingest(
                    manifest,
                    source_url=manifest.source_url,
                    cookies_path=resolved_cookies,
                    use_archive=not self._active_ignore_archive,
                    estimated_full_vod_bytes=est_full_bytes,
                )
                if ingest_cfg.pass1_skip_demucs and self.config.resolve_enable_demucs():
                    StemCleaner(self.config).clean(manifest, allow_fallback=True, dry_run=False)
                if manifest.ingest_stats is not None:
                    full_dl = manifest.ingest_stats.total_downloaded_bytes
                    manifest.ingest_stats = IngestStats(
                        resolved_mode="single_pass",
                        pass1_bytes=pass1_bytes,
                        pass2_bytes=full_dl,
                        total_downloaded_bytes=pass1_bytes + full_dl,
                        estimated_full_vod_bytes=est_full_bytes,
                        bandwidth_saved_pct=_compute_bandwidth_saved_pct(
                            pass1_bytes + full_dl, est_full_bytes
                        ),
                        sections_downloaded=0,
                    )
                return find_thematic_segments(
                    manifest,
                    {"src_01": pass1_doc},
                    effective_topic,
                    self.config,
                    llm_client,
                )

            manifest.downloaded_sections = sections
            manifest.source_path = sections[0].file_path
            if (not self._active_ignore_archive) and vod_meta is not None:
                fetcher.record_in_archive(vod_meta.extractor, vod_meta.video_id)

            pass1_bytes = manifest.ingest_stats.pass1_bytes if manifest.ingest_stats else 0
            pass2_bytes = sum(s.filesize_bytes for s in sections)
            total_bytes = pass1_bytes + pass2_bytes
            manifest.ingest_stats = IngestStats(
                resolved_mode="two_pass_audio",
                pass1_bytes=pass1_bytes,
                pass2_bytes=pass2_bytes,
                total_downloaded_bytes=total_bytes,
                estimated_full_vod_bytes=est_full_bytes,
                bandwidth_saved_pct=_compute_bandwidth_saved_pct(total_bytes, est_full_bytes),
                sections_downloaded=len(sections),
            )

            sec_state: dict[
                str,
                tuple[DownloadedSection, float, TranscriptDocument | None, Path | None, Path | None, Path],
            ] = {}
            section_transcripts_for_merge: list[tuple[DownloadedSection, TranscriptDocument]] = []
            for sec in sections:
                sec_dir = self._section_dir(job_work, sec.section_id)
                sec_tr_path = sec_dir / "transcript.json"
                sec_offset = sec.vod_start_sec
                if ingest_cfg.retranscribe_sections:
                    sec_doc, sec_voc, sec_acc = self._run_section_stage2(sec, job_work, manifest)
                else:
                    if manifest.audio_source_path is not None and manifest.audio_source_path.is_file():
                        sec_offset = estimate_section_audio_offset(
                            manifest.audio_source_path,
                            sec.file_path,
                            sec.vod_start_sec,
                        )
                    sec_dur = sec.actual_duration_sec or (sec.vod_end_sec - sec.vod_start_sec)
                    sec_doc = rebase_transcript_for_section(
                        pass1_doc,
                        section_offset_sec=sec_offset,
                        section_duration_sec=sec_dur,
                        section_audio_path=sec.file_path,
                    )
                    sec_doc.save(sec_tr_path)
                    sec_voc, sec_acc = None, None
                    if self.config.resolve_enable_demucs():
                        stem_m = JobManifest(job_id=manifest.job_id, source_path=sec.file_path)
                        StemCleaner(self.config).clean(
                            stem_m,
                            output_dir=sec_dir / "stems",
                            allow_fallback=True,
                            dry_run=False,
                        )
                        sec_voc = stem_m.vocals_path
                        sec_acc = stem_m.accompaniment_path
                        for skipped in stem_m.skipped_modules:
                            self._record_skipped(manifest, skipped)

                if sec_doc is not None:
                    section_transcripts_for_merge.append((sec, sec_doc))
                sec_state[sec.section_id] = (
                    sec,
                    sec_offset,
                    sec_doc,
                    sec_voc,
                    sec_acc,
                    sec_tr_path,
                )

            if section_transcripts_for_merge:
                merged_global = _merge_section_transcripts_to_global(
                    section_transcripts_for_merge,
                    audio_path=sections[0].file_path,
                )
                if merged_global is not None:
                    global_path = job_work / "transcript.json"
                    merged_global.save(global_path)
                    manifest.transcript_path = global_path

            updated_segments = []
            for seg in pass1_comp.segments:
                matched_sec = self._match_interval_to_section(seg.start_sec, seg.end_sec, sections)
                sec, sec_offset, sec_doc, sec_voc, sec_acc, sec_tr_path = sec_state[matched_sec.section_id]
                sec_dur_cap = sec.actual_duration_sec or max(0.5, sec.vod_end_sec - sec_offset)
                local_approx_s = max(0.0, seg.start_sec - sec_offset)
                local_approx_e = min(sec_dur_cap, max(local_approx_s + 0.5, seg.end_sec - sec_offset))
                local_s = round(local_approx_s, 3)
                local_e = round(local_approx_e, 3)
                if ingest_cfg.retranscribe_sections and sec_doc is not None:
                    sec_words = sec_doc.words or [w for s in sec_doc.segments for w in s.words]
                    if sec_words:
                        snapped = _snap_thematic_window(
                            sec_words,
                            local_approx_s,
                            local_approx_e,
                            source_dur=sec_dur_cap,
                            min_segment_sec=min(
                                th_cfg.min_segment_sec,
                                max(0.5, local_approx_e - local_approx_s - 0.5),
                            ),
                            max_segment_sec=th_cfg.max_segment_sec,
                            snap_window_sec=h_cfg.snap_window_sec,
                            pause_boundary_sec=h_cfg.pause_boundary_sec,
                            pre_roll_sec=h_cfg.pre_roll_sec,
                            post_roll_sec=h_cfg.post_roll_sec,
                            post_roll_max_tail_sec=h_cfg.post_roll_max_tail_sec,
                            boundary_word_clearance_sec=h_cfg.boundary_word_clearance_sec,
                            rms_envelope=None,
                        )
                        if snapped is not None:
                            local_s, local_e, _ = snapped
                updated_segments.append(
                    seg.model_copy(
                        update={
                            "start_sec": local_s,
                            "end_sec": local_e,
                            "clip_source_path": sec.file_path,
                            "vocals_path": sec_voc,
                            "accompaniment_path": sec_acc,
                            "transcript_path": sec_tr_path if sec_tr_path.is_file() else None,
                        }
                    )
                )

            if (
                ingest_cfg.cleanup_pass1_audio
                and manifest.audio_source_path is not None
                and manifest.audio_source_path.is_file()
            ):
                manifest.audio_source_path.unlink(missing_ok=True)

            total_dur = round(sum(s.end_sec - s.start_sec for s in updated_segments), 3)
            return pass1_comp.model_copy(
                update={
                    "segments": updated_segments,
                    "total_duration_sec": total_dur,
                }
            )

        if manifest.transcript_path is not None and manifest.transcript_path.is_file():
            doc = TranscriptDocument.load(manifest.transcript_path)
            return find_thematic_segments(
                manifest,
                {"src_01": doc},
                effective_topic,
                self.config,
                llm_client,
            )

        return None

    def stage_3_vision_highlights(
        self,
        manifest: JobManifest,
        *,
        cookies_path: Path | None = None,
        dry_run: bool = False,
        range_spec: str | None = None,
        topic_prompt: str | None = None,
        condense_mode: StoryCondenseMode | None = None,
        keywords: str | Sequence[str] | None = None,
        lexicon: str | Path | None = None,
    ) -> JobManifest:
        """Stage 3: Vision & Highlights (AI Shorts Generator + Unified LLM, OpenCV/Supervision/Norfair)."""
        from vision.highlight_finder import HighlightFinder, select_global_section_clips
        from vision.llm_client import LlmClient
        from vision.tracker import VisionTracker

        job_work = self._job_work_dir(manifest)
        target_tracking = manifest.tracking_data_path or (job_work / "tracking.json")
        llm_client = LlmClient(self.config)
        if dry_run:
            manifest.tracking_data_path = target_tracking
            model_chain = llm_client.resolve_model_chain()
            active_model = model_chain[0] if model_chain else self.config.llm.model
            logger.info(
                "[Stage 3] Dry-run Vision & Highlights: mode=%s, clips=%d, tracking='%s', llm_model='%s'",
                manifest.clip_mode,
                len(manifest.clips),
                manifest.tracking_data_path,
                active_model,
            )
            self._record_stage(manifest, StageName.VISION_HIGHLIGHTS)
            return manifest

        h_cfg = self.config.highlights
        ingest_cfg = self.config.ingest
        gemini_ready = llm_client.is_available() and (
            self.config.llm.provider != "gemini" or self._module_installed("google.genai")
        )
        allow_fallback = h_cfg.gemini_fallback_to_heuristic or (not gemini_ready)

        if manifest.clip_mode == "thematic_compilation" and (
            manifest.compilation is None or not manifest.compilation.segments
        ):
            manifest.compilation = self._run_thematic_stage3(
                manifest,
                job_work=job_work,
                cookies_path=cookies_path,
                topic_prompt=topic_prompt,
                llm_client=llm_client,
            )
        elif manifest.clip_mode == "supercut_keywords" and (
            manifest.compilation is None or not manifest.compilation.segments
        ):
            manifest.compilation = self._run_supercut_stage3(
                manifest,
                job_work=job_work,
                cookies_path=cookies_path,
                keywords=keywords,
                lexicon=lexicon,
            )
        elif (not manifest.clips) and manifest.clip_mode == "one_part_story":
            manifest.clips = self._run_one_part_story_stage3(
                manifest,
                job_work=job_work,
                cookies_path=cookies_path,
                range_spec=range_spec,
                topic_prompt=topic_prompt,
                condense_mode=condense_mode,
                llm_client=llm_client,
            )
        elif (not manifest.clips) and manifest.ingest_mode == "two_pass_heatmap" and manifest.downloaded_sections:
            vod_meta = self._load_vod_metadata(job_work)
            heatmap_points = vod_meta.heatmap if vod_meta is not None else None
            section_clip_lists: list[list[ClipSpec]] = []
            sec_docs_by_id: dict[str, TranscriptDocument] = {}

            for section in manifest.downloaded_sections:
                sec_transcript_path = self._section_dir(job_work, section.section_id) / "transcript.json"
                if not sec_transcript_path.is_file():
                    continue
                sec_doc = TranscriptDocument.load(sec_transcript_path)
                sec_docs_by_id[section.section_id] = sec_doc
                sec_vocals, sec_accomp = self._load_section_state(job_work, section.section_id)
                sec_manifest = JobManifest(
                    job_id=manifest.job_id,
                    source_path=section.file_path,
                    vocals_path=sec_vocals,
                    accompaniment_path=sec_accomp,
                    transcript_path=sec_transcript_path,
                )
                found = HighlightFinder(self.config).find_highlights(
                    sec_manifest,
                    transcript=sec_doc,
                    max_clips=h_cfg.max_clips,
                    min_duration_sec=h_cfg.min_duration_sec,
                    max_duration_sec=h_cfg.max_duration_sec,
                    allow_heuristic_fallback=allow_fallback,
                    section_heatmap_score=section.peak_heatmap_value,
                    heatmap_points=heatmap_points,
                    section_offset_sec=section.vod_start_sec,
                )
                tagged: list[ClipSpec] = []
                for clip in found:
                    hm_val = clip.heatmap_score if clip.heatmap_score is not None else section.peak_heatmap_value
                    tagged.append(
                        clip.model_copy(
                            update={
                                "clip_source_path": section.file_path,
                                "clip_vocals_path": sec_vocals,
                                "clip_accompaniment_path": sec_accomp,
                                "section_offset_sec": section.vod_start_sec,
                                "vod_start_sec": round(section.vod_start_sec + clip.start_sec, 3),
                                "vod_end_sec": round(section.vod_start_sec + clip.end_sec, 3),
                                "heatmap_score": hm_val,
                            }
                        )
                    )
                section_clip_lists.append(tagged)

            manifest.clips = select_global_section_clips(
                section_clip_lists,
                max_clips=h_cfg.max_clips,
                max_overlap_ratio=h_cfg.max_overlap_ratio,
            )
            sec_id_by_path = {sec.file_path: sec.section_id for sec in manifest.downloaded_sections}
            for clip in manifest.clips:
                sec_id = sec_id_by_path.get(clip.clip_source_path) if clip.clip_source_path else None
                sec_doc = sec_docs_by_id.get(sec_id) if sec_id else None
                if sec_doc is not None:
                    sec_doc.save(self._per_clip_transcript_path(job_work, clip.clip_id))

        elif (
            (not manifest.clips)
            and manifest.ingest_mode == "two_pass_audio"
            and manifest.source_url
            and manifest.transcript_path is not None
            and manifest.transcript_path.is_file()
        ):
            from audio.stem_cleaner import StemCleaner
            from ingest.ytdlp_fetcher import YtdlpFetcher, merge_time_windows

            pass1_doc = TranscriptDocument.load(manifest.transcript_path)
            pass1_clips = HighlightFinder(self.config).find_highlights(
                manifest,
                transcript=pass1_doc,
                max_clips=h_cfg.max_clips,
                min_duration_sec=h_cfg.min_duration_sec,
                max_duration_sec=h_cfg.max_duration_sec,
                allow_heuristic_fallback=allow_fallback,
            )
            manifest.clips = []

            if pass1_clips:
                vod_meta = self._load_vod_metadata(job_work)
                vod_dur = manifest.vod_duration_sec or (
                    vod_meta.duration_sec if vod_meta is not None and vod_meta.duration_sec > 0.0 else None
                )
                est_full_bytes = vod_meta.estimated_filesize_bytes if vod_meta is not None else None
                raw_windows = [
                    (
                        max(0.0, c.start_sec - ingest_cfg.audio_first_section_pad_before_sec),
                        c.end_sec + ingest_cfg.audio_first_section_pad_after_sec,
                    )
                    for c in pass1_clips
                ]
                merged_windows = merge_time_windows(
                    raw_windows,
                    merge_gap_sec=ingest_cfg.merge_gap_sec,
                    max_duration_sec=vod_dur,
                )
                resolved_cookies = cookies_path if cookies_path is not None else self._active_cookies_path
                fetcher = YtdlpFetcher(self.config)

                try:
                    sections = fetcher.download_sections(
                        manifest.source_url,
                        merged_windows,
                        job_work / "sections",
                        config=ingest_cfg,
                        cookies_path=resolved_cookies,
                        max_duration_sec=vod_dur,
                    )
                except Exception as exc:
                    if not ingest_cfg.fallback_to_single_pass_on_error:
                        raise
                    logger.warning(
                        "[Stage 3] Audio-First Pass 2 download_sections failed (%s); falling back to single-pass.",
                        exc,
                    )
                    pass1_bytes = manifest.ingest_stats.pass1_bytes if manifest.ingest_stats else 0
                    self._run_single_pass_ingest(
                        manifest,
                        source_url=manifest.source_url,
                        cookies_path=resolved_cookies,
                        use_archive=not self._active_ignore_archive,
                        estimated_full_vod_bytes=est_full_bytes,
                    )
                    manifest.clips = pass1_clips
                    if ingest_cfg.pass1_skip_demucs and self.config.resolve_enable_demucs():
                        StemCleaner(self.config).clean(manifest, allow_fallback=True, dry_run=False)
                    if manifest.ingest_stats is not None:
                        full_dl = manifest.ingest_stats.total_downloaded_bytes
                        manifest.ingest_stats = IngestStats(
                            resolved_mode="single_pass",
                            pass1_bytes=pass1_bytes,
                            pass2_bytes=full_dl,
                            total_downloaded_bytes=pass1_bytes + full_dl,
                            estimated_full_vod_bytes=est_full_bytes,
                            bandwidth_saved_pct=_compute_bandwidth_saved_pct(
                                pass1_bytes + full_dl, est_full_bytes
                            ),
                            sections_downloaded=0,
                        )
                else:
                    manifest.downloaded_sections = sections
                    manifest.source_path = sections[0].file_path
                    if (not self._active_ignore_archive) and vod_meta is not None:
                        fetcher.record_in_archive(vod_meta.extractor, vod_meta.video_id)

                    pass1_bytes = manifest.ingest_stats.pass1_bytes if manifest.ingest_stats else 0
                    pass2_bytes = sum(s.filesize_bytes for s in sections)
                    total_bytes = pass1_bytes + pass2_bytes
                    manifest.ingest_stats = IngestStats(
                        resolved_mode="two_pass_audio",
                        pass1_bytes=pass1_bytes,
                        pass2_bytes=pass2_bytes,
                        total_downloaded_bytes=total_bytes,
                        estimated_full_vod_bytes=est_full_bytes,
                        bandwidth_saved_pct=_compute_bandwidth_saved_pct(total_bytes, est_full_bytes),
                        sections_downloaded=len(sections),
                    )
                    manifest.clips = self._refine_audio_first_sections(
                        manifest,
                        pass1_clips,
                        sections,
                        pass1_transcript=pass1_doc,
                    )
                    if (
                        ingest_cfg.cleanup_pass1_audio
                        and manifest.audio_source_path is not None
                        and manifest.audio_source_path.is_file()
                    ):
                        manifest.audio_source_path.unlink(missing_ok=True)
        elif (
            not manifest.clips
            and manifest.transcript_path is not None
            and manifest.transcript_path.is_file()
        ):
            HighlightFinder(self.config).find_highlights(
                manifest,
                max_clips=h_cfg.max_clips,
                min_duration_sec=h_cfg.min_duration_sec,
                max_duration_sec=h_cfg.max_duration_sec,
                allow_heuristic_fallback=allow_fallback,
            )

        comp_segments = (
            manifest.compilation.segments
            if manifest.compilation is not None
            else []
        )
        _audio_only_exts = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}
        def _is_video_file(p: Path | None) -> bool:
            return p is not None and p.is_file() and p.suffix.lower() not in _audio_only_exts

        has_comp_video = any(
            _is_video_file(seg.clip_source_path or manifest.source_path)
            for seg in comp_segments
        )
        has_video_source = (
            _is_video_file(manifest.source_path)
            or any(
                _is_video_file(clip.clip_source_path)
                for clip in manifest.clips
            )
            or has_comp_video
        )
        cv_ready = has_video_source and all(
            self._module_installed(pkg) for pkg in ("cv2", "supervision", "norfair", "numpy")
        )
        if cv_ready and manifest.clip_mode in ("supercut_keywords", "thematic_compilation"):
            if comp_segments:
                proxy_clips = [
                    ClipSpec(
                        clip_id=seg.segment_id,
                        start_sec=seg.start_sec,
                        end_sec=seg.end_sec,
                        title=seg.chapter_label or seg.segment_id,
                        clip_source_path=seg.clip_source_path,
                    )
                    for seg in comp_segments
                ]
                proxy_manifest = manifest.model_copy(update={"clips": proxy_clips})
                VisionTracker(self.config).track(proxy_manifest, output_path=target_tracking)
                manifest.tracking_data_path = proxy_manifest.tracking_data_path
            else:
                manifest.tracking_data_path = target_tracking
        elif cv_ready and manifest.clips:
            VisionTracker(self.config).track(manifest, output_path=target_tracking)
        elif not cv_ready:
            logger.warning(
                "[Stage 3] CV stack (cv2/supervision/norfair/numpy) or video source unavailable; "
                "keeping planned tracking_data_path '%s'",
                target_tracking,
            )
            manifest.tracking_data_path = target_tracking

        self._record_stage(manifest, StageName.VISION_HIGHLIGHTS)
        return manifest

    def stage_4_subtitles_assembly(
        self,
        manifest: JobManifest,
        *,
        dry_run: bool = False,
        hook_text: str | None = None,
        crop_mode: CropMode | None = None,
    ) -> JobManifest:
        """Stage 4: Subtitles & Assembly (PyAV, pysubs2, FFmpeg libass, Editly, Mediabunny)."""
        from assembly.captions import CaptionRenderer
        from assembly.editly_builder import EditlyCompilationBuilder
        from assembly.slicer import SliceResult, VideoSlicer
        from schemas import TrackingDocument, TranscriptDocument
        from vision.highlight_finder import apply_publish_pre_filter, should_skip_clip_render

        self._apply_clip_overrides(manifest, hook_text=hook_text, crop_mode=crop_mode)
        job_work = self._job_work_dir(manifest)
        job_exports = self._job_exports_dir(manifest)

        if manifest.clip_mode in ("supercut_keywords", "thematic_compilation"):
            from assembly.compilation_renderer import CompilationRenderer

            comp = manifest.compilation
            comp_transcript = (
                TranscriptDocument.load(manifest.transcript_path)
                if manifest.transcript_path is not None and manifest.transcript_path.is_file()
                else None
            )
            comp_tracking = (
                TrackingDocument.load(manifest.tracking_data_path)
                if manifest.tracking_data_path is not None and manifest.tracking_data_path.is_file()
                else None
            )
            if comp is not None and comp.segments:
                CompilationRenderer(self.config).render_compilation(
                    manifest,
                    comp,
                    comp_tracking,
                    self.config,
                    transcript=comp_transcript,
                    hook_text=hook_text,
                    crop_mode_override=crop_mode,
                    dry_run=dry_run,
                )
            elif dry_run:
                suffix = "supercut" if manifest.clip_mode == "supercut_keywords" else "thematic"
                out_mp4 = job_exports / f"{manifest.job_id}_{suffix}.mp4"
                out_ass = job_work / "captions" / f"{manifest.job_id}_{suffix}.ass"
                if comp is not None:
                    comp.output_path = out_mp4
                    comp.subtitle_path = out_ass
                manifest.exports["compilation"] = out_mp4
                logger.info(
                    "[Stage 4] Dry-run native %s compilation -> '%s'",
                    suffix,
                    out_mp4,
                )
            else:
                logger.info(
                    "[Stage 4] Compilation mode (%s) yielded 0 matched segments for '%s'; skipping render.",
                    manifest.clip_mode,
                    manifest.job_id,
                )
            self._record_stage(manifest, StageName.SUBTITLES_ASSEMBLY)
            return manifest

        if self.config.publish.enabled and self.config.publish.skip_render_below_min_score:
            render_clips = apply_publish_pre_filter(manifest.clips, self.config.publish)
        else:
            render_clips = list(manifest.clips)

        for clip in manifest.clips:
            if should_skip_clip_render(clip, self.config.publish):
                reason = (
                    "; ".join(clip.publish_check.violations)
                    if clip.publish_check is not None and clip.publish_check.violations
                    else "below publish threshold"
                )
                logger.info(
                    "[Stage 4] Skipping render for '%s' (publish_tier=skip: %s)",
                    clip.clip_id,
                    reason,
                )
                continue
            if clip.subtitles_path is None:
                clip.subtitles_path = job_work / "captions" / f"{clip.clip_id}.ass"
            if clip.rendered_path is None:
                clip.rendered_path = job_work / "clips" / f"{clip.clip_id}.mp4"

        if dry_run:
            logger.info(
                "[Stage 4] Dry-run Subtitles & Assembly: prepared %d/%d clip spec(s) using ffmpeg='%s'",
                len(render_clips),
                len(manifest.clips),
                self.config.binaries.ffmpeg,
            )
            if self._can_run_optional_module(
                self.config.pipeline.enable_editly_compilation,
                "editly_compilation",
                self.config.vendor_repos.editly,
                manifest,
                "skipping Editly compilation reel",
            ):
                manifest.exports["compilation"] = job_exports / "compilation.mp4"
                logger.info(
                    "[Stage 4] Editly compilation stub: -> '%s'",
                    manifest.exports["compilation"],
                )
            self._record_stage(manifest, StageName.SUBTITLES_ASSEMBLY)
            return manifest

        from assembly.captions import (
            resolve_clip_audio_stems,
            resolve_clip_transcript,
            resolve_clip_video_path,
        )

        slicing_cfg = self.config.assembly.slicing
        slice_results: dict[str, SliceResult] = {}
        media_meta_by_path: dict[Path, Any] = {}
        source_fps: float | None = None
        source_width: int | None = None

        unique_sources: list[Path] = []
        for clip in render_clips:
            src = resolve_clip_video_path(clip, manifest.source_path)
            if src not in unique_sources and src.is_file():
                unique_sources.append(src)
        if not unique_sources and render_clips and manifest.source_path.is_file():
            unique_sources.append(manifest.source_path)

        if render_clips and unique_sources and self._module_installed("av"):
            slicer = VideoSlicer(self.config)
            for src_path in unique_sources:
                try:
                    meta = slicer.inspect_media(src_path)
                    media_meta_by_path[src_path] = meta
                    if source_fps is None:
                        source_fps = meta.fps
                    if source_width is None:
                        source_width = meta.width
                except Exception as exc:
                    logger.debug("[Stage 4] PyAV inspect_media skipped for '%s': %s", src_path, exc)
            if slicing_cfg.use_intermediate_raw_slice:
                slice_target = (
                    manifest
                    if len(render_clips) == len(manifest.clips)
                    else manifest.model_copy(update={"clips": render_clips})
                )
                slice_results = slicer.slice_clips(slice_target)
        elif render_clips and slicing_cfg.use_intermediate_raw_slice:
            logger.warning(
                "[Stage 4] PyAV ('av') or source file unavailable; FFmpeg will seek directly on '%s'",
                manifest.source_path,
            )

        tracking_map = {}
        if manifest.tracking_data_path is not None and manifest.tracking_data_path.is_file():
            tracking_doc = TrackingDocument.load(manifest.tracking_data_path)
            tracking_map = {c.clip_id: c for c in tracking_doc.clips}
            if source_fps is None:
                source_fps = tracking_doc.fps
            if source_width is None:
                source_width = tracking_doc.frame_width

        has_per_clip_transcript = any(
            self._per_clip_transcript_path(job_work, c.clip_id).is_file()
            or (
                c.clip_source_path is not None
                and (c.clip_source_path.parent / c.clip_source_path.stem / "transcript.json").is_file()
            )
            for c in render_clips
        )
        has_global_transcript = (
            manifest.transcript_path is not None and manifest.transcript_path.is_file()
        )
        subs_ready = (has_global_transcript or has_per_clip_transcript) and self._module_installed("pysubs2")
        ffmpeg_ready = self._executable_exists(self.config.binaries.ffmpeg)
        if not dry_run:
            for clip in render_clips:
                if (not subs_ready) and clip.subtitles_path is not None and not clip.subtitles_path.is_file():
                    clip.subtitles_path = None
                if (not subs_ready or not ffmpeg_ready) and clip.rendered_path is not None and not clip.rendered_path.is_file():
                    clip.rendered_path = None
        if render_clips and subs_ready:
            transcript = (
                TranscriptDocument.load(manifest.transcript_path)
                if has_global_transcript and manifest.transcript_path is not None
                else TranscriptDocument(backend=self.config.resolve_asr_backend(), audio_path=manifest.source_path)
            )
            renderer = CaptionRenderer(self.config)
            ffmpeg_ready = self._executable_exists(self.config.binaries.ffmpeg)

            for clip in render_clips:
                clip_tracking = tracking_map.get(clip.clip_id)
                if crop_mode is not None and clip_tracking is not None:
                    if crop_mode == "blurred_bg":
                        clip_tracking = None
                    elif clip_tracking.crop_mode != crop_mode or any(
                        seg.crop_mode != crop_mode for seg in clip_tracking.layout_segments
                    ):
                        clip_tracking = clip_tracking.model_copy(
                            update={"crop_mode": crop_mode, "layout_segments": []}
                        )
                clip_transcript = resolve_clip_transcript(
                    clip,
                    transcript,
                    work_dir=job_work,
                )
                renderer.generate_clip_subtitles(
                    clip,
                    clip_transcript,
                    clip.subtitles_path,
                    clip_tracking=clip_tracking,
                    work_dir=job_work,
                    hook_text=hook_text,
                )
                if ffmpeg_ready:
                    slice_res = slice_results.get(clip.clip_id)
                    use_single_pass = slice_res is None and (not slicing_cfg.use_intermediate_raw_slice)
                    active_video = resolve_clip_video_path(clip, manifest.source_path)
                    input_vid = slice_res.output_path if slice_res is not None else active_video
                    trim_lead = (
                        slice_res.trim_lead_sec
                        if slice_res is not None
                        else (0.0 if use_single_pass else clip.start_sec)
                    )
                    clip_meta = media_meta_by_path.get(active_video)
                    audio_override, accompaniment_override = resolve_clip_audio_stems(
                        clip,
                        active_video=active_video,
                        fallback_vocals=manifest.vocals_path,
                        fallback_accompaniment=manifest.accompaniment_path,
                        require_existing=True,
                    )
                    renderer.render_clip(
                        clip,
                        input_vid,
                        clip.rendered_path,
                        clip_tracking=clip_tracking,
                        audio_override=audio_override,
                        accompaniment_path=accompaniment_override,
                        trim_lead_sec=trim_lead,
                        source_fps=clip_meta.fps if clip_meta is not None else source_fps,
                        source_width=clip_meta.width if clip_meta is not None else source_width,
                        container_start_sec=clip_meta.start_time_sec if clip_meta is not None else 0.0,
                        audio_start_time_sec=clip_meta.audio_start_time_sec if clip_meta is not None else None,
                        use_single_pass=use_single_pass,
                        has_audio=(clip_meta.audio_codec is not None) if clip_meta is not None else True,
                    )
            if not ffmpeg_ready:
                logger.warning(
                    "[Stage 4] FFmpeg executable '%s' not found on PATH; skipping clip rendering",
                    self.config.binaries.ffmpeg,
                )
        elif render_clips:
            logger.warning(
                "[Stage 4] pysubs2 or transcript unavailable; keeping planned subtitles/rendered paths"
            )

        EditlyCompilationBuilder(self.config).build_compilation(
            manifest,
            allow_fallback=True,
            dry_run=False,
        )

        self._record_stage(manifest, StageName.SUBTITLES_ASSEMBLY)
        return manifest

    def stage_5_enhance_export(
        self,
        manifest: JobManifest,
        *,
        dry_run: bool = False,
        campaign_rules_path: Path | None = None,
    ) -> JobManifest:
        """Stage 5: AI Enhance & Export (Real-ESRGAN, RIFE, Kdenlive, Shotcut, OpenCut)."""
        from post.enhancer import VideoEnhancer
        from post.project_exporters import ProjectExporter
        from post.publish_checker import PublishChecker, format_publish_summary_table
        from post.scoreboard import ScoreboardManager
        from vision.highlight_finder import should_skip_clip_render

        job_work = self._job_work_dir(manifest)
        job_exports = self._job_exports_dir(manifest)
        formats = self.config.integrations.export_formats
        exportable_clips = [
            c for c in manifest.clips if not should_skip_clip_render(c, self.config.publish)
        ]

        if dry_run:
            run_realesrgan = self._can_run_optional_module(
                self.config.pipeline.enable_realesrgan,
                "realesrgan",
                self.config.binaries.realesrgan_ncnn_vulkan,
                manifest,
                "keeping rendered clip resolution",
            )
            rife_exec: Path = (
                self.config.binaries.rife_ncnn_vulkan
                if self.config.integrations.rife_backend == "ncnn_vulkan"
                else self.config.venvs.rife_python
            )
            run_rife = self._can_run_optional_module(
                self.config.pipeline.enable_rife,
                "rife",
                rife_exec,
                manifest,
                "keeping source frame rate",
            )
            for clip in exportable_clips:
                if run_realesrgan or run_rife:
                    clip.enhanced_path = clip.enhanced_path or (
                        job_work / "enhanced" / f"{clip.clip_id}.mp4"
                    )
                else:
                    clip.enhanced_path = clip.rendered_path

            if formats.mp4:
                mp4_list = [
                    clip.enhanced_path or clip.rendered_path or (job_exports / f"{clip.clip_id}.mp4")
                    for clip in exportable_clips
                ]
                if (
                    not mp4_list
                    and manifest.compilation is not None
                    and manifest.compilation.output_path is not None
                ):
                    mp4_list = [manifest.compilation.output_path]
                manifest.exports["mp4"] = mp4_list
            if formats.kdenlive:
                manifest.exports["kdenlive"] = job_exports / f"{manifest.job_id}.kdenlive"
            if formats.shotcut:
                manifest.exports["shotcut"] = job_exports / f"{manifest.job_id}.mlt"
            if formats.fcpxml:
                manifest.exports["fcpxml"] = job_exports / f"{manifest.job_id}.fcpxml"
            if formats.otio:
                manifest.exports["otio"] = job_exports / f"{manifest.job_id}.otio"
            if formats.premiere_xml:
                manifest.exports["premiere_xml"] = job_exports / f"{manifest.job_id}_premiere.xml"

            logger.info("[Stage 5] Dry-run Enhance & Export: exports=%s", sorted(manifest.exports.keys()))
            self._record_stage(manifest, StageName.ENHANCE_EXPORT)
            return manifest

        VideoEnhancer(self.config).enhance_manifest(
            manifest,
            allow_fallback=True,
            dry_run=False,
        )

        if formats.mp4:
            mp4_list = [
                clip.enhanced_path or clip.rendered_path or (job_exports / f"{clip.clip_id}.mp4")
                for clip in exportable_clips
            ]
            if (
                not mp4_list
                and manifest.compilation is not None
                and manifest.compilation.output_path is not None
            ):
                mp4_list = [manifest.compilation.output_path]
            manifest.exports["mp4"] = mp4_list

        ProjectExporter(self.config).export_all(manifest)

        if self.config.publish.enabled:
            summary = PublishChecker(
                self.config,
                rules_override=campaign_rules_path,
            ).evaluate_job(manifest)
            logger.info("\n%s", format_publish_summary_table(summary))

        if self.config.scoreboard.enabled and self.config.scoreboard.auto_log_on_export:
            ScoreboardManager(self.config).log_job(manifest)

        logger.info("[Stage 5] Enhance & Export completed: exports=%s", sorted(manifest.exports.keys()))
        self._record_stage(manifest, StageName.ENHANCE_EXPORT)
        return manifest

    def run(
        self,
        manifest: JobManifest,
        *,
        source_url: str | None = None,
        source_urls: Sequence[str] | None = None,
        discover_topic: str | None = None,
        discover_top: int = 4,
        live_from_start: bool = False,
        cookies_path: Path | None = None,
        ignore_archive: bool = False,
        dry_run: bool = False,
        hook_text: str | None = None,
        crop_mode: CropMode | None = None,
        creator_name: str | None = None,
        campaign_rules_path: Path | None = None,
        clip_mode: ClipMode | None = None,
        range_spec: str | None = None,
        topic_prompt: str | None = None,
        condense_mode: StoryCondenseMode | None = None,
        llm_model: str | None = None,
        keywords: str | Sequence[str] | None = None,
        lexicon: str | Path | None = None,
        censor_bleep: bool | None = None,
        supercut_sort: SupercutSortOrder | None = None,
        show_counter: bool | None = None,
    ) -> JobManifest:
        """Validate `manifest` and invoke Stage 1..5 sequentially with checkpointing."""
        from web.task_runtime import TaskCancelledError

        saved_config = self.config
        self.config = self.config.model_copy(deep=True)
        manifest = JobManifest.model_validate(manifest.model_dump())
        if clip_mode is not None:
            manifest.clip_mode = clip_mode
        if llm_model and llm_model.strip():
            self.config.llm.model = llm_model.strip()
        if condense_mode is not None:
            self.config.story.condense_mode = condense_mode
        if censor_bleep is not None:
            self.config.supercut.censor_bleep = bool(censor_bleep)
        if supercut_sort is not None:
            self.config.supercut.sort_order = supercut_sort
        if show_counter is not None:
            self.config.supercut.show_counter = bool(show_counter)
        manifest_file = self._job_work_dir(manifest) / "manifest.json"
        had_prior_manifest = manifest_file.is_file() and (
            StageName.INGEST not in manifest.completed_stages and not manifest.clips
        )
        manifest.status = JobStatus.RUNNING
        if creator_name and creator_name.strip():
            manifest.creator_name = creator_name.strip()

        def checkpoint() -> None:
            if not dry_run:
                manifest.save(manifest_file)

        stage1_done = False
        try:
            self.stage_1_ingest(
                manifest,
                source_url=source_url,
                source_urls=source_urls,
                discover_topic=discover_topic,
                discover_top=discover_top,
                live_from_start=live_from_start,
                cookies_path=cookies_path,
                ignore_archive=ignore_archive,
                dry_run=dry_run,
                range_spec=range_spec,
                topic_prompt=topic_prompt,
            )
            stage1_done = True
            checkpoint()
            self.stage_2_audio_asr(manifest, dry_run=dry_run)
            checkpoint()
            self.stage_3_vision_highlights(
                manifest,
                cookies_path=cookies_path,
                dry_run=dry_run,
                range_spec=range_spec,
                topic_prompt=topic_prompt,
                condense_mode=condense_mode,
                keywords=keywords,
                lexicon=lexicon,
            )
            self._apply_clip_overrides(manifest, hook_text=hook_text, crop_mode=crop_mode)
            checkpoint()
            self.stage_4_subtitles_assembly(
                manifest,
                dry_run=dry_run,
                hook_text=hook_text,
                crop_mode=crop_mode,
            )
            checkpoint()
            self.stage_5_enhance_export(
                manifest,
                dry_run=dry_run,
                campaign_rules_path=campaign_rules_path,
            )
            manifest.status = JobStatus.COMPLETED
            checkpoint()
        except (TaskCancelledError, KeyboardInterrupt):
            manifest.status = JobStatus.CANCELLED
            if stage1_done or not had_prior_manifest:
                checkpoint()
            raise
        except Exception:
            manifest.status = JobStatus.FAILED
            if stage1_done or not had_prior_manifest:
                checkpoint()
            raise
        finally:
            self.config = saved_config

        return manifest


def derive_job_id_from_url(url: str) -> str:
    """Derive a deterministic, filesystem-safe job_id from a VOD URL instead of sharing 'ytdlp_job'."""
    raw = (url or "").strip()
    if not raw:
        return "ytdlp_job"
    try:
        parsed = urlparse(raw)
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"] and qs["v"][0].strip():
            cand = re.sub(r"[^A-Za-z0-9_-]+", "_", qs["v"][0].strip()).strip("_")
            if cand:
                return cand
        parts = [p for p in (parsed.path or "").split("/") if p]
        host = (parsed.hostname or "").lower()
        if host in {"youtu.be", "www.youtu.be"} and parts:
            cand = re.sub(r"[^A-Za-z0-9_-]+", "_", parts[0]).strip("_")
            if cand:
                return cand
        for prefix in ("live", "shorts", "embed", "v", "videos"):
            if prefix in parts:
                idx = parts.index(prefix)
                if idx + 1 < len(parts):
                    cand = re.sub(r"[^A-Za-z0-9_-]+", "_", parts[idx + 1]).strip("_")
                    if cand:
                        return cand
        if parts:
            tail = re.sub(r"[^A-Za-z0-9_-]+", "_", parts[-1]).strip("_")[:64]
            if tail and tail.lower() not in {"watch", "live", "video", "videos"}:
                return tail
    except Exception:
        pass
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"ytdlp_{digest}"


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for OmniClips Studio pipeline runs."""
    parser = argparse.ArgumentParser(description="OmniClips Studio 5-stage pipeline orchestrator")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument(
        "--source",
        "--local",
        dest="source",
        type=Path,
        help="Input local video/audio source path",
    )
    parser.add_argument(
        "--source-url",
        "--url",
        dest="source_url",
        type=str,
        help="Optional Stage 1 source URL for yt-dlp",
    )
    parser.add_argument("--live-from-start", action="store_true", help="Download livestream from start via yt-dlp")
    parser.add_argument(
        "--ingest-mode",
        choices=("auto", "single_pass", "two_pass_heatmap", "two_pass_audio"),
        default=None,
        help="Override RFC-003 Stage 1 ingestion strategy",
    )
    parser.add_argument(
        "--single-pass",
        action="store_true",
        help="Force legacy single-pass full download (shorthand for --ingest-mode single_pass)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore archive.txt deduplication when ingesting a URL",
    )
    parser.add_argument("--cookies", type=Path, help="Path to Netscape cookies.txt for yt-dlp")
    parser.add_argument("--manifest", type=Path, help="Existing JobManifest JSON file to resume/run")
    parser.add_argument("--job-id", type=str, help="Job identifier (defaults to source filename stem or URL video ID)")
    parser.add_argument("--max-clips", type=int, default=None, help="Override highlights.max_clips")
    parser.add_argument("--asr", choices=("whisper_cpp", "whisper_stable"), help="Override ASR backend")
    parser.add_argument("--denoise", action="store_true", help="Enable Demucs + DeepFilterNet")
    parser.add_argument("--diarize", action="store_true", help="Enable pyannote speaker diarization")
    parser.add_argument("--upscale", action="store_true", help="Enable Real-ESRGAN facecam upscaling")
    parser.add_argument("--fps60", action="store_true", help="Enable RIFE 60fps interpolation")
    parser.add_argument("--compilation", action="store_true", help="Enable Editly compilation export")
    parser.add_argument(
        "--hook",
        type=str,
        default=None,
        help="Opening hook title text override for generated clips",
    )
    parser.add_argument(
        "--crop-mode",
        choices=("blurred_bg", "split_facecam_gameplay", "vertical_9_16", "facecam_punchin", "fullscreen"),
        default=None,
        help="Override clip framing crop_mode",
    )
    parser.add_argument(
        "--creator",
        type=str,
        default=None,
        help="Creator/channel name recorded on JobManifest",
    )
    parser.add_argument(
        "--campaign",
        type=Path,
        default=None,
        help="Optional external campaign rules YAML/JSON override",
    )
    parser.add_argument(
        "--only-publish-ready",
        action="store_true",
        help="Skip rendering clips pre-classified below min_publish_score / max_dead_air_ratio",
    )
    parser.add_argument(
        "--clip-mode",
        choices=("highlights", "one_part_story", "supercut_keywords", "thematic_compilation"),
        default=None,
        help="RFC-005 curation mode (default: highlights)",
    )
    parser.add_argument(
        "--range",
        dest="range_spec",
        type=str,
        default=None,
        help="Time range for one_part_story mode (e.g. '01:12:00-01:15:30')",
    )
    parser.add_argument(
        "--topic-prompt",
        type=str,
        default=None,
        help="Natural-language topic prompt for one_part_story or thematic_compilation",
    )
    parser.add_argument(
        "--condense-mode",
        choices=("none", "local_dead_air", "llm_narrative"),
        default=None,
        help="Override story.condense_mode for one_part_story",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="Override llm.model ID for this run",
    )
    parser.add_argument(
        "--keywords",
        type=str,
        default=None,
        help="Comma-separated keywords/regex for supercut_keywords mode",
    )
    parser.add_argument(
        "--lexicon",
        type=str,
        default=None,
        help="JSON lexicon path or preset name (e.g. id_profanity, gaming_hype)",
    )
    parser.add_argument(
        "--censor-bleep",
        action="store_true",
        help="Replace matched supercut censor_spans with a 1 kHz bleep tone",
    )
    parser.add_argument(
        "--supercut-sort",
        choices=("chronological", "energy_desc", "build_up"),
        default=None,
        help="Override supercut.sort_order (chronological, energy_desc, build_up)",
    )
    parser.add_argument(
        "--no-counter",
        action="store_true",
        help="Disable Layer=2 #1..#N counter badge overlay in supercut_keywords",
    )
    parser.add_argument(
        "--urls",
        nargs="+",
        type=str,
        default=None,
        help="Explicit multi-VOD URLs for thematic_compilation mode",
    )
    parser.add_argument(
        "--discover-topic",
        type=str,
        default=None,
        help="Auto-discover top non-archived VODs via DiscoveryRadar for thematic_compilation",
    )
    parser.add_argument(
        "--discover-top",
        type=int,
        default=4,
        help="Number of top non-archived VODs to ingest with --discover-topic (default: 4)",
    )
    parser.add_argument("--watermark", action="store_true", help="Enable full-video PNG watermark overlay (cut before outro)")
    parser.add_argument("--watermark-path", type=Path, default=None, help="Custom watermark PNG path")
    parser.add_argument("--watermark-scale", type=float, default=None, help="Watermark resize scale factor (0.1..2.0)")
    parser.add_argument("--watermark-opacity", type=float, default=None, help="Watermark opacity (0.0..1.0)")
    parser.add_argument("--outro", action="store_true", help="Append outro video after the main clip/compilation")
    parser.add_argument("--outro-path", type=Path, default=None, help="Custom outro video path")
    parser.add_argument("--outro-scale", type=float, default=None, help="Outro video resize scale factor (0.1..2.0)")
    parser.add_argument("--outro-opacity", type=float, default=None, help="Outro video opacity (0.0..1.0)")
    parser.add_argument(
        "--pack",
        type=str,
        default=None,
        help="Apply a shareable OmniClips Pack ID or file path ephemerally for this run",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run stage skeleton without writing files")
    return parser


def build_scoreboard_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for `orchestrator.py scoreboard log|update|report`."""
    config_parent = argparse.ArgumentParser(add_help=False)
    config_parent.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Path to config.yaml",
    )

    parser = argparse.ArgumentParser(
        prog="orchestrator.py scoreboard",
        parents=[config_parent],
        description="OmniClips Studio RFC-004 local performance scoreboard CLI",
    )
    sub = parser.add_subparsers(dest="scoreboard_action", required=True)

    p_log = sub.add_parser("log", parents=[config_parent], help="Log all clips from a job manifest")
    p_log.add_argument("--job-id", type=str, required=True, help="Job ID under paths.work_dir")

    p_upd = sub.add_parser("update", parents=[config_parent], help="Update performance metrics for a clip")
    p_upd.add_argument("--clip-uid", type=str, required=True, help="Clip UID formatted as '{job_id}:{clip_id}'")
    p_upd.add_argument("--posted-at", type=str, default=None, help="ISO-8601 post timestamp")
    p_upd.add_argument("--platform", type=str, default=None, help="Target platform (tiktok/shorts/reels)")
    p_upd.add_argument("--post-url", type=str, default=None, help="Published post URL")
    p_upd.add_argument("--views-24h", type=int, default=None, help="24h view count")
    p_upd.add_argument("--views-72h", type=int, default=None, help="72h view count")
    p_upd.add_argument("--avg-watch-pct", type=float, default=None, help="Average watch percentage")
    p_upd.add_argument("--likes", type=int, default=None, help="Like count")
    p_upd.add_argument("--notes", type=str, default=None, help="Editorial notes")

    sub.add_parser("report", parents=[config_parent], help="Print grouped scoreboard analytics report")

    p_taste = sub.add_parser(
        "taste",
        parents=[config_parent],
        help="Inspect, recompute, or reset the closed-loop Creator Taste profile",
    )
    p_taste.add_argument("--fit", action="store_true", help="Recompute and save the taste profile now")
    p_taste.add_argument("--reset", action="store_true", help="Reset learned taste weights to neutral defaults")
    p_taste.add_argument(
        "--clear-edits",
        action="store_true",
        help="Also delete logged Clip Studio edit events when used with --reset",
    )
    return parser


def _format_taste_status(profile: Any, *, enabled: bool, active: bool, edits_count: int) -> str:
    state = "active" if active else ("learning" if enabled else "disabled")
    lines = [
        f"Creator Taste status: {state}",
        f"  Samples: {profile.sample_count} (scoreboard={profile.scoreboard_samples}, edits={profile.edit_samples}, log_events={edits_count})",
        f"  Confidence: {profile.confidence:.0%}",
        f"  Preferred duration: {profile.preferred_duration_sec:.1f}s | pace: {profile.preferred_wps:.2f} words/s",
        f"  Preferred framing: {profile.preferred_crop_mode or 'neutral'}",
        "  Weights: "
        + ", ".join(f"{k}={v:.2f}x" for k, v in profile.weights.model_dump().items()),
    ]
    if profile.boost_keywords:
        lines.append("  Boost keywords: " + ", ".join(f"{k}({v:+.2f})" for k, v in profile.boost_keywords.items()))
    if profile.penalty_keywords:
        lines.append(
            "  Penalty keywords: " + ", ".join(f"{k}({v:+.2f})" for k, v in profile.penalty_keywords.items())
        )
    if profile.insights:
        lines.append("  Insights:")
        for insight in profile.insights:
            lines.append(f"    - {insight}")
    return "\n".join(lines)


def build_taste_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for `orchestrator.py taste [status|fit|reset]`."""
    config_parent = argparse.ArgumentParser(add_help=False)
    config_parent.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Path to config.yaml",
    )

    parser = argparse.ArgumentParser(
        prog="orchestrator.py taste",
        parents=[config_parent],
        description="OmniClips Studio closed-loop Creator Taste CLI",
    )
    sub = parser.add_subparsers(dest="taste_action")
    sub.add_parser("status", parents=[config_parent], help="Show current Creator Taste profile")
    sub.add_parser("fit", parents=[config_parent], help="Recompute and save Creator Taste profile")
    p_reset = sub.add_parser("reset", parents=[config_parent], help="Reset Creator Taste weights to neutral")
    p_reset.add_argument(
        "--clear-edits",
        action="store_true",
        help="Also delete logged Clip Studio edit events",
    )
    return parser


def _run_taste_cli(
    argv: Sequence[str],
    *,
    default_config: Path = Path("config.yaml"),
) -> int:
    from vision.creator_taste import CreatorTasteEngine

    parser = build_taste_arg_parser()
    args = parser.parse_args(list(argv))
    config_path = getattr(args, "config", default_config)
    config = load_config(config_path)
    engine = CreatorTasteEngine(config)
    action = args.taste_action or "status"

    if action == "reset":
        profile = engine.reset(clear_edits=bool(getattr(args, "clear_edits", False)))
        print(f"Reset Creator Taste profile -> '{engine.profile_path}'")
    elif action == "fit":
        profile = engine.fit_and_save()
        print(f"Fitted Creator Taste profile -> '{engine.profile_path}'")
    else:
        profile = engine.load_profile() or engine.fit()

    active = engine.load_active_profile() is not None
    edits_count = len(engine.load_edit_events())
    print(_format_taste_status(profile, enabled=config.creator_taste.enabled, active=active, edits_count=edits_count))
    return 0


def build_pack_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for `orchestrator.py pack list|export|inspect|import|apply|delete`."""
    config_parent = argparse.ArgumentParser(add_help=False)
    config_parent.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Path to config.yaml",
    )

    parser = argparse.ArgumentParser(
        prog="orchestrator.py pack",
        parents=[config_parent],
        description="OmniClips Studio Shareable Packs CLI",
    )
    sub = parser.add_subparsers(dest="pack_action", required=True)

    sub.add_parser("list", parents=[config_parent], help="List installed and built-in packs")

    p_exp = sub.add_parser("export", parents=[config_parent], help="Bundle current workspace into a shareable pack")
    p_exp.add_argument("--id", dest="pack_id", type=str, default=None, help="Pack slug ID (defaults to slugified name)")
    p_exp.add_argument("--name", type=str, required=True, help="Display name")
    p_exp.add_argument("--version", type=str, default="1.0.0", help="Pack semantic version")
    p_exp.add_argument("--author", type=str, default="", help="Author handle")
    p_exp.add_argument("--description", type=str, default="", help="Short pack description")
    p_exp.add_argument("--tags", type=str, default="", help="Comma-separated tags")
    p_exp.add_argument("--output", type=Path, default=None, help="Output .ocpack.zip or .ocpack.json path")
    p_exp.add_argument("--no-captions", action="store_true", help="Exclude caption style & .ass template")
    p_exp.add_argument("--no-vocab", action="store_true", help="Exclude vocab_overrides.json")
    p_exp.add_argument("--no-lexicons", action="store_true", help="Exclude supercut lexicons")
    p_exp.add_argument("--no-publish", action="store_true", help="Exclude publish thresholds & campaign rules")
    p_exp.add_argument("--lexicons", type=str, default=None, help="Comma-separated lexicon names to include")

    p_ins = sub.add_parser("inspect", parents=[config_parent], help="Inspect a pack by ID or file path")
    p_ins.add_argument("target", type=str, help="Pack ID or path to .ocpack.zip / .ocpack.json")

    p_imp = sub.add_parser("import", parents=[config_parent], help="Validate and install a pack file")
    p_imp.add_argument("file", type=Path, help="Path to .ocpack.zip or .ocpack.json")
    p_imp.add_argument("--apply", action="store_true", help="Also apply pack after importing")
    p_imp.add_argument("--mode", choices=("merge", "replace"), default="merge", help="Apply mode (default: merge)")

    p_app = sub.add_parser("apply", parents=[config_parent], help="Apply a pack to the workspace")
    p_app.add_argument("target", type=str, help="Pack ID or file path")
    p_app.add_argument("--mode", choices=("merge", "replace"), default="merge", help="Merge or replace vocab/lexicons")
    p_app.add_argument("--components", type=str, default=None, help="Comma-separated subset: captions,vocab,lexicons,publish")
    p_app.add_argument("--no-persist", action="store_true", help="Do not persist changes to config.yaml")

    p_del = sub.add_parser("delete", parents=[config_parent], help="Delete a user-installed pack")
    p_del.add_argument("pack_id", type=str, help="User pack ID to delete")
    return parser


def _run_pack_cli(
    argv: Sequence[str],
    *,
    default_config: Path = Path("config.yaml"),
) -> int:
    from post.packs import (
        PackManager,
        parse_pack_bytes,
        serialize_pack_json,
        serialize_pack_zip,
        slugify_pack_id,
    )

    parser = build_pack_arg_parser()
    args = parser.parse_args(list(argv))
    config_path = getattr(args, "config", default_config)
    config = load_config(config_path)
    manager = PackManager(config, config_path=config_path)

    if args.pack_action == "list":
        packs = manager.list_packs()
        if not packs:
            print("No OmniClips Packs found.")
            return 0
        for item in packs:
            origin = "built-in" if item["builtin"] else "user"
            comps = ",".join(item["components"]) or "empty"
            print(f"{item['pack_id']} ({item['version']}, {origin}) — {item['name']} [{comps}]")
        return 0

    if args.pack_action == "export":
        pack_id = args.pack_id or slugify_pack_id(args.name)
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        lex_names = [n.strip() for n in args.lexicons.split(",") if n.strip()] if args.lexicons else None
        pack = manager.build_pack_from_workspace(
            pack_id=pack_id,
            name=args.name,
            version=args.version,
            author=args.author,
            description=args.description,
            tags=tags,
            include_captions=not args.no_captions,
            include_vocab=not args.no_vocab,
            include_lexicons=not args.no_lexicons,
            include_publish=not args.no_publish,
            lexicon_names=lex_names,
        )
        saved_path = manager.save_pack(pack)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if args.output.suffix.lower() == ".json":
                args.output.write_bytes(serialize_pack_json(pack))
            else:
                args.output.write_bytes(serialize_pack_zip(pack))
            print(f"Exported pack '{pack.metadata.pack_id}' -> '{args.output}' (installed at '{saved_path}')")
        else:
            print(f"Exported pack '{pack.metadata.pack_id}' -> '{saved_path}'")
        return 0

    if args.pack_action == "inspect":
        pack, is_builtin = manager.load_pack(args.target)
        print(
            f"Pack: {pack.metadata.name} ({pack.metadata.pack_id} v{pack.metadata.version}, "
            f"{'built-in' if is_builtin else 'user'})"
        )
        if pack.metadata.author:
            print(f"  Author: {pack.metadata.author}")
        if pack.metadata.description:
            print(f"  Description: {pack.metadata.description}")
        print(f"  Captions: {'yes' if pack.captions else 'no'} | ASS template: {'yes' if pack.captions and pack.captions.ass_template else 'no'}")
        print(f"  Vocab overrides: {len(pack.vocab_overrides or {})}")
        print(f"  Lexicons: {', '.join(lx.name for lx in (pack.lexicons or [])) or 'none'}")
        print(f"  Publish rules: {pack.publish.rules.name if pack.publish and pack.publish.rules else ('thresholds' if pack.publish else 'no')}")
        return 0

    if args.pack_action == "import":
        pack = parse_pack_bytes(args.file.read_bytes(), filename=args.file.name)
        saved_path = manager.save_pack(pack)
        print(f"Imported pack '{pack.metadata.pack_id}' v{pack.metadata.version} -> '{saved_path}'")
        if args.apply:
            summary = manager.apply_pack(pack, mode=args.mode, persist_config=True)
            print(f"Applied '{summary['pack_id']}' ({summary['mode']}): {', '.join(summary['applied_components'])}")
        return 0

    if args.pack_action == "apply":
        pack, _ = manager.load_pack(args.target)
        comps = [c.strip() for c in args.components.split(",") if c.strip()] if args.components else None
        summary = manager.apply_pack(
            pack,
            mode=args.mode,
            components=comps,
            persist_config=not args.no_persist,
        )
        print(
            f"Applied pack '{summary['pack_id']}' ({summary['mode']}): "
            f"{', '.join(summary['applied_components'])} "
            f"(vocab={summary['vocab_count']}, lexicons={len(summary['lexicons_written'])}, "
            f"config_persisted={summary['config_persisted']})"
        )
        return 0

    manager.delete_pack(args.pack_id)
    print(f"Deleted pack '{args.pack_id}'")
    return 0


def _run_scoreboard_cli(
    argv: Sequence[str],
    *,
    default_config: Path = Path("config.yaml"),
) -> int:
    from post.scoreboard import ScoreboardManager, format_scoreboard_report
    from vision.creator_taste import CreatorTasteEngine

    parser = build_scoreboard_arg_parser()
    args = parser.parse_args(list(argv))
    config_path = getattr(args, "config", default_config)
    config = load_config(config_path)
    manager = ScoreboardManager(config)

    if args.scoreboard_action == "log":
        manifest_path = config.paths.work_dir / args.job_id / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found for job '{args.job_id}': '{manifest_path}'")
        manifest = JobManifest.load(manifest_path)
        logged = manager.log_job(manifest)
        print(f"Logged {len(logged)} clip(s) from '{args.job_id}' -> '{manager.csv_path}'")
        return 0

    if args.scoreboard_action == "update":
        updated = manager.update_entry(
            args.clip_uid,
            posted_at=args.posted_at,
            platform=args.platform,
            post_url=args.post_url,
            views_24h=args.views_24h,
            views_72h=args.views_72h,
            avg_watch_pct=args.avg_watch_pct,
            likes=args.likes,
            notes=args.notes,
        )
        print(
            f"Updated '{updated.clip_uid}' (platform={updated.platform}, "
            f"views_24h={updated.views_24h}, views_72h={updated.views_72h})"
        )
        return 0

    if args.scoreboard_action == "taste":
        engine = CreatorTasteEngine(config)
        if args.reset:
            profile = engine.reset(clear_edits=bool(args.clear_edits))
            print(f"Reset Creator Taste profile -> '{engine.profile_path}'")
        elif args.fit:
            profile = engine.fit_and_save()
            print(f"Fitted Creator Taste profile -> '{engine.profile_path}'")
        else:
            profile = engine.load_profile() or engine.fit()
        active = engine.load_active_profile() is not None
        edits_count = len(engine.load_edit_events())
        print(
            _format_taste_status(
                profile,
                enabled=config.creator_taste.enabled,
                active=active,
                edits_count=edits_count,
            )
        )
        return 0

    report = manager.build_report()
    print(format_scoreboard_report(report))
    return 0


def build_discover_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for `orchestrator.py discover`."""
    config_parent = argparse.ArgumentParser(add_help=False)
    config_parent.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Path to config.yaml",
    )

    parser = argparse.ArgumentParser(
        prog="orchestrator.py discover",
        parents=[config_parent],
        description="OmniClips Studio RFC-004 keyless yt-dlp discovery radar CLI",
    )
    parser.add_argument("--query", type=str, required=True, help="Search query or YouTube channel/playlist URL")
    parser.add_argument(
        "--mode",
        choices=("vod", "live"),
        default="vod",
        help="Discovery mode: trending VODs (views/hr) or active livestreams",
    )
    parser.add_argument("--hours", type=int, default=None, help="Lookback window in hours for VOD mode")
    parser.add_argument("--top", type=int, default=None, help="Maximum ranked candidates to display")
    parser.add_argument("--fetch-limit", type=int, default=None, help="Max flat-playlist entries to inspect")
    parser.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Save JSON discovery snapshot under paths.work_dir",
    )
    parser.add_argument(
        "--pick",
        type=int,
        default=None,
        help="1-based candidate index to immediately ingest and process",
    )
    parser.add_argument("--cookies", type=Path, default=None, help="Path to Netscape cookies.txt for yt-dlp")
    parser.add_argument("--force", action="store_true", help="Ignore archive.txt deduplication when picking")
    parser.add_argument("--job-id", type=str, default=None, help="Optional job identifier for --pick")
    parser.add_argument("--max-clips", type=int, default=None, help="Override highlights.max_clips for --pick")
    parser.add_argument("--creator", type=str, default=None, help="Override manifest.creator_name for --pick")
    parser.add_argument("--hook", type=str, default=None, help="Opening hook title override for --pick")
    parser.add_argument(
        "--crop-mode",
        choices=("blurred_bg", "split_facecam_gameplay", "vertical_9_16", "facecam_punchin", "fullscreen"),
        default=None,
        help="Override clip crop_mode for --pick",
    )
    parser.add_argument("--campaign", type=Path, default=None, help="Optional campaign rules YAML/JSON for --pick")
    parser.add_argument(
        "--only-publish-ready",
        action="store_true",
        help="Skip rendering clips below min_publish_score for --pick",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run pipeline dry-run after --pick")
    return parser


def _run_discover_cli(
    argv: Sequence[str],
    *,
    default_config: Path = Path("config.yaml"),
) -> int:
    from ingest.discovery import (
        DiscoveryRadar,
        format_discovery_table,
        pick_discovery_candidate,
    )

    parser = build_discover_arg_parser()
    args = parser.parse_args(list(argv))
    config_path = getattr(args, "config", default_config)
    config = load_config(config_path)

    radar = DiscoveryRadar(config)
    candidates = radar.discover(
        args.query,
        mode=args.mode,
        hours=args.hours,
        top=args.top,
        fetch_limit=args.fetch_limit,
        cookies_path=args.cookies,
        save_snapshot=args.save,
    )
    print(format_discovery_table(candidates, mode=args.mode))

    if args.pick is None:
        return 0

    try:
        chosen = pick_discovery_candidate(candidates, args.pick)
    except ValueError as exc:
        parser.error(str(exc))

    if args.max_clips is not None:
        config.highlights.max_clips = args.max_clips
    if args.only_publish_ready:
        config.publish.skip_render_below_min_score = True
    if args.campaign is not None:
        from post.publish_checker import load_campaign_rules

        config.publish.rules = load_campaign_rules(args.campaign)

    job_id = args.job_id or derive_job_id_from_url(chosen.url)
    resolved_creator = (
        args.creator.strip()
        if args.creator and args.creator.strip()
        else (chosen.channel or None)
    )
    manifest = JobManifest(
        job_id=job_id,
        source_path=config.paths.raw_dir / f"{job_id}.mp4",
        source_url=chosen.url,
        creator_name=resolved_creator,
        discovery_candidate=chosen,
    )
    result = OmniClipsOrchestrator(config).run(
        manifest,
        source_url=chosen.url,
        live_from_start=(args.mode == "live"),
        cookies_path=args.cookies,
        ignore_archive=args.force,
        dry_run=args.dry_run,
        hook_text=args.hook,
        crop_mode=args.crop_mode,
        creator_name=resolved_creator,
        campaign_rules_path=args.campaign,
    )
    logger.info(
        "Discovery pick '%s' finished job '%s' with status=%s",
        chosen.video_id,
        result.job_id,
        result.status.value,
    )
    return 0


def _split_top_level_subcommand(
    raw_argv: Sequence[str],
    command_name: str,
) -> tuple[bool, list[str], Path]:
    """Detect a top-level subcommand while honoring a leading `--config` flag."""
    tokens = list(raw_argv)
    default_cfg = Path("config.yaml")
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--config" and idx + 1 < len(tokens):
            default_cfg = Path(tokens[idx + 1])
            idx += 2
            continue
        if tok.startswith("--config="):
            default_cfg = Path(tok.split("=", 1)[1])
            idx += 1
            continue
        if tok == command_name:
            return True, tokens[idx + 1 :], default_cfg
        return False, tokens, default_cfg
    return False, tokens, default_cfg


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for executing the OmniClips Studio orchestrator."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    is_sb, sb_argv, sb_default_cfg = _split_top_level_subcommand(raw_argv, "scoreboard")
    if is_sb:
        return _run_scoreboard_cli(sb_argv, default_config=sb_default_cfg)

    is_taste, taste_argv, taste_default_cfg = _split_top_level_subcommand(raw_argv, "taste")
    if is_taste:
        return _run_taste_cli(taste_argv, default_config=taste_default_cfg)

    is_pack, pack_argv, pack_default_cfg = _split_top_level_subcommand(raw_argv, "pack")
    if is_pack:
        return _run_pack_cli(pack_argv, default_config=pack_default_cfg)

    is_disc, disc_argv, disc_default_cfg = _split_top_level_subcommand(raw_argv, "discover")
    if is_disc:
        return _run_discover_cli(disc_argv, default_config=disc_default_cfg)

    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)

    config = load_config(args.config)
    if args.pack:
        from post.packs import PackManager

        pack_mgr = PackManager(config, config_path=args.config)
        pack_obj, _ = pack_mgr.load_pack(args.pack)
        config = pack_mgr.apply_pack_ephemeral(pack_obj, work_dir=config.paths.work_dir)
    if args.only_publish_ready:
        config.publish.skip_render_below_min_score = True
    if args.llm_model:
        config.llm.model = args.llm_model
    if args.condense_mode:
        config.story.condense_mode = args.condense_mode
    if args.censor_bleep:
        config.supercut.censor_bleep = True
    if args.supercut_sort:
        config.supercut.sort_order = args.supercut_sort
    if args.no_counter:
        config.supercut.show_counter = False
    if args.campaign is not None:
        from post.publish_checker import load_campaign_rules

        config.publish.rules = load_campaign_rules(args.campaign)
    if args.max_clips is not None:
        config.highlights.max_clips = args.max_clips
    if args.single_pass:
        config.ingest.mode = "single_pass"
    elif args.ingest_mode:
        config.ingest.mode = args.ingest_mode
    if args.asr:
        config.pipeline.asr_backend = args.asr
        if config.audio.asr_backend is not None:
            config.audio.asr_backend = args.asr
    if args.denoise:
        config.pipeline.enable_demucs = True
        config.pipeline.enable_deepfilternet = True
        if config.audio.enable_demucs is not None:
            config.audio.enable_demucs = True
        if config.audio.enable_deepfilternet is not None:
            config.audio.enable_deepfilternet = True
    if args.diarize:
        config.pipeline.enable_diarization = True
        if config.audio.enable_diarization is not None:
            config.audio.enable_diarization = True
    if args.upscale:
        config.pipeline.enable_realesrgan = True
    if args.fps60:
        config.pipeline.enable_rife = True
    if args.compilation:
        config.pipeline.enable_editly_compilation = True
    if args.watermark:
        config.assembly.branding.watermark.enabled = True
    if args.watermark_path is not None:
        config.assembly.branding.watermark.image_path = args.watermark_path
    if args.watermark_scale is not None:
        config.assembly.branding.watermark.scale = args.watermark_scale
    if args.watermark_opacity is not None:
        config.assembly.branding.watermark.opacity = args.watermark_opacity
    if args.outro:
        config.assembly.branding.outro.enabled = True
    if args.outro_path is not None:
        config.assembly.branding.outro.video_path = args.outro_path
    if args.outro_scale is not None:
        config.assembly.branding.outro.scale = args.outro_scale
    if args.outro_opacity is not None:
        config.assembly.branding.outro.opacity = args.outro_opacity

    effective_clip_mode: ClipMode | None = args.clip_mode
    if (args.urls or args.discover_topic) and effective_clip_mode in (None, "highlights"):
        effective_clip_mode = "thematic_compilation"
    effective_topic_prompt = args.topic_prompt
    if (not effective_topic_prompt) and args.discover_topic:
        effective_topic_prompt = args.discover_topic

    if args.manifest:
        manifest = JobManifest.load(args.manifest)
        if args.job_id:
            manifest.job_id = args.job_id
    elif args.source:
        raw_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", args.source.stem).strip("._-")[:64] or "local_job"
        job_id = args.job_id or raw_stem
        manifest = JobManifest(job_id=job_id, source_path=args.source)
    elif args.source_url:
        job_id = args.job_id or derive_job_id_from_url(args.source_url)
        manifest = JobManifest(
            job_id=job_id,
            source_path=config.paths.raw_dir / f"{job_id}.mp4",
        )
    elif args.urls:
        first_id = derive_job_id_from_url(args.urls[0])
        job_id = args.job_id or f"thematic_{first_id}"
        manifest = JobManifest(
            job_id=job_id,
            source_path=config.paths.raw_dir / f"{job_id}.mp4",
        )
    elif args.discover_topic:
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", args.discover_topic.strip().lower()).strip("_")[:24] or "topic"
        digest = hashlib.sha1(args.discover_topic.strip().encode("utf-8")).hexdigest()[:6]
        job_id = args.job_id or f"thematic_{slug}_{digest}"
        manifest = JobManifest(
            job_id=job_id,
            source_path=config.paths.raw_dir / f"{job_id}.mp4",
        )
    else:
        parser.error("Provide --source/--local, --source-url/--url, --urls, --discover-topic, or --manifest.")

    if args.creator and args.creator.strip():
        manifest.creator_name = args.creator.strip()
    if effective_clip_mode is not None:
        manifest.clip_mode = effective_clip_mode

    merged_urls = list(args.urls or [])
    if args.source_url and merged_urls and args.source_url not in merged_urls:
        merged_urls.insert(0, args.source_url)
    effective_source_urls = merged_urls or None
    effective_single_url = None if effective_source_urls else args.source_url

    result = OmniClipsOrchestrator(config).run(
        manifest,
        source_url=effective_single_url,
        source_urls=effective_source_urls,
        discover_topic=args.discover_topic,
        discover_top=args.discover_top,
        live_from_start=args.live_from_start,
        cookies_path=args.cookies,
        ignore_archive=args.force,
        dry_run=args.dry_run,
        hook_text=args.hook,
        crop_mode=args.crop_mode,
        creator_name=args.creator,
        campaign_rules_path=args.campaign,
        clip_mode=effective_clip_mode,
        range_spec=args.range_spec,
        topic_prompt=effective_topic_prompt,
        condense_mode=args.condense_mode,
        llm_model=args.llm_model,
        keywords=args.keywords,
        lexicon=args.lexicon,
        censor_bleep=True if args.censor_bleep else None,
        supercut_sort=args.supercut_sort,
        show_counter=False if args.no_counter else None,
    )
    logger.info(
        "Job '%s' finished with status=%s (stages=%d, skipped=%s)",
        result.job_id,
        result.status.value,
        len(result.completed_stages),
        result.skipped_modules,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
