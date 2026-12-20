"""RFC-004 local publish quality gate, campaign rule compliance checker, and caption pack builder."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

import yaml

from schemas import (
    AppConfig,
    CampaignRulesConfig,
    ClipSpec,
    JobManifest,
    PublishCheckReport,
    PublishTier,
    TranscriptDocument,
    WordTimestamp,
)

logger = logging.getLogger("omniclips.post.publish_checker")


def load_campaign_rules(path: Path) -> CampaignRulesConfig:
    """Load and validate an external campaign rules YAML or JSON override."""
    if not path.is_file():
        raise FileNotFoundError(f"Campaign rules file not found: '{path}'")
    raw_data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Campaign rules file '{path}' must contain a YAML/JSON mapping at root.")
    if "publish" in raw_data and isinstance(raw_data["publish"], dict) and "rules" in raw_data["publish"]:
        candidate = raw_data["publish"]["rules"]
    elif "rules" in raw_data and isinstance(raw_data["rules"], dict):
        candidate = raw_data["rules"]
    else:
        candidate = raw_data
    return CampaignRulesConfig.model_validate(candidate)


def compute_clip_publish_score(clip: ClipSpec) -> float:
    """Resolve effective publish score in `[0.0, 100.0]` from clip scoring fields."""
    raw = getattr(clip, "score", None)
    if raw is None:
        raw = clip.virality_score
    if raw is None:
        raw = clip.hook_score
    if raw is None:
        raw = 0.0
    return round(max(0.0, min(100.0, float(raw))), 2)


def inspect_rendered_clip_media(
    media_path: Path,
    ffprobe_bin: str = "ffprobe",
) -> tuple[float | None, int | None, int | None]:
    """Inspect `(duration_sec, width, height)` of a rendered clip via PyAV or `ffprobe`."""
    if not media_path.is_file():
        return None, None, None

    try:
        import av

        with av.open(str(media_path)) as container:
            duration_sec: float | None = None
            width: int | None = None
            height: int | None = None

            if container.duration is not None and container.duration > 0:
                duration_sec = float(container.duration) / float(av.time_base)

            if container.streams.video:
                vs = container.streams.video[0]
                raw_w = getattr(vs.codec_context, "width", None) or getattr(vs, "width", None)
                raw_h = getattr(vs.codec_context, "height", None) or getattr(vs, "height", None)
                if raw_w and int(raw_w) > 0:
                    width = int(raw_w)
                if raw_h and int(raw_h) > 0:
                    height = int(raw_h)
                if duration_sec is None and vs.duration is not None and vs.time_base is not None:
                    cand = float(vs.duration * vs.time_base)
                    if cand > 0.0:
                        duration_sec = cand

            return (
                round(duration_sec, 3) if duration_sec is not None else None,
                width,
                height,
            )
    except Exception:
        pass

    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "stream=width,height:format=duration",
                "-of",
                "json",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, None, None
        payload = json.loads(proc.stdout)
        width = None
        height = None
        for stream in payload.get("streams", []) or []:
            if not isinstance(stream, dict):
                continue
            sw = stream.get("width")
            sh = stream.get("height")
            if sw and sh and int(sw) > 0 and int(sh) > 0:
                width = int(sw)
                height = int(sh)
                break
        duration_sec = None
        raw_dur = (payload.get("format") or {}).get("duration")
        if raw_dur is not None:
            parsed = float(raw_dur)
            if parsed > 0.0:
                duration_sec = round(parsed, 3)
        return duration_sec, width, height
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, json.JSONDecodeError):
        return None, None, None


def _extract_clip_words_text(
    clip: ClipSpec,
    transcript_words: Sequence[WordTimestamp],
) -> str:
    """Collect transcript words overlapping `clip` (checking section-offset fallback if needed)."""
    if not transcript_words:
        return ""
    def _word_in_edit_spans(ws: float, we: float) -> bool:
        if not clip.edit_segments:
            return True
        return any(we > seg.start_sec + 1e-6 and ws < seg.end_sec - 1e-6 for seg in clip.edit_segments)

    local_words = [
        w.word.strip()
        for w in transcript_words
        if w.end > clip.start_sec + 1e-6
        and w.start < clip.end_sec - 1e-6
        and _word_in_edit_spans(w.start, w.end)
        and w.word.strip()
    ]
    if not local_words and clip.section_offset_sec > 0.0:
        off = float(clip.section_offset_sec)
        vod_s = off + clip.start_sec
        vod_e = off + clip.end_sec
        local_words = [
            w.word.strip()
            for w in transcript_words
            if w.end > vod_s + 1e-6
            and w.start < vod_e - 1e-6
            and _word_in_edit_spans(w.start - off, w.end - off)
            and w.word.strip()
        ]
    return " ".join(local_words)


def _find_banned_phrases(text: str, banned_phrases: Sequence[str]) -> list[str]:
    """Return banned phrases matched case-insensitively on word boundaries."""
    if not text.strip() or not banned_phrases:
        return []
    matches: list[str] = []
    seen: set[str] = set()
    for raw_phrase in banned_phrases:
        cleaned = " ".join(str(raw_phrase).strip().split())
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        pattern = re.compile(
            r"(?<!\w)" + r"\s+".join(re.escape(tok) for tok in cleaned.split()) + r"(?!\w)",
            flags=re.IGNORECASE,
        )
        if pattern.search(text):
            seen.add(key)
            matches.append(cleaned)
    return matches


def _words_from_doc(doc: TranscriptDocument | None) -> list[WordTimestamp]:
    if doc is None:
        return []
    if doc.words:
        return list(doc.words)
    return [w for seg in doc.segments for w in seg.words]


class PublishChecker:
    """Evaluates rendered or candidate clips against quality thresholds and campaign rules."""

    def __init__(
        self,
        config: AppConfig,
        *,
        rules_override: CampaignRulesConfig | Path | None = None,
    ) -> None:
        self.config = config
        self.publish_cfg = config.publish
        if isinstance(rules_override, CampaignRulesConfig):
            self.rules = rules_override
        elif rules_override is not None:
            self.rules = load_campaign_rules(Path(rules_override))
        else:
            self.rules = config.publish.rules

    def evaluate_clip(
        self,
        clip: ClipSpec,
        manifest: JobManifest,
        *,
        transcript_words: Sequence[WordTimestamp] | None = None,
    ) -> PublishCheckReport:
        """Validate `clip`, assign `publish_tier` / `publish_ready` / `publish_check`, and return report."""
        violations: list[str] = []
        warnings: list[str] = []

        media_path = clip.enhanced_path or clip.rendered_path
        probed_dur: float | None = None
        probed_w: int | None = None
        probed_h: int | None = None
        media_exists = media_path is not None and media_path.is_file()
        if media_exists and media_path is not None:
            probed_dur, probed_w, probed_h = inspect_rendered_clip_media(
                media_path,
                ffprobe_bin=self.config.binaries.ffprobe,
            )

        checked_duration = (
            float(probed_dur) if probed_dur is not None else float(clip.effective_duration_sec)
        )
        if checked_duration < self.rules.min_duration_sec:
            violations.append(
                f"Duration {checked_duration:.2f}s below min_duration_sec ({self.rules.min_duration_sec:.2f}s)"
            )
        elif checked_duration > self.rules.max_duration_sec:
            violations.append(
                f"Duration {checked_duration:.2f}s exceeds max_duration_sec ({self.rules.max_duration_sec:.2f}s)"
            )

        if media_exists and self.rules.require_vertical_1080x1920:
            if probed_w is not None and probed_h is not None:
                if (probed_w, probed_h) != (1080, 1920):
                    violations.append(
                        f"Dimensions {probed_w}x{probed_h} do not match required 1080x1920"
                    )
            else:
                warnings.append(
                    f"Unable to probe video dimensions for '{media_path}' during vertical aspect check"
                )

        if clip.audio_stats is not None:
            gain = clip.audio_stats.applied_gain_db
            gain_val = float(gain) if gain is not None else 0.0
            target_lufs = float(self.config.assembly.audio.target_lufs)
            target_tp = float(self.config.assembly.audio.true_peak_dbtp)
            tp_in = clip.audio_stats.input_true_peak_dbtp
            is_peak_capped_dynamic = (
                self.config.assembly.audio.loudnorm_mode != "off"
                and tp_in is not None
                and gain is not None
                and gain_val > 0.0
                and abs((float(tp_in) + gain_val) - target_tp) <= 0.15
            )
            if clip.audio_stats.input_lufs is not None and not is_peak_capped_dynamic:
                effective_lufs = float(clip.audio_stats.input_lufs) + gain_val
                if abs(effective_lufs - target_lufs) > self.rules.lufs_tolerance_db:
                    violations.append(
                        f"Loudness {effective_lufs:.2f} LUFS outside {target_lufs:.1f} +/- "
                        f"{self.rules.lufs_tolerance_db:.1f} dB"
                    )
            if tp_in is not None:
                effective_tp = float(tp_in) + gain_val
                if effective_tp > self.rules.max_true_peak_dbtp:
                    violations.append(
                        f"True peak {effective_tp:.2f} dBTP exceeds max_true_peak_dbtp "
                        f"({self.rules.max_true_peak_dbtp:.2f} dBTP)"
                    )

        words_text = _extract_clip_words_text(clip, transcript_words or ())
        combined_text = " ".join(
            part for part in (words_text, clip.title or "", clip.hook_text or "") if part
        )
        for matched in _find_banned_phrases(combined_text, self.rules.banned_phrases):
            violations.append(f"Banned phrase matched: '{matched}'")

        creator = (manifest.creator_name or "").strip()
        if creator:
            tmpl = str(self.rules.credit_template or "")
            credit_line = tmpl.replace("{creator}", creator) if "{creator}" in tmpl else f"Credit: {creator}"
        else:
            credit_line = ""
            if self.rules.require_creator_credit:
                warnings.append("Missing manifest.creator_name while require_creator_credit=True")

        hashtags = [
            tag if tag.startswith("#") else f"#{tag}"
            for raw_tag in self.rules.required_hashtags
            if (tag := str(raw_tag).strip())
        ]
        caption_parts = [
            (clip.hook_text or "").strip(),
            credit_line.strip(),
            " ".join(hashtags).strip(),
        ]
        suggested_caption = "\n".join(part for part in caption_parts if part)

        score = compute_clip_publish_score(clip)
        dead_air_ratio = clip.dead_air_ratio
        dead_air_ok = (dead_air_ratio is None) or (
            dead_air_ratio <= self.publish_cfg.max_dead_air_ratio
        )
        if score < self.publish_cfg.min_publish_score:
            violations.append(
                f"Score {score:.1f} below min_publish_score ({self.publish_cfg.min_publish_score:.1f})"
            )
        if not dead_air_ok and dead_air_ratio is not None:
            violations.append(
                f"Dead air ratio {dead_air_ratio:.2f} exceeds max_dead_air_ratio "
                f"({self.publish_cfg.max_dead_air_ratio:.2f})"
            )

        if not violations and dead_air_ok and score >= self.publish_cfg.tier_a_score:
            tier: PublishTier = "A"
        elif not violations and dead_air_ok and score >= self.publish_cfg.min_publish_score:
            tier = "B"
        else:
            tier = "skip"

        publish_ready = tier in ("A", "B") and len(violations) == 0
        report = PublishCheckReport(
            passed=publish_ready,
            tier=tier,
            score=score,
            dead_air_ratio=dead_air_ratio,
            violations=violations,
            warnings=warnings,
            credit_line=credit_line,
            suggested_caption=suggested_caption,
            checked_duration_sec=round(checked_duration, 3),
        )
        clip.publish_tier = tier
        clip.publish_ready = publish_ready
        clip.publish_check = report
        return report

    def _resolve_job_words(
        self,
        manifest: JobManifest,
        transcript_words: Sequence[WordTimestamp] | TranscriptDocument | None,
    ) -> tuple[list[WordTimestamp], dict[str, list[WordTimestamp]]]:
        if isinstance(transcript_words, TranscriptDocument):
            return _words_from_doc(transcript_words), {}
        if transcript_words is not None:
            return list(transcript_words), {}

        global_words: list[WordTimestamp] = []
        if manifest.transcript_path is not None and manifest.transcript_path.is_file():
            try:
                global_words = _words_from_doc(TranscriptDocument.load(manifest.transcript_path))
            except Exception as exc:
                logger.debug("[Stage 5] Could not load global transcript '%s': %s", manifest.transcript_path, exc)

        per_clip: dict[str, list[WordTimestamp]] = {}
        job_work = self.config.paths.work_dir / manifest.job_id
        for clip in manifest.clips:
            candidates = [job_work / "transcripts" / f"{clip.clip_id}.json"]
            if clip.clip_source_path is not None:
                candidates.append(
                    clip.clip_source_path.parent / clip.clip_source_path.stem / "transcript.json"
                )
            for cand in candidates:
                if cand.is_file():
                    try:
                        per_clip[clip.clip_id] = _words_from_doc(TranscriptDocument.load(cand))
                        break
                    except Exception:
                        continue
        return global_words, per_clip

    def evaluate_job(
        self,
        manifest: JobManifest,
        transcript_words: Sequence[WordTimestamp] | TranscriptDocument | None = None,
        *,
        output_path: Path | None = None,
        write_report: bool = True,
    ) -> dict[str, Any]:
        """Evaluate every clip in `manifest`, populate reports, and write `publish_report.json`."""
        global_words, per_clip_words = self._resolve_job_words(manifest, transcript_words)

        tier_counts: dict[str, int] = {"A": 0, "B": 0, "skip": 0}
        clip_rows: list[dict[str, Any]] = []
        publish_ready_count = 0

        for clip in manifest.clips:
            words_for_clip = per_clip_words.get(clip.clip_id, global_words)
            report = self.evaluate_clip(
                clip,
                manifest,
                transcript_words=words_for_clip,
            )
            tier_counts[report.tier] = tier_counts.get(report.tier, 0) + 1
            if report.passed:
                publish_ready_count += 1
            clip_rows.append(
                {
                    "clip_id": clip.clip_id,
                    "title": clip.title,
                    "crop_mode": clip.crop_mode,
                    "hook_text": clip.hook_text,
                    "publish_tier": report.tier,
                    "publish_ready": report.passed,
                    "report": report.model_dump(mode="json"),
                }
            )

        summary: dict[str, Any] = {
            "job_id": manifest.job_id,
            "creator_name": manifest.creator_name,
            "rules_name": self.rules.name,
            "total_clips": len(manifest.clips),
            "publish_ready_count": publish_ready_count,
            "tier_counts": tier_counts,
            "clips": clip_rows,
        }

        if write_report:
            report_path = output_path or (
                self.config.paths.exports_dir / manifest.job_id / "publish_report.json"
            )
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            manifest.publish_report_path = str(report_path)
            logger.info(
                "[Stage 5] Publish check complete for '%s': ready=%d/%d (A=%d, B=%d, skip=%d) -> '%s'",
                manifest.job_id,
                publish_ready_count,
                len(manifest.clips),
                tier_counts["A"],
                tier_counts["B"],
                tier_counts["skip"],
                report_path,
            )

        return summary


def format_publish_summary_table(summary: dict[str, Any]) -> str:
    """Format a concise terminal publish-readiness summary table."""
    lines = [
        f"Publish Check ({summary.get('job_id', '')}, rules={summary.get('rules_name', 'default')}): "
        f"{summary.get('publish_ready_count', 0)}/{summary.get('total_clips', 0)} ready",
        f"{'Clip':<12} {'Tier':<5} {'Ready':<6} {'Score':>6} {'DeadAir':>8}  Notes",
    ]
    for item in summary.get("clips", []):
        rep = item.get("report") or {}
        score_val = rep.get("score")
        da_val = rep.get("dead_air_ratio")
        score_str = f"{float(score_val):5.1f}" if score_val is not None else "  n/a"
        da_str = f"{float(da_val):6.2f}" if da_val is not None else "   n/a"
        violations = rep.get("violations") or []
        warnings = rep.get("warnings") or []
        notes = "; ".join(violations) if violations else (
            f"warnings={len(warnings)}" if warnings else "ok"
        )
        lines.append(
            f"{str(item.get('clip_id', '')):<12} "
            f"{str(item.get('publish_tier', 'skip')):<5} "
            f"{('yes' if item.get('publish_ready') else 'no'):<6} "
            f"{score_str:>6} {da_str:>8}  {notes}"
        )
    return "\n".join(lines)
