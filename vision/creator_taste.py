"""Closed-loop 'Creator Taste' learner combining Scoreboard outcomes and Clip Studio edits."""

from __future__ import annotations

import logging
import math
import re
import statistics
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from schemas import (
    AppConfig,
    CreatorEditEvent,
    CreatorTasteProfile,
    CreatorTasteWeights,
    CropMode,
    JobManifest,
    ScoreboardEntry,
    _atomic_write_text,
)

logger = logging.getLogger("omniclips.vision.creator_taste")

_VALID_CROP_MODES: frozenset[str] = frozenset(
    {
        "vertical_9_16",
        "split_facecam_gameplay",
        "fullscreen",
        "facecam_punchin",
        "blurred_bg",
    }
)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "your",
        "you",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "just",
        "when",
        "what",
        "who",
        "how",
        "why",
        "all",
        "out",
        "into",
        "over",
        "they",
        "them",
        "his",
        "her",
        "its",
        "our",
        "can",
        "will",
        "about",
        "there",
        "their",
        "then",
        "than",
        "got",
        "get",
        "yang",
        "dan",
        "ini",
        "itu",
        "dari",
        "untuk",
        "dengan",
        "kalau",
        "bisa",
        "jadi",
        "ada",
        "aja",
        "dia",
        "aku",
        "gua",
        "gue",
        "kamu",
    }
)
_KEYWORD_TOKEN_RE = re.compile(r"[a-z0-9]{3,24}")

_TASTE_LOCKS_GUARD = threading.Lock()
_TASTE_LOCKS: dict[Path, threading.RLock] = {}


def _get_taste_lock(path: Path) -> threading.RLock:
    resolved = path.resolve()
    with _TASTE_LOCKS_GUARD:
        lock = _TASTE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _TASTE_LOCKS[resolved] = lock
        return lock


def resolve_taste_profile_path(config: AppConfig) -> Path:
    """Resolve `creator_taste.profile_path` inside `paths.data_dir` when using the default path."""
    raw = Path(config.creator_taste.profile_path)
    if raw.is_absolute():
        return raw
    if raw.parts == ("data", "creator_taste_profile.json"):
        return config.paths.data_dir / "creator_taste_profile.json"
    return raw


def resolve_taste_edits_path(config: AppConfig) -> Path:
    """Resolve `creator_taste.edits_log_path` inside `paths.data_dir` when using the default path."""
    raw = Path(config.creator_taste.edits_log_path)
    if raw.is_absolute():
        return raw
    if raw.parts == ("data", "creator_taste_edits.jsonl"):
        return config.paths.data_dir / "creator_taste_edits.jsonl"
    return raw


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def extract_taste_keywords(text: str | None) -> list[str]:
    """Extract normalized alphanumeric tokens (len 3..24) excluding common stopwords."""
    if not text:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for tok in _KEYWORD_TOKEN_RE.findall(text.lower()):
        if tok in _STOPWORDS or tok.isdigit():
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _compute_outcome_value(entry: ScoreboardEntry) -> float | None:
    """Combine 24h/72h views, watch retention, and like-rate into a log-scaled outcome score."""
    reach: float | None = None
    if entry.views_72h is not None and entry.views_24h is not None:
        reach = 0.65 * math.log1p(entry.views_72h) + 0.35 * math.log1p(entry.views_24h)
    elif entry.views_72h is not None:
        reach = math.log1p(entry.views_72h)
    elif entry.views_24h is not None:
        reach = math.log1p(entry.views_24h)

    watch = (
        _clamp(float(entry.avg_watch_pct) / 100.0, 0.0, 1.5)
        if entry.avg_watch_pct is not None
        else None
    )
    if reach is None and watch is None:
        return None

    score = 0.0
    if reach is not None and watch is not None:
        score = 0.72 * reach + 0.28 * (watch * 8.0)
    elif reach is not None:
        score = reach
    else:
        assert watch is not None
        score = watch * 8.0

    denom = entry.views_72h if entry.views_72h is not None else entry.views_24h
    if entry.likes is not None and denom and denom > 0:
        like_rate = _clamp(float(entry.likes) / float(denom), 0.0, 0.5)
        score += 0.35 * like_rate

    return score


def _normalize_targets(raw_values: Sequence[float]) -> list[float]:
    """Robustly normalize outcomes using median + MAD/std and squash via `tanh` into `[-1, 1]`."""
    if not raw_values:
        return []
    med = float(statistics.median(raw_values))
    abs_devs = [abs(v - med) for v in raw_values]
    mad = float(statistics.median(abs_devs))
    scale = mad * 1.4826
    if scale < 1e-6:
        scale = float(statistics.pstdev(raw_values)) if len(raw_values) > 1 else 0.0
    if scale < 1e-6:
        return [0.0 for _ in raw_values]
    return [math.tanh((v - med) / max(scale, 1e-6)) for v in raw_values]


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute safe Pearson correlation in `[-1.0, 1.0]`, returning `0.0` for constant inputs."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    denom = math.sqrt(dx * dy)
    if denom < 1e-9:
        return 0.0
    return _clamp(num / denom, -1.0, 1.0)


def format_taste_prompt_guidance(profile: CreatorTasteProfile) -> str:
    """Format strictly sanitized numeric & alphanumeric-only guidance for LLM highlight prompts."""
    if profile.confidence <= 0.0:
        return ""
    lines = [
        "CREATOR PREFERENCE SIGNALS (learned from past performance and edits):",
        f"- Target duration around {profile.preferred_duration_sec:.0f}s (confidence {profile.confidence:.0%}).",
        f"- Preferred speaking pace around {profile.preferred_wps:.1f} words/sec.",
    ]
    if profile.preferred_crop_mode in _VALID_CROP_MODES:
        lines.append(f"- Preferred framing layout: {profile.preferred_crop_mode}.")

    w = profile.weights
    emphases: list[str] = []
    if w.hook_quality >= 1.12:
        emphases.append("strong opening 0-3s hook")
    if w.dead_air_penalty >= 1.12:
        emphases.append("minimal dead air and tight pacing")
    if w.rms_dynamics >= 1.12:
        emphases.append("high energy vocal peaks")
    if w.lexical_energy >= 1.12:
        emphases.append("expressive hype wording")
    if w.speaker_banter >= 1.12:
        emphases.append("multi-speaker banter")
    if w.heatmap >= 1.12:
        emphases.append("high replay-heatmap peaks")
    if emphases:
        lines.append("- Emphasize: " + ", ".join(emphases) + ".")

    safe_boost = [k for k in profile.boost_keywords if _KEYWORD_TOKEN_RE.fullmatch(k)][:8]
    if safe_boost:
        lines.append("- Historically engaging topic words: " + ", ".join(safe_boost) + ".")
    return "\n".join(lines) + "\n"


def create_edit_event(
    *,
    job_id: str,
    clip_id: str,
    action: str,
    old_duration_sec: float | None = None,
    new_duration_sec: float | None = None,
    delta_start_sec: float | None = None,
    delta_end_sec: float | None = None,
    old_crop_mode: CropMode | None = None,
    new_crop_mode: CropMode | None = None,
    hook_changed: bool = False,
    hook_text: str | None = None,
    applied_jump_cuts: bool | None = None,
    snapped_to_words: bool = False,
) -> CreatorEditEvent:
    """Build a validated `CreatorEditEvent` with a unique ID and UTC timestamp."""
    safe_action = action if action in ("patch_clip", "rerender_clip", "edit_subtitles") else "patch_clip"
    return CreatorEditEvent(
        event_id=f"edit_{uuid.uuid4().hex[:12]}",
        recorded_at=datetime.now(timezone.utc),
        job_id=job_id,
        clip_id=clip_id,
        action=safe_action,  # type: ignore[arg-type]
        old_duration_sec=round(old_duration_sec, 3) if old_duration_sec is not None else None,
        new_duration_sec=round(new_duration_sec, 3) if new_duration_sec is not None else None,
        delta_start_sec=round(delta_start_sec, 3) if delta_start_sec is not None else None,
        delta_end_sec=round(delta_end_sec, 3) if delta_end_sec is not None else None,
        old_crop_mode=old_crop_mode,
        new_crop_mode=new_crop_mode,
        hook_changed=bool(hook_changed),
        hook_text=hook_text,
        applied_jump_cuts=applied_jump_cuts,
        snapped_to_words=bool(snapped_to_words),
    )


class CreatorTasteEngine:
    """Fits, persists, and queries closed-loop Creator Taste scoring weights."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.profile_path = resolve_taste_profile_path(config)
        self.edits_path = resolve_taste_edits_path(config)
        self._profile_lock = _get_taste_lock(self.profile_path)
        self._edits_lock = _get_taste_lock(self.edits_path)

    def load_edit_events(self) -> list[CreatorEditEvent]:
        """Load persisted Clip Studio edit events, safely skipping any corrupted lines."""
        with self._edits_lock:
            if not self.edits_path.is_file():
                return []
            events: list[CreatorEditEvent] = []
            for raw_line in self.edits_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    events.append(CreatorEditEvent.model_validate_json(line))
                except Exception:
                    continue
            return events

    def record_edit_event(self, event: CreatorEditEvent) -> CreatorEditEvent:
        """Append a Clip Studio edit event and auto-update the Creator Taste profile if enabled."""
        with self._edits_lock:
            self.edits_path.parent.mkdir(parents=True, exist_ok=True)
            with self.edits_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(event.model_dump_json() + "\n")
                fh.flush()
        if self.config.creator_taste.enabled and self.config.creator_taste.auto_update:
            try:
                self.fit_and_save()
            except Exception as exc:
                logger.warning("[CreatorTaste] Auto-update after edit event failed: %s", exc)
        return event

    def load_profile(self) -> CreatorTasteProfile | None:
        """Load persisted profile JSON if present and valid."""
        with self._profile_lock:
            if not self.profile_path.is_file():
                return None
            try:
                return CreatorTasteProfile.load(self.profile_path)
            except Exception as exc:
                logger.warning("[CreatorTaste] Failed loading profile '%s': %s", self.profile_path, exc)
                return None

    def load_active_profile(self) -> CreatorTasteProfile | None:
        """Return the profile only when enabled, warmed up (`>= min_samples`), and confident."""
        cfg = self.config.creator_taste
        if not cfg.enabled:
            return None
        profile = self.load_profile()
        if profile is None:
            return None
        if profile.sample_count < cfg.min_samples or profile.confidence <= 0.0:
            return None
        return profile

    def _load_manifest_clip_map(self, job_id: str, cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
        if job_id in cache:
            return cache[job_id]
        clip_map: dict[str, Any] = {}
        manifest_file = self.config.paths.work_dir / job_id / "manifest.json"
        if manifest_file.is_file():
            try:
                manifest = JobManifest.load(manifest_file)
                clip_map = {c.clip_id: c for c in manifest.clips}
            except Exception:
                clip_map = {}
        cache[job_id] = clip_map
        return clip_map

    def fit(
        self,
        *,
        entries: Sequence[ScoreboardEntry] | None = None,
        edit_events: Sequence[CreatorEditEvent] | None = None,
    ) -> CreatorTasteProfile:
        """Fit a regularized Creator Taste profile from Scoreboard metrics and Clip Studio edits."""
        cfg = self.config.creator_taste
        base_target_dur = _clamp(float(self.config.highlights.target_duration_sec), 10.0, 120.0)
        if entries is None:
            from post.scoreboard import ScoreboardManager

            entries = ScoreboardManager(self.config).load_entries()
        if edit_events is None:
            edit_events = self.load_edit_events()

        scored_rows: list[tuple[ScoreboardEntry, float]] = []
        for entry in entries:
            raw_y = _compute_outcome_value(entry)
            if raw_y is not None:
                scored_rows.append((entry, raw_y))

        raw_targets = [y for _, y in scored_rows]
        norm_targets = _normalize_targets(raw_targets)
        sb_count = len(scored_rows)
        edit_count = len(edit_events)
        total_samples = sb_count + edit_count
        effective_n = float(sb_count) + 0.5 * float(edit_count)

        if total_samples < cfg.min_samples or effective_n <= 0.0:
            waiting_msg = (
                f"Collecting feedback ({total_samples}/{cfg.min_samples} samples needed before scoring adapts)."
            )
            return CreatorTasteProfile(
                updated_at=datetime.now(timezone.utc),
                sample_count=total_samples,
                scoreboard_samples=sb_count,
                edit_samples=edit_count,
                confidence=0.0,
                preferred_duration_sec=round(base_target_dur, 2),
                preferred_wps=2.9,
                preferred_crop_mode=None,
                crop_mode_bias={},
                weights=CreatorTasteWeights(),
                boost_keywords={},
                penalty_keywords={},
                insights=[waiting_msg],
            )

        confidence = round(
            _clamp(effective_n / (effective_n + float(cfg.prior_strength)), 0.0, 1.0),
            4,
        )

        # Accumulators
        manifest_cache: dict[str, dict[str, Any]] = {}
        dur_weighted_sum = 0.0
        dur_weight_total = 0.0
        wps_weighted_sum = 0.0
        wps_weight_total = 0.0
        crop_scores: dict[str, list[tuple[float, float]]] = {}
        keyword_outcomes: dict[str, list[float]] = {}

        feature_pairs: dict[str, tuple[list[float], list[float]]] = {
            "duration": ([], []),
            "pacing": ([], []),
            "lexical_energy": ([], []),
            "rms_dynamics": ([], []),
            "hook_quality": ([], []),
            "speaker_banter": ([], []),
            "dead_air_penalty": ([], []),
            "heatmap": ([], []),
        }

        def _add_feature(name: str, x: float | None, y: float) -> None:
            if x is None or not math.isfinite(x):
                return
            feature_pairs[name][0].append(float(x))
            feature_pairs[name][1].append(float(y))

        for (entry, _raw_y), y in zip(scored_rows, norm_targets, strict=True):
            clip = self._load_manifest_clip_map(entry.job_id, manifest_cache).get(entry.clip_id)
            feats: dict[str, float] = (
                dict(clip.scoring_features) if clip is not None and clip.scoring_features else {}
            )

            dur_val = entry.duration_sec if entry.duration_sec > 0.0 else feats.get("duration_sec")
            if dur_val is not None and 5.0 <= float(dur_val) <= 120.0:
                pos_w = max(0.05, 1.0 + y)
                dur_weighted_sum += float(dur_val) * pos_w
                dur_weight_total += pos_w
                _add_feature("duration", feats.get("duration_score"), y)

            wps_val = feats.get("wps")
            if wps_val is not None and 0.5 <= float(wps_val) <= 7.0:
                pos_w = max(0.05, 1.0 + y)
                wps_weighted_sum += float(wps_val) * pos_w
                wps_weight_total += pos_w
                _add_feature("pacing", feats.get("pacing_score"), y)

            _add_feature("lexical_energy", feats.get("lexical_energy_score"), y)
            _add_feature("rms_dynamics", feats.get("rms_score"), y)

            hook_val = entry.hook_score if entry.hook_score is not None else feats.get("hook_score")
            _add_feature("hook_quality", hook_val, y)

            if "speaker_bonus" in feats:
                _add_feature("speaker_banter", feats.get("speaker_bonus"), y)
            elif clip is not None and clip.speakers:
                _add_feature("speaker_banter", 5.0 if len(clip.speakers) >= 2 else 2.5, y)

            da_val = (
                entry.dead_air_ratio
                if entry.dead_air_ratio is not None
                else feats.get("dead_air_ratio")
            )
            if da_val is not None:
                # Higher dead air should correlate negatively with y; invert so positive corr boosts penalty weight.
                _add_feature("dead_air_penalty", -float(da_val), y)

            hm_val = (
                clip.heatmap_score
                if clip is not None and clip.heatmap_score is not None
                else feats.get("hm_boost")
            )
            _add_feature("heatmap", hm_val, y)

            if entry.crop_mode in _VALID_CROP_MODES:
                crop_scores.setdefault(entry.crop_mode, []).append((y, 1.0))

            text_parts = [entry.hook_text]
            if clip is not None and clip.title:
                text_parts.append(clip.title)
            for kw in extract_taste_keywords(" ".join(text_parts)):
                keyword_outcomes.setdefault(kw, []).append(y)

        # Incorporate Clip Studio edits with 0.5 weight
        jump_cut_true = 0
        jump_cut_false = 0
        hook_edits = 0
        for ev in edit_events:
            if ev.new_duration_sec is not None and 5.0 <= ev.new_duration_sec <= 120.0:
                if ev.old_duration_sec is None or abs(ev.new_duration_sec - ev.old_duration_sec) >= 0.25:
                    dur_weighted_sum += float(ev.new_duration_sec) * 0.5
                    dur_weight_total += 0.5
            if (
                ev.old_crop_mode
                and ev.new_crop_mode
                and ev.old_crop_mode != ev.new_crop_mode
            ):
                if ev.new_crop_mode in _VALID_CROP_MODES:
                    crop_scores.setdefault(ev.new_crop_mode, []).append((0.65, 0.5))
                if ev.old_crop_mode in _VALID_CROP_MODES:
                    crop_scores.setdefault(ev.old_crop_mode, []).append((-0.45, 0.5))
            if ev.applied_jump_cuts is True:
                jump_cut_true += 1
            elif ev.applied_jump_cuts is False:
                jump_cut_false += 1
            if ev.hook_changed:
                hook_edits += 1
                for kw in extract_taste_keywords(ev.hook_text):
                    keyword_outcomes.setdefault(kw, []).append(0.35)

        prior_w = float(cfg.prior_strength) * 0.6
        preferred_duration = (
            (dur_weighted_sum + base_target_dur * prior_w) / (dur_weight_total + prior_w)
            if dur_weight_total > 0.0
            else base_target_dur
        )
        preferred_duration = round(_clamp(preferred_duration, 10.0, 120.0), 2)

        preferred_wps = (
            (wps_weighted_sum + 2.9 * prior_w) / (wps_weight_total + prior_w)
            if wps_weight_total > 0.0
            else 2.9
        )
        preferred_wps = round(_clamp(preferred_wps, 1.2, 5.5), 2)

        # Compute regularized scoring weight multipliers
        weights_dict: dict[str, float] = {}
        for feat_name, (xs, ys) in feature_pairs.items():
            if len(xs) >= 2:
                corr = _pearson_corr(xs, ys)
                shrink = len(xs) / (len(xs) + float(cfg.prior_strength))
                mult = 1.0 + 0.65 * corr * shrink
            else:
                mult = 1.0
            weights_dict[feat_name] = round(_clamp(mult, 0.55, 1.65), 3)

        if jump_cut_true or jump_cut_false:
            jc_delta = (jump_cut_true - jump_cut_false) * 0.06
            weights_dict["dead_air_penalty"] = round(
                _clamp(weights_dict["dead_air_penalty"] + jc_delta, 0.55, 1.65), 3
            )
        if hook_edits:
            weights_dict["hook_quality"] = round(
                _clamp(weights_dict["hook_quality"] + min(0.25, hook_edits * 0.04), 0.55, 1.65), 3
            )

        weights = CreatorTasteWeights.model_validate(weights_dict)

        # Crop mode biases in [-6.0, +6.0]
        crop_mode_bias: dict[str, float] = {}
        for mode, pairs in sorted(crop_scores.items()):
            w_sum = sum(w for _, w in pairs)
            if w_sum <= 0.0:
                continue
            mean_y = sum(val * w for val, w in pairs) / w_sum
            shrunk = mean_y * (w_sum / (w_sum + 2.5))
            crop_mode_bias[mode] = round(_clamp(shrunk * 6.0, -6.0, 6.0), 2)

        preferred_crop_mode: CropMode | None = None
        if crop_mode_bias:
            best_mode, best_bias = max(crop_mode_bias.items(), key=lambda item: item[1])
            if best_bias >= 0.35 and best_mode in _VALID_CROP_MODES:
                preferred_crop_mode = best_mode  # type: ignore[assignment]

        # Keyword weights (must appear >= 2 times across clips/edits)
        boost_kw: dict[str, float] = {}
        penalty_kw: dict[str, float] = {}
        for kw, vals in keyword_outcomes.items():
            if len(vals) < 2:
                continue
            mean_y = sum(vals) / len(vals)
            shrunk = mean_y * (len(vals) / (len(vals) + 2.0))
            pts = round(_clamp(shrunk * 2.5, -2.0, 2.0), 2)
            if pts >= 0.25:
                boost_kw[kw] = pts
            elif pts <= -0.25:
                penalty_kw[kw] = pts

        boost_kw = dict(sorted(boost_kw.items(), key=lambda item: item[1], reverse=True)[:15])
        penalty_kw = dict(sorted(penalty_kw.items(), key=lambda item: item[1])[:10])

        insights: list[str] = [
            f"Learned from {sb_count} scored clip(s) and {edit_count} Clip Studio edit(s) ({confidence:.0%} confidence).",
            f"Optimal clip length shifted to ~{preferred_duration:.0f}s (pacing ~{preferred_wps:.1f} words/sec).",
        ]
        if preferred_crop_mode is not None:
            insights.append(
                f"Top-performing framing: {preferred_crop_mode} ({crop_mode_bias[preferred_crop_mode]:+.1f} pts bias)."
            )
        weight_items = sorted(weights.model_dump().items(), key=lambda item: abs(item[1] - 1.0), reverse=True)
        if weight_items and abs(weight_items[0][1] - 1.0) >= 0.05:
            top_name, top_mult = weight_items[0]
            direction = "boosts" if top_mult > 1.0 else "softens"
            insights.append(f"Strongest signal: {top_name.replace('_', ' ')} ({direction} at {top_mult:.2f}x).")
        if boost_kw:
            insights.append(
                "Winning hook keywords: " + ", ".join(list(boost_kw.keys())[:5]) + "."
            )

        return CreatorTasteProfile(
            updated_at=datetime.now(timezone.utc),
            sample_count=total_samples,
            scoreboard_samples=sb_count,
            edit_samples=edit_count,
            confidence=confidence,
            preferred_duration_sec=preferred_duration,
            preferred_wps=preferred_wps,
            preferred_crop_mode=preferred_crop_mode,
            crop_mode_bias=crop_mode_bias,
            weights=weights,
            boost_keywords=boost_kw,
            penalty_keywords=penalty_kw,
            insights=insights,
        )

    def fit_and_save(
        self,
        *,
        entries: Sequence[ScoreboardEntry] | None = None,
        edit_events: Sequence[CreatorEditEvent] | None = None,
    ) -> CreatorTasteProfile:
        """Fit Creator Taste profile and persist atomically to `profile_path`."""
        with self._profile_lock:
            profile = self.fit(entries=entries, edit_events=edit_events)
            profile.save(self.profile_path)
            logger.info(
                "[CreatorTaste] Updated profile '%s' (samples=%d, confidence=%.2f, target_dur=%.1fs)",
                self.profile_path,
                profile.sample_count,
                profile.confidence,
                profile.preferred_duration_sec,
            )
            return profile

    def reset(self, *, clear_edits: bool = False) -> CreatorTasteProfile:
        """Reset learned weights back to neutral defaults (optionally clearing logged edit events)."""
        with self._edits_lock:
            if clear_edits and self.edits_path.is_file():
                self.edits_path.unlink(missing_ok=True)
        with self._profile_lock:
            base_target = _clamp(float(self.config.highlights.target_duration_sec), 10.0, 120.0)
            neutral = CreatorTasteProfile(
                updated_at=datetime.now(timezone.utc),
                sample_count=0,
                scoreboard_samples=0,
                edit_samples=0,
                confidence=0.0,
                preferred_duration_sec=round(base_target, 2),
                preferred_wps=2.9,
                preferred_crop_mode=None,
                crop_mode_bias={},
                weights=CreatorTasteWeights(),
                boost_keywords={},
                penalty_keywords={},
                insights=["Creator Taste reset to neutral defaults."],
            )
            _atomic_write_text(self.profile_path, neutral.model_dump_json(indent=2))
            return neutral
