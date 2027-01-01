"""RFC-004 append-only local CSV performance scoreboard ledger and analytics reporter."""

from __future__ import annotations

import csv
import os
import statistics
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from schemas import AppConfig, JobManifest, ScoreboardEntry

SCOREBOARD_COLUMNS: tuple[str, ...] = (
    "clip_uid",
    "job_id",
    "clip_id",
    "source_url",
    "creator",
    "hook_text",
    "crop_mode",
    "duration_sec",
    "hook_score",
    "dead_air_ratio",
    "publish_tier",
    "publish_ready",
    "exported_at",
    "posted_at",
    "platform",
    "post_url",
    "views_24h",
    "views_72h",
    "avg_watch_pct",
    "likes",
    "notes",
)


def resolve_scoreboard_csv_path(config: AppConfig) -> Path:
    """Resolve `scoreboard.csv_path` relative to `paths.data_dir` when using default path."""
    raw_path = Path(config.scoreboard.csv_path)
    if raw_path.is_absolute():
        return raw_path
    if raw_path.parts == ("data", "scoreboard.csv"):
        return config.paths.data_dir / "scoreboard.csv"
    return raw_path


def _opt_str(raw: str | None) -> str | None:
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def _opt_int(raw: str | None) -> int | None:
    val = _opt_str(raw)
    if val is None:
        return None
    normalized = val.replace(",", "").strip()
    try:
        return int(normalized)
    except ValueError:
        return int(round(float(normalized)))


def _opt_float(raw: str | None) -> float | None:
    val = _opt_str(raw)
    return float(val) if val is not None else None


def _opt_bool(raw: str | None) -> bool | None:
    val = _opt_str(raw)
    if val is None:
        return None
    low = val.lower()
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    return None


def _format_csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _parse_iso_datetime(raw: str | None) -> datetime | None:
    text = _opt_str(raw)
    if text is None:
        return None
    normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _summarize_group(entries: Sequence[ScoreboardEntry]) -> dict[str, Any]:
    v24 = [float(e.views_24h) for e in entries if e.views_24h is not None]
    v72 = [float(e.views_72h) for e in entries if e.views_72h is not None]
    watch = [float(e.avg_watch_pct) for e in entries if e.avg_watch_pct is not None]
    return {
        "count": len(entries),
        "views_24h_count": len(v24),
        "mean_views_24h": round(statistics.mean(v24), 2) if v24 else None,
        "median_views_24h": round(statistics.median(v24), 2) if v24 else None,
        "views_72h_count": len(v72),
        "mean_views_72h": round(statistics.mean(v72), 2) if v72 else None,
        "median_views_72h": round(statistics.median(v72), 2) if v72 else None,
        "mean_avg_watch_pct": round(statistics.mean(watch), 2) if watch else None,
    }


_SCOREBOARD_LOCKS_GUARD = threading.Lock()
_SCOREBOARD_LOCKS: dict[Path, threading.RLock] = {}


def _get_scoreboard_lock(csv_path: Path) -> threading.RLock:
    resolved = csv_path.resolve()
    with _SCOREBOARD_LOCKS_GUARD:
        lock = _SCOREBOARD_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _SCOREBOARD_LOCKS[resolved] = lock
        return lock


class ScoreboardManager:
    """Atomic CSV-backed performance scoreboard ledger for exported clips."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        csv_path: Path | str | None = None,
    ) -> None:
        self._config = config
        if csv_path is not None:
            self.csv_path = Path(csv_path)
        elif config is not None:
            self.csv_path = resolve_scoreboard_csv_path(config)
        else:
            raise ValueError("ScoreboardManager requires either `config` or `csv_path`.")
        self._lock = _get_scoreboard_lock(self.csv_path)

    def load_entries(self) -> list[ScoreboardEntry]:
        """Load and validate all rows from the CSV ledger."""
        with self._lock:
            if not self.csv_path.is_file():
                return []
            entries: list[ScoreboardEntry] = []
            with self.csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    if not row or not (row.get("clip_uid") or "").strip():
                        continue
                    entries.append(
                        ScoreboardEntry(
                            clip_uid=row["clip_uid"].strip(),
                            job_id=(row.get("job_id") or "").strip(),
                            clip_id=(row.get("clip_id") or "").strip(),
                            source_url=(row.get("source_url") or "").strip(),
                            creator=(row.get("creator") or "").strip(),
                            hook_text=(row.get("hook_text") or "").strip(),
                            crop_mode=_opt_str(row.get("crop_mode")) or "split_facecam_gameplay",
                            duration_sec=float(row["duration_sec"])
                            if _opt_str(row.get("duration_sec"))
                            else 0.0,
                            hook_score=_opt_float(row.get("hook_score")),
                            dead_air_ratio=_opt_float(row.get("dead_air_ratio")),
                            publish_tier=_opt_str(row.get("publish_tier")),
                            publish_ready=_opt_bool(row.get("publish_ready")),
                            exported_at=(row.get("exported_at") or "").strip(),
                            posted_at=_opt_str(row.get("posted_at")),
                            platform=_opt_str(row.get("platform")),
                            post_url=_opt_str(row.get("post_url")),
                            views_24h=_opt_int(row.get("views_24h")),
                            views_72h=_opt_int(row.get("views_72h")),
                            avg_watch_pct=_opt_float(row.get("avg_watch_pct")),
                            likes=_opt_int(row.get("likes")),
                            notes=(row.get("notes") or "").strip(),
                        )
                    )
            return entries

    def _write_entries_atomic(self, entries: Sequence[ScoreboardEntry]) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=self.csv_path.parent,
                prefix=".scoreboard_",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                writer = csv.DictWriter(tmp, fieldnames=list(SCOREBOARD_COLUMNS))
                writer.writeheader()
                for entry in entries:
                    dumped = entry.model_dump(mode="python")
                    writer.writerow(
                        {col: _format_csv_cell(dumped.get(col)) for col in SCOREBOARD_COLUMNS}
                    )
                tmp.flush()
                os.fsync(tmp.fileno())
            for attempt in range(5):
                try:
                    os.replace(tmp_path, self.csv_path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.03 * (attempt + 1))
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def log_job(
        self,
        manifest: JobManifest,
        *,
        exported_at: str | None = None,
    ) -> list[ScoreboardEntry]:
        """Idempotently upsert all clips from `manifest` without overwriting existing view metrics."""
        with self._lock:
            entries = self.load_entries()
            by_uid: dict[str, int] = {entry.clip_uid: idx for idx, entry in enumerate(entries)}
            timestamp = exported_at or datetime.now(timezone.utc).isoformat()
            upserted: list[ScoreboardEntry] = []

            for clip in manifest.clips:
                clip_uid = f"{manifest.job_id}:{clip.clip_id}"
                duration_sec = (
                    clip.publish_check.checked_duration_sec
                    if clip.publish_check is not None
                    and clip.publish_check.checked_duration_sec is not None
                    else clip.effective_duration_sec
                )
                source_url = manifest.source_url or ""
                creator = manifest.creator_name or ""
                hook_text = clip.hook_text or ""

                if clip_uid in by_uid:
                    existing = entries[by_uid[clip_uid]]
                    updated = existing.model_copy(
                        update={
                            "source_url": source_url or existing.source_url,
                            "creator": creator or existing.creator,
                            "hook_text": hook_text or existing.hook_text,
                            "crop_mode": clip.crop_mode,
                            "duration_sec": duration_sec,
                            "hook_score": clip.hook_score
                            if clip.hook_score is not None
                            else existing.hook_score,
                            "dead_air_ratio": (
                                clip.dead_air_ratio
                                if clip.dead_air_ratio is not None
                                else existing.dead_air_ratio
                            ),
                            "publish_tier": (
                                clip.publish_tier
                                if clip.publish_tier is not None
                                else existing.publish_tier
                            ),
                            "publish_ready": (
                                clip.publish_ready
                                if clip.publish_ready is not None
                                else existing.publish_ready
                            ),
                            "exported_at": existing.exported_at or timestamp,
                        }
                    )
                    entries[by_uid[clip_uid]] = updated
                    upserted.append(updated)
                else:
                    new_entry = ScoreboardEntry(
                        clip_uid=clip_uid,
                        job_id=manifest.job_id,
                        clip_id=clip.clip_id,
                        source_url=source_url,
                        creator=creator,
                        hook_text=hook_text,
                        crop_mode=clip.crop_mode,
                        duration_sec=duration_sec,
                        hook_score=clip.hook_score,
                        dead_air_ratio=clip.dead_air_ratio,
                        publish_tier=clip.publish_tier,
                        publish_ready=clip.publish_ready,
                        exported_at=timestamp,
                    )
                    by_uid[clip_uid] = len(entries)
                    entries.append(new_entry)
                    upserted.append(new_entry)

            self._write_entries_atomic(entries)
            return upserted

    def update_entry(
        self,
        clip_uid: str,
        *,
        posted_at: str | None = None,
        platform: str | None = None,
        post_url: str | None = None,
        views_24h: int | None = None,
        views_72h: int | None = None,
        avg_watch_pct: float | None = None,
        likes: int | None = None,
        notes: str | None = None,
    ) -> ScoreboardEntry:
        """Update posting metadata and performance metrics for an existing `clip_uid`."""
        with self._lock:
            entries = self.load_entries()
            target_idx = next(
                (idx for idx, e in enumerate(entries) if e.clip_uid == clip_uid), None
            )
            if target_idx is None:
                raise KeyError(f"Clip UID '{clip_uid}' not found in scoreboard '{self.csv_path}'.")

            updates: dict[str, Any] = {}
            if posted_at is not None:
                updates["posted_at"] = posted_at.strip() or None
            if platform is not None:
                updates["platform"] = platform.strip() or None
            if post_url is not None:
                updates["post_url"] = post_url.strip() or None
            if views_24h is not None:
                updates["views_24h"] = views_24h
            if views_72h is not None:
                updates["views_72h"] = views_72h
            if avg_watch_pct is not None:
                updates["avg_watch_pct"] = avg_watch_pct
            if likes is not None:
                updates["likes"] = likes
            if notes is not None:
                updates["notes"] = notes

            merged = entries[target_idx].model_dump(mode="python")
            merged.update(updates)
            validated = ScoreboardEntry.model_validate(merged)
            entries[target_idx] = validated
            self._write_entries_atomic(entries)
            if (
                self._config is not None
                and self._config.creator_taste.enabled
                and self._config.creator_taste.auto_update
            ):
                try:
                    from vision.creator_taste import CreatorTasteEngine

                    CreatorTasteEngine(self._config).fit_and_save(entries=entries)
                except Exception:
                    pass
            return validated

    def build_report(
        self,
        *,
        now: datetime | None = None,
        entries: Sequence[ScoreboardEntry] | None = None,
    ) -> dict[str, Any]:
        """Compute grouped mean/median analytics and list posted clips due for 24h/72h check-ins."""
        if entries is None:
            entries = self.load_entries()
        ref_now = now or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        else:
            ref_now = ref_now.astimezone(timezone.utc)

        by_crop_groups: dict[str, list[ScoreboardEntry]] = {}
        by_tier_groups: dict[str, list[ScoreboardEntry]] = {}
        with_hook: list[ScoreboardEntry] = []
        without_hook: list[ScoreboardEntry] = []
        posted_count = 0
        due_24h: list[dict[str, Any]] = []
        due_72h: list[dict[str, Any]] = []

        for entry in entries:
            by_crop_groups.setdefault(entry.crop_mode, []).append(entry)
            tier_key = entry.publish_tier or "unrated"
            by_tier_groups.setdefault(tier_key, []).append(entry)
            if entry.hook_text.strip():
                with_hook.append(entry)
            else:
                without_hook.append(entry)

            if entry.posted_at:
                posted_count += 1
                posted_dt = _parse_iso_datetime(entry.posted_at)
                if posted_dt is not None:
                    hours = round((ref_now - posted_dt).total_seconds() / 3600.0, 2)
                    if hours >= 24.0 and entry.views_24h is None:
                        due_24h.append(
                            {
                                "clip_uid": entry.clip_uid,
                                "platform": entry.platform,
                                "posted_at": entry.posted_at,
                                "hours_since_post": hours,
                            }
                        )
                    if hours >= 72.0 and entry.views_72h is None:
                        due_72h.append(
                            {
                                "clip_uid": entry.clip_uid,
                                "platform": entry.platform,
                                "posted_at": entry.posted_at,
                                "hours_since_post": hours,
                            }
                        )

        return {
            "total_clips": len(entries),
            "posted_clips": posted_count,
            "overall": _summarize_group(entries),
            "by_crop_mode": {k: _summarize_group(v) for k, v in sorted(by_crop_groups.items())},
            "by_publish_tier": {k: _summarize_group(v) for k, v in sorted(by_tier_groups.items())},
            "by_hook_presence": {
                "with_hook": _summarize_group(with_hook),
                "without_hook": _summarize_group(without_hook),
            },
            "due_for_checkin_24h": due_24h,
            "due_for_checkin_72h": due_72h,
        }


def format_scoreboard_report(report: dict[str, Any]) -> str:
    """Format a human-readable scoreboard analytics summary."""
    overall = report.get("overall") or {}
    lines = [
        f"Scoreboard Report: total={report.get('total_clips', 0)}, "
        f"posted={report.get('posted_clips', 0)}, "
        f"mean_24h={overall.get('mean_views_24h')}, "
        f"median_24h={overall.get('median_views_24h')}, "
        f"mean_72h={overall.get('mean_views_72h')}, "
        f"median_72h={overall.get('median_views_72h')}",
    ]
    for section_label, key in (
        ("By Crop Mode", "by_crop_mode"),
        ("By Publish Tier", "by_publish_tier"),
        ("By Hook Presence", "by_hook_presence"),
    ):
        group_map = report.get(key) or {}
        if group_map:
            lines.append(f"{section_label}:")
            for g_name, stats in group_map.items():
                lines.append(
                    f"  - {g_name}: n={stats.get('count', 0)}, "
                    f"mean_24h={stats.get('mean_views_24h')}, "
                    f"median_24h={stats.get('median_views_24h')}, "
                    f"mean_72h={stats.get('mean_views_72h')}, "
                    f"median_72h={stats.get('median_views_72h')}"
                )
    due_24 = report.get("due_for_checkin_24h") or []
    due_72 = report.get("due_for_checkin_72h") or []
    if due_24:
        lines.append(
            f"Due for 24h check-in ({len(due_24)}): " + ", ".join(d["clip_uid"] for d in due_24)
        )
    if due_72:
        lines.append(
            f"Due for 72h check-in ({len(due_72)}): " + ", ".join(d["clip_uid"] for d in due_72)
        )
    return "\n".join(lines)
