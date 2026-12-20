"""RFC-004 keyless yt-dlp trending VOD and active livestream discovery radar."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from schemas import AppConfig, DiscoveryCandidate, DiscoveryMode

logger = logging.getLogger("omniclips.ingest.discovery")


def load_archived_video_ids(archive_path: Path | str | None) -> set[str]:
    """Read `yt-dlp` `archive.txt` video IDs without modifying the file."""
    if archive_path is None:
        return set()
    path = Path(archive_path)
    if not path.is_file():
        return set()

    ids: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) >= 2:
            ids.add(parts[1].strip())
        elif len(parts) == 1:
            ids.add(parts[0].strip())
    return ids


def _extract_published_ts(entry: dict[str, Any]) -> float | None:
    """Extract UNIX publish timestamp from yt-dlp `timestamp`, `release_timestamp`, or `upload_date`."""
    for key in ("timestamp", "release_timestamp"):
        raw = entry.get(key)
        if raw is not None:
            try:
                val = float(raw)
                if math.isfinite(val) and val > 0.0:
                    return val
            except (TypeError, ValueError):
                pass

    raw_date = entry.get("upload_date")
    if isinstance(raw_date, str):
        cleaned = raw_date.strip()
        if len(cleaned) == 8 and cleaned.isdigit():
            try:
                dt = datetime.strptime(cleaned, "%Y%m%d").replace(tzinfo=timezone.utc)
                return dt.timestamp()
            except ValueError:
                return None
    return None


def _opt_nonneg_int(raw: Any) -> int | None:
    if raw is None:
        return None
    try:
        val = int(float(raw))
        return max(0, val)
    except (TypeError, ValueError):
        return None


def _opt_nonneg_float(raw: Any) -> float | None:
    if raw is None:
        return None
    try:
        val = float(raw)
        if math.isfinite(val) and val >= 0.0:
            return val
    except (TypeError, ValueError):
        pass
    return None


def _format_duration_hms(seconds: float | None) -> str:
    if seconds is None:
        return "LIVE/na"
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def pick_discovery_candidate(
    candidates: Sequence[DiscoveryCandidate],
    pick_index: int,
) -> DiscoveryCandidate:
    """Select a 1-based candidate from `candidates` with bounds validation."""
    if not candidates:
        raise ValueError("No discovery candidates available to pick from.")
    if pick_index < 1 or pick_index > len(candidates):
        raise ValueError(
            f"--pick {pick_index} out of range (valid: 1..{len(candidates)})."
        )
    return candidates[pick_index - 1]


def format_discovery_table(
    candidates: Sequence[DiscoveryCandidate],
    *,
    mode: DiscoveryMode = "vod",
) -> str:
    """Format ranked `DiscoveryCandidate` entries as a concise terminal table."""
    metric_hdr = "Viewers" if mode == "live" else "Views/hr"
    lines = [
        f"{'#':>2}  {metric_hdr:>10}  {'Duration':>8}  {'Channel':<18}  {'Age(h)':>6}  {'Status':<10}  Title | URL"
    ]
    for idx, cand in enumerate(candidates, start=1):
        metric_val = (
            f"{cand.concurrent_viewers:,}"
            if mode == "live" and cand.concurrent_viewers is not None
            else f"{cand.views_per_hour:,.1f}"
        )
        dur_str = _format_duration_hms(cand.duration_sec)
        chan = (cand.channel or "-")[:18]
        age_str = f"{cand.age_hours:.1f}" if cand.age_hours is not None else "n/a"
        status = "[ARCHIVED]" if cand.already_archived else "new"
        title = (cand.title or "")[:44]
        lines.append(
            f"{idx:>2}  {metric_val:>10}  {dur_str:>8}  {chan:<18}  {age_str:>6}  {status:<10}  {title} | {cand.url}"
        )
    if not candidates:
        lines.append("  (no matching candidates)")
    return "\n".join(lines)


class DiscoveryRadar:
    """Keyless `yt-dlp` VOD trend & active livestream discovery scanner ($0 API cost)."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.discovery_cfg = config.discovery

    def _resolve_ytdlp(self) -> str:
        from audio.stem_cleaner import resolve_executable_path

        configured = self.config.binaries.yt_dlp
        resolved = resolve_executable_path(configured)
        if resolved is not None:
            return str(resolved)
        raise FileNotFoundError(
            f"yt-dlp binary '{configured}' not found. Ensure yt-dlp is installed and on PATH."
        )

    def build_command(
        self,
        query_or_url: str,
        *,
        mode: DiscoveryMode = "vod",
        fetch_limit: int | None = None,
        cookies_path: Path | None = None,
        ytdlp_bin: str | None = None,
    ) -> list[str]:
        """Build a keyless `--flat-playlist --dump-single-json` yt-dlp discovery command."""
        del mode
        limit = max(1, int(fetch_limit if fetch_limit is not None else self.discovery_cfg.fetch_limit))
        cleaned = query_or_url.strip()
        if not cleaned:
            raise ValueError("Discovery query or URL cannot be empty.")

        cmd: list[str] = [
            ytdlp_bin or self.config.binaries.yt_dlp,
            "--flat-playlist",
            "--dump-single-json",
            "--no-warnings",
            "--skip-download",
            "--ignore-errors",
        ]
        cookies = cookies_path if cookies_path is not None else self.config.paths.ytdlp_cookies
        if cookies is not None and Path(cookies).is_file():
            cmd.extend(["--cookies", str(cookies)])

        if cleaned.lower().startswith(("http://", "https://")):
            cmd.extend(["--playlist-end", str(limit), "--", cleaned])
        else:
            cmd.extend(["--", f"ytsearch{limit}:{cleaned}"])
        return cmd

    def parse_entries(
        self,
        raw_entries: Sequence[dict[str, Any]],
        *,
        mode: DiscoveryMode = "vod",
        hours: int | None = None,
        top: int | None = None,
        now_ts: float | None = None,
        archived_ids: set[str] | None = None,
    ) -> list[DiscoveryCandidate]:
        """Filter, score, deduplicate against `archive.txt`, and rank raw yt-dlp entries."""
        eff_hours = self.discovery_cfg.default_hours if hours is None else int(hours)
        eff_top = max(1, self.discovery_cfg.top_results if top is None else int(top))
        ref_now = time.time() if now_ts is None else float(now_ts)
        archived = (
            load_archived_video_ids(self.config.paths.ytdlp_archive)
            if archived_ids is None
            else archived_ids
        )

        candidates: list[DiscoveryCandidate] = []
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            video_id = str(entry.get("id") or "").strip()
            if not video_id:
                continue

            title = str(entry.get("title") or video_id).strip()
            raw_url = str(entry.get("webpage_url") or entry.get("url") or "").strip()
            if raw_url.lower().startswith(("http://", "https://")):
                url = raw_url
            else:
                url = f"https://www.youtube.com/watch?v={video_id}"

            channel = str(
                entry.get("channel") or entry.get("uploader") or entry.get("uploader_id") or ""
            ).strip()
            duration_sec = _opt_nonneg_float(entry.get("duration"))
            live_status = str(entry.get("live_status") or "").strip().lower()
            is_live = bool(entry.get("is_live")) or live_status == "is_live"
            view_count = _opt_nonneg_int(entry.get("view_count")) or 0
            raw_concurrent = _opt_nonneg_int(entry.get("concurrent_view_count"))
            published_ts = _extract_published_ts(entry)

            if mode == "vod":
                if is_live or live_status in {"is_live", "is_upcoming"}:
                    continue
                if self.discovery_cfg.exclude_shorts:
                    if "/shorts/" in url.lower():
                        continue
                    if duration_sec is not None and duration_sec <= float(
                        self.discovery_cfg.min_vod_duration_sec
                    ):
                        continue

                if published_ts is not None:
                    raw_age_hours = max(0.0, (ref_now - published_ts) / 3600.0)
                    if eff_hours > 0 and raw_age_hours > float(eff_hours):
                        continue
                    age_hours: float | None = round(max(raw_age_hours, 0.5), 3)
                    views_per_hour = round(float(view_count) / max(raw_age_hours, 0.5), 2)
                else:
                    age_hours = None
                    fallback_window = max(float(eff_hours if eff_hours > 0 else 24), 0.5)
                    views_per_hour = round(float(view_count) / fallback_window, 2)
                concurrent_viewers: int | None = None
            else:
                if not is_live:
                    continue
                concurrent_viewers = raw_concurrent if raw_concurrent is not None else view_count
                age_hours = (
                    round(max(0.0, (ref_now - published_ts) / 3600.0), 3)
                    if published_ts is not None
                    else None
                )
                views_per_hour = 0.0

            candidates.append(
                DiscoveryCandidate(
                    video_id=video_id,
                    title=title,
                    url=url,
                    channel=channel,
                    mode=mode,
                    duration_sec=duration_sec,
                    view_count=view_count,
                    views_per_hour=views_per_hour,
                    concurrent_viewers=concurrent_viewers,
                    age_hours=age_hours,
                    already_archived=(video_id in archived),
                )
            )

        if mode == "live":
            candidates.sort(
                key=lambda c: (c.concurrent_viewers or 0, c.view_count),
                reverse=True,
            )
        else:
            candidates.sort(
                key=lambda c: (c.views_per_hour, c.view_count),
                reverse=True,
            )
        return candidates[:eff_top]

    def save_snapshot(
        self,
        candidates: Sequence[DiscoveryCandidate],
        *,
        query: str,
        mode: DiscoveryMode,
        output_dir: Path | None = None,
    ) -> Path:
        """Persist ranked discovery candidates as a timestamped JSON snapshot."""
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", query.strip().lower()).strip("_") or "query"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        target_dir = output_dir or self.config.paths.work_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / f"discovery_{slug[:40]}_{stamp}.json"
        payload = {
            "query": query,
            "mode": mode,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "candidates": [c.model_dump(mode="json") for c in candidates],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    def discover(
        self,
        query_or_url: str,
        *,
        mode: DiscoveryMode = "vod",
        hours: int | None = None,
        top: int | None = None,
        fetch_limit: int | None = None,
        cookies_path: Path | None = None,
        save_snapshot: bool | None = None,
        now_ts: float | None = None,
    ) -> list[DiscoveryCandidate]:
        """Execute keyless `yt-dlp` discovery, rank results, and optionally persist snapshot."""
        ytdlp_bin = self._resolve_ytdlp()
        cmd = self.build_command(
            query_or_url,
            mode=mode,
            fetch_limit=fetch_limit,
            cookies_path=cookies_path,
            ytdlp_bin=ytdlp_bin,
        )
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=120.0,
            check=False,
        )

        payload: dict[str, Any] | None = None
        stdout_text = (proc.stdout or "").strip()
        if stdout_text:
            try:
                parsed = json.loads(stdout_text)
                if isinstance(parsed, dict):
                    payload = parsed
            except json.JSONDecodeError:
                for line in reversed(stdout_text.splitlines()):
                    line = line.strip()
                    if line.startswith("{"):
                        try:
                            parsed = json.loads(line)
                            if isinstance(parsed, dict):
                                payload = parsed
                                break
                        except json.JSONDecodeError:
                            continue

        if payload is None:
            raise RuntimeError(
                f"yt-dlp discovery failed (exit={proc.returncode}): {(proc.stderr or '').strip()}"
            )

        raw_entries = payload.get("entries")
        entries_list = list(raw_entries) if isinstance(raw_entries, list) else [payload]

        candidates = self.parse_entries(
            entries_list,
            mode=mode,
            hours=hours,
            top=top,
            now_ts=now_ts,
        )
        should_save = self.discovery_cfg.save_snapshots if save_snapshot is None else save_snapshot
        if should_save:
            snap_path = self.save_snapshot(candidates, query=query_or_url, mode=mode)
            logger.info("[Discovery] Saved %d candidate(s) -> '%s'", len(candidates), snap_path)
        return candidates
