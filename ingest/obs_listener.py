"""Stage 1 OBS Studio WebSocket v5 listener that auto-enqueues saved clips."""

import argparse
import logging
import os
import queue
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, Sequence

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from pydantic import Field

from orchestrator import OmniClipsOrchestrator, load_config
from schemas import AppConfig, JobManifest, StrictBaseModel

logger = logging.getLogger("omniclips.ingest.obs")

OBS_RECORD_STOPPED_STATE = "OBS_WEBSOCKET_OUTPUT_STOPPED"
_DEDUPE_WINDOW_SEC = 2.0


class _CallbackRegistryProtocol(Protocol):
    def register(self, fn: Any) -> Any: ...


class EventClientProtocol(Protocol):
    """Minimal protocol satisfied by `obsws_python.EventClient` and test doubles."""

    callback: _CallbackRegistryProtocol

    def disconnect(self) -> Any: ...


class OBSQueuedJob(StrictBaseModel):
    """Metadata for a local OBS capture queued for orchestrated processing."""

    job_id: str = Field(..., min_length=1)
    source_path: Path
    trigger_event: Literal["ReplayBufferSaved", "RecordStateChanged"]
    enqueued_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class OBSListener:
    """Listens to OBS WebSocket v5 output events and dispatches jobs to `OmniClipsOrchestrator`."""

    def __init__(
        self,
        config: AppConfig,
        *,
        orchestrator: OmniClipsOrchestrator | None = None,
        password: str | None = None,
        dry_run: bool = False,
        file_settle_timeout_sec: float = 5.0,
        file_settle_interval_sec: float = 0.25,
        event_client_factory: Callable[..., EventClientProtocol] | None = None,
        on_job_complete: Callable[[JobManifest], None] | None = None,
        on_job_error: Callable[[OBSQueuedJob, Exception], None] | None = None,
    ) -> None:
        self.config = config
        self.orchestrator = orchestrator or OmniClipsOrchestrator(config)
        self.dry_run = dry_run
        self.file_settle_timeout_sec = file_settle_timeout_sec
        self.file_settle_interval_sec = file_settle_interval_sec
        self._event_client_factory = event_client_factory
        self._on_job_complete = on_job_complete
        self._on_job_error = on_job_error

        ws_cfg = config.integrations.obs_websocket
        self._host = ws_cfg.host
        self._port = ws_cfg.port
        self._password = (
            password if password is not None else os.environ.get(ws_cfg.password_env, "")
        )

        self._queue: queue.Queue[OBSQueuedJob | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._enqueue_lock = threading.Lock()
        self._recent_enqueues: dict[tuple[str, str], float] = {}
        self._client: EventClientProtocol | None = None
        self._worker_thread: threading.Thread | None = None

    @staticmethod
    def _make_job_id(video_path: Path, trigger_event: str) -> str:
        prefix = "replay" if trigger_event == "ReplayBufferSaved" else "rec"
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", video_path.stem).strip("_")[:40] or "clip"
        utc_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"obs_{prefix}_{safe_stem}_{utc_ts}_{uuid.uuid4().hex[:6]}"

    def on_replay_buffer_saved(self, data: Any) -> None:
        """Handle OBS WebSocket v5 `ReplayBufferSaved` events."""
        raw_path = getattr(data, "saved_replay_path", None) or getattr(data, "output_path", None)
        if not isinstance(raw_path, str) or not raw_path.strip():
            logger.warning("Ignoring ReplayBufferSaved event with missing saved_replay_path.")
            return
        self.enqueue_video(Path(raw_path.strip()), trigger_event="ReplayBufferSaved")

    def on_record_state_changed(self, data: Any) -> None:
        """Handle OBS WebSocket v5 `RecordStateChanged` events when recording stops."""
        output_state = getattr(data, "output_state", None)
        output_active = getattr(data, "output_active", None)
        if output_state != OBS_RECORD_STOPPED_STATE or output_active is True:
            logger.debug(
                "Ignoring non-stopped RecordStateChanged event (state=%s, active=%s)",
                output_state,
                output_active,
            )
            return

        raw_path = getattr(data, "output_path", None)
        if not isinstance(raw_path, str) or not raw_path.strip():
            logger.warning("Ignoring stopped RecordStateChanged event with missing output_path.")
            return
        self.enqueue_video(Path(raw_path.strip()), trigger_event="RecordStateChanged")

    def enqueue_video(
        self,
        video_path: Path,
        *,
        trigger_event: Literal["ReplayBufferSaved", "RecordStateChanged"],
    ) -> OBSQueuedJob | None:
        """Validate and enqueue a saved OBS video path for background orchestration."""
        if self._stop_event.is_set():
            return None
        now = time.monotonic()
        dedupe_key = (str(video_path), trigger_event)
        with self._enqueue_lock:
            expired = [k for k, ts in self._recent_enqueues.items() if (now - ts) >= _DEDUPE_WINDOW_SEC]
            for k in expired:
                self._recent_enqueues.pop(k, None)
            last_seen = self._recent_enqueues.get(dedupe_key)
            if last_seen is not None and (now - last_seen) < _DEDUPE_WINDOW_SEC:
                logger.debug("Skipping duplicate %s event for '%s'", trigger_event, video_path)
                return None
            self._recent_enqueues[dedupe_key] = now

        queued = OBSQueuedJob(
            job_id=self._make_job_id(video_path, trigger_event),
            source_path=video_path,
            trigger_event=trigger_event,
        )
        self._queue.put(queued)
        logger.info("Enqueued %s job_id='%s' path='%s'", trigger_event, queued.job_id, queued.source_path)
        return queued

    def _wait_for_file_ready(self, path: Path) -> None:
        """Wait briefly for OBS to finish flushing/closing the saved media container."""
        if self.dry_run or self.file_settle_timeout_sec <= 0:
            return

        deadline = time.monotonic() + self.file_settle_timeout_sec
        previous_size: int | None = None
        while time.monotonic() < deadline and not self._stop_event.is_set():
            try:
                if path.is_file():
                    current_size = path.stat().st_size
                    if current_size > 0 and previous_size == current_size:
                        return
                    previous_size = current_size
            except OSError:
                pass
            time.sleep(self.file_settle_interval_sec)

        logger.warning(
            "File '%s' did not stabilize within %.1fs; proceeding with orchestration.",
            path,
            self.file_settle_timeout_sec,
        )

    def _process_job(self, queued: OBSQueuedJob) -> JobManifest:
        """Build a `JobManifest` for `queued` and run the 5-stage orchestrator."""
        self._wait_for_file_ready(queued.source_path)
        manifest = JobManifest(job_id=queued.job_id, source_path=queued.source_path)
        result = self.orchestrator.run(manifest, dry_run=self.dry_run)
        if self._on_job_complete is not None:
            self._on_job_complete(result)
        return result

    def _worker_loop(self) -> None:
        """Serially process queued OBS captures until a sentinel `None` is received."""
        while not self._stop_event.is_set():
            queued = self._queue.get()
            try:
                if queued is None or self._stop_event.is_set():
                    return
                self._process_job(queued)
            except Exception as exc:
                logger.exception(
                    "Failed processing OBS job '%s' (%s)",
                    queued.job_id if queued else "<sentinel>",
                    queued.source_path if queued else "",
                )
                if queued is not None and self._on_job_error is not None:
                    self._on_job_error(queued, exc)
            finally:
                self._queue.task_done()

    def _create_default_client(self, host: str, port: int, password: str) -> EventClientProtocol:
        """Connect using `obsws-python` EventClient subscribed to OBS output events."""
        try:
            import obsws_python as obs
        except ImportError as exc:
            raise ImportError(
                "obsws-python is required for OBSListener. Install it with: pip install obsws-python"
            ) from exc

        subs = getattr(obs.Subs, "OUTPUTS", obs.Subs.LOW_VOLUME)
        return obs.EventClient(host=host, port=port, password=password, subs=subs)

    def start(self) -> None:
        """Connect to OBS WebSocket v5, register event callbacks, and start the worker thread."""
        if self._client is not None:
            return

        self._stop_event.clear()
        factory = self._event_client_factory or self._create_default_client
        client = factory(self._host, self._port, self._password)

        worker = threading.Thread(target=self._worker_loop, name="obs-ingest-worker", daemon=True)
        self._client = client
        self._worker_thread = worker

        try:
            worker.start()
            client.callback.register([self.on_replay_buffer_saved, self.on_record_state_changed])
        except Exception:
            self.stop(drain=False)
            raise

        logger.info("Connected to OBS WebSocket v5 at %s:%d", self._host, self._port)

    def wait_until_empty(self) -> None:
        """Block until all currently enqueued OBS jobs finish processing."""
        self._queue.join()

    def stop(self, *, drain: bool = True, timeout: float = 10.0) -> None:
        """Disconnect OBS WebSocket client and stop the background job worker."""
        self._stop_event.set()
        client = self._client
        self._client = None
        if client is not None:
            try:
                client.disconnect()
            except Exception as exc:
                logger.warning("Error disconnecting OBS WebSocket client: %s", exc)

        worker = self._worker_thread
        if worker is not None and worker.is_alive():
            if not drain:
                while True:
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    self._queue.task_done()
                    if item is None:
                        break
            self._queue.put(None)
            worker.join(timeout=timeout)
        self._worker_thread = None

    def run_forever(self, *, stop_event: threading.Event | None = None) -> None:
        """Start listening for OBS events and block until interrupted or signaled."""
        halt = stop_event or self._stop_event
        self.start()
        try:
            while not halt.wait(timeout=0.5):
                pass
        except KeyboardInterrupt:
            logger.info("OBS listener interrupted; shutting down.")
        finally:
            self.stop()


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Stage 1 OBS WebSocket listening."""
    parser = argparse.ArgumentParser(description="OmniClips Studio Stage 1 OBS WebSocket v5 listener")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--host", type=str, help="Override OBS WebSocket host")
    parser.add_argument("--port", type=int, help="Override OBS WebSocket port")
    parser.add_argument("--password", type=str, help="OBS WebSocket password (prefers password_env)")
    parser.add_argument("--asr", choices=("whisper_cpp", "whisper_stable"), help="Override ASR backend")
    parser.add_argument("--denoise", action="store_true", help="Enable Demucs + DeepFilterNet")
    parser.add_argument("--diarize", action="store_true", help="Enable pyannote speaker diarization")
    parser.add_argument("--upscale", action="store_true", help="Enable Real-ESRGAN facecam upscaling")
    parser.add_argument("--fps60", action="store_true", help="Enable RIFE 60fps interpolation")
    parser.add_argument("--compilation", action="store_true", help="Enable Editly compilation export")
    parser.add_argument("--dry-run", action="store_true", help="Run orchestrator skeleton without writing files")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the OBS WebSocket auto-queue listener."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.host:
        config.integrations.obs_websocket.host = args.host
    if args.port:
        config.integrations.obs_websocket.port = args.port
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

    listener = OBSListener(config, password=args.password, dry_run=args.dry_run)
    listener.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
