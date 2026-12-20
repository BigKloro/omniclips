"""Tests for Running Tasks overview, per-task kill, child PID kill, and Kill All Running Instances."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from fastapi.testclient import TestClient

from schemas import AppConfig
from web.bridge import _TaskStore, create_app
from web.task_runtime import TaskCancelledError


def _make_test_config(tmp_dir: Path) -> AppConfig:
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["paths"]["data_dir"] = str(tmp_dir / "data")
    raw["paths"]["raw_dir"] = str(tmp_dir / "data" / "raw")
    raw["paths"]["work_dir"] = str(tmp_dir / "data" / "work")
    raw["paths"]["exports_dir"] = str(tmp_dir / "data" / "exports")
    raw["paths"]["vendor_dir"] = str(tmp_dir / "vendor")
    raw["paths"]["ytdlp_archive"] = str(tmp_dir / "data" / "raw" / "archive.txt")
    raw["paths"]["ytdlp_cookies"] = str(tmp_dir / "cookies.txt")
    raw["audio"]["vocab_overrides_path"] = str(tmp_dir / "vocab_overrides.json")
    raw["scoreboard"]["csv_path"] = str(tmp_dir / "data" / "scoreboard.csv")
    return AppConfig.model_validate(raw)


class TestRunningTasksAndKillAll(unittest.TestCase):
    def test_task_store_cancellation_is_sticky(self) -> None:
        store = _TaskStore()
        t_running = store.create("job_a", "pipeline_run")
        t_done = store.create("job_b", "pipeline_run")

        store.set_running(t_running.task_id, "stage_2_audio_asr")
        store.complete(t_done.task_id, result={"ok": True})

        snap, tid, newly = store.cancel(t_running.task_id, reason="Stopped in unit test")
        self.assertTrue(newly)
        self.assertIsNone(tid)
        self.assertIsNotNone(snap)
        self.assertEqual(snap.status, "cancelled")
        self.assertTrue(store.is_cancelled(t_running.task_id))

        store.set_running(t_running.task_id, "stage_3_vision_highlights")
        store.complete(t_running.task_id, result={"ok": True})
        store.fail(t_running.task_id, "late error")
        latest = store.get(t_running.task_id)
        self.assertIsNotNone(latest)
        self.assertEqual(latest.status, "cancelled")

        _, _, again = store.cancel(t_running.task_id)
        self.assertFalse(again)
        done_snap, _, done_newly = store.cancel(t_done.task_id)
        self.assertFalse(done_newly)
        self.assertEqual(done_snap.status, "completed")
        self.assertEqual(store.active_count(), 0)

    def test_kill_single_inflight_worker_task_and_overview(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            raw_video = cfg.paths.raw_dir / "sample_source.mp4"
            raw_video.parent.mkdir(parents=True, exist_ok=True)
            raw_video.write_bytes(b"FAKE_VIDEO")

            entered = threading.Event()
            exited = threading.Event()

            class _BlockingOrchestrator:
                def __init__(self, _cfg: AppConfig) -> None:
                    pass

                def run(self, manifest, **_kwargs):
                    entered.set()
                    try:
                        while True:
                            time.sleep(0.05)
                    except TaskCancelledError:
                        exited.set()
                        raise

            client = TestClient(create_app(cfg))
            with patch("orchestrator.OmniClipsOrchestrator", _BlockingOrchestrator):
                resp = client.post(
                    "/api/jobs/run",
                    json={
                        "job_id": "kill_single_job",
                        "local_source": str(raw_video),
                        "dry_run": True,
                    },
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                task_id = resp.json()["task_id"]

                self.assertTrue(entered.wait(timeout=3.0), "Worker thread did not enter run()")
                ov_before = client.get("/api/tasks/overview")
                self.assertEqual(ov_before.status_code, 200)
                ov_data = ov_before.json()
                self.assertEqual(ov_data["server_pid"], os.getpid())
                self.assertGreaterEqual(ov_data["active_task_count"], 1)
                self.assertTrue(any(t["task_id"] == task_id for t in ov_data["tasks"]))

                kill_resp = client.post(f"/api/tasks/{task_id}/kill")
                self.assertEqual(kill_resp.status_code, 200, kill_resp.text)
                kill_json = kill_resp.json()
                self.assertTrue(kill_json["killed"])
                self.assertEqual(kill_json["task"]["status"], "cancelled")

                self.assertTrue(exited.wait(timeout=3.0), "Worker thread did not exit via TaskCancelledError")

                ov_after = client.get("/api/tasks/overview").json()
                self.assertEqual(ov_after["active_task_count"], 0)
                snap = client.get(f"/api/tasks/{task_id}").json()
                self.assertEqual(snap["status"], "cancelled")

    def test_kill_all_terminates_child_process_tasks_and_obs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            raw_video = cfg.paths.raw_dir / "child_source.mp4"
            raw_video.parent.mkdir(parents=True, exist_ok=True)
            raw_video.write_bytes(b"FAKE_VIDEO")

            entered = threading.Event()
            obs_stopped = threading.Event()

            class _FakeOBSListener:
                def __init__(self, *_args, **_kwargs) -> None:
                    self.running = False

                def start(self) -> None:
                    self.running = True

                def stop(self, drain: bool = False) -> None:
                    self.running = False
                    obs_stopped.set()

            class _SlowOrchestrator:
                def __init__(self, _cfg: AppConfig) -> None:
                    pass

                def run(self, manifest, **_kwargs):
                    entered.set()
                    while True:
                        time.sleep(0.05)

            client = TestClient(create_app(cfg))
            child_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            try:
                with (
                    patch("ingest.obs_listener.OBSListener", _FakeOBSListener),
                    patch("orchestrator.OmniClipsOrchestrator", _SlowOrchestrator),
                ):
                    r_obs = client.post("/api/obs/start", json={"dry_run": True})
                    self.assertEqual(r_obs.status_code, 200, r_obs.text)

                    r_run = client.post(
                        "/api/jobs/run",
                        json={
                            "job_id": "kill_all_job",
                            "local_source": str(raw_video),
                            "dry_run": True,
                        },
                    )
                    self.assertEqual(r_run.status_code, 200, r_run.text)
                    self.assertTrue(entered.wait(timeout=3.0))

                    time.sleep(0.1)
                    ov = client.get("/api/tasks/overview").json()
                    child_pids = [p["pid"] for p in ov["child_processes"]]
                    self.assertIn(child_proc.pid, child_pids)
                    self.assertTrue(ov["obs_listener"]["running"])
                    self.assertGreaterEqual(ov["running_instances_count"], 3)

                    r_kill_all = client.post("/api/tasks/kill-all", json={"include_obs": True})
                    self.assertEqual(r_kill_all.status_code, 200, r_kill_all.text)
                    res = r_kill_all.json()

                    self.assertIn(child_proc.pid, res["killed_processes"])
                    self.assertNotIn(os.getpid(), res["killed_processes"])
                    self.assertTrue(res["stopped_obs"])
                    self.assertGreaterEqual(len(res["killed_tasks"]), 1)
                    self.assertEqual(res["remaining_active_tasks"], 0)

                    rc = child_proc.wait(timeout=5.0)
                    self.assertIsNotNone(rc)
                    self.assertTrue(obs_stopped.is_set())
            finally:
                if child_proc.poll() is None:
                    child_proc.kill()
                    child_proc.wait(timeout=5.0)

    def test_kill_child_process_refuses_server_and_foreign_pids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_test_config(Path(tmp))
            client = TestClient(create_app(cfg))

            r_self = client.post(f"/api/tasks/processes/{os.getpid()}/kill")
            self.assertEqual(r_self.status_code, 403)

            ppid = os.getppid()
            if ppid > 1:
                r_parent = client.post(f"/api/tasks/processes/{ppid}/kill")
                self.assertEqual(r_parent.status_code, 403)

            r_unknown = client.post("/api/tasks/processes/999999/kill")
            self.assertEqual(r_unknown.status_code, 404)

    def test_frontend_bundle_exposes_running_tasks_screen_and_kill_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_test_config(Path(tmp))
            client = TestClient(create_app(cfg))

            r_root = client.get("/")
            self.assertEqual(r_root.status_code, 200)
            match = re.search(r'src="(/assets/[^"]+\.js)"', r_root.text)
            self.assertIsNotNone(match, f"Expected Vite JS bundle in GET /: {r_root.text}")
            js_resp = client.get(match.group(1))
            self.assertEqual(js_resp.status_code, 200)
            js_text = js_resp.text

            for token in (
                "Running Tasks",
                "Kill All Running Instances",
                "/api/tasks/overview",
                "/api/tasks/kill-all",
                "visibilitychange",
                "showNotification",
                "Enable OS notifications",
                "Test alert",
            ):
                self.assertIn(token, js_text)

    def test_pwa_and_service_worker_assets_served(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_test_config(Path(tmp))
            client = TestClient(create_app(cfg))

            r_sw = client.get("/sw.js")
            self.assertEqual(r_sw.status_code, 200, r_sw.text)
            self.assertIn("javascript", r_sw.headers.get("content-type", ""))
            self.assertEqual(r_sw.headers.get("service-worker-allowed"), "/")
            self.assertIn("notificationclick", r_sw.text)

            r_man = client.get("/manifest.webmanifest")
            self.assertEqual(r_man.status_code, 200, r_man.text)
            self.assertIn("manifest+json", r_man.headers.get("content-type", ""))
            self.assertEqual(r_man.json()["name"], "OmniClips Studio")

            r_fav = client.get("/favicon.svg")
            self.assertEqual(r_fav.status_code, 200)
            self.assertIn("svg", r_fav.headers.get("content-type", ""))


if __name__ == "__main__":
    unittest.main()
