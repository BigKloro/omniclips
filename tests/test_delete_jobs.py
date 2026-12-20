"""Tests for DELETE /api/jobs/{job_id} and DELETE /api/jobs (clear all)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from tests.test_running_tasks_and_kill_all import _make_test_config
from web.bridge import create_app


class TestDeleteJobs(unittest.TestCase):
    def test_delete_one_and_clear_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_test_config(Path(tmp))
            for job in ("job_a", "job_b", "job_c"):
                (cfg.paths.work_dir / job).mkdir(parents=True)
                (cfg.paths.work_dir / job / "manifest.json").write_text("{}", encoding="utf-8")
                (cfg.paths.exports_dir / job).mkdir(parents=True)
            stray = cfg.paths.work_dir / "not_a_job"
            stray.mkdir()
            client = TestClient(create_app(cfg))

            self.assertEqual(client.delete("/api/jobs/missing").status_code, 404)
            self.assertEqual(client.delete("/api/jobs/..%2Fx").status_code in (400, 404), True)

            r = client.delete("/api/jobs/job_a")
            self.assertEqual(r.status_code, 200)
            self.assertFalse((cfg.paths.work_dir / "job_a").exists())
            self.assertFalse((cfg.paths.exports_dir / "job_a").exists())
            self.assertTrue((cfg.paths.work_dir / "job_b").exists())

            r = client.delete("/api/jobs")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), {"deleted": ["job_b", "job_c"], "skipped_running": []})
            self.assertFalse((cfg.paths.exports_dir / "job_c").exists())
            self.assertTrue(stray.exists())


if __name__ == "__main__":
    unittest.main()
