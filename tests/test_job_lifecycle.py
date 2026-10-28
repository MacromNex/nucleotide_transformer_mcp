"""Regression tests for cancellation, restart, and terminal job state."""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from jobs.manager import JobManager, atomic_write_json


class JobLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.previous_device = os.environ.get("NT_MCP_DEVICE")
        os.environ["NT_MCP_DEVICE"] = "cpu"
        self.temp = tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp",
            prefix="lifecycle-test-",
        )
        self.root = Path(self.temp.name)
        self.worker = PROJECT_ROOT / "tests" / "fixtures" / "fake_worker.py"
        self.manager = JobManager(self.root / "jobs")

    def tearDown(self):
        if self.previous_device is None:
            os.environ.pop("NT_MCP_DEVICE", None)
        else:
            os.environ["NT_MCP_DEVICE"] = self.previous_device
        self.temp.cleanup()

    def test_cancelled_status_is_not_overwritten(self):
        submission = self.manager.submit_job(
            self.worker,
            {"sleep": 30},
            job_name="cancel-test",
        )
        job_id = submission["job_id"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if self.manager.get_job_status(job_id)["status"] == "running":
                break
            time.sleep(0.1)
        else:
            self.fail("job did not start")
        cancelled = self.manager.cancel_job(job_id)
        self.assertEqual(cancelled["status"], "success")
        time.sleep(1.2)
        self.assertEqual(
            self.manager.get_job_status(job_id)["status"],
            "cancelled",
        )

    def test_restart_reconciles_dead_running_job(self):
        job_id = "deadbeef"
        job_dir = self.root / "jobs" / job_id
        job_dir.mkdir(parents=True)
        atomic_write_json(
            job_dir / "status.json",
            {
                "job_id": job_id,
                "job_name": "orphan",
                "status": "running",
                "pid": 99999999,
                "supervisor_pid": 99999999,
            },
        )
        restarted = JobManager(self.root / "jobs")
        status = restarted.get_job_status(job_id)
        self.assertEqual(status["status"], "failed")
        self.assertIn("interrupted", status["error"].lower())

    def test_detached_job_finishes_after_manager_recreation(self):
        submission = self.manager.submit_job(
            self.worker,
            {"sleep": 0.5},
            job_name="detached-test",
        )
        restarted = JobManager(self.root / "jobs")
        status = restarted.wait_for_terminal(
            submission["job_id"],
            timeout=20,
        )
        self.assertEqual(status["status"], "completed")

    def test_invalid_status_filter_is_rejected(self):
        result = self.manager.list_jobs("bogus")
        self.assertEqual(result["status"], "error")

    def test_job_directory_defaults_are_resolved_inside_job_dir(self):
        submission = self.manager.submit_job(
            self.worker,
            {},
            job_name="job-dir-default",
            job_dir_defaults={"output_dir": "batch-output"},
        )
        job_dir = Path(submission["job_dir"])
        request = json.loads((job_dir / "request.json").read_text())
        self.manager.cancel_job(submission["job_id"])

        self.assertEqual(
            request["args"]["output_dir"],
            str((job_dir / "batch-output").resolve()),
        )

    def test_job_directory_defaults_reject_path_escape(self):
        with self.assertRaisesRegex(ValueError, "inside the job directory"):
            self.manager.submit_job(
                self.worker,
                {},
                job_name="job-dir-escape",
                job_dir_defaults={"output_dir": "../outside"},
            )

    def test_concurrent_jobs_can_be_cancelled_independently(self):
        running = []
        for index in range(2):
            running.append(
                self.manager.submit_job(
                    self.worker,
                    {"sleep": 30},
                    job_name=f"concurrent-{index}",
                )
            )
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            statuses = [
                self.manager.get_job_status(item["job_id"])["status"]
                for item in running
            ]
            if statuses == ["running", "running"]:
                break
            time.sleep(0.1)
        else:
            self.fail(f"jobs did not both start: {statuses}")

        cancelled = self.manager.cancel_job(running[0]["job_id"])
        self.assertEqual(cancelled["status"], "success")
        time.sleep(1.2)
        first = self.manager.get_job_status(running[0]["job_id"])
        second = self.manager.get_job_status(running[1]["job_id"])
        self.assertEqual(first["status"], "cancelled")
        self.assertEqual(second["status"], "running")
        self.manager.cancel_job(running[1]["job_id"])


if __name__ == "__main__":
    unittest.main()
