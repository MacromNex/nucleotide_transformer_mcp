"""Regression tests for job id containment."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from jobs.manager import JobManager


class JobSecurityTests(unittest.TestCase):
    def test_job_id_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            root = Path(directory)
            jobs = root / "jobs"
            probe = root / "audit-traversal-probe"
            probe.mkdir()
            (probe / "status.json").write_text(
                json.dumps(
                    {
                        "job_id": "../audit-traversal-probe",
                        "status": "failed",
                        "error": "outside jobs root",
                    }
                )
            )
            manager = JobManager(jobs)
            result = manager.get_job_status("../audit-traversal-probe")

        self.assertEqual(result["status"], "error")
        self.assertIn("Invalid job_id", result["error"])
        self.assertNotIn("outside jobs root", json.dumps(result))

    def test_job_id_must_be_eight_hex_characters(self):
        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            manager = JobManager(Path(directory) / "jobs")
            result = manager.get_job_result("not-a-job-id")

        self.assertEqual(result["status"], "error")
        self.assertIn("Invalid job_id", result["error"])


if __name__ == "__main__":
    unittest.main()
