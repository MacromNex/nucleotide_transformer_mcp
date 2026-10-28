"""Regression tests for JSON results, interpreter selection, and GPU routing."""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import jobs.manager as manager_module

JobManager = manager_module.JobManager


class ExecutionContractTests(unittest.TestCase):
    def setUp(self):
        self.previous_device = os.environ.get("NT_MCP_DEVICE")
        os.environ["NT_MCP_DEVICE"] = "cpu"
        self.temp = tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp",
            prefix="manager-test-",
        )
        self.root = Path(self.temp.name)
        self.worker = PROJECT_ROOT / "tests" / "fixtures" / "fake_worker.py"
        self.manager = JobManager(jobs_dir=self.root / "jobs")

    def tearDown(self):
        self.temp.cleanup()
        if self.previous_device is None:
            os.environ.pop("NT_MCP_DEVICE", None)
        else:
            os.environ["NT_MCP_DEVICE"] = self.previous_device

    def test_command_uses_absolute_interpreter(self):
        build_script_command = getattr(manager_module, "build_script_command", None)
        if build_script_command is None:
            self.fail("build_script_command is not implemented")
        command = build_script_command(
            self.worker,
            {"sequence": ["A", "B"]},
            self.root / "result.json",
            device="cpu",
        )
        self.assertEqual(command[0], sys.executable)
        self.assertNotEqual(command[0], "python")
        self.assertEqual(command.count("--sequence"), 1)
        self.assertIn("A", command)
        self.assertIn("B", command)

    def test_model_workers_use_project_cache_under_data_root(self):
        worker_environment = getattr(
            manager_module,
            "model_worker_environment",
            None,
        )
        if worker_environment is None:
            self.fail("model_worker_environment is not implemented")
        with patch.dict(os.environ, {}, clear=True):
            env = worker_environment()
        cache_root = (
            "/data1024/macromnex/cache/nucleotide_transformer_mcp/hf"
            "/nucleotide_transformer"
        )
        self.assertEqual(env["XDG_CACHE_HOME"], cache_root)
        self.assertEqual(env["HF_HOME"], cache_root)
        self.assertEqual(env["HF_HUB_CACHE"], f"{cache_root}/hub")
        self.assertNotIn("HF_HUB_OFFLINE", env)

    def test_gpu_command_is_wrapped_by_scheduler(self):
        build_script_command = getattr(manager_module, "build_script_command", None)
        if build_script_command is None:
            self.fail("build_script_command is not implemented")
        command = build_script_command(
            self.worker,
            {},
            self.root / "result.json",
            device="gpu",
        )
        self.assertIn("with_gpu.py", command[1])
        self.assertIn("--profile", command)
        self.assertIn("nucleotide_transformer_mcp", command)

    def test_run_sync_returns_persisted_json_result(self):
        if not hasattr(self.manager, "run_sync"):
            self.fail("JobManager.run_sync is not implemented")
        result = self.manager.run_sync(
            self.worker,
            {
                "artifact": str(self.root / "artifact.bin"),
                "sequence": ["A", "B"],
            },
            timeout=30,
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["result"]["sequences"], ["A", "B"])
        self.assertEqual(result["artifacts"][0]["bytes"], len(b"fake-artifact"))
        json.dumps(result)

    def test_async_job_uses_same_interpreter_and_is_retrievable(self):
        if not hasattr(self.manager, "wait_for_terminal"):
            self.fail("JobManager.wait_for_terminal is not implemented")
        submission = self.manager.submit_job(
            script_path=self.worker,
            args={"artifact": str(self.root / "async.bin")},
            job_name="interpreter-test",
        )
        terminal = self.manager.wait_for_terminal(submission["job_id"], timeout=30)
        self.assertEqual(terminal["status"], "completed")
        self.assertEqual(terminal["interpreter"], sys.executable)
        result = self.manager.get_job_result(submission["job_id"])
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["result"]["status"], "success")

    def test_failed_async_worker_is_not_reported_as_completed(self):
        if not hasattr(self.manager, "wait_for_terminal"):
            self.fail("JobManager.wait_for_terminal is not implemented")
        submission = self.manager.submit_job(
            script_path=self.worker,
            args={"fail": True},
            job_name="failure-test",
        )
        terminal = self.manager.wait_for_terminal(submission["job_id"], timeout=30)
        self.assertEqual(terminal["status"], "failed")
        self.assertEqual(terminal["exit_code"], 7)
        result = self.manager.get_job_result(submission["job_id"])
        self.assertEqual(result["status"], "error")
        self.assertIn("intentional failure", result["error"])


if __name__ == "__main__":
    unittest.main()
