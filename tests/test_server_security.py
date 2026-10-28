"""Server-level regression tests for path containment."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVER = PROJECT_ROOT / "src" / "server.py"


class ServerSecurityTests(unittest.TestCase):
    def test_async_output_dir_outside_allowed_roots_is_rejected(self):
        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            allowed = Path(directory) / "allowed"
            outside = Path(directory) / "outside"
            allowed.mkdir()
            outside.mkdir()
            env = {
                "NT_MCP_JOBS_DIR": str(Path(directory) / "jobs"),
                "NT_MCP_ALLOWED_OUTPUT_ROOTS": str(allowed),
            }
            with patch.dict(os.environ, env, clear=False):
                import importlib.util

                spec = importlib.util.spec_from_file_location(
                    "server_under_test",
                    SERVER,
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                result = module.submit_dna_embeddings.fn(
                    sequences=["ATCG"],
                    output_dir=str(outside),
                )

        self.assertEqual(result["status"], "error")
        self.assertIn("Output path", result["error"])

    def test_sync_output_file_outside_allowed_roots_is_rejected(self):
        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            allowed = Path(directory) / "allowed"
            outside = Path(directory) / "outside"
            allowed.mkdir()
            outside.mkdir()
            env = {
                "NT_MCP_JOBS_DIR": str(Path(directory) / "jobs"),
                "NT_MCP_ALLOWED_OUTPUT_ROOTS": str(allowed),
            }
            with patch.dict(os.environ, env, clear=False):
                import importlib.util

                spec = importlib.util.spec_from_file_location(
                    "server_under_test_sync",
                    SERVER,
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                result = module.extract_dna_embeddings.fn(
                    sequences=["ATCG"],
                    output_file=str(outside / "result.npz"),
                )

        self.assertEqual(result["status"], "error")
        self.assertIn("Output path", result["error"])


if __name__ == "__main__":
    unittest.main()
