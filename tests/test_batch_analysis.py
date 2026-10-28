"""Regression tests for the per-file batch worker."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


class BatchAnalysisTests(unittest.TestCase):
    def _submit_with_capture(self, **kwargs):
        captured = {}

        def fake_submit(script, args, **submit_kwargs):
            captured.update(script=script, args=args, kwargs=submit_kwargs)
            return {"status": "submitted", "job_id": "12345678"}

        server = PROJECT_ROOT / "src" / "server.py"
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "server_batch_under_test",
            server,
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.object(
            module.job_manager,
            "submit_job",
            side_effect=fake_submit,
        ):
            result = module.submit_batch_dna_analysis.fn(**kwargs)
        return result, captured

    def test_batch_worker_uses_project_cache_inside_data_root(self):
        try:
            from batch_analysis import worker_environment
        except ImportError as error:
            self.fail(f"worker_environment is missing: {error}")

        with patch.dict(os.environ, {}, clear=True):
            env = worker_environment()

        self.assertEqual(
            env["XDG_CACHE_HOME"],
            "/data1024/macromnex/cache/nucleotide_transformer_mcp/hf"
            "/nucleotide_transformer",
        )
        self.assertEqual(
            env["HF_HOME"],
            "/data1024/macromnex/cache/nucleotide_transformer_mcp/hf"
            "/nucleotide_transformer",
        )
        self.assertEqual(
            env["HF_HUB_CACHE"],
            "/data1024/macromnex/cache/nucleotide_transformer_mcp/hf"
            "/nucleotide_transformer/hub",
        )

    def test_batch_submit_does_not_inject_output_flag(self):
        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            root = Path(directory)
            allowed = root / "output"
            allowed.mkdir()

            env = {
                "NT_MCP_JOBS_DIR": str(root / "jobs"),
                "NT_MCP_ALLOWED_OUTPUT_ROOTS": str(allowed),
            }
            with patch.dict(os.environ, env, clear=False):
                result, captured = self._submit_with_capture(
                    input_files=[str(root / "first.txt")],
                    analysis_type="embeddings",
                    output_dir=str(allowed),
                )

        self.assertEqual(result["status"], "submitted")
        self.assertNotIn("output", captured["args"])
        self.assertIsNone(captured["kwargs"].get("default_artifact_name"))

    def test_batch_submit_uses_job_directory_when_output_dir_omitted(self):
        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            root = Path(directory)
            allowed = root / "output"
            allowed.mkdir()
            env = {
                "NT_MCP_JOBS_DIR": str(root / "jobs"),
                "NT_MCP_ALLOWED_OUTPUT_ROOTS": str(allowed),
            }
            with patch.dict(os.environ, env, clear=False):
                result, captured = self._submit_with_capture(
                    input_files=[str(root / "first.txt")],
                    analysis_type="embeddings",
                )

        self.assertEqual(result["status"], "submitted")
        self.assertEqual(
            captured["kwargs"]["job_dir_defaults"],
            {"output_dir": "batch-output"},
        )
        self.assertNotIn("output", captured["args"])

    def test_each_input_file_produces_an_entry(self):
        try:
            from batch_analysis import run_batch
        except ImportError as error:
            self.fail(f"batch_analysis is missing: {error}")
        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            root = Path(directory)
            first = root / "first.txt"
            second = root / "second.txt"
            first.write_text("ATCG\n")
            second.write_text("GCTA\n")
            calls = []

            def fake_runner(input_file, output_dir, model, options):
                calls.append((input_file, model, options))
                output_dir.mkdir(parents=True, exist_ok=True)
                artifact = output_dir / "result.txt"
                artifact.write_text(Path(input_file).read_text())
                return {
                    "status": "success",
                    "artifact": str(artifact),
                    "sequences": Path(input_file).read_text().splitlines(),
                }

            result = run_batch(
                input_files=[str(first), str(second)],
                analysis_type="embeddings",
                model="50M_multi_species_v2",
                output_dir=str(root / "outputs"),
                runner=fake_runner,
            )
        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["files"]), 2)
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(item["status"] == "success" for item in result["files"]))

    def test_batch_parser_accepts_server_flags(self):
        try:
            from batch_analysis import build_parser
        except ImportError as error:
            self.fail(f"batch_analysis is missing: {error}")
        parser = build_parser()
        args = parser.parse_args(
            [
                "--input-files",
                "a.txt",
                "b.txt",
                "--analysis-type",
                "prediction",
                "--output-dir",
                "/data1024/macromnex/tmp/nucleotide_transformer_mcp/batch",
            ]
        )
        self.assertEqual(args.input_files, ["a.txt", "b.txt"])
        self.assertEqual(args.analysis_type, "prediction")


if __name__ == "__main__":
    unittest.main()
