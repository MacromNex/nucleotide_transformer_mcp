"""Regression tests for the per-file batch worker."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


class BatchAnalysisTests(unittest.TestCase):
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
