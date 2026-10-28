"""End-to-end contracts for CLI exits and real FastMCP stdio calls."""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
SERVER = PROJECT_ROOT / "src" / "server.py"


class CliContractTests(unittest.TestCase):
    def test_missing_input_file_exits_nonzero_without_model_load(self):
        import subprocess

        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            manifest = Path(directory) / "missing-input.json"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "dna_embedding.py"),
                    "--input",
                    str(Path(directory) / "absent.txt"),
                    "--result-json",
                    str(manifest),
                ],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Input file not found", completed.stderr)

    def test_missing_input_file_manifest_is_json_error(self):
        import subprocess

        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            manifest = Path(directory) / "missing-input.json"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "dna_embedding.py"),
                    "--input",
                    str(Path(directory) / "absent.txt"),
                    "--result-json",
                    str(manifest),
                ],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            payload = json.loads(manifest.read_text())

        self.assertNotEqual(completed.returncode, 0)
        self.assertEqual(payload["status"], "error")
        self.assertIn("Input file not found", payload["error"])

    def test_empty_sequences_exit_nonzero_without_model_load(self):
        import subprocess

        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "nucleotide_prediction.py"),
                "--sequences",
                "",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("empty", completed.stderr.lower())

    def test_all_model_scripts_missing_input_exit_nonzero(self):
        import subprocess

        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            missing = Path(directory) / "absent.txt"
            for script_name in (
                "dna_embedding.py",
                "dna_embedding_v2.py",
                "attention_visualization.py",
                "nucleotide_prediction.py",
            ):
                with self.subTest(script=script_name):
                    completed = subprocess.run(
                        [
                            sys.executable,
                            str(SCRIPTS / script_name),
                            "--input",
                            str(missing),
                        ],
                        cwd=str(PROJECT_ROOT),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(completed.returncode, 0)
                    self.assertIn(
                        "Input file not found",
                        completed.stderr,
                    )

    def test_missing_output_artifact_is_a_failure_not_success(self):
        import subprocess

        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            manifest = Path(directory) / "result.json"
            manifest.write_text(
                json.dumps(
                    {
                        "status": "success",
                        "operation": "dna_embedding",
                        "output_file": str(Path(directory) / "absent.npz"),
                    }
                )
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "from pathlib import Path; "
                        "from lib.results import artifact_metadata; "
                        f"artifact_metadata(Path({str(Path(directory) / 'absent.npz')!r}))"
                    ),
                ],
                cwd=str(PROJECT_ROOT / "scripts"),
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("missing or empty", completed.stderr.lower())


class McpContractTests(unittest.TestCase):
    def test_stdio_server_exposes_json_result_for_failed_worker(self):
        """Failed child processes must be reported as data, not transport errors."""

        async def probe() -> dict:
            env = os.environ.copy()
            env.update(
                {
                    "NT_MCP_DEVICE": "cpu",
                    "NT_MCP_JOBS_DIR": str(self.jobs_dir),
                    "NT_MCP_ALLOWED_OUTPUT_ROOTS": str(self.jobs_dir),
                }
            )
            transport = StdioTransport(
                command=sys.executable,
                args=[str(SERVER)],
                env=env,
                cwd=str(PROJECT_ROOT),
            )
            async with Client(transport, timeout=20) as client:
                tools = await client.list_tools()
                result = await client.call_tool(
                    "extract_dna_embeddings",
                    {
                        "sequences": ["ATCG"],
                        "output_file": str(self.jobs_dir / "never.npz"),
                        "model": "not-a-model",
                    },
                    raise_on_error=False,
                    timeout=20,
                )
                return {
                    "tool_names": [tool.name for tool in tools],
                    "is_error": bool(result.is_error),
                    "structured": result.structured_content,
                    "content": [
                        getattr(item, "text", None) for item in result.content
                    ],
                }

        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            self.jobs_dir = Path(directory) / "jobs"
            observation = asyncio.run(probe())

        self.assertIn("extract_dna_embeddings", observation["tool_names"])
        self.assertFalse(observation["is_error"])
        self.assertEqual(observation["structured"]["status"], "error")
        self.assertIn(
            "not-a-model",
            json.dumps(observation),
        )


if __name__ == "__main__":
    unittest.main()
