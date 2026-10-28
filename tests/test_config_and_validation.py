"""Regression tests for config precedence, empty input, and output safety."""

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


class ConfigAndValidationTests(unittest.TestCase):
    def test_nested_embedding_config_is_mapped(self):
        from lib.config import normalize_config

        config = normalize_config(
            {
                "model": {"name": "50M_multi_species_v2"},
                "embedding": {"layer": 1, "max_positions": 8},
                "sequences": {"default": ["ATCG"]},
            }
        )
        self.assertEqual(config["model"], "50M_multi_species_v2")
        self.assertEqual(config["layer"], 1)
        self.assertEqual(config["max_positions"], 8)
        self.assertEqual(config["default_sequences"], ["ATCG"])

    def test_nested_attention_and_prediction_configs_are_mapped(self):
        from lib.config import normalize_config

        attention = normalize_config(
            {
                "model": {"name": "50M_multi_species_v2"},
                "attention": {
                    "layer": 2,
                    "head": 3,
                    "max_positions": 16,
                },
                "visualization": {"dpi": 120},
            }
        )
        prediction = normalize_config(
            {
                "model": {"name": "50M_multi_species_v2"},
                "prediction": {"top_k": 2, "max_positions": 12},
            }
        )
        self.assertEqual(
            (attention["layer"], attention["head"], attention["max_positions"]),
            (2, 3, 16),
        )
        self.assertEqual(attention["dpi"], 120)
        self.assertEqual(
            (prediction["top_k"], prediction["max_positions"]),
            (2, 12),
        )

    def test_invalid_config_values_are_rejected(self):
        from lib.config import validate_runtime_config

        with self.assertRaises(ValueError):
            validate_runtime_config(
                {"model": "50M_multi_species_v2", "layer": 0}
            )
        with self.assertRaises(ValueError):
            validate_runtime_config(
                {
                    "model": "50M_multi_species_v2",
                    "default_sequences": [],
                }
            )

    def test_empty_sequences_are_rejected_without_model_loading(self):
        from lib.validation import validate_sequences

        with self.assertRaises(ValueError):
            validate_sequences([])
        with self.assertRaises(ValueError):
            validate_sequences([""])
        with self.assertRaises(ValueError):
            validate_sequences(["ATCG", " "])

    def test_output_symlink_is_rejected(self):
        from lib.validation import validate_output_path

        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            root = Path(directory)
            sentinel = root / "sentinel.txt"
            sentinel.write_text("unchanged")
            link = root / "result.npz"
            link.symlink_to(sentinel)

            with self.assertRaises(ValueError):
                validate_output_path(link, allowed_root=root)
            self.assertEqual(sentinel.read_text(), "unchanged")

    def test_output_outside_allowed_root_is_rejected(self):
        from lib.validation import validate_output_path

        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            root = Path(directory) / "allowed"
            root.mkdir()
            with self.assertRaises(ValueError):
                validate_output_path(root / ".." / "escape.npz", allowed_root=root)

    def test_configured_output_root_replaces_default_root(self):
        from unittest.mock import patch

        from lib.validation import approved_output_roots

        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            with patch.dict(
                "os.environ",
                {"NT_MCP_ALLOWED_OUTPUT_ROOTS": directory},
            ):
                self.assertEqual(
                    approved_output_roots(),
                    [Path(directory).resolve()],
                )

    def test_embedding_config_layer_reaches_model_loader(self):
        from dna_embedding import run_dna_embedding

        captured = {}

        def fake_loader(model, layer, max_positions):
            captured.update(
                model=model,
                layer=layer,
                max_positions=max_positions,
            )
            raise RuntimeError("stop after config resolution")

        import dna_embedding

        original = dna_embedding.load_nucleotide_model
        dna_embedding.load_nucleotide_model = fake_loader
        try:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                run_dna_embedding(
                    sequences=["ATCG"],
                    config={
                        "model": {"name": "50M_multi_species_v2"},
                        "embedding": {"layer": 1, "max_positions": 8},
                    },
                )
        finally:
            dna_embedding.load_nucleotide_model = original
        self.assertEqual(
            captured,
            {
                "model": "50M_multi_species_v2",
                "layer": 1,
                "max_positions": 8,
            },
        )

    def test_empty_public_sequence_argument_does_not_fall_back(self):
        from dna_embedding import run_dna_embedding

        with self.assertRaises(ValueError):
            run_dna_embedding(sequences=[])

    def test_cli_config_errors_are_reported_as_json_with_nonzero_exit(self):
        import json
        import subprocess

        script = PROJECT_ROOT / "scripts" / "dna_embedding.py"
        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            root = Path(directory)
            manifest = root / "error.json"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--sequences",
                    "ATCG",
                    "--config",
                    str(root / "missing.json"),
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
        self.assertIn("missing.json", payload["error"])


if __name__ == "__main__":
    unittest.main()
