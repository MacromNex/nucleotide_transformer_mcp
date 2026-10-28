"""Regression tests for JSON-safe scientific result manifests."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


class ResultManifestTests(unittest.TestCase):
    def test_numpy_values_are_json_serializable(self):
        try:
            from lib.results import to_jsonable, write_result_json
        except ImportError as error:
            self.fail(f"result manifest helper is missing: {error}")
        payload = {
            "shape": np.asarray([1, 512]),
            "score": np.float32(1.25),
            "finite": np.bool_(True),
        }
        converted = to_jsonable(payload)
        json.dumps(converted)
        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            target = Path(directory) / "result.json"
            write_result_json(target, payload)
            loaded = json.loads(target.read_text())
        self.assertEqual(loaded["shape"], [1, 512])
        self.assertEqual(loaded["score"], 1.25)
        self.assertIs(loaded["finite"], True)

    def test_artifact_metadata_contains_checksum(self):
        try:
            from lib.results import artifact_metadata
        except ImportError as error:
            self.fail(f"artifact_metadata is missing: {error}")
        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            artifact = Path(directory) / "artifact.npz"
            artifact.write_bytes(b"abc")
            metadata = artifact_metadata(artifact)
        self.assertEqual(metadata["bytes"], 3)
        self.assertEqual(
            metadata["sha256"],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )


if __name__ == "__main__":
    unittest.main()
