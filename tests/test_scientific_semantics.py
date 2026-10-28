"""Regression tests for padding, attention display, and reconstruction metrics."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
TOOLS = PROJECT_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


class ScientificSemanticsTests(unittest.TestCase):
    def test_prediction_csv_includes_actual_probability(self):
        import csv
        import numpy as np
        import tempfile
        from nucleotide_prediction import (
            calculate_prediction_metrics,
            save_predictions_csv,
        )

        results = [
            {
                "sequence_id": 1,
                "sequence": "AAA",
                "positions": [
                    {
                        "position": 1,
                        "actual_token": "AAA",
                        "actual_probability": 0.2,
                        "predictions": [
                            {
                                "token": "CCC",
                                "probability": 0.7,
                                "is_correct": False,
                            }
                        ],
                    }
                ],
            }
        ]
        with tempfile.TemporaryDirectory(
            dir="/data1024/macromnex/tmp/nucleotide_transformer_mcp"
        ) as directory:
            target = Path(directory) / "prediction.csv"
            save_predictions_csv(
                results,
                calculate_prediction_metrics(results),
                target,
            )
            with target.open() as handle:
                row = next(csv.DictReader(handle))

        self.assertAlmostEqual(float(row["actual_probability"]), 0.2)

    def test_only_lowercase_pad_tokens_are_padding(self):
        try:
            from lib.tokens import content_token_count, is_padding_token
        except ImportError as error:
            self.fail(f"token helpers are missing: {error}")

        tokens = ["<cls>", "ATTCCG", "AAATCG", "<pad>", "<pad>"]
        self.assertTrue(is_padding_token("<pad>"))
        self.assertFalse(is_padding_token("<PAD>"))
        self.assertEqual(content_token_count(tokens), 2)

    def test_prediction_excludes_padding_and_uses_full_vocabulary_probability(self):
        import numpy as np
        from nucleotide_prediction import analyze_nucleotide_predictions

        class FakeTokenizer:
            tokens = {"<pad>": 0, "<cls>": 1, "AAA": 2, "CCC": 3, "GGG": 4}
            names = {value: key for key, value in tokens.items()}
            pad_token_id = 0

            def token_to_id(self, token):
                return self.tokens[token]

            def id_to_token(self, token_id):
                return self.names[int(token_id)]

        # The actual token is deliberately outside the requested top-1 result.
        probabilities = np.asarray(
            [
                [
                    [0.00, 0.00, 0.25, 0.00, 0.05],
                    [0.00, 0.00, 0.20, 0.10, 0.70],
                    [0.00, 0.00, 0.10, 0.30, 0.60],
                    [0.95, 0.05, 0.00, 0.00, 0.00],
                ]
            ],
            dtype=np.float32,
        )
        tokens_str = [["<cls>", "AAA", "CCC", "<pad>"]]

        results = analyze_nucleotide_predictions(
            probabilities,
            tokens_str,
            [[1, 2, 3, 0]],
            ["AAACCC"],
            FakeTokenizer(),
            top_k=1,
        )

        positions = results[0]["positions"]
        self.assertEqual([item["position"] for item in positions], [1, 2])
        self.assertEqual(positions[0]["actual_token"], "AAA")
        self.assertAlmostEqual(positions[0]["actual_probability"], 0.20)
        self.assertEqual(positions[0]["predictions"][0]["token"], "GGG")
        self.assertFalse(positions[0]["predictions"][0]["is_correct"])

    def test_attention_display_is_renormalized_after_slicing(self):
        try:
            from lib.visualization import normalize_attention_submatrix
        except ImportError as error:
            self.fail(f"normalize_attention_submatrix is missing: {error}")
        import numpy as np

        attention = np.asarray(
            [
                [0.1, 0.2, 0.3, 0.4],
                [0.2, 0.1, 0.5, 0.2],
                [0.25, 0.25, 0.25, 0.25],
                [0.4, 0.3, 0.2, 0.1],
            ]
        )
        displayed = normalize_attention_submatrix(attention)
        self.assertTrue(
            np.allclose(displayed.sum(axis=-1), 1.0, atol=1e-6)
        )
        self.assertTrue((displayed >= 0).all())

    def test_attention_statistics_keep_raw_row_mass(self):
        import numpy as np
        from lib.visualization import create_attention_visualization

        attention_maps = np.asarray(
            [
                [
                    [0.25, 0.25, 0.25, 0.25],
                    [0.10, 0.20, 0.40, 0.00],
                    [0.10, 0.20, 0.00, 0.00],
                    [0.25, 0.25, 0.25, 0.25],
                ]
            ]
        )
        figure, stats = create_attention_visualization(
            attention_maps,
            [["<cls>", "AAA", "CCC", "<pad>", "<pad>"]],
            [[1, 2, 3, 0, 0]],
            ["AAACCC"],
            {},
            pad_token_id=0,
        )
        import matplotlib.pyplot as plt
        plt.close(figure)

        self.assertEqual(stats[0]["attention_shape"], (2, 2))
        self.assertAlmostEqual(stats[0]["mean_row_mass"], 0.40)
        self.assertTrue(stats[0]["display_renormalized"])

    def test_perplexity_uses_full_vocabulary_actual_probability(self):
        from nucleotide_prediction import calculate_prediction_metrics

        results = [
            {
                "sequence_id": 1,
                "positions": [
                    {
                        "position": 1,
                        "actual_token": "A",
                        "actual_probability": 1e-6,
                        "predictions": [
                            {
                                "token": "T",
                                "probability": 0.9,
                                "is_correct": False,
                            }
                        ],
                    }
                ],
            }
        ]
        metrics = calculate_prediction_metrics(results)
        self.assertAlmostEqual(
            metrics["average_perplexity"],
            1e6,
            places=3,
        )
        self.assertEqual(
            metrics["metric_semantics"],
            "unmasked_reconstruction",
        )

    def test_attention_oracle_metric_accepts_identical_tensors(self):
        import numpy as np
        from compare_attention_oracles import metric

        matrix = np.arange(16, dtype=np.float32).reshape(4, 4)
        comparison = metric(matrix, matrix.copy())
        self.assertAlmostEqual(comparison["cosine"], 1.0, places=6)
        self.assertEqual(comparison["max_abs_error"], 0.0)


if __name__ == "__main__":
    unittest.main()
