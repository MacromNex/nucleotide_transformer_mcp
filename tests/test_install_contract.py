"""Regression tests for reproducible dependency declarations."""

import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class InstallContractTests(unittest.TestCase):
    def test_lockfile_pins_full_runtime_dependency_graph(self):
        lines = [
            line.strip()
            for line in (PROJECT_ROOT / "requirements.lock.txt").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        for requirement in lines:
            self.assertRegex(
                requirement,
                r"^[A-Za-z0-9_.-]+(?:\[[A-Za-z0-9_,.-]+\])?==[^;]+$",
                f"dependency is not exactly pinned: {requirement}",
            )

    def test_upstream_nucleotide_transformer_is_pinned(self):
        requirements = (PROJECT_ROOT / "requirements-upstream.txt").read_text()
        self.assertRegex(
            requirements,
            r"nucleotide-transformer\s*@\s*git\+https://github\.com/"
            r"instadeepai/nucleotide-transformer(?:\.git)?@[0-9a-f]{40}",
        )

    def test_quick_setup_uses_requirements_and_fails_when_upstream_missing(self):
        script = (PROJECT_ROOT / "quick_setup.sh").read_text()
        self.assertIn("requirements.lock.txt", script)
        self.assertIn("requirements-upstream.txt", script)
        self.assertIn("--no-deps", script)
        self.assertIn("set -e", script)
        self.assertNotIn("pip check", script)
        self.assertNotIn('"jax>=', script)


if __name__ == "__main__":
    unittest.main()
