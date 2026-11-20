"""README batch example must reference shipped fixtures."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_readme_batch_example_fixtures_exist():
    names = [
        "promoters_sequences.txt",
        "genes_sequences.txt",
        "intergenic_sequences.txt",
    ]
    readme = (ROOT / "README.md").read_text()
    for name in names:
        relative = f"examples/data/{name}"
        assert relative in readme
        assert (ROOT / relative).is_file()
