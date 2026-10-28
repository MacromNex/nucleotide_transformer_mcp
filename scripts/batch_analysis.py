#!/usr/bin/env python3
"""Run the same model analysis over multiple sequence files."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional

from lib.results import artifact_metadata, read_json, write_result_json


SCRIPT_MAP = {
    "embeddings": ("dna_embedding.py", "npz"),
    "attention": ("attention_visualization.py", "png"),
    "prediction": ("nucleotide_prediction.py", "csv"),
}

DEFAULT_CACHE_ROOT = Path(
    "/data1024/macromnex/cache/nucleotide_transformer_mcp/hf"
    "/nucleotide_transformer"
)

Runner = Callable[[str, Path, str, Dict[str, Any]], Dict[str, Any]]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-files", nargs="+", required=True)
    parser.add_argument(
        "--analysis-type",
        choices=sorted(SCRIPT_MAP),
        default="embeddings",
    )
    parser.add_argument("--model", default="50M_multi_species_v2")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--result-json")
    return parser


def worker_environment() -> Dict[str, str]:
    """Return the cache environment inherited from the job supervisor."""
    env = os.environ.copy()
    env.setdefault("XDG_CACHE_HOME", str(DEFAULT_CACHE_ROOT))
    env.setdefault("HF_HOME", str(DEFAULT_CACHE_ROOT))
    env.setdefault("HF_HUB_CACHE", str(DEFAULT_CACHE_ROOT / "hub"))
    return env


def _default_runner(
    input_file: str,
    output_dir: Path,
    model: str,
    options: Dict[str, Any],
) -> Dict[str, Any]:
    analysis_type = options["analysis_type"]
    script_name, extension = SCRIPT_MAP[analysis_type]
    script = Path(__file__).resolve().with_name(script_name)
    input_path = Path(input_file).resolve()
    output = output_dir / f"{input_path.stem}.{extension}"
    result_json = output_dir / f"{input_path.stem}.result.json"
    command = [
        sys.executable,
        str(script),
        "--input",
        str(input_path),
        "--output",
        str(output),
        "--model",
        model,
        "--result-json",
        str(result_json),
    ]
    completed = subprocess.run(
        command,
        cwd=str(script.parent.parent),
        capture_output=True,
        text=True,
        check=False,
        env=worker_environment(),
    )
    payload = read_json(result_json)
    if completed.returncode != 0 or not payload:
        return {
            "status": "error",
            "input_file": str(input_path),
            "exit_code": completed.returncode,
            "error": (completed.stderr or completed.stdout or "worker failed")[
                -4000:
            ],
            "command": command,
        }
    return {
        "status": payload.get("status", "error"),
        "input_file": str(input_path),
        "exit_code": completed.returncode,
        "result": payload,
        "command": command,
    }


def run_batch(
    *,
    input_files: Iterable[str],
    analysis_type: str,
    model: str,
    output_dir: str | Path,
    options: Optional[Dict[str, Any]] = None,
    runner: Optional[Runner] = None,
) -> Dict[str, Any]:
    if analysis_type not in SCRIPT_MAP:
        raise ValueError(f"Unsupported analysis_type: {analysis_type}")
    inputs = [str(Path(item).resolve()) for item in input_files]
    if not inputs:
        raise ValueError("At least one input file is required")
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    execute = runner or _default_runner
    records = []
    for input_file in inputs:
        record = execute(
            input_file,
            destination,
            model,
            {"analysis_type": analysis_type, **(options or {})},
        )
        records.append(record)

    success = all(record.get("status") == "success" for record in records)
    manifest = {
        "status": "success" if success else "error",
        "operation": "batch_analysis",
        "analysis_type": analysis_type,
        "model": model,
        "num_inputs": len(inputs),
        "num_success": sum(
            record.get("status") == "success" for record in records
        ),
        "files": records,
    }
    manifest_path = destination / "batch-manifest.json"
    write_result_json(manifest_path, manifest)
    manifest["artifact"] = artifact_metadata(manifest_path)
    return manifest


def main() -> int:
    args = build_parser().parse_args()
    try:
        result = run_batch(
            input_files=args.input_files,
            analysis_type=args.analysis_type,
            model=args.model,
            output_dir=args.output_dir,
        )
        if args.result_json:
            write_result_json(args.result_json, result)
        return 0 if result["status"] == "success" else 1
    except Exception as error:
        payload = {
            "status": "error",
            "operation": "batch_analysis",
            "error": str(error),
        }
        if args.result_json:
            write_result_json(args.result_json, payload)
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
