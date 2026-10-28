#!/usr/bin/env python3
"""MCP server for nucleotide-transformer.

Model work runs in persistent supervised workers. The server only handles
JSON-safe summaries and job state.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, List, Optional

from fastmcp import FastMCP
from loguru import logger


SCRIPT_DIR = Path(__file__).parent.resolve()
MCP_ROOT = SCRIPT_DIR.parent
SCRIPTS_DIR = MCP_ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from jobs.manager import JobError, JobManager  # noqa: E402
from lib.validation import (  # noqa: E402
    approved_output_roots,
    validate_output_path,
)


JOB_ROOT = Path(
    os.getenv(
        "NT_MCP_JOBS_DIR",
        f"/data1024/macromnex/evidence/{MCP_ROOT.name}/jobs",
    )
)
job_manager = JobManager(JOB_ROOT)
mcp = FastMCP("nucleotide-transformer")


def _sync_timeout() -> float:
    return float(os.getenv("NT_MCP_SYNC_TIMEOUT", "1800"))


def _run_sync(script_name: str, args: dict[str, Any]) -> dict[str, Any]:
    try:
        envelope = job_manager.run_sync(
            SCRIPTS_DIR / script_name,
            args,
            timeout=_sync_timeout(),
        )
        return {
            "job_id": envelope["job_id"],
            "job_status": envelope["job_status"],
            "job_dir": envelope["job_dir"],
            **envelope["result"],
        }
    except (JobError, TimeoutError, ValueError, RuntimeError) as error:
        logger.error(f"{script_name} failed: {error}")
        return {"status": "error", "error": str(error)}


def _validate_sequences(
    sequences: Optional[List[str]],
    input_file: Optional[str],
) -> Optional[dict[str, Any]]:
    if input_file:
        return None
    if sequences is None:
        return None
    if not sequences:
        return {"status": "error", "error": "sequences must not be empty"}
    if any(not sequence.strip() for sequence in sequences):
        return {"status": "error", "error": "sequences must not contain empty strings"}
    return None


def _sequence_args(
    sequences: Optional[List[str]],
    input_file: Optional[str],
) -> dict[str, Any]:
    args: dict[str, Any] = {}
    if sequences is not None:
        args["sequences"] = sequences
    if input_file:
        args["input"] = input_file
    return args


def _validated_output(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    try:
        return str(
            validate_output_path(
                path,
                allowed_roots=approved_output_roots(),
            )
        )
    except ValueError as error:
        raise ValueError(str(error)) from error


def _output_error(path: Optional[str]) -> Optional[dict[str, Any]]:
    try:
        _validated_output(path)
    except ValueError as error:
        return {"status": "error", "error": str(error)}
    return None


@mcp.tool()
def get_job_status(job_id: str) -> dict:
    """Get persisted status for a submitted job."""
    return job_manager.get_job_status(job_id)


@mcp.tool()
def get_job_result(job_id: str) -> dict:
    """Get a completed job's JSON result manifest and artifacts."""
    return job_manager.get_job_result(job_id)


@mcp.tool()
def get_job_log(job_id: str, tail: int = 50) -> dict:
    """Read the worker log for a job."""
    if tail < 0:
        return {"status": "error", "error": "tail must be non-negative"}
    return job_manager.get_job_log(job_id, tail)


@mcp.tool()
def cancel_job(job_id: str) -> dict:
    """Cancel a pending or running job."""
    return job_manager.cancel_job(job_id)


@mcp.tool()
def list_jobs(status: Optional[str] = None) -> dict:
    """List jobs, optionally filtered by persisted status."""
    return job_manager.list_jobs(status)


@mcp.tool()
def extract_dna_embeddings(
    sequences: Optional[List[str]] = None,
    input_file: Optional[str] = None,
    output_file: Optional[str] = None,
    model: str = "50M_multi_species_v2",
    layer: int = 12,
    max_positions: int = 32,
) -> dict:
    """Extract DNA embeddings and return a JSON-safe artifact summary."""
    invalid = _validate_sequences(sequences, input_file)
    if invalid:
        return invalid
    invalid = _output_error(output_file)
    if invalid:
        return invalid
    args = {
        **_sequence_args(sequences, input_file),
        "output": output_file,
        "model": model,
        "layer": layer,
        "max_positions": max_positions,
    }
    return _run_sync("dna_embedding.py", args)


@mcp.tool()
def extract_dna_embeddings_v2(
    sequences: Optional[List[str]] = None,
    input_file: Optional[str] = None,
    output_file: Optional[str] = None,
    model: str = "50M_multi_species_v2",
    layer: int = 12,
    max_positions: int = 32,
) -> dict:
    """Extract embeddings through the shared-library worker."""
    invalid = _validate_sequences(sequences, input_file)
    if invalid:
        return invalid
    invalid = _output_error(output_file)
    if invalid:
        return invalid
    args = {
        **_sequence_args(sequences, input_file),
        "output": output_file,
        "model": model,
        "layer": layer,
        "max_positions": max_positions,
    }
    return _run_sync("dna_embedding_v2.py", args)


@mcp.tool()
def visualize_attention_patterns(
    sequences: Optional[List[str]] = None,
    input_file: Optional[str] = None,
    output_file: Optional[str] = None,
    model: str = "50M_multi_species_v2",
    layer: int = 1,
    head: int = 4,
    dpi: int = 300,
) -> dict:
    """Create an attention heatmap and return its JSON artifact summary."""
    invalid = _validate_sequences(sequences, input_file)
    if invalid:
        return invalid
    invalid = _output_error(output_file)
    if invalid:
        return invalid
    args = {
        **_sequence_args(sequences, input_file),
        "output": output_file,
        "model": model,
        "layer": layer,
        "head": head,
        "dpi": dpi,
    }
    return _run_sync("attention_visualization.py", args)


@mcp.tool()
def predict_nucleotide_probabilities(
    sequences: Optional[List[str]] = None,
    input_file: Optional[str] = None,
    output_file: Optional[str] = None,
    model: str = "50M_multi_species_v2",
    top_k: int = 5,
    max_positions: int = 32,
) -> dict:
    """Run unmasked token reconstruction and return JSON metrics."""
    invalid = _validate_sequences(sequences, input_file)
    if invalid:
        return invalid
    invalid = _output_error(output_file)
    if invalid:
        return invalid
    if top_k <= 0:
        return {"status": "error", "error": "top_k must be positive"}
    args = {
        **_sequence_args(sequences, input_file),
        "output": output_file,
        "model": model,
        "top_k": top_k,
        "max_positions": max_positions,
    }
    return _run_sync("nucleotide_prediction.py", args)


def _submit(
    script_name: str,
    args: dict[str, Any],
    *,
    job_name: Optional[str],
    default_artifact: Optional[str] = None,
    job_dir_defaults: Optional[dict[str, str]] = None,
) -> dict:
    try:
        return job_manager.submit_job(
            SCRIPTS_DIR / script_name,
            args,
            job_name=job_name,
            default_artifact_name=default_artifact,
            job_dir_defaults=job_dir_defaults,
        )
    except (OSError, ValueError, RuntimeError) as error:
        return {"status": "error", "error": str(error)}


@mcp.tool()
def submit_dna_embeddings(
    sequences: Optional[List[str]] = None,
    input_file: Optional[str] = None,
    output_dir: Optional[str] = None,
    model: str = "50M_multi_species_v2",
    layer: int = 12,
    max_positions: int = 32,
    job_name: Optional[str] = None,
) -> dict:
    """Submit a persistent DNA embedding worker."""
    invalid = _validate_sequences(sequences, input_file)
    if invalid:
        return invalid
    if output_dir:
        invalid = _output_error(
            str(Path(output_dir) / "embeddings.npz")
        )
        if invalid:
            return invalid
    args = {
        **_sequence_args(sequences, input_file),
        "model": model,
        "layer": layer,
        "max_positions": max_positions,
    }
    if output_dir:
        args["output"] = str(Path(output_dir) / "embeddings.npz")
    return _submit(
        "dna_embedding.py",
        args,
        job_name=job_name,
        default_artifact="embeddings.npz",
    )


@mcp.tool()
def submit_dna_embeddings_v2(
    sequences: Optional[List[str]] = None,
    input_file: Optional[str] = None,
    output_dir: Optional[str] = None,
    model: str = "50M_multi_species_v2",
    layer: int = 12,
    max_positions: int = 32,
    job_name: Optional[str] = None,
) -> dict:
    """Submit a persistent shared-library embedding worker."""
    invalid = _validate_sequences(sequences, input_file)
    if invalid:
        return invalid
    if output_dir:
        invalid = _output_error(
            str(Path(output_dir) / "embeddings_v2.npz")
        )
        if invalid:
            return invalid
    args = {
        **_sequence_args(sequences, input_file),
        "model": model,
        "layer": layer,
        "max_positions": max_positions,
    }
    if output_dir:
        args["output"] = str(Path(output_dir) / "embeddings_v2.npz")
    return _submit(
        "dna_embedding_v2.py",
        args,
        job_name=job_name,
        default_artifact="embeddings_v2.npz",
    )


@mcp.tool()
def submit_attention_visualization(
    sequences: Optional[List[str]] = None,
    input_file: Optional[str] = None,
    output_dir: Optional[str] = None,
    model: str = "50M_multi_species_v2",
    layer: int = 1,
    head: int = 4,
    dpi: int = 300,
    job_name: Optional[str] = None,
) -> dict:
    """Submit a persistent attention visualization worker."""
    invalid = _validate_sequences(sequences, input_file)
    if invalid:
        return invalid
    if output_dir:
        invalid = _output_error(
            str(Path(output_dir) / "attention.png")
        )
        if invalid:
            return invalid
    args = {
        **_sequence_args(sequences, input_file),
        "model": model,
        "layer": layer,
        "head": head,
        "dpi": dpi,
    }
    if output_dir:
        args["output"] = str(Path(output_dir) / "attention.png")
    return _submit(
        "attention_visualization.py",
        args,
        job_name=job_name,
        default_artifact="attention.png",
    )


@mcp.tool()
def submit_nucleotide_prediction(
    sequences: Optional[List[str]] = None,
    input_file: Optional[str] = None,
    output_dir: Optional[str] = None,
    model: str = "50M_multi_species_v2",
    top_k: int = 5,
    max_positions: int = 32,
    job_name: Optional[str] = None,
) -> dict:
    """Submit a persistent reconstruction metrics worker."""
    invalid = _validate_sequences(sequences, input_file)
    if invalid:
        return invalid
    if output_dir:
        invalid = _output_error(
            str(Path(output_dir) / "predictions.csv")
        )
        if invalid:
            return invalid
    if top_k <= 0:
        return {"status": "error", "error": "top_k must be positive"}
    args = {
        **_sequence_args(sequences, input_file),
        "model": model,
        "top_k": top_k,
        "max_positions": max_positions,
    }
    if output_dir:
        args["output"] = str(Path(output_dir) / "predictions.csv")
    return _submit(
        "nucleotide_prediction.py",
        args,
        job_name=job_name,
        default_artifact="predictions.csv",
    )


@mcp.tool()
def submit_batch_dna_analysis(
    input_files: List[str],
    analysis_type: str = "embeddings",
    model: str = "50M_multi_species_v2",
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None,
) -> dict:
    """Submit a persistent per-file batch analysis."""
    if not input_files:
        return {"status": "error", "error": "input_files must not be empty"}
    if analysis_type not in {"embeddings", "attention", "prediction"}:
        return {
            "status": "error",
            "error": "analysis_type must be embeddings, attention, or prediction",
        }
    if output_dir:
        invalid = _output_error(
            str(Path(output_dir) / "batch-manifest.json")
        )
        if invalid:
            return invalid
    args = {
        "input_files": input_files,
        "analysis_type": analysis_type,
        "model": model,
    }
    if output_dir:
        args["output_dir"] = output_dir
    return _submit(
        "batch_analysis.py",
        args,
        job_name=job_name
        or f"batch_{analysis_type}_{len(input_files)}_files",
        job_dir_defaults=(
            None if output_dir else {"output_dir": "batch-output"}
        ),
    )


if __name__ == "__main__":
    mcp.run()
