#!/usr/bin/env python3
"""Detached supervisor that owns one model worker process."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from manager import (
    JobStatus,
    atomic_write_json,
    build_script_command,
    file_metadata,
    utc_now,
)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact_list(result: dict) -> list[dict]:
    artifacts = []
    artifact = result.get("artifact")
    if isinstance(artifact, dict) and artifact.get("path"):
        path = Path(artifact["path"])
        if path.exists():
            artifacts.append(file_metadata(path))
    return artifacts


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: supervisor.py JOB_DIR", file=sys.stderr)
        return 2
    job_dir = Path(sys.argv[1]).resolve()
    request = _load(job_dir / "request.json")
    status_path = job_dir / "status.json"
    status = _load(status_path)
    status.update(
        {
            "status": JobStatus.RUNNING.value,
            "started_at": utc_now(),
            "pid": os.getpid(),
            "interpreter": sys.executable,
        }
    )
    atomic_write_json(status_path, status)

    result_json = job_dir / "result.json"
    try:
        command = build_script_command(
            request["script"],
            request["args"],
            result_json,
        )
        status["command"] = command
        atomic_write_json(status_path, status)
        with (job_dir / "job.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                cwd=str(Path(request["script"]).resolve().parents[1]),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=os.environ.copy(),
            )
            return_code = process.wait()

        status["exit_code"] = return_code
        if return_code != 0:
            raise RuntimeError(f"Worker exited with code {return_code}")
        result = _load(result_json)
        if not result or result.get("status") != "success":
            raise RuntimeError("Worker did not produce a success result manifest")
        status["artifacts"] = _artifact_list(result)
        status["status"] = JobStatus.COMPLETED.value
        status["completed_at"] = utc_now()
        status["error"] = None
    except Exception as error:
        status["status"] = JobStatus.FAILED.value
        status["completed_at"] = utc_now()
        status["error"] = str(error)
        atomic_write_json(status_path, status)
        return 1

    atomic_write_json(status_path, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
