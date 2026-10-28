#!/usr/bin/env python3
"""Persistent job management for model workers.

The MCP server creates jobs; a detached supervisor owns each worker process.
Both sync and async paths use the same JSON result contract.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from loguru import logger


JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{8}$")
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
DEFAULT_SCHEDULER = Path("/data1024/macromnex/runtime/gpu/with_gpu.py")
DEFAULT_PROFILE = "nucleotide_transformer_mcp"
DATA_ROOT = Path("/data1024/macromnex")
DEFAULT_CACHE_ROOT = (
    DATA_ROOT / "cache" / "nucleotide_transformer_mcp" / "hf"
    / "nucleotide_transformer"
)


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobError(RuntimeError):
    """A job failed and its diagnostic should be returned to the caller."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def file_metadata(path: Path) -> Dict[str, Any]:
    resolved = path.resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": digest.hexdigest(),
        "format": resolved.suffix.lstrip(".").lower(),
    }


def model_worker_environment() -> Dict[str, str]:
    """Return the model cache contract inherited by every worker."""
    env = os.environ.copy()
    cache_root = Path(
        env.get("NT_MCP_CACHE_ROOT") or DEFAULT_CACHE_ROOT
    ).expanduser().resolve()
    data_root = DATA_ROOT.resolve()
    if cache_root != data_root and data_root not in cache_root.parents:
        raise ValueError(
            f"NT_MCP_CACHE_ROOT must be inside {data_root}: {cache_root}"
        )
    env["XDG_CACHE_HOME"] = str(cache_root)
    env["HF_HOME"] = str(cache_root)
    env["HF_HUB_CACHE"] = str(cache_root / "hub")
    return env


def _gpu_present() -> bool:
    return Path("/dev/nvidia0").exists() and (
        subprocess.run(
            ["sh", "-c", "command -v nvidia-smi >/dev/null 2>&1"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


def resolve_device(device: Optional[str] = None) -> str:
    requested = (device or os.getenv("NT_MCP_DEVICE", "auto")).strip().lower()
    if requested not in {"auto", "gpu", "cpu"}:
        raise ValueError("NT_MCP_DEVICE must be auto, gpu, or cpu")
    if requested == "auto":
        return "gpu" if _gpu_present() else "cpu"
    if requested == "gpu" and not _gpu_present():
        raise RuntimeError("GPU requested but no NVIDIA device is available")
    return requested


def _append_argument(command: list[str], key: str, value: Any) -> None:
    if value is None or value is False:
        return
    flag = f"--{key.replace('_', '-')}"
    if value is True:
        command.append(flag)
        return
    if isinstance(value, (list, tuple)):
        command.append(flag)
        command.extend(str(item) for item in value)
        return
    command.extend([flag, str(value)])


def build_script_command(
    script_path: str | Path,
    args: Dict[str, Any],
    result_json: str | Path,
    *,
    device: Optional[str] = None,
) -> list[str]:
    """Build an absolute-interpreter command, optionally through the GPU queue."""
    script = str(Path(script_path).resolve())
    result_path = str(Path(result_json).resolve())
    worker_command = [sys.executable, script]
    for key, value in args.items():
        _append_argument(worker_command, key, value)
    worker_command.extend(["--result-json", result_path])

    if resolve_device(device) == "cpu":
        return worker_command

    scheduler = Path(
        os.getenv("NT_MCP_GPU_SCHEDULER", str(DEFAULT_SCHEDULER))
    ).resolve()
    profile = os.getenv("NT_MCP_GPU_PROFILE", DEFAULT_PROFILE)
    timeout = os.getenv("NT_MCP_GPU_TIMEOUT", "3600")
    command = [
        sys.executable,
        str(scheduler),
        "run",
        "--project",
        profile,
        "--profile",
        profile,
        "--device",
        os.getenv("NT_MCP_GPU_DEVICE", "0"),
        "--timeout",
        timeout,
        "--",
    ]
    command.extend(worker_command)
    return command


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        fields = stat_path.read_text().split()
        if len(fields) > 2 and fields[2] == "Z":
            return False
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


class JobManager:
    """Create, supervise, inspect, and cancel persistent model jobs."""

    def __init__(
        self,
        jobs_dir: Optional[Path] = None,
        *,
        reconcile: bool = True,
    ) -> None:
        default_root = (
            Path("/data1024/macromnex/evidence")
            / Path(__file__).resolve().parents[2].name
            / "jobs"
        )
        self.jobs_dir = Path(
            jobs_dir or os.getenv("NT_MCP_JOBS_DIR") or default_root
        ).resolve()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._supervisors: Dict[str, subprocess.Popen] = {}
        self._reapers: Dict[str, threading.Thread] = {}
        logger.info(f"JobManager initialized with jobs_dir: {self.jobs_dir}")
        if reconcile:
            self.reconcile()

    def _job_dir(self, job_id: str) -> Path:
        if not JOB_ID_PATTERN.fullmatch(job_id):
            raise ValueError(f"Invalid job_id: {job_id!r}")
        job_dir = (self.jobs_dir / job_id).resolve()
        if job_dir.parent != self.jobs_dir:
            raise ValueError(f"Invalid job_id: {job_id!r}")
        return job_dir

    def _status_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "status.json"

    def _save_status(self, job_id: str, payload: Dict[str, Any]) -> None:
        payload["updated_at"] = utc_now()
        atomic_write_json(self._status_path(job_id), payload)

    def _load_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        return read_json(self._status_path(job_id))

    def _create_job(
        self,
        script_path: str | Path,
        args: Dict[str, Any],
        job_name: Optional[str],
        *,
        default_artifact_name: Optional[str],
        artifact_argument: str,
        job_dir_defaults: Optional[Mapping[str, str]] = None,
    ) -> tuple[str, Path, Dict[str, Any]]:
        job_id = uuid.uuid4().hex[:8]
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=False)
        request_args = dict(args)
        if default_artifact_name and not request_args.get(artifact_argument):
            request_args[artifact_argument] = str(
                job_dir / default_artifact_name
            )
        for key, relative_path in (job_dir_defaults or {}).items():
            if not isinstance(relative_path, str) or not relative_path.strip():
                raise ValueError(f"Invalid job directory default: {key}")
            candidate = Path(relative_path)
            if candidate.is_absolute():
                raise ValueError(
                    f"Job directory default for {key} must be relative"
                )
            resolved = (job_dir / candidate).resolve()
            if resolved != job_dir and job_dir not in resolved.parents:
                raise ValueError(
                    f"Job directory default for {key} must stay inside "
                    "the job directory"
                )
            if not request_args.get(key):
                request_args[key] = str(resolved)
        request = {
            "job_id": job_id,
            "job_name": job_name or f"job_{job_id}",
            "script": str(Path(script_path).resolve()),
            "args": request_args,
            "created_at": utc_now(),
        }
        atomic_write_json(job_dir / "request.json", request)
        status = {
            "job_id": job_id,
            "job_name": request["job_name"],
            "status": JobStatus.PENDING.value,
            "created_at": request["created_at"],
            "started_at": None,
            "completed_at": None,
            "pid": None,
            "interpreter": sys.executable,
            "exit_code": None,
            "error": None,
            "artifacts": [],
        }
        self._save_status(job_id, status)
        return job_id, job_dir, request

    def _start_supervisor(self, job_id: str, job_dir: Path) -> subprocess.Popen:
        supervisor = Path(__file__).with_name("supervisor.py")
        with (job_dir / "supervisor.log").open("a", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, str(supervisor), str(job_dir)],
                cwd=str(Path(__file__).resolve().parents[2]),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=model_worker_environment(),
            )
        status = self._load_status(job_id) or {}
        status["supervisor_pid"] = process.pid
        self._save_status(job_id, status)
        self._supervisors[job_id] = process
        reaper = threading.Thread(
            target=self._wait_supervisor,
            args=(job_id, process),
            daemon=True,
        )
        self._reapers[job_id] = reaper
        reaper.start()
        return process

    def _wait_supervisor(self, job_id: str, process: subprocess.Popen) -> None:
        try:
            process.wait()
        finally:
            self._supervisors.pop(job_id, None)
            self._reapers.pop(job_id, None)

    def submit_job(
        self,
        script_path: str | Path,
        args: Dict[str, Any],
        job_name: Optional[str] = None,
        *,
        default_artifact_name: Optional[str] = None,
        artifact_argument: str = "output",
        job_dir_defaults: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        job_id, job_dir, _ = self._create_job(
            script_path,
            args,
            job_name,
            default_artifact_name=default_artifact_name,
            artifact_argument=artifact_argument,
            job_dir_defaults=job_dir_defaults,
        )
        self._start_supervisor(job_id, job_dir)
        logger.info(f"Job {job_id} submitted: {job_name}")
        return {
            "status": "submitted",
            "job_id": job_id,
            "job_dir": str(job_dir),
            "message": f"Job submitted. Use get_job_status('{job_id}') to check progress.",
        }

    def run_sync(
        self,
        script_path: str | Path,
        args: Dict[str, Any],
        *,
        timeout: float = 1800,
        artifact_argument: str = "output",
    ) -> Dict[str, Any]:
        job_id, job_dir, _ = self._create_job(
            script_path,
            args,
            "sync",
            default_artifact_name=None,
            artifact_argument=artifact_argument,
            job_dir_defaults=None,
        )
        self._start_supervisor(job_id, job_dir)
        status = self.wait_for_terminal(job_id, timeout=timeout)
        if status["status"] != JobStatus.COMPLETED.value:
            raise JobError(self._failure_message(job_id, status))
        result = self.get_job_result(job_id)
        result["job_id"] = job_id
        result["job_dir"] = str(job_dir)
        return result

    def wait_for_terminal(
        self,
        job_id: str,
        *,
        timeout: float = 1800,
        poll_interval: float = 0.2,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self._load_status(job_id)
            if status is None:
                raise FileNotFoundError(f"Job {job_id} not found")
            if status.get("status") in TERMINAL_STATUSES:
                self._reap(job_id)
                return status
            pid = status.get("supervisor_pid") or status.get("pid")
            if status.get("status") == JobStatus.RUNNING.value and not _pid_alive(pid):
                time.sleep(1.0)
                status = self._load_status(job_id) or status
                if status.get("status") not in TERMINAL_STATUSES:
                    status.update(
                        {
                            "status": JobStatus.FAILED.value,
                            "completed_at": utc_now(),
                            "error": "Worker was interrupted or orphaned",
                        }
                    )
                    self._save_status(job_id, status)
                    return status
            time.sleep(poll_interval)
        raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")

    def _reap(self, job_id: str) -> None:
        process = self._supervisors.pop(job_id, None)
        if process is not None:
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass

    def reconcile(self) -> None:
        for status_path in self.jobs_dir.glob("*/status.json"):
            status = read_json(status_path)
            if not status or status.get("status") not in {
                JobStatus.PENDING.value,
                JobStatus.RUNNING.value,
            }:
                continue
            pid = status.get("supervisor_pid") or status.get("pid")
            if _pid_alive(pid):
                continue
            job_id = status.get("job_id") or status_path.parent.name
            status.update(
                {
                    "status": JobStatus.FAILED.value,
                    "completed_at": utc_now(),
                    "error": "Worker was interrupted or orphaned",
                }
            )
            self._save_status(job_id, status)

    def _failure_message(self, job_id: str, status: Dict[str, Any]) -> str:
        message = status.get("error") or (
            f"Job {job_id} failed with exit code {status.get('exit_code')}"
        )
        log = self._job_dir(job_id) / "job.log"
        if log.exists():
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
            if tail:
                message = f"{message}\n" + "\n".join(tail)
        return message

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        try:
            status = self._load_status(job_id)
        except ValueError as error:
            return {"status": "error", "error": str(error)}
        if not status:
            return {"status": "error", "error": f"Job {job_id} not found"}
        return status

    def get_job_result(self, job_id: str) -> Dict[str, Any]:
        try:
            status = self._load_status(job_id)
        except ValueError as error:
            return {"status": "error", "error": str(error)}
        if not status:
            return {"status": "error", "error": f"Job {job_id} not found"}
        if status["status"] != JobStatus.COMPLETED.value:
            return {
                "status": "error",
                "job_status": status["status"],
                "error": self._failure_message(job_id, status),
            }
        result_path = self._job_dir(job_id) / "result.json"
        result = read_json(result_path)
        if result is None:
            return {
                "status": "error",
                "job_status": status["status"],
                "error": "Result manifest missing or invalid",
            }
        return {
            "status": "success",
            "job_status": status["status"],
            "result": result,
            "artifacts": status.get("artifacts", []),
        }

    def get_job_log(self, job_id: str, tail: int = 50) -> Dict[str, Any]:
        try:
            job_dir = self._job_dir(job_id)
        except ValueError as error:
            return {"status": "error", "error": str(error)}
        log_file = job_dir / "job.log"
        if not log_file.exists():
            return {"status": "error", "error": f"Log not found for job {job_id}"}
        lines = log_file.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines(keepends=True)
        return {
            "status": "success",
            "job_id": job_id,
            "log_lines": lines[-tail:] if tail else lines,
            "total_lines": len(lines),
        }

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        try:
            status = self._load_status(job_id)
        except ValueError as error:
            return {"status": "error", "error": str(error)}
        if not status:
            return {"status": "error", "error": f"Job {job_id} not found"}
        if status["status"] in TERMINAL_STATUSES:
            return {
                "status": "error",
                "error": f"Job {job_id} is already {status['status']}",
            }
        pid = status.get("supervisor_pid") or status.get("pid")
        if not _pid_alive(pid):
            self.reconcile()
            return {"status": "error", "error": f"Job {job_id} is not running"}
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and _pid_alive(pid):
            time.sleep(0.1)
        if _pid_alive(pid):
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        status.update(
            {
                "status": JobStatus.CANCELLED.value,
                "completed_at": utc_now(),
                "exit_code": -signal.SIGTERM,
                "error": "Cancelled by user",
            }
        )
        self._save_status(job_id, status)
        self._reap(job_id)
        return {"status": "success", "message": f"Job {job_id} cancelled"}

    def list_jobs(self, status_filter: Optional[str] = None) -> Dict[str, Any]:
        if status_filter and status_filter not in {
            item.value for item in JobStatus
        }:
            return {"status": "error", "error": f"Invalid status: {status_filter}"}
        jobs = []
        for status_path in self.jobs_dir.glob("*/status.json"):
            status = read_json(status_path)
            if not status:
                continue
            if status_filter and status.get("status") != status_filter:
                continue
            jobs.append(
                {
                    "job_id": status["job_id"],
                    "job_name": status.get("job_name"),
                    "status": status.get("status"),
                    "created_at": status.get("created_at"),
                    "started_at": status.get("started_at"),
                    "completed_at": status.get("completed_at"),
                }
            )
        jobs.sort(key=lambda item: item.get("created_at") or "", reverse=True)
        return {"status": "success", "jobs": jobs, "total": len(jobs)}


default_jobs_dir = (
    Path("/data1024/macromnex/evidence")
    / Path(__file__).resolve().parents[2].name
    / "jobs"
)
job_manager = JobManager(default_jobs_dir)
