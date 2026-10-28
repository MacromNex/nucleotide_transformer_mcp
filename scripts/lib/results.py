"""JSON-safe result and artifact manifests for CLI workers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def read_json(path: str | Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def artifact_metadata(path: str | Path) -> Dict[str, Any]:
    candidate = Path(path)
    if candidate.is_symlink():
        raise ValueError(f"Artifact path must not be a symlink: {candidate}")
    artifact = candidate.resolve()
    if not artifact.is_file() or artifact.stat().st_size == 0:
        raise ValueError(f"Artifact is missing or empty: {artifact}")
    digest = hashlib.sha256()
    with artifact.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": str(artifact),
        "bytes": artifact.stat().st_size,
        "sha256": digest.hexdigest(),
        "format": artifact.suffix.lstrip(".").lower(),
    }


def write_result_json(path: str | Path, payload: Dict[str, Any]) -> None:
    candidate = Path(path)
    if candidate.is_symlink():
        raise ValueError(f"Result path must not be a symlink: {candidate}")
    target = candidate.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
