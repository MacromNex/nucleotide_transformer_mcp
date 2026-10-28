"""Validation helpers for scientific inputs and output locations."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List


DEFAULT_OUTPUT_ROOT = Path("/data1024/macromnex")


def approved_output_roots() -> List[Path]:
    configured = os.getenv("NT_MCP_ALLOWED_OUTPUT_ROOTS")
    if configured and configured.strip():
        roots = [
            Path(item).expanduser()
            for item in configured.split(os.pathsep)
            if item.strip()
        ]
    else:
        roots = [DEFAULT_OUTPUT_ROOT]
    unique = []
    for root in roots:
        resolved = root.resolve()
        if resolved not in unique:
            unique.append(resolved)
    return unique


def validate_sequences(
    sequences: Iterable[str],
    *,
    max_positions: int | None = None,
) -> List[str]:
    items = list(sequences)
    if not items:
        raise ValueError("No sequences provided")
    normalized = []
    for index, sequence in enumerate(items):
        if not isinstance(sequence, str) or not sequence.strip():
            raise ValueError(f"Sequence {index + 1} is empty")
        value = sequence.strip().upper()
        if any(base not in "ATCGN" for base in value):
            raise ValueError(
                f"Sequence {index + 1} contains unsupported bases"
            )
        if max_positions is not None and len(value) > max_positions * 6:
            raise ValueError(
                f"Sequence {index + 1} exceeds max_positions*6 bases"
            )
        normalized.append(value)
    return normalized


def validate_output_path(
    path: str | Path,
    *,
    allowed_root: str | Path | None = None,
    allowed_roots: Iterable[str | Path] | None = None,
) -> Path:
    if allowed_root is not None and allowed_roots is not None:
        raise ValueError("Provide allowed_root or allowed_roots, not both")
    if allowed_roots is None:
        roots = [
            Path(allowed_root).resolve()
            if allowed_root is not None
            else DEFAULT_OUTPUT_ROOT.resolve()
        ]
    else:
        roots = [Path(root).resolve() for root in allowed_roots]
    if not roots:
        raise ValueError("At least one allowed output root is required")

    target = Path(path)
    if target.is_symlink():
        raise ValueError(f"Output path must not be a symlink: {target}")
    parent = target.parent.resolve()
    if not any(parent == root or root in parent.parents for root in roots):
        rendered = ", ".join(str(root) for root in roots)
        raise ValueError(f"Output path must be inside one of: {rendered}")
    return parent / target.name


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)
