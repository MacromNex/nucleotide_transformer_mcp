"""Configuration loading and validation for model scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


DEFAULT_SEQUENCES = [
    "ATTCCGAAATCGCTGACCGATCGTACGAAA",
    "ATTTCTCTCTCTCTCTGAGATCGATCGATCGATATCTCTCGAGCTAGC",
]


def _first(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def normalize_config(raw: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Map the documented nested config schema to runtime options."""
    if not raw:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("config must be a JSON object")

    normalized: Dict[str, Any] = {}
    model = raw.get("model")
    if isinstance(model, str):
        normalized["model"] = model
    elif isinstance(model, Mapping):
        name = _first(model, "name", "default_name")
        if name is not None:
            normalized["model"] = name

    embedding = raw.get("embedding") or {}
    attention = raw.get("attention") or {}
    prediction = raw.get("prediction") or {}
    sequences = raw.get("sequences") or {}
    visualization = raw.get("visualization") or {}

    for aliases, target in (
        (("layer", embedding.get("layer"), attention.get("layer")), "layer"),
        (
            (
                "max_positions",
                embedding.get("max_positions"),
                attention.get("max_positions"),
                prediction.get("max_positions"),
                sequences.get("max_positions"),
            ),
            "max_positions",
        ),
        (("head", attention.get("head")), "head"),
        (("top_k", prediction.get("top_k")), "top_k"),
        (("dpi", visualization.get("dpi")), "dpi"),
    ):
        for value in aliases[1:]:
            if value is not None:
                normalized[target] = value
                break

    default_sequences = _first(sequences, "default", "default_test")
    if default_sequences is not None:
        normalized["default_sequences"] = default_sequences

    for key, value in raw.items():
        if key.startswith("_") or key in {
            "model",
            "embedding",
            "attention",
            "prediction",
            "sequences",
            "visualization",
        }:
            continue
        if not isinstance(value, Mapping):
            normalized[key] = value
    return normalized


def load_json_config(path: str | Path) -> Dict[str, Any]:
    target = Path(path)
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON config {target}: {error}") from error
    return normalize_config(raw)


def validate_runtime_config(
    config: Mapping[str, Any],
    *,
    default_sequences=tuple(DEFAULT_SEQUENCES),
    require_layer: bool = False,
    require_head: bool = False,
    require_top_k: bool = False,
) -> Dict[str, Any]:
    validated = dict(config)
    model = validated.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("config.model must be a non-empty string")

    for key in ("layer", "head", "top_k", "dpi"):
        if key in validated:
            if isinstance(validated[key], bool) or not isinstance(
                validated[key], int
            ):
                raise ValueError(f"config.{key} must be an integer")
    for key in ("layer", "head", "top_k", "dpi", "max_positions"):
        if key in validated and validated[key] <= 0:
            raise ValueError(f"config.{key} must be positive")

    if require_layer and "layer" not in validated:
        raise ValueError("config.layer is required")
    if require_head and "head" not in validated:
        raise ValueError("config.head is required")
    if require_top_k and "top_k" not in validated:
        raise ValueError("config.top_k is required")

    sequences = validated.get("default_sequences")
    if sequences is None:
        sequences = list(default_sequences)
    if not isinstance(sequences, list) or not sequences or any(
        not isinstance(item, str) or not item.strip() for item in sequences
    ):
        raise ValueError("config.default_sequences must be non-empty strings")
    validated["default_sequences"] = sequences
    return validated
