"""Compare every raw JAX attention head with the PyTorch oracle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer


SEQUENCE = "ATTCCGAAATCGCTGACCGATCGTACGAAA"
MODEL_ID = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
REVISION = "81b29e5786726d891dbf929404ef20adca5b36f1"


def metric(left, right) -> dict:
    a = np.asarray(left, dtype=np.float64).ravel()
    b = np.asarray(right, dtype=np.float64).ravel()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return {
        "cosine": float(np.dot(a, b) / denominator) if denominator else 0.0,
        "max_abs_error": float(np.max(np.abs(a - b))),
        "mean_abs_error": float(np.mean(np.abs(a - b))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jax-attention", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-positions", type=int, default=32)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        local_files_only=True,
    )
    model = AutoModelForMaskedLM.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.float32,
    )
    model.eval()
    encoded = tokenizer(
        [SEQUENCE],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=args.max_positions,
    )
    with torch.inference_mode():
        outputs = model(
            encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            output_attentions=True,
        )

    jax_attention = np.load(args.jax_attention, allow_pickle=False)
    if jax_attention.ndim == 5 and jax_attention.shape[1] == 1:
        jax_attention = jax_attention[:, 0]
    expected = (12, 16, 32, 32)
    if jax_attention.shape != expected:
        raise ValueError(f"Unexpected JAX shape: {jax_attention.shape}")

    content = slice(1, 6)
    rows = []
    for layer in range(12):
        torch_attention = outputs.attentions[layer][0].cpu().numpy()
        for head in range(16):
            content_metrics = metric(
                jax_attention[layer, head, content, content],
                torch_attention[head, content, content],
            )
            rows.append(
                {
                    "layer": layer + 1,
                    "head": head,
                    "content": content_metrics,
                    "full": metric(
                        jax_attention[layer, head],
                        torch_attention[head],
                    ),
                    "passed": bool(
                        content_metrics["cosine"] >= 0.999
                        and content_metrics["max_abs_error"] <= 1e-3
                    ),
                }
            )

    result = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "sequence": SEQUENCE,
        "max_positions": args.max_positions,
        "jax_shape": list(jax_attention.shape),
        "cells": len(rows),
        "passed": sum(row["passed"] for row in rows),
        "failed": sum(not row["passed"] for row in rows),
        "min_cosine": min(row["content"]["cosine"] for row in rows),
        "max_abs_error": max(
            row["content"]["max_abs_error"] for row in rows
        ),
        "rows": rows,
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
