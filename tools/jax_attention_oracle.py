"""Export all raw JAX attention heads for oracle comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from nucleotide_transformer.model import NucleotideTransformer
from nucleotide_transformer.pretrained import get_pretrained_model


SEQUENCE = "ATTCCGAAATCGCTGACCGATCGTACGAAA"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--max-positions", type=int, default=32)
    args = parser.parse_args()

    parameters, forward_fn, tokenizer, config = get_pretrained_model(
        model_name="50M_multi_species_v2",
        embeddings_layers_to_save=(),
        attention_maps_to_save=(),
        max_positions=args.max_positions,
    )
    captured = {}
    original = NucleotideTransformer.apply_attention_blocks

    def capture_all_heads(self, x, outs, attention_mask=None):
        for layer_index in range(self._config.num_layers):
            layer = self._attention_block(layer_index)
            output = layer(
                x=x,
                attention_mask=attention_mask,
                attention_weight_bias=None,
            )
            x = output["embeddings"]
            captured[layer_index + 1] = np.asarray(
                jax.device_get(output["attention_weights"])
            )
        return x, outs

    NucleotideTransformer.apply_attention_blocks = capture_all_heads
    try:
        forward = hk.transform(forward_fn)
        batch = tokenizer.batch_tokenize([SEQUENCE])
        tokens = jnp.asarray([entry[1] for entry in batch], dtype=jnp.int32)
        forward.apply(parameters, jax.random.PRNGKey(0), tokens)
    finally:
        NucleotideTransformer.apply_attention_blocks = original

    attention = np.stack(
        [captured[layer] for layer in range(1, config.num_layers + 1)],
        axis=0,
    )
    np.save(args.output, attention)
    metadata = {
        "sequence": SEQUENCE,
        "shape": list(attention.shape),
        "finite": bool(np.isfinite(attention).all()),
        "nonnegative": bool((attention >= 0).all()),
        "row_sum_max_abs_error": float(
            np.max(np.abs(attention.sum(axis=-1) - 1))
        ),
        "attention_heads": config.attention_heads,
    }
    Path(args.metadata).write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
