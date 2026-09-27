#!/bin/bash
# Quick setup script for Nucleotide Transformer MCP
# DNA sequence analysis using Nucleotide Transformer deep learning models

set -e
cd "$(dirname "$0")"

echo "Setting up Nucleotide Transformer MCP..."

# Create conda/mamba environment with Python 3.10
(command -v mamba >/dev/null 2>&1 && mamba create -p ./env python=3.10 pip -y) || \
(command -v conda >/dev/null 2>&1 && conda create -p ./env python=3.10 pip -y) || \
(echo "Warning: Neither mamba nor conda found, creating venv instead" && python3 -m venv ./env)

# Install Python dependencies
./env/bin/pip install fastmcp loguru click pandas numpy tqdm

# Install deep learning dependencies
./env/bin/pip install "jax>=0.3.25" "jaxlib>=0.3.25" "dm-haiku>=0.0.9" \
    "transformers>=4.52.4" "torch>=2.7.1" "einops>=0.8.1" \
    "matplotlib>=3.5.0" "seaborn>=0.11.0" "pyfaidx>=0.7.0"

# Install nucleotide-transformer package
if [ -d repo/nucleotide-transformer ]; then
    cd repo/nucleotide-transformer && ../../env/bin/pip install -e . && cd ../..
fi

echo "Setup complete for Nucleotide Transformer MCP!"
echo "To activate: conda activate ./env"
