#!/bin/bash
# Quick setup script for Nucleotide Transformer MCP
# DNA sequence analysis using Nucleotide Transformer deep learning models

set -e
cd "$(dirname "$0")"

echo "Setting up Nucleotide Transformer MCP..."

# Create a Python 3.10 environment when one does not exist.
if [ ! -x ./env/bin/python ]; then
    (command -v mamba >/dev/null 2>&1 && mamba create -p ./env python=3.10 pip -y) || \
    (command -v conda >/dev/null 2>&1 && conda create -p ./env python=3.10 pip -y) || \
    python3 -m venv ./env
fi

./env/bin/pip install --upgrade pip
./env/bin/pip install \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.lock.txt
./env/bin/pip install --no-deps -r requirements-upstream.txt
./env/bin/python -c "from src.server import mcp; assert len(mcp.get_tools()) == 14"

echo "Setup complete for Nucleotide Transformer MCP!"
echo "To activate: source ./env/bin/activate"
