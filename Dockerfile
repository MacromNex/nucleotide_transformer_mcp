FROM condaforge/miniforge3:24.11.3-2

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# Single env (/app/env): MCP server + JAX/Haiku model stack.
# CPU JAX, matching the working local env (jaxlib without a CUDA plugin); no GPU needed.
RUN mamba create -y -p /app/env python=3.10 pip && mamba clean -afy
RUN /app/env/bin/pip install --no-cache-dir \
      fastmcp==2.14.1 "mcp<2" pydantic-settings loguru \
      jax==0.6.2 jaxlib==0.6.2 dm-haiku==0.0.16 jmp joblib regex typing_extensions \
      huggingface-hub==0.36.0 "numpy==1.26.4" matplotlib==3.10.8

# nucleotide_transformer package at the pinned commit. Installed with --no-deps: its
# install_requires pulls torch/scanpy/flax/etc. that the MCP code paths never import.
ARG NT_COMMIT=387dcc8b89f3cba99ba3d60e82c70408d1a1e69f
RUN for i in 1 2 3; do git clone https://github.com/instadeepai/nucleotide-transformer /tmp/nt && break || sleep 5; done \
    && git -C /tmp/nt checkout ${NT_COMMIT} \
    && /app/env/bin/pip install --no-cache-dir --no-deps /tmp/nt \
    && rm -rf /tmp/nt

# Bake the default (50M) and 100M v2 checkpoints into the cache that
# nucleotide_transformer.pretrained reads ($XDG_CACHE_HOME/nucleotide_transformer/<model>).
# Other models download lazily from Hugging Face into the same (writable) cache.
# The job manager requires the cache to live under /data1024/macromnex (src/jobs/manager.py
# DATA_ROOT, not configurable), so the image uses its default cache path.
ENV XDG_CACHE_HOME=/data1024/macromnex/cache/nucleotide_transformer_mcp/hf
RUN /app/env/bin/python -c "from huggingface_hub import hf_hub_download as d; \
[d(repo_id='InstaDeepAI/nucleotide-transformer-v2-'+r, filename='jax_model/'+f, cache_dir='/data1024/macromnex/cache/nucleotide_transformer_mcp/hf/nucleotide_transformer/'+m) \
 for m, r in [('50M_multi_species_v2','50m-multi-species'),('100M_multi_species_v2','100m-multi-species')] \
 for f in ('hyperparams.json','pytree_ckpt.joblib')]" \
    && cd /data1024/macromnex/cache/nucleotide_transformer_mcp/hf/nucleotide_transformer \
    && echo "3015d19197e0d8e4dcddc03bd819e71491cdeca604ec69633cdb9e662566791f  50M_multi_species_v2/models--InstaDeepAI--nucleotide-transformer-v2-50m-multi-species/blobs/3015d19197e0d8e4dcddc03bd819e71491cdeca604ec69633cdb9e662566791f" | sha256sum -c - \
    && echo "52174442aff5ec4127b790c3ef1c5537f2e297fb33fd7d7fe21159baececa539  100M_multi_species_v2/models--InstaDeepAI--nucleotide-transformer-v2-100m-multi-species/blobs/52174442aff5ec4127b790c3ef1c5537f2e297fb33fd7d7fe21159baececa539" | sha256sum -c - \
    && chmod -R a+rwX /data1024

COPY --chmod=a+rX src/ ./src/
COPY --chmod=a+rX scripts/ ./scripts/
COPY --chmod=a+rX configs/ ./configs/
COPY --chmod=a+rX examples/ ./examples/

RUN mkdir -p /app/jobs /app/results /app/tmp \
    && chmod a+rwx /app/jobs /app/results /app/tmp

ENV HOME=/tmp \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NT_MCP_JOBS_DIR=/app/jobs \
    NT_MCP_DEVICE=cpu \
    NT_MCP_ALLOWED_OUTPUT_ROOTS=/ \
    JAX_PLATFORMS=cpu \
    PATH=/app/env/bin:$PATH
ENTRYPOINT []
CMD ["/app/env/bin/python", "src/server.py"]
