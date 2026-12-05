#!/bin/bash
# Spike setup: two venvs (Python 3.12), model downloads. Hard stop below 3 GiB free (decision G).
set -euo pipefail
cd "$(dirname "$0")"
guard() { free=$(df -g ~ | tail -1 | awk '{print $4}'); echo "free_gib=$free"; [ "$free" -ge 3 ] || { echo "ABORT: <3 GiB free"; exit 2; }; }
guard
uv venv .venv-needle --python 3.12 -q
uv pip install --python .venv-needle/bin/python -q "cactus-needle[train]==3.0.6" huggingface_hub
guard
uv venv .venv-mlx --python 3.12 -q
uv pip install --python .venv-mlx/bin/python -q mlx-lm huggingface_hub
guard
.venv-mlx/bin/hf download mlx-community/Qwen3-1.7B-4bit --local-dir models/qwen3-1.7b-4bit
guard
.venv-needle/bin/hf download Cactus-Compute/needle3 --local-dir models/needle3 --force-download
guard
{ echo "# versions"; .venv-needle/bin/python -V; uv pip list --python .venv-needle/bin/python 2>/dev/null | grep -i -E "cactus|jax|needle"; .venv-mlx/bin/python -V; uv pip list --python .venv-mlx/bin/python 2>/dev/null | grep -i -E "^mlx"; } > results/versions.txt
du -sh models/*
echo SETUP_OK
