#!/usr/bin/env bash
set -euo pipefail
model_dir=${VLM_MODEL_DIR:-/home/orne_beta/ishiguro_ws/vlm_runtime/models}
exec "${LLAMA_SERVER:-llama-server}" \
  -m "$model_dir/Qwen3.5-2B-Q4_K_M.gguf" \
  --mmproj "$model_dir/mmproj-F16.gguf" --alias qwen35-gguf \
  --host 127.0.0.1 --port "${VLM_PORT:-18485}" -ngl 99 -c 2048 \
  --parallel 1 -b 512 -ub 512 --flash-attn off --no-warmup --jinja \
  --reasoning off --image-min-tokens 256 --image-max-tokens 512 --seed 42
