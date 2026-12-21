#!/usr/bin/env bash
# Like env.sh, for the time /bigtemp is read-only (since 2026-12-20): new data, models, caches and temporary files go to
# the lab folder; environments, public weights and simulator assets are still read from /bigtemp. Also used on pods,
# which recreate both paths. MLSPACES_ROOT may name a writable folder for simulator assets (they are fetched on demand).
lab_store=/p/liverobotics/xna8aw/long-horizon-policy-learning
lab_tmp="${TMPDIR:-/tmp}"
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh" 2>/dev/null
export PART_BASELINE_ROOT="$lab_store/baseline" TMPDIR="$lab_tmp"
export XDG_CACHE_HOME="$lab_tmp/xna8aw_cache/xdg" MPLCONFIGDIR="$lab_tmp/xna8aw_cache/matplotlib"
export HF_MODULES_CACHE="$lab_tmp/xna8aw_cache/hf_modules" PYTHONPATH="$PYTHONPATH:$PART_POLICY_ROOT/LRL_project"
export CUDA_CACHE_PATH="$lab_tmp/xna8aw_cache/cuda" NUMBA_CACHE_DIR="$lab_tmp/xna8aw_cache/numba"
export TORCH_EXTENSIONS_DIR="$lab_tmp/xna8aw_cache/torch_extensions" TRITON_CACHE_DIR="$lab_tmp/xna8aw_cache/triton"
export WANDB_DIR="$lab_tmp/xna8aw_cache/wandb" WARP_CACHE_PATH="$lab_tmp/xna8aw_cache/warp"
if [ -n "${MLSPACES_ROOT:-}" ]; then
  export MLSPACES_CACHE_DIR="$MLSPACES_ROOT/resources" MLSPACES_ASSETS_DIR="$MLSPACES_ROOT/assets"
  mkdir -p "$MLSPACES_CACHE_DIR" "$MLSPACES_ASSETS_DIR"
fi
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$WANDB_DIR"
