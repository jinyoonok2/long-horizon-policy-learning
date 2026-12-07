#!/usr/bin/env bash
# Source this file from any directory to use the isolated project environment.
export PART_POLICY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PART_POLICY_STORE=/bigtemp/xna8aw/long-horizon-policy-learning
export PART_ARTIFACTS_ROOT="$PART_POLICY_STORE/artifacts"
# Baseline version: all new data, models and evaluations go here (course-version data is read-only input).
export PART_BASELINE_ROOT="$PART_POLICY_STORE/baseline"
export PART_PYTHON="$PART_POLICY_STORE/envs/mlspaces/bin/python"
export PYTHONPATH="$PART_POLICY_ROOT:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME="$PART_POLICY_STORE/cache/huggingface" TORCH_HOME="$PART_POLICY_STORE/cache/torch"
export XDG_CACHE_HOME="$PART_POLICY_STORE/cache/xdg" MPLCONFIGDIR="$PART_POLICY_STORE/cache/matplotlib"
export MLSPACES_CACHE_DIR="$PART_POLICY_STORE/cache/molmo-spaces-resources"
export MLSPACES_ASSETS_DIR="$PART_POLICY_STORE/cache/molmospaces/assets"
export HF_HUB_OFFLINE=1 WANDB_MODE=offline
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl JAX_PLATFORMS=cpu

# Keep this project's generated caches, temporary files and logs off the home quota.
export PIP_CACHE_DIR="$PART_POLICY_STORE/cache/pip"
export UV_CACHE_DIR="$PART_POLICY_STORE/cache/uv"
export CONDA_PKGS_DIRS="$PART_POLICY_STORE/cache/conda/pkgs"
export CUDA_CACHE_PATH="$PART_POLICY_STORE/cache/cuda"
export TORCH_EXTENSIONS_DIR="$PART_POLICY_STORE/cache/torch_extensions"
export TRITON_CACHE_DIR="$PART_POLICY_STORE/cache/triton"
export NUMBA_CACHE_DIR="$PART_POLICY_STORE/cache/numba"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export TMPDIR="$PART_POLICY_STORE/cache/tmp"
export WANDB_DIR="$PART_ARTIFACTS_ROOT/logs/wandb"
export WANDB_CACHE_DIR="$PART_POLICY_STORE/cache/wandb"
export WANDB_CONFIG_DIR="$PART_POLICY_STORE/cache/wandb_config"
mkdir -p "$TMPDIR" "$WANDB_DIR"
