#!/usr/bin/env bash
#SBATCH --job-name=nav-open-data
#SBATCH --account=xna8aw_base
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|a100_40gb|a100_80gb|h100_94gb
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${NAV_OPEN_COLLECTION:?Set the frozen collection directory}"
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
module load cuda/12.8.1 gcc/12.4.0
export PYTHONPATH="$NAV_OPEN_COLLECTION/source:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces"
export PYTHONUNBUFFERED=1
unset LIBGL_ALWAYS_SOFTWARE __EGL_VENDOR_LIBRARY_FILENAMES
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
cd "$NAV_OPEN_COLLECTION/source"
exec "$PART_PYTHON" -u -m navigation_opening.collect worker \
  --run "$NAV_OPEN_COLLECTION" --index "${NAV_OPEN_CASE_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"
