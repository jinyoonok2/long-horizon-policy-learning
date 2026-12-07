#!/usr/bin/env bash
#SBATCH --job-name=nav-replay-pilot
#SBATCH --account=xna8aw_base
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|a100_40gb|a100_80gb|h100_94gb
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
set -euo pipefail
: "${NAV_REPLAY_RUN:?Set the frozen ten-case replay pilot directory}"
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
module load cuda/12.8.1 gcc/12.4.0
export PYTHONPATH="$NAV_REPLAY_RUN/source:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces"
unset LIBGL_ALWAYS_SOFTWARE __EGL_VENDOR_LIBRARY_FILENAMES
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
cd "$NAV_REPLAY_RUN/source"
exec "$PART_PYTHON" -u -m navigation_opening.sequences.pilot worker \
  --run "$NAV_REPLAY_RUN" --index "${NAV_REPLAY_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"
