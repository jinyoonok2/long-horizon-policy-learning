#!/usr/bin/env bash
#SBATCH --job-name=planner-geometry
#SBATCH --account=xna8aw_base
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
set -euo pipefail
: "${NAV_OPEN_CAMPAIGN:?Set the frozen campaign directory}"
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
export PYTHONPATH="$NAV_OPEN_CAMPAIGN/source:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export MPLCONFIGDIR="${TMPDIR:-/tmp}/planner_mpl_${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/planner_xdg_${SLURM_JOB_ID}"
cd "$NAV_OPEN_CAMPAIGN/source"
exec "$PART_PYTHON" -u -m navigation_opening.campaign prepare-group \
  --campaign "$NAV_OPEN_CAMPAIGN" --index "${NAV_OPEN_GROUP_INDEX:-${SLURM_ARRAY_TASK_ID:?}}"
