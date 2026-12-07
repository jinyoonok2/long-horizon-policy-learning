#!/usr/bin/env bash
#SBATCH --job-name=planner-stage
#SBATCH --account=xna8aw_base
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail
: "${NAV_OPEN_CAMPAIGN:?Set the frozen campaign directory}"
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
export PYTHONPATH="$NAV_OPEN_CAMPAIGN/source:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces"
cd "$NAV_OPEN_CAMPAIGN/source"
exec "$PART_PYTHON" -u -m navigation_opening.campaign finalize --campaign "$NAV_OPEN_CAMPAIGN" --submit
