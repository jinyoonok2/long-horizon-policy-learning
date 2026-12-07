#!/usr/bin/env bash
set -euo pipefail
: "${NAV_OPEN_COLLECTION:?Set the frozen recording directory}"
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
export PYTHONPATH="$NAV_OPEN_COLLECTION/source:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces"
cd "$NAV_OPEN_COLLECTION/source"
"$PART_PYTHON" -m navigation_opening.collect report --run "$NAV_OPEN_COLLECTION"
exec "$PART_PYTHON" -m navigation_opening.planner_data --run "$NAV_OPEN_COLLECTION"
