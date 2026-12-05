# Long-horizon policy learning

*Formerly part-aware policy learning.* RB-Y1 long-horizon household tasks
(navigate, open, pick and their chains) in MolmoSpaces houses, with a learned
supervisor over replaceable skill executors. Two versions share this repository
and the project store:

| Version | Scope | Code | Data | Status |
| --- | --- | --- | --- | --- |
| **Baseline** (this branch) | Multitask long-horizon chains; models use only realistic information; baseline for Yan's paper | Branch `baseline`, checkout `workspaces/baseline` | `baseline/` space in the project store | Design stage |
| **Course** (CS 6501) | Navigate → open door (→ traverse → pick), Qwen3.5-4B supervisor, oracle-assisted | Tag `course-final` on branch `long-horizon-framework`, checkout `workspaces/active` | Store `datasets/`, `artifacts/`, `models/` (read-only now) | Completed December 4, 2026 |

Start here:

- [PROJECT_PLAN.md](PROJECT_PLAN.md): Part 1 baseline goal, data plan, planned
  system, evaluation and decisions; Part 2 course summary and pointers.
- [DATASET.md](DATASET.md): Part 1 information policy (what is realistic, what is
  privileged) and planned data; Part 2 course data guide.
- [AGENTS.md](AGENTS.md): working rules for both versions.

```bash
# baseline version
cd /u/xna8aw/workspace/part-aware-policy-learning-baseline
source env.sh          # exports PART_BASELINE_ROOT

# course version (unchanged)
cd /u/xna8aw/workspace/part-aware-policy-learning
source env.sh
```

Both workspace paths are links into `/bigtemp/xna8aw/part-aware-policy-learning/workspaces/`;
local folders and the project store keep the old name. Large data, models,
environments and caches stay in that project store and are shared by both
versions. `MolmoBot/` and `molmospaces/` are pinned dependencies (forks, branch
`rby1-compatible`). `LRL_project/` is a sub-repository of this project: the Live
Robotics Lab work on fine-tuning MolmoBot for RB-Y1 navigation and door opening
(submodule, branch `main`; its own nested submodules are not needed here).
`git submodule update --init` fetches all three. Frozen run snapshots and
model/source documentation under linked storage are reproducibility records, not
additional plans. Keep work separate from Part2Action.
