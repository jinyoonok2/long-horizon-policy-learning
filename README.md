# Long-horizon policy learning

*Formerly part-aware policy learning.* RB-Y1 long-horizon household tasks
(navigate, open, pick and their chains) in MolmoSpaces houses, with a learned
supervisor over replaceable skill executors. Two versions share this repository
and the project store:

| Version | Scope | Code | Data | Status |
| --- | --- | --- | --- | --- |
| **Baseline** (this branch) | Multitask long-horizon chains; models use only realistic information; baseline for Yan's paper | Branch `baseline`, checkout `workspaces/baseline` | `baseline/` space in the project store | Dataset v1 frozen; pointing, NavDP and supervisor trained and connected; closed-loop evaluation next |
| **Course** (CS 6501) | Navigate → open door (→ traverse → pick), Qwen3.5-4B supervisor, oracle-assisted | Tag `course-final` on branch `long-horizon-framework` (no local checkout) | Store `datasets/`, `artifacts/`, `models/` (read-only now) | Completed December 4, 2026 |

Start here:

- [PROJECT_PLAN.md](PROJECT_PLAN.md): Part 1 baseline goal, data plan, planned
  system, evaluation and decisions; Part 2 course summary and pointers.
- [DATASET.md](DATASET.md): Part 1 information policy (what is realistic, what is
  privileged) and planned data; Part 2 course data guide.
- [AGENTS.md](AGENTS.md): working rules for both versions.

```bash
cd /u/xna8aw/workspace/long-horizon-policy-learning
source env.sh          # exports PART_BASELINE_ROOT
```

The workspace path is a link to
`/bigtemp/xna8aw/long-horizon-policy-learning/workspaces/baseline`. While `/bigtemp` is
read-only (since December 20, 2026) the working copy is
`/p/liverobotics/xna8aw/long-horizon-policy-learning/workspaces/baseline`: use
`source env_lab.sh` there (new outputs go to the lab folder; environments, public
weights and simulator assets are still read from `/bigtemp`). The course
version has no local checkout; check out tag `course-final` to run it. Large data,
models, environments and caches stay in the project store
`/bigtemp/xna8aw/long-horizon-policy-learning` and are shared by both versions.
The old store path `/bigtemp/xna8aw/part-aware-policy-learning` is kept as a link,
because the environments and older run records contain it. `MolmoBot/` and `molmospaces/` are pinned dependencies (forks, branch
`rby1-compatible`). `LRL_project/` is a sub-repository of this project: the Live
Robotics Lab work on fine-tuning MolmoBot for RB-Y1 navigation and door opening
(submodule, branch `main`; its own nested submodules are not needed here).
`git submodule update --init` fetches all three. Frozen run snapshots and
model/source documentation under linked storage are reproducibility records, not
additional plans. Keep work separate from Part2Action.
