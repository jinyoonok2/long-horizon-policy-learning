# Project plan

Updated December 4, 2026 (America/New_York). This is the current project plan
for **part-aware-policy-learning** (CS 6501 course project, "Failure-Aware VLM
Supervision for Mobile Door Opening with MolmoBot"). Data definitions and
preparation live in [DATASET.md](DATASET.md). The previous (November 24) version
is kept at `maintenance/cleanup_20261204_01/PROJECT_PLAN_before_20261204.txt`.

This plan describes the **completed course version** (tag `course-final`). The
baseline version for Yan's paper is planned on branch `baseline`
(`/u/xna8aw/workspace/part-aware-policy-learning-baseline`, PROJECT_PLAN.md Part 1).

## Goal and scope

An RB-Y1 robot navigates to a door, opens it, drives through, and picks up an
object in the next room. A fine-tuned Qwen3.5-4B supervisor chooses the skill
and decides when the task is finished or should stop; replaceable executors
produce the robot actions. The supervisor never outputs motor commands.

Course deliverables are listed in [doc/final_deliverables.md](doc/final_deliverables.md).
The demo video and the presentation are done. The 7-9 page CoRL report is due
**December 7, 2026**. All experiments are finished; no jobs or pods are running.

## Final system (`long_horizon/`)

| Component | Implementation | Notes |
| --- | --- | --- |
| Supervisor | Qwen3.5-4B + LoRA | Door task: v1 (`qwen4b_long_horizon_01`, teacher episodes) and v2 (`qwen4b_long_horizon_02`, adds DAgger corrections). Chain task: `qwen4b_chain_01`. Sees head/wrist RGB history, non-base joints and command history; no simulator success flags. |
| Navigate | Native A* or pretrained NavDP | NavDP is the public pretrained model (`models/navigation/navdp`), point-goal driven. The fine-tuned NavDP runs were not used in the final system. |
| Align | Learned handle locator (`long_horizon/alignment/`) | ResNet-18 on head RGB + depth; predicts the handle position and visibility; the robot then faces the handle from 1.2-1.5 m. Robot pose still comes from the simulator. |
| Open | Pretrained MolmoBot RB-Y1 multitask | Weights not trained here. |
| Recover | Scripted | Release, back off, arms home. The supervisor only decides when. |
| Traverse | A* grid route through the doorway (`long_horizon/chain/`) | Chain task only. |
| Pick | Pretrained MolmoBot RB-Y1 multitask (pick mode) | Chain task only. |

Open, finish, recover and stop need two consecutive votes. Every evaluation runs
each case twice: a normal start and a parking-error start (navigation ends with an
induced pose error, so the first opening attempt is likely to fail).

## Results (December 4)

All numbers below are recounted from the run records by
`artifacts/report_20261204/results/collect.py`. CSV tables, `results.json`,
charts, simulator figures and draft captions are in `artifacts/report_20261204/`
(index: `figures.json`). Intervals are Wilson 95%; paired tests are exact McNemar.

**Door task, A* navigation** (31 development houses, successes per 31 runs):

| Supervisor | Normal | Parking error |
| --- | --- | --- |
| Fixed schedule | 25 (6 false finishes) | 9 (22 false finishes) |
| Qwen3.5-4B zero-shot | 0 | 0 |
| Qwen v1 | 12 | 3 |
| Qwen v2 | 22 | 14 (7 after recovery) |

Qwen v2 beats v1 (p = 0.021 normal, p = 0.001 parking error); it is not
significantly different from the schedule (p = 0.51, p = 0.23) but cuts false
finishes after parking errors from 22 to 2.

**Door task, NavDP navigation.** With an oracle approach pose: schedule 18 / 11,
Qwen v2 15 / 12 (normal / parking error, of 31). Without any final alignment:
schedule 7 / 6, Qwen v2 4 / 2.

**Final alignment** (schedule supervisor, NavDP, 50 houses = development 31 +
calibration 19, normal + parking error = 100 runs each): none 16, oracle approach
pose 43, oracle handle facing 56, learned locator 51. Learned vs oracle handle:
discordant 10 / 15, p = 0.42. Learned vs none: 39 / 4, p = 3e-8. Locator on
development frames: visibility accuracy 0.93, median position error 6 cm
(90th percentile 18 cm).

**Chain task** (navigate → open → traverse → pick; 11 cases; schedule and Qwen
two seeds each, privileged teacher one seed; normal + parking error):

| Arm | Runs | Door opened | At pick pose | Picked | Full success | False finish | Correct final report |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (privileged) | 22 | 21 | 17 | 1 | 1 | 0 | 17 |
| Fixed schedule | 44 | 35 | 30 | 1 | 1 | 29 | 1 |
| Qwen chain LoRA | 44 | 41 | 29 | 2 | 0 | 0 | 28 |

The chain supervisor reached calibration macro F1 0.93 (base model 0.15). On 76
replayed pick segments (42 with the object lifted) it never claimed a false
finish but confirmed only 1 of 42 real lifts; it prefers to stop.

**Pick is the bottleneck, and the cause is not found.** Pick-only success with
the same policy and budget: released training starts 17/30, official benchmark
(held-out houses) 15/40, chain targets v3 2/36, v6 6/40, v7 (data-generation
target rules) 7/36. Swapping start poses and cameras between benchmark and chain
cases gave 15/40 and 9/40, so neither the target rule nor the robot start explains
the gap. Single episodes flip with small start changes (16 of 40). Untested
hypotheses: the data generator's planner-success filter, and scene/object
differences.

## Earlier findings (November, historical)

| Experiment | Result | Interpretation |
| --- | --- | --- |
| Retired PAP pose correction | On 189 matched pairs, opening/retained-grasp opening changed from 153/189 and 52/189 to 146/189 and 31/189. In a separate 179-case expert-pose comparison, retained-grasp opening was 55/179 baseline versus 41/179 with recorded expert poses. | Neither predicted nor supplied expert poses fixed execution. Pose guidance was retired. |
| PAP navigation + recorded opening replay | 270 successes from 400 attempts; 30-frame contact criterion passed in 251/270 originals but 135/270 replays. | Re-execution degraded contact continuity; motivated live MolmoBot instead of replay. |
| Qwen v1 (9B, hierarchy v1) offline phase recognition | Accuracy 85/141 → 105/141; opening recall 60/64 → 36/64. | Offline recognition is not task success. |

Evidence: [v1 rollout summary](artifacts/recordings/navigation_opening/phase_rollouts_20261122_03/summary.json),
[original contact audit](artifacts/diagnostics/navigation_opening/grasp_audit_original270_20261122_01/summary.json),
[replay contact audit](artifacts/diagnostics/navigation_opening/grasp_audit_success270_20261122_01/summary.json),
[artifact catalog](artifacts/catalog.json).

## Next work

1. Write the CoRL report from `artifacts/report_20261204/` (due December 7).
2. Limitations to state: the locator uses the simulator robot pose; NavDP is not
   fine-tuned; pick success on chain targets stays low and unexplained; the chain
   supervisor rarely confirms a real pick.
3. Storage cleanup of December 4 is done: about 226 GB of unused data removed
   (`maintenance/cleanup_20261204_01` and `_02`; each has `receipt.json` and a
   deleted-item list). Removed: the v3 data and DAgger round 2 episodes, raw
   MolmoBot door/pick-and-place downloads, Qwen3.5-9B, legacy v2/v1 images and
   rollouts, intermediate Qwen/NavDP checkpoints, smoke/aborted runs and media of
   the unreported no-handoff arms. The report numbers were recounted afterwards
   and did not change.

## Code, environment and working rules

| Location | Purpose |
| --- | --- |
| `long_horizon/` | Final framework: runtime, skills, supervisor, dataset, evaluation, Slurm. |
| `long_horizon/chain/` | Chain task cases (`cases.py`), pick segments, traverse. |
| `long_horizon/alignment/` | Handle-locator data, training and the align skill. |
| `tools/demo_video/` | Scene export and third-person replays of recorded states (video and report figures). |
| `navigation_opening/` | Older v1/v2 hierarchy, NavDP training and sequence code. `long_horizon` still imports `navigation_opening.sequences`. |
| `legacy/` | Symlinked view of older code, data and artifacts. |
| `data/`, `artifacts/`, `maintenance/` | Links into the project store; JSON receipts and run evidence. |

```bash
cd /u/xna8aw/workspace/part-aware-policy-learning
source env.sh
"$PART_PYTHON" artifacts/report_20261204/results/collect.py   # recount every report number
"$PART_PYTHON" artifacts/report_20261204/charts/make_charts.py
```

Rendering on CPU nodes uses `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl` with the Mesa
EGL vendor file. Keep separate environments under
`/bigtemp/xna8aw/part-aware-policy-learning/envs/` (`mlspaces`, `planner-vlm-20261121`,
`navdp-20261124`).

The original workspace path is a symlink to the store's `workspaces/active/`.
Source `env.sh` so caches and outputs stay off the home quota. Do not modify
shared LRL data, other projects, live checkpoints or frozen `source/` snapshots.
The latter may contain Markdown required by recorded source hashes; they are
historical evidence, not additional project plans. Current documentation belongs
in this file and `DATASET.md`; per-run evidence belongs in JSON/JSONL/CSV.
