# Project plan

Updated December 5, 2026 (America/New_York), branch `baseline`. Project name:
long-horizon policy learning (formerly part-aware policy learning); the LRL
repository is included as the `LRL_project/` sub-repository. This repository
holds two versions of the project:

- **Part 1, baseline version (active):** a more complete long-horizon system to be
  used as a baseline in Yan's paper. Design stage; nothing is built yet.
- **Part 2, course version (completed):** the CS 6501 project, frozen at tag
  `course-final`. Summary and pointers at the end of this file.

Data definitions, including the information policy, live in [DATASET.md](DATASET.md).

---

# Part 1. Baseline version (active)

## Goal

An RB-Y1 robot carries out multitask long-horizon household tasks in MolmoSpaces
houses, for example navigate → open a door → navigate → pick, using **only
information a real home robot would have**. The system must be reproducible by
others, because it will serve as a baseline in another paper.

## What changes from the course version

| Topic | Course version | Baseline version |
| --- | --- | --- |
| Information at inference | Simulator map and exact robot pose, approach poses computed from the simulator, handle points from simulator masks, push/pull from door geometry | Only realistic information (DATASET.md, Part 1). Simulator truth is used for expert demonstrations, labels and scoring only |
| Data | Several sources stitched together (LRL601, PAP replays, MolmoBot demos, our runtime recordings, self-made chain targets) | One source (MolmoSpaces data-generation pipeline), one format, long-horizon chains generated in one continuous simulation |
| Tasks | Door task; one door → traverse → pick chain | Several chain templates (below) |
| Supervisor | Qwen3.5-4B LoRA choosing one of a few commands every five actions | Larger VLM with structured outputs (plan, subtask status, failure reason, next skill and its target) |
| Final approach | ResNet-18 regression plus simulator pose | Learned visual approach policy, merged into navigation |
| Navigation | A* on the simulator map, or NavDP with simulator goals | Setup map with noisy localization, perceived goals, NavDP as local policy |
| Opening / picking | Pretrained MolmoBot | Pretrained MolmoBot, unchanged; its handle point and push/pull now come from our own perception |

## Information policy (summary)

A model input is **realistic** if a real home robot could hear it from the user,
measure it with its own sensors, or have built it itself during setup:
language instruction, RGB-D and wrist cameras, joints, gripper, wheel odometry,
IMU, a setup map with room names, and the robot's own estimates (noisy pose,
target points, push/pull, success). Everything only the simulator knows is
**privileged**. Realistic information is the model input in both training and
inference; privileged information is used only by the data-generating expert,
as training labels, and for scoring. Full definition: DATASET.md, Part 1.

## Data plan

- **Single source:** the MolmoSpaces data-generation pipeline
  (`molmospaces/molmo_spaces/data_generation`), the same pipeline that produced
  MolmoBot-Data. It has RB-Y1 experts for door opening (cuRobo), general opening,
  pick, pick-and-place, and A* navigation to objects. Manipulation stages then start
  under the same conditions as MolmoBot's training data.
- **Native chain generation (to build):** the pipeline has no sequential task
  (`MultiTask` means "any one subtask succeeds"). Needed: a sequential task with
  per-step stage labels and per-stage success, a chain sampler that picks feasible
  chains and approach poses with the existing samplers' rules, and a chain expert
  that hands over between the existing experts in one simulation. Episodes are
  produced by the existing house-parallel runner.
- **Chain templates:** navigate → pick; navigate → open door → navigate → pick
  (main); navigate → open drawer/cabinet → pick; navigate → pick → navigate →
  place; chains through two doors.
- **Data types (same source, same format):** (1) expert chain demonstrations,
  the bulk, thousands or more; (2) perturbed chains with expert recovery
  (parking errors, slips); (3) on-policy corrections (DAgger) from the learned system.
- **Format:** one episode format for all types, fixed after the generator smoke
  test. Every episode stores model inputs and privileged truth in separate files.
- **Storage:** `$PART_BASELINE_ROOT` (`baseline/` in the project store).

## Planned system

| Component | Inputs (training and inference) | Trained from |
| --- | --- | --- |
| Onboard state | Odometry, IMU, setup map, depth | Not learned: noisy localization in the setup map, local obstacle map from depth |
| Supervisor (9B-class VLM, first candidate Qwen3.5-9B) | Instruction, head/wrist image history, joints, own decision history, map view | Stage, subtask success/failure and failure-reason labels from privileged truth |
| Pointing (may be part of the supervisor) | Head image, target description | Target points projected from privileged object/handle positions |
| Navigation + approach | RGB-D, noisy pose, setup map, perceived target | Distillation of the privileged expert (A* and approach poses), then DAgger |
| Open / pick | MolmoBot's native inputs; handle point and push/pull from our pointing/supervisor | Not trained (pretrained MolmoBot) |
| Recover | Depth-based free space | Scripted |

## Evaluation

Training chains come only from the `procthor-10k` train split; evaluation uses 100
houses of the val split (decision 6). Report
full-chain success, per-stage success, false finish, missed finish and correct
final report. Main setting **R** uses only realistic information. Diagnostic
levels add privileged information one step at a time: **O1** exact pose; **O2**
O1 + simulator target points and push/pull (MolmoBot benchmark conditions);
**O3** O2 + exact approach poses (close to the course version).

## Decisions (December 5, 2026)

1. **Setup map:** built from the simulator's static structure (walls, fixed
   furniture, doorways), movable objects removed, door state unknown, then degraded
   with noise and missing cells to the level of a real SLAM map. A map from the
   robot's own exploration run is a later extension.
2. **Map semantics:** room names only. Furniture names in the map are a diagnostic only.
3. **Noise:** base levels from published indoor SLAM and wheel-odometry accuracy
   (values to be looked up and recorded in DATASET.md). Results at none / base / 2x base.
4. **Instructions:** may name the room and the furniture ("the mug on the kitchen
   counter"). Instructions without any location are a separate, harder setting.
5. **Supervisor:** 9B-class VLM trained on school GPUs. First candidate Qwen3.5-9B;
   its local weights were deleted on December 4 and must be downloaded again
   (revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, about 19 GB).
6. **First chain template and size:** navigate → open door → navigate → pick.
   Pilot: 20 train houses, 2 chains each, to measure chain feasibility, expert
   success per stage, and time and disk per chain. Phase-1 target, confirmed after
   the pilot: 3,000 successful expert chains from about 1,500 `procthor-10k` train
   houses (at most 2 per house) plus 1,000 perturbed chains with expert recovery.
   Evaluation: 100 `procthor-10k` val houses, each with a normal and a perturbed
   start (200 runs). Other templates and more chains (phase 2) follow if a
   1,000- vs 3,000-chain comparison (same initialization, same epochs) shows the
   models still improving.
   Reasons: the template uses all three skills, includes the hardest hand-over
   (door opening) and matches the course chain, so results stay comparable. The
   size is close to MolmoBot's door training data (5,173 trajectories, 982 houses)
   and more than 10x the course chain data (228 episodes: 166 teacher + 62 offset
   in `datasets/long_horizon/chain_01`). At most 2 chains per house because the
   learned navigation and supervisor must generalize to new layouts. Perturbed
   chains are 25% because recovery data (DAgger) was what lifted the course
   supervisor (v1 12 / 3 → v2 22 / 14). With 100 runs per start condition the
   95% Wilson interval at 50% success is about ±10 points (±7 over all 200 runs),
   against about ±17 for the course's 31 houses.

7. **Head depth:** record an added D455-like head depth camera (58° vertical field of
   view) beside MolmoBot's head GoPro, as allowed by the information policy (class B).
   MolmoBot's inputs stay unchanged.

8. **Template mix (December 8, amends 6):** the target is a few thousand successful
   chains in total, over several templates; one template is not required. Wave 1
   (480 houses, door template only) gave 144 successes: 338 of 609 chains failed at
   the door, and 119 houses have no interior door with a leaf (86 are one-room
   houses). From wave 2 on, each house runs a door chain and a navigate → pick
   chain; a house without a door chain runs navigate → pick only. Door chains that
   failed only at the pick also give a navigate → open door → navigate segment
   (`chain_data/salvage.py`; 95 from wave 1). Same-task door retries are not used:
   0 of 19 door-stage failures recovered on a rerun.

## Next steps

1. Look up the noise levels (decision 3); download Qwen3.5-9B again (decision 5).
2. Smoke-test the existing single-skill generators (door, pick, navigation) on a GPU:
   runtime, success rate, output format.
3. Build the chain task, sampler and expert; run the 20-house pilot (decision 6).
4. Onboard state estimation and a test that model code reads only model inputs.
5. Generate phase 1, train components, evaluate R and O1-O3.

---

# Part 2. Course version (completed)

CS 6501 project "Failure-Aware VLM Supervision for Mobile Door Opening with
MolmoBot". Frozen at tag `course-final` (commit `e699a7a`, branch
`long-horizon-framework`); no local checkout since December 7. The full course plan is
`git show course-final:PROJECT_PLAN.md`. Report material (numbers, charts,
simulator figures) is in `artifacts/report_20261204/`; the submitted report, its
LaTeX source and the scripts behind its numbers are in `report/` on branch
`long-horizon-framework`.

The course system was **oracle-assisted**: A* used the simulator map and pose, the
final approach used simulator poses, and MolmoBot's handle point came from a
simulator mask. Main results (recounted by `artifacts/report_20261204/results/collect.py`):

| Experiment | Result |
| --- | --- |
| Door task, A* (31 houses, normal / parking error) | Schedule 25 / 9 (22 false finishes after parking errors); Qwen v1 12 / 3; Qwen v2 22 / 14 |
| Final alignment, NavDP (100 runs each) | None 16, oracle approach pose 43, oracle handle 56, learned locator 51 |
| Door → traverse → pick chain (44 runs per arm) | Qwen: 0 false finishes, 28 correct final reports, 2 picks; schedule: 29 false finishes |
| Pick-only success | Official benchmark 15/40; chain targets 6/40; target rule and start pose do not explain the gap |

Course-version data, models and evaluations in the project store are read-only
input for the baseline. The storage cleanup of December 4 is recorded in
`maintenance/cleanup_20261204_01` and `_02`.

---

# Code, environment and working rules

| Location | Purpose |
| --- | --- |
| `workspaces/baseline` (this checkout) | Branch `baseline`; linked as `/u/xna8aw/workspace/long-horizon-policy-learning` |
| `baseline/` (link) | Baseline data space in the project store (`space.json`) |
| `long_horizon/` | Course framework: runtime, skills, supervisor, dataset, evaluation, Slurm, `chain/`, `alignment/` |
| `tools/demo_video/` | Scene export and third-person replays of recorded states |
| `navigation_opening/` | Older v1/v2 hierarchy and NavDP training; `long_horizon` imports `navigation_opening.sequences` |
| `MolmoBot/`, `molmospaces/` | Pinned dependencies (forks, branch `rby1-compatible`) |
| `LRL_project/` | Sub-repository (submodule, branch `main`): LRL work on MolmoBot fine-tuning for RB-Y1 navigation and door opening; its data and weights are read-only input |
| `data/`, `artifacts/`, `maintenance/`, `runs/` | Links into the project store |

```bash
cd /u/xna8aw/workspace/long-horizon-policy-learning
source env.sh          # also exports PART_BASELINE_ROOT
```

Rendering on CPU nodes uses `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl` with the Mesa
EGL vendor file. Environments live under
`/bigtemp/xna8aw/long-horizon-policy-learning/envs/` and are shared by both versions.
Source `env.sh` so caches and outputs stay off the home quota. Do not modify shared
LRL data, other projects, live checkpoints or frozen `source/` snapshots.
