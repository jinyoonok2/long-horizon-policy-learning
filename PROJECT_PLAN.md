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

9. **Navigation and approach design (December 8):** the setup map stands in for the
   robot's own mapping run (say so in the paper; a robot-built map is a later check).
   A* on the setup map gives the room-to-room path from the noisy pose; NavDP drives
   to sub-goals about 1.5 m apart from RGB-D and handles what the map lacks. Final
   approach: the pointing model's image point plus head depth gives the target in 3D
   (re-measured every few steps); the robot stands where MolmoBot's data places it
   (door: facing the handle at the data-generation distance; pick: within 0.7 m,
   facing the object), checked for free space with depth. The course's ResNet-18
   locator, retrained on chain data, is the fallback. Pointing: a separate Molmo2
   pointing model fine-tuned on projected simulator points. Push/pull: predicted by
   the supervisor, with a retry in the other direction if the door does not move.
10. **Head depth recording (December 8):** MolmoSpaces writes every depth video in the
   wrist D405 encoding (0.05-0.55 m, lossy), so head depth kept only ~9 % of pixels.
   From commit 7cd8480 on, head depth is a lossless 16-bit millimetre .mkv (0.05-10 m).
   Waves 2-8 were cancelled before they started and resubmitted with the fix
   (`recordings/chain_spec_20261208b.json`); chains recorded earlier get their head
   depth re-rendered from the recorded camera poses when needed.

## Next steps

Status (December 21, 2026): dataset v1 is frozen (DATASET.md, "Dataset versions"). All three learned parts are trained:
pointing (hit rate 63.5 % before, 81.1 % after), NavDP (beats a straight line to the sub-goal only on curves) and the
supervisor (recorded MolmoBot runs in held-out houses: sees 84 % of opened doors and 62 % of lifts; 6.5 % and 1.5 % false).
They are connected to the robot since December 21: `supervisor/serve.py` and `pointing/serve.py` are local model servers,
`onboard/supervision.py` and `onboard/pointers.py` ask them, `onboard/local_path.py` is NavDP as an optional driver
(default: straight to the A* sub-goals), `onboard/checks.py` is the robot's own check after a pick, and
`onboard/evaluate.py` runs many houses and prints the table.

December 22: the approach follows A* on the setup map when the standing pose is far, adds what blocks it (seen in head
depth, or touched: a bag hidden by the base in house 1013) to the map and goes around; a pick stands on the free side of
the object that is nearest to drive to (house 10: the side first seen was the table). The rule supervisor ends a pick when
the object is seen held and raised twice (house 1126: MolmoBot held the bowl for 145 steps, then put it down before the
budget ended) and counts each recovery once. Two runs with every part real at level R (trained supervisor and pointing,
MolmoBot, A* driving; one GPU): train house 1126 succeeded and the supervisor finished itself (885 actions, 11 minutes);
val house 2 failed (the door opened to 41 %, the supervisor stopped). These are plumbing checks, not results. Next is the
closed-loop evaluation at level R on RunPod: the 3 train houses of December 13 first, then 100 val houses with a closed
door on the way; NavDP driving and O1-O3 afterwards on the same houses. The perturbed start of decision 6 is not defined in
this version's code, so the first evaluation uses the normal start.

1. Head depth fix: GPU smoke, then resubmit waves 2-8 (decision 10).
2. Setup maps for all chain houses (`onboard/setup_map.py`, CPU Slurm array).
3. Pointing: export image points from the chain h5 files, fine-tune Molmo2.
4. Approach: pointing + depth -> standing pose (decision 9).
5. NavDP data from chains (sub-goals from A* on the setup map), fine-tune, DAgger.
6. Supervisor (Qwen3.5-9B) data from stage labels and outcomes; train.
7. Test that model code reads only model inputs; evaluate R and O1-O3.
   Runtime and guard (December 8): `onboard/sensors.py` is the only path from simulator
   observations to model input (whitelist; levels R / O1 / O2); `python -m onboard.guard`
   checks model code for simulator access; `onboard/runtime.py` wires the skills
   (navigate, approach, MolmoBot open/pick, recover) to the course runtime with a rule
   supervisor; `onboard/rollout.py` runs it in chain scenes in MolmoBot's command modes
   (`cpu` check, `plan`/`run` GPU array). MolmoBot gets its own prompts: "Pull the door
   open" first (874 pull vs 791 push training door chains), "Push the door open" after a
   failed opening; "Pick up the {object}". Standing poses: measured at the chain hand-overs
   (`onboard/approach_geometry.py` -> `prepared/approach/geometry.json`; scenes load with
   doors open, so doors are closed before measuring; 471 successful chains: door 1.08 m from
   the handle facing it, 0.10 rad off the door normal for pull and 0.51 rad for push, spread
   about 1 cm; pick 0.66 m from the object, facing error 0.13 rad). Setup maps store each doorway's centre
   and normal from the closed frame geometry. Open: a pick success rule (the rule
   supervisor claims completion when the pick budget ends), the learned pointer (level R).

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
