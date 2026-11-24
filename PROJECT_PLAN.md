# Project plan

Updated November 24, 2026 (America/New_York). This is the current project plan
for **part-aware-policy-learning**. Data definitions and preparation live in
[DATASET.md](DATASET.md). Runtime JSON files, rather than this dated snapshot,
determine whether a job is running or complete.

## Goal and scope

Build a hierarchical RB-Y1 system that navigates to a door and opens it.
Qwen supervises skill continuation, switching and completion; replaceable
executors produce robot actions. Start with navigation → opening, then consider
return navigation or picking once that chain works. Those additional skills
are not implemented in the current v2 task order.

The earlier course milestone requested a 3–4 page CoRL-style report covering
related work, problem/data/evaluation, methods and preliminary results, with a
GenAI-use appendix. The old template paths were retired; the current deadline
has not been specified.

The current system uses A* navigation and pretrained MolmoBot opening. NavDP
adaptation is a separate experiment toward replacing A*. LRL supplies read-only
demonstrations; LRL and Part2Action remain independent projects.

## Architecture and information flow

| Component | Current implementation | Role and limits |
| --- | --- | --- |
| Supervisor | Qwen3.5-9B with a separate v2 LoRA | Chooses `navigate`, `continue`, `open`, `finish`, or `stop`; no direct motor output. |
| Navigation | Native A* through the v2 action adapter | Uses map, robot pose and an approach goal; remains an assisted baseline. |
| Opening | Pretrained MolmoBot-RBY1Multitask | Produces opening actions with its native visual/state/point conditioning. Its weights are not being trained here. |
| Learned navigator experiment | Public NavDP pretrained base | Offline point-goal adaptation; not connected to the live v2 executor yet. |
| Scoring | Separate post-run evaluator | Compares model completion claims with physical opening and full-chain success. |

V2 queries Qwen before motion and after every five physical actions: 0.5 seconds
of simulated motion at the current 100 ms action interval. Inputs are the public
instruction/target description, head RGB history plus current wrist RGB, non-base
joints, and issued-command history. Arrival flags, native success, reward, future
frames and simulator target IDs are excluded from the supervisor packet.

**Phase ownership:** navigation includes the final outer base alignment.
Once the opening executor takes over, its internal close approach, reach,
grasp, actuation and recovery belong to `open`.

Skill switching preserves the same environment and reached physical state;
it does not reset the robot. Cancellation clears buffered actions. Native
success does not automatically switch or terminate v2: Qwen must decide.
Collision checks may abort, but cannot choose the phase. A* and MolmoBot still
use their native assistance, so this is not yet a fully perception-only system.

## New system under construction: `long_horizon/`

Started November 24. A task-independent supervisor framework; its first and only
task is `nav_open_door`. It replaces v2 for new work; v2 stays unchanged as the
source of the running Qwen job. Implemented and CPU-tested with fakes; **no
simulator episode, training run or model result exists yet.**

| Package | Role |
| --- | --- |
| `core/` | Contracts, the single packet builder, and the runtime (transitions, budgets, votes). |
| `skills/` | `navigate` (A*), `open` (pretrained MolmoBot), `recover` (scripted release, retreat, home). |
| `supervisor/` | Prompt and Qwen client; privileged teacher for collection and fixed baseline. |
| `tasks/` | One declaration per task. |
| `dataset/` | Recorder (public inputs apart from truth), hindsight labels, rows, layout. |
| `evaluation/`, `slurm/` | Post-run scoring; frozen-source episode arrays. |

One runtime serves collection, training data and live control. This addresses a
v2 data defect: exact boundary frames fall off the five-action grid. In v2 Train,
queries under five actions after the last command are switches 34% of the time,
versus 0.3% at five actions, a cue absent live. New packets omit action counts.
V2 also treats handle contact as a robot collision in its abort check; the new
runtime aborts only on sustained non-target contact during navigation. Failed
openings go `open -> recover -> navigate`, at most twice. Open, finish, recover
and stop need two consecutive votes.

Also written: the LRL/success270 importer, row mixing, Qwen training and serving
for this schema, and a gated Slurm pipeline (`pipeline_20261124_01` under
`artifacts/recordings/long_horizon/`): smoke test, 16-start recovery test,
collection of about 500 episodes, mixing, then training. Each stage is submitted only
if the previous gate passes; read each run's `gate.json`. Training and serving
have not been run. Still to build: LRL evaluation starts, the evaluation array,
and NavDP as a `navigate` implementation (after November 29).
`legacy/` holds symlinks classifying older code, data and artifacts; the real
files stay in place because jobs, hashes and path lookups depend on them.

## Active runs

| Run | Snapshot status | Budget and authoritative records |
| --- | --- | --- |
| Qwen v2, LRL demonstrations | Training, epoch 1; last checked near update 3,171 | 431 Train / 168 development episodes; 54,661 / 22,352 decisions; two epochs, 14,312 optimizer updates. [Status](artifacts/models/high_level/v2_decision_lrl601_20261122_01/training/status.json), [jobs](artifacts/models/high_level/v2_decision_lrl601_20261122_01/jobs.json), [recipe](artifacts/models/high_level/v2_decision_lrl601_20261122_01/train_plan.json). |
| NavDP, repaired attempt `_02` | Pilot passed November 24; full run released | 30,294 / 13,001 navigation examples; full run is two epochs, batch 16, 3,788 updates. [Jobs](artifacts/models/navigation/navdp_lrl599_20261124_02/jobs.json), [recipe](artifacts/models/navigation/navdp_lrl599_20261124_02/plan.json). |

Qwen job **6968657** has continuation allocations **6968658/6968659** for the
cluster's 96-hour limit. These resume one run; they are not additional models.
Checkpoints are saved every 250 updates. The current recipe selects an epoch
checkpoint using development macro F1, then false-finish rate. Two epochs are
the planned budget, not a validated requirement for a final model. Earlier
checkpoint evaluation has been proposed but not implemented for this run.

Measured Qwen throughput has been about 34 seconds/update. Missing optimized
convolution/linear-attention kernels and sequential microbatches are known
efficiency concerns; no speed fix has been deployed. The deadline and required
deliverable have not been recorded. Do not infer quality from low training loss.

NavDP pilot **6988604** passed real matched RGB-D export, training and throughput
measurement on November 24, and full job **6988605** became eligible. The first attempt, **6979983**,
failed during native import initialization; dependent full job **6979984** was
cancelled. A PAP-only import-order fix passed a fresh-process sampler/episode
configuration check. The failed attempt is preserved. Neither attempt has
established navigation success.

NavDP adapts the diffusion decoder, point encoder and action-side embeddings,
with the visual encoder frozen. This first experiment supplies recorded relative
approach goals. Perception-based goal estimation and trajectory tracking still
need integration. The critic is not retrained; shared-decoder adaptation requires
critic-transfer validation. Offline diffusion loss is not a rollout success rate.

The prior 270-episode Qwen run, job **6967986**, was cancelled at update 97 when
the user chose the LRL source. Its outputs are separate from the active run.

## Verified findings that guide the work

| Experiment | Result | Interpretation |
| --- | --- | --- |
| Retired PAP pose correction | On 189 matched pairs, opening/retained-grasp opening changed from 153/189 and 52/189 to 146/189 and 31/189. In a separate 179-case expert-pose comparison, retained-grasp opening was 55/179 baseline versus 41/179 with recorded expert poses. | Neither predicted nor supplied expert poses fixed execution. Each comparison excluded eight technical failures; populations are different. Pose guidance is retired from active implementation. |
| Separate LRL corrected 20k training | Opening improved from 41/169 to 52/169 on 12 held-out houses; no execution errors. Only 16/169 met its 30-cumulative-contact criterion. | Historical LRL result, not the performance of the current PAP supervisor or NavDP. Cumulative contact does not establish continuous grasp. |
| PAP navigation + recorded opening replay | 270 successes from 400 fixed attempts. Matched originals passed the 30-consecutive-contact-frames-ending-at-success criterion in 251/270 cases; our replays passed in 135/270. | Re-execution substantially degraded contact continuity. The audit did not isolate its cause; this motivated reusing LRL demonstrations. |
| Qwen v1 offline phase recognition | Accuracy increased from 85/141 (60.3%) to 105/141 (74.5%); opening recall fell from 60/64 to 36/64. | Offline phase recognition is not robot task success. |
| Qwen v1 ten-start live pilot | Fixed planner: 10/10 full missions; base Qwen: 0/10; adapted Qwen: 0/10. Both model arms recorded invalid decisions on all ten attempts. | This was the older boundary-triggered v1 architecture, using live MolmoBot rather than opening replay. It does not measure v2 performance. |

Evidence retained as machine-readable records: [v1 rollout summary](artifacts/recordings/navigation_opening/phase_rollouts_20261122_03/summary.json),
[original contact audit](artifacts/diagnostics/navigation_opening/grasp_audit_original270_20261122_01/summary.json),
[replay contact audit](artifacts/diagnostics/navigation_opening/grasp_audit_success270_20261122_01/summary.json),
and [artifact catalog](artifacts/catalog.json). Old report folders and presentation
media have been removed; historical summaries above are not new experiments.

## Next work, in order

1. Check the active job/status files. Resolve NavDP's real RGB-D pilot before
   treating its full run as started or estimating its completion time.
2. Evaluate a saved Qwen checkpoint on fixed development examples, emphasizing
   handoff, continue and false-finish errors. Benchmark runtime improvements in
   an isolated environment before changing the active training environment.
3. Run a small, fixed development rollout comparison: fixed planner, unchanged
   Qwen and the selected v2 adapter, with identical starts and executors.
4. Verify NavDP goal conditioning, collision behavior, tracking and final
   approach accuracy before replacing A*. Then connect an estimated door goal.
5. Freeze the selected method and evaluate all declared starts, retaining
   physical failures, geometry exclusions and technical errors separately.

Report model completion claims, physical opening, navigation + opening success,
contact continuity, technical failures and wall time separately. Keep house splits
fixed and never choose evaluation starts by the model's success. LRL development
has prior project exposure; it is not an untouched final test set.

## Code, environment and working rules

| Location | Purpose |
| --- | --- |
| `long_horizon/` | New framework (see above). Reuses native, A* and recording helpers from `navigation_opening/`. |
| `legacy/` | Symlinked view of older code, data and artifacts. |
| `navigation_opening/hierarchy_v2/` | V2 supervisor; frozen copy serves the running Qwen job. |
| `navigation_opening/navdp_training/` | Navigation target conversion, matched RGB-D rendering and NavDP adaptation. |
| `navigation_opening/sequences/` | Continuous nav → align → recorded-opening collection and replay diagnostics. |
| `navigation_opening/hierarchy/` | Older v1 baseline; keep separate from v2. |
| `tools/` | Queue and inspection entry points. |
| `data/`, `artifacts/`, `maintenance/` | Links into the project store; JSON receipts and immutable source/run evidence. |

```bash
cd /u/xna8aw/workspace/part-aware-policy-learning
source env.sh
"$PART_PYTHON" -m navigation_opening inspect
"$PART_PYTHON" -m navigation_opening.hierarchy_v2 inspect
"$PART_PYTHON" -m unittest navigation_opening.navdp_training.test_data -q
```

`demo` commands are scripted interface fixtures, not learned or simulator results.
Rendering requires an allocated GPU and the CUDA-to-EGL mapping in `native.py`.
Slurm wrappers load CUDA 12.8.1 and GCC 12.4.0. Keep separate environments:
`envs/mlspaces/`, `envs/planner-vlm-20261121/`, and `envs/navdp-20261124/`, all
under `/bigtemp/xna8aw/part-aware-policy-learning`.

The original workspace path is a symlink to that store's `workspaces/active/`.
Source `env.sh` so caches and outputs stay off the home quota. Do not modify
shared LRL data, other projects, live checkpoints or frozen `source/` snapshots.
The latter may contain Markdown required by recorded source hashes; they are
historical evidence, not additional project plans. Current documentation belongs
in this file and `DATASET.md`; per-run evidence belongs in JSON/JSONL/CSV.
