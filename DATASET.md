# Dataset guide

Updated December 17, 2026 (America/New_York), branch `baseline`.

- **Part 1, baseline data (active):** the information policy, the dataset versions and
  the phase-1 data. The current data is **version 1 (v1)**, frozen on December 17, 2026.
- **Part 2, course-version data (frozen):** the data guide of the CS 6501 version,
  unchanged except for the December 4 cleanup note. This data is read-only input.

Paths beginning `data/` or `artifacts/` are workspace links into
`/bigtemp/xna8aw/long-horizon-policy-learning`; `baseline/` links the baseline data
space. Read [PROJECT_PLAN.md](PROJECT_PLAN.md) for the plan.

---

# Part 1. Baseline data (active)

## Data space

All baseline data, models, recordings and evaluations go to `$PART_BASELINE_ROOT`
= `/bigtemp/xna8aw/long-horizon-policy-learning/baseline/`: `datasets/` (episodes),
`prepared/` (training rows), `models/`, `recordings/` (plans, scripts, logs) and
`evaluations/`. Its `space.json` states the rules. Course-version data (Part 2) is
never rebuilt or overwritten.

## Information policy (v1, agreed December 5, 2026)

**Rule.** Information is *realistic* if a real home robot could (1) hear it from
the user, (2) measure it with its own sensors, or (3) have built it itself during
setup, or if the robot's own models estimate it from those. Everything only the
simulator knows is *privileged*.

**Use.** Realistic information is the model input in both training and inference,
with the same noise in both. Privileged information is never a model input, not
even in training; it is used only by the data-generating expert, as training
labels, and for scoring.

### Information classes

| Class | Content | Model input |
| --- | --- | --- |
| A. Task specification (user) | Language a person would naturally say: object category, colour, size, room name, furniture name | Yes |
| B. Robot sensors (every step) | Head RGB (MolmoBot's GoPro) and head depth (added depth camera), wrist RGB-D (D455), camera calibration, joint positions/velocities/efforts, gripper opening, wheel odometry, IMU | Yes |
| C. Setup knowledge | Map the robot built during setup (walls, fixed furniture, doorways) and room names given by the user | Yes |
| D. Own estimates | Pose in the setup map (with error), target image points, push/pull, paths, success judgements | Yes, when produced by the robot's own models |
| E. Simulator truth | See list below | **No** (expert, labels, scoring only) |

Class E includes: exact poses of objects, handles, doors and the robot; door joint
angles and open state; door geometry such as push/pull and hinge side;
segmentation masks and points sampled from them; maps that contain movable
objects; computed approach and grasp poses; contact flags, rewards and success
signals; stage labels; collision checks against true geometry. Instructions must
not contain facts a person would not normally say (push/pull, distances,
coordinates, handle locations).

### Per skill

| Skill | Provided (realistic) | Produced by the robot | Not allowed |
| --- | --- | --- | --- |
| Navigation | Language goal, setup map with room names, noisy pose, RGB-D, odometry | Goal region, path, final approach pose (from the perceived target and depth) | Exact goal or approach poses, door open state, positions of movable objects |
| Open (door, drawer, cabinet) | Target in language, doorway location from the setup map, RGB-D, joints, first-frame conditioning image from its own camera | MolmoBot's handle point (pointing model), push/pull (vision or trial), opened/passable judgement (vision, depth) | Mask points, push/pull from geometry, door joint angle |
| Pick | Object description in language, RGB-D, joints, gripper state (MolmoBot's pick input is language only) | Start pose in front of the object, pick success (wrist view, gripper not fully closed) | Placing the robot from the object pose, success from simulator height or contacts |
| Chains | One instruction for the whole task, the inputs above, the robot's own memory | Subtask plan, transitions, failure detection, recovery, final completion | Stage labels, per-stage success signals, subtask order chosen by the simulator |

### Producing realistic information in simulation

| Realistic information | Implementation |
| --- | --- |
| Setup map | Static structure only (walls, fixed furniture, doorways), movable objects removed, door state unknown, degraded with noise and missing cells to SLAM-map level; room names only. A map from the robot's own exploration run is a later extension. Built by `onboard/setup_map.py` (December 8): top-down render without `is_static: false` objects and door leaves, 5 cm cells, room polygons as user room names, doorway centres; degradation per level: obstacle boundaries shifted by 1 cell in smooth patches, 2 % of boundary cells missed, 0.2 % spurious cells near obstacles (our assumption: one cell = usual SLAM grid). Stored in `prepared/setup_maps/<split>/house_<n>.npz` |
| Localization | Simulator pose plus a slowly varying error (`onboard/localization.py`): base 10.5 cm per axis and 1.52° yaw, the AMCL pose-tracking error with a 2D LiDAR in IR-MCL (Kuang et al., RA-L 2023, Table II); first-order Gauss-Markov, correlation time 2 s (assumption); levels none / base / 2x base |
| Odometry | Integrated base velocity with noise (same levels); base joint values are never read directly (they equal the global pose) |
| Instructions | Templates that use only class A descriptors; room and furniture may be named. A no-location setting is reported separately |
| Depth | Simulator depth, with noise at the same levels |
| Camera calibration | `obs/sensor_param/<cam>` as recorded by MolmoSpaces has two traps (found December 8): `intrinsic_cv` is built for a 480 x 480 image, not the rendered 1024 x 576 (its cy / fy = tan(fovy / 2) is right, so rebuild K for the real size), and `cam2world_gl` is the camera pose in OpenCV axes (x right, y down, z forward). `onboard/sensors.py` (`intrinsics`) handles both and gives the pose relative to the robot base |
| Head depth camera | MolmoBot's camera set has no head depth (head GoPro is RGB only, 139°). An extra D455-like camera (58° vertical field of view, RGB-D) is rendered from the head mount and recorded every step. MolmoBot's own inputs are unchanged; a camera has no physical body, so scenes and physics are unchanged (decided December 5, 2026). Recording format (December 8): `episode_<n>_head_depth_camera_depth<suffix>.mkv`, uint16 millimetres, 0 = invalid (outside 0.05-10 m), FFV1 lossless (`chain_data/head_depth.py`, `read()`); the h5 reference still names the .mp4. Chains recorded before December 8 (wave 1, pilot, back-fills) have a head depth .mp4 in MolmoSpaces' wrist encoding that keeps only depth below 0.55 m: re-render their head depth from the recorded camera poses when needed |

### Diagnostic levels

Main setting **R** follows this policy. **O1** adds the exact pose; **O2** adds
simulator target points and push/pull (MolmoBot benchmark conditions); **O3** adds
exact approach poses (close to the course version). Diagnostic levels are reported
separately and never mixed into training inputs of the R models.

### Boundary decisions (December 5, 2026)

1. Setup map from the simulator's static structure, degraded to SLAM-map level;
   self-built exploration maps later.
2. Room names only in the map; furniture names in the map only as a diagnostic.
3. Noise: base levels from published indoor SLAM, odometry and depth-sensor
   accuracy; results at none / base / 2x base. Localization and map values are in
   the table above (December 8); depth-sensor noise is still to be set.
4. Instructions may name the room and the furniture; no-location instructions are a
   separate, harder setting.

## Dataset versions

**v1** is all baseline data as of December 17, 2026: the 13 phase-1 datasets below and the training
examples made from them. It is frozen: its files are never edited, overwritten or deleted. Later fixes or
additions (for example more precise door-handle grasps) become **v2**: new folders plus a new version file,
which may list v1 folders again instead of copying them. Every training run states its dataset version.

- Version file: `$PART_BASELINE_ROOT/versions/v1/` (`version.json`: folders, counts, code commit;
  `files.tsv.gz`: every file with its size, plus sha256 of the records and example lists).
- Check that nothing changed: `python -m prepare.version check v1 [--hashes]`.
- New version: `python -m prepare.version freeze v2 --folders ...`.

| v1 part | Folder | Content |
| --- | --- | --- |
| Recorded chains | `datasets/` (13 datasets, see "Phase-1 data") | 4,113 clean successes, 1,076 retry chains, 312 door segments, and the failed chains |
| Pointing examples | `prepared/pointing` | 321,084 (target visible in 250,107) |
| NavDP examples | `prepared/navdp`, features in `prepared/navdp_features` | 80,153 from 7,086 chains; 59,014 with the goal in front of the robot are used |
| Supervisor examples | `prepared/supervisor` | 82,684 from 5,501 chains (train 74,547, calibration 8,137) |
| Setup maps, standing poses | `prepared/setup_maps`, `prepared/approach` | 4,208 houses |

Trained on v1: `models/pointing/pointing_molmo2_4b_lora_20261214` (Molmo2-4B LoRA) and
`models/navdp/navdp_pointgoal_front_20261216` (from the public X-NavDP weights).

### Supervisor examples (v1)

Made by `supervisor/export.py` (its module note has all rules; CPU array `recordings/prep_supervisor_20261217`).
One example is one moment at which the supervisor is asked: instruction, current skill, earlier skills, the skill's
own report, head images at 6, 3, 1 and 0 s before, both wrist images, joints; answer = status of the skill, failure
reason, next command, and push/pull at doors.

| Next command | Examples | When |
| --- | --- | --- |
| continue | 52,280 | one moment per 4 s while a skill runs |
| navigate | 7,195 | episode start 5,501, door open 1,583, after a recovery 111 |
| approach_door / open | 2,359 / 2,359 | near the door / at the standing pose |
| approach_object / pick | 6,390 / 6,390 | near the object / at the standing pose |
| finish | 4,389 | object lifted |
| recover | 1,003 | failure with recoveries left: door not open 495, object not held 407, blocked 101 |
| stop | 319 | failure after two recoveries of that kind 275, object fell when it was let go 44 |

- Only failures with a visible sign are labelled. Left out: 909 pick and 132 door failures where the expert's motion
  planner gave up without one, 243 failed picks with the object raised by more than 1 cm (164 of them had passed the
  visible-sign test), 46 with the door open or the object lifted at that moment, 5 technical ends.
- Checked against simulator truth: door opening below 70 % at all 598 "door not open" labels.
- Limits: the expert's failures look different from MolmoBot's, so data from our own system (DAgger) is expected to be
  needed; successful chains alone have no `recover` or `stop` examples.

## Planned data

- **Source:** the MolmoSpaces data-generation pipeline only (see PROJECT_PLAN.md,
  Part 1). Earlier sources (LRL601, PAP success270 replays, imported MolmoBot demos,
  self-made chain targets) are not used.
- **Types:** (1) expert chain demonstrations; (2) perturbed chains with expert
  recovery; (3) on-policy corrections (DAgger). All share one format.
- **Recording rule:** each episode stores classes A–D (model inputs) and class E
  (privileged truth) in separate files; model code may read only the input files,
  enforced by a test.
- **Splits:** by house, fixed before any model result. Training chains come from the
  `procthor-10k` train split (10,000 houses; 172 cached locally, the rest download on
  demand); evaluation uses 100 houses of the val split (1,001 houses; 365 cached).
- **First template and size:** navigate → open door → navigate → pick. Pilot on 20
  train houses (2 chains each) measures chain feasibility, expert success per stage,
  and time and disk per chain. Phase-1 target, confirmed after the pilot: 3,000
  expert chains from about 1,500 train houses (at most 2 per house) plus 1,000
  perturbed chains; evaluation on the 100 val houses with a normal and a perturbed
  start each (200 runs).
- **Template mix (December 8, PROJECT_PLAN decision 8):** a few thousand chains in
  total over several templates. Trial records carry `chain_template`:
  `navigate>open_door>navigate>pick` or `navigate>pick` (no door stage; the door
  task's door slot holds an unused closed door, recorded as `task_door_body_name`).
  `salvage.json` in a dataset lists `navigate>open_door>navigate` segments cut from
  door chains that failed only at the pick (rows up to the pick start).

## Phase-1 data (final, December 14, 2026)

Counts from `python -m chain_data.table --json $PART_BASELINE_ROOT/prepared/episode_table.json`
(read-only; about 2.5 min). A chain is a retry chain when one of its `chain.attempts` was retried
(recovery waves only). The two retry pilots (`chain_retry_pilot_20261209`,
`chain_retry_pilot2_20261211`) are tests, not training data.

| Group | Door chains: ok / run | Navigate → pick: ok / run | Notes |
| --- | --- | --- | --- |
| main (11 datasets: wave 1 to wave 7, backfills, navigate → pick pilot) | 620 / 2,424 | 2,073 / 3,002 | plus 312 door segments (`salvage.json`); 470 of the successful chains predate the head-depth fix |
| recovery (`chain_recovery_20261211`, `chain_recovery2_20261212`), no retry needed | 306 / 629 | 1,114 / 1,184 | successes join the main training data |
| recovery, retried after the expert's own failure | 151 recovered / 571 | 125 recovered / 505 | 1,076 retry chains, 276 recovered |

Use (decisions of December 13, 2026):

- **Successful episodes:** 2,693 main chains + 312 segments + 1,420 recovery-wave successes without a
  retry = 4,425.
- **Retry chains** (1,076) go to the supervisor only, in a "successful only" vs "successful + retry
  chains" comparison (same initialization, same epochs).
- **NavDP** uses only chains recorded after the head-depth fix (leaves out 470 chains and 99 segments).
- **Pointing examples:** `prepared/pointing/<dataset>/examples_pNNN.jsonl` + 640×360 head-depth-camera
  RGB JPEGs (8.3 GB): 321,084 examples, 250,107 with the target visible (main 178,989 from 5,426 chains;
  recovery 142,095 from 2,889 chains; 0 failed). Houses are split 90 / 10 into train / calibration by
  `pointing.export.house_split`.
- **Setup maps:** `prepared/setup_maps/train/house_<id>.npz`, 4,208 houses (25 MB).
- Built by the CPU arrays `recordings/prep_main_20261213` (80 tasks) and `recordings/prep_recovery_20261213`
  (39 tasks; submitted on its own after the last recovery wave).

---

# Part 2. Course-version data (frozen)

Course data guide, updated November 24, 2026 (cleanup note December 4). It
describes the data of tag `course-final`; for the baseline it is read-only input.

## What each name means

| Name | Contains | Relationship to this project |
| --- | --- | --- |
| MolmoSpaces | Simulator code, RB-Y1 robot, house/object assets and task definitions. | Supplies environments. House assets are separate from demonstration recordings. |
| MolmoBot-Data | Official expert demonstrations: robot state/actions, observations, task metadata and camera videos. | Downloaded source data, not our generated nav → open dataset. |
| Official MolmoSpaces benchmark | Episode definitions and evaluation starts. | Separate from MolmoBot-Data Val; a definition is not a guaranteed successful trajectory. |
| LRL nav → open data | Locally generated A* + cuRobo demonstrations in official MolmoSpaces houses. | Read-only source for current Qwen v2 and NavDP preparation. |
| PAP success270 | Our earlier A* navigation + alignment + replayed MolmoBot opening missions. | Retained comparison dataset; superseded as active Qwen training source. |

An episode is one complete recorded attempt. A training example is one sampled
observation/history and target within an episode. Hundreds of episodes can yield
tens of thousands of examples. Package parts (`part0`, `part1`) are release
shards, not Train/Val splits or evidence of house matching.

## Local inventory

Counts come from trajectory indexes and status receipts, not directory names.

| Data | Local location | Indexed population / role |
| --- | --- | --- |
| Official RB-Y1 door Train | `data/molmobot/train/` | 5,173 trajectories from 982 contributing houses; 5,149 have a true released-valid mask. |
| Official RB-Y1 door Val | `data/molmobot/validation/` | 197 trajectories from 100 contributing houses. Also indexed in the Train bundle's `val_trajectories.jsonl`. |
| Official RB-Y1 pick | `data/molmobot/pick/` | Train: 592 trajectories / 269 houses, 500 released-valid. Val: 62 / 46 houses; valid-mask status is unknown, not false. |
| Official RB-Y1 pick-and-place | `data/molmobot/pick_and_place/` | Train: 159 / 95 houses, 146 released-valid. Val: 32 / 26 houses; valid-mask status unknown. |
| LRL source import | `data/navigation_opening/imported/lrl601_20261122_01/` | All 601 source identities; original 432 Train / 169 development episodes across 51 / 12 houses. |
| Eligible LRL training source | Same import, selected by prepared manifests | 599 episodes: 431 Train / 168 development, across 50 / 12 houses. |
| Earlier PAP generated corpus | `data/navigation_opening/curated/success270_20261122_01/` | 270 successful missions: 244 Train / 26 development, one source house each. |
| All PAP generation outcomes | `data/navigation_opening/provenance/generation400_20261122_01/` | 400 attempts: 270 successes, 66 completed task failures, 39 geometry exclusions, 25 technical errors. |
| Official benchmark definitions | `artifacts/sources/benchmarks/molmospaces_v2/` | Original catalog and door-opening episode definitions; not the active LRL split. |

The official door download is a local subset of the released data, not the whole
release. Its status counts 984 processed houses, while only 982 contribute indexed
trajectories. The 5,004 general-pose and 4,866 early-pose subsets were historical
pose-label filters; they are not the full source population or a current navigation
eligibility rule. The bundle records about 55.3 GB of compressed packages; expanded
HDF5/video storage is separate and aliases/hard links must not be double-counted.

Official Val has already been used in prior PAP pose diagnostics. A local
house split also does not establish that a pretrained model never saw those
scenes. Keep these exposure limits distinct from optimizer split separation.

**Removed on December 4, 2026 (unused by the final system):** the door Train
bundle, pick-and-place and `initial_subset` downloads. Door Train demonstrations
were already copied into `long_horizon_01/demos/molmobot_demos`. File lists and
the small status/index files are kept in `maintenance/cleanup_20261204_02/metadata/`;
re-download from the pinned revision below if needed. Also removed: the 1,081
`long_horizon_01` episodes used only by the untrained v3 list (DAgger round 2,
second induced draws; per-episode JSON kept in the same folder), and the images and
shards of the legacy `v2_decisions_*` preparations (their JSONL files remain).
The links below to removed folders are historical.

Authoritative inventories: [door Train status](data/molmobot/train/status.json),
[door Val status](data/molmobot/validation/status.json),
[pick Train](data/molmobot/pick/train_status.json), [pick Val](data/molmobot/pick/val_status.json),
[pick-and-place Train](data/molmobot/pick_and_place/train_status.json),
[pick-and-place Val](data/molmobot/pick_and_place/val_status.json).

## LRL house and demonstration origins

Original recordings live at **`/bigtemp/xna8aw/nav_door/data/final/house/`**.
PAP references them through the import's `house/` symlink; it does not own or
modify them. The [source manifest](data/navigation_opening/imported/lrl601_20261122_01/source_manifest.json)
records every source HDF5/video path, identity, size and checksum.

LRL loaded **`procthor-10k`, scene split `train`**, from MolmoSpaces. Its generation
campaign covered house indices 0–99, producing 601 retained demonstrations across
63 houses. A* performed navigation, custom logic handled alignment/handoff, and
cuRobo generated opening actions. The final recordings were re-rendered at 10 Hz
with navigation slowed to each trajectory's opening-speed profile.

The scene assets are package version `20251122` of
`procthor-10k-train`; the same package is in the project store cache
(`cache/molmospaces/assets/scenes/procthor-10k-train/`). These are provided simulator houses, not houses
created by LRL and not trajectories downloaded from MolmoBot-Data. LRL's own
development split is a house split inside that scene Train collection.

Sharing MolmoSpaces does not establish identical scenes across releases. House
IDs must be qualified by scene family, split, package version and asset/body
identity. The LRL IDs do not overlap our downloaded door Train IDs; numeric
comparisons alone cannot prove geometry disjointness or full-release coverage.

Current preparation excludes two source episodes whose native opening success
precedes the opening-expert handoff: `lrl_0245` (development house 16) and
`lrl_0608` (Train house 44). They remain in source provenance. House 44 loses its
only Train episode, explaining the eligible 50-house count. One near-door teacher
navigation-failure fallback remains explicitly labeled; it was not changed into
a successful arrival flag. Previously used LRL development is not a fresh Test set.

## Active derived datasets

| Consumer | Preparation and labels | Current artifacts |
| --- | --- | --- |
| Qwen v2 supervisor | 54,661 Train / 22,352 development decisions. Every five actions, label the next issued command; add exact switch/finish boundaries and nearby continue negatives. Use only current/past observations and issued-command history. | `artifacts/prepared/navigation_opening/v2_decisions_lrl601_20261122_01/`: `split.json`, `dataset.json`, `train.jsonl`, `development.jsonl`, images and validation receipts. |
| NavDP navigator | 30,294 Train / 13,001 development navigation examples. Eight RGB history slots, current metric depth, a relative point goal and 24 future local XY/yaw waypoints at 0.5-second intervals. Short tails hold the navigation endpoint. | `artifacts/prepared/navigation_opening/navdp_lrl599_20261124_01/manifest.json`; matched RGB-D/features will be produced under the active NavDP run's `pilot/` or `full/`. |

Outer `final_align` belongs to navigation; internal opening-expert approach,
reach and grasp belong to opening. After the first opening-expert state, legacy
interpolated zero/nav tags do not reactivate navigation. Qwen labels stop at first
recorded opening success. This is recorded teacher-switch imitation, not proof
that live MolmoBot can open from every labeled handoff.

LRL recordings contain RGB videos, poses and camera calibration but no saved
depth. NavDP preparation re-renders **matched RGB and metric depth** at recorded
robot/object/door states, using a declared 224-square head-camera profile. Original
videos are not combined with unaligned depth. Renderer writes restore states only
offline; they are not successful live execution. GPU depth validation is pending.

NavDP's first experiment supplies the recorded navigation-end position in the
current robot frame as its goal. These are assisted training/inference goals;
estimating them from images remains unfinished. The action target is four times
the difference of consecutive local waypoints, matching the pinned model's scaling.
Future poses are labels, not current sensor observations.

## `long_horizon_01` (layout only)

`data/long_horizon/long_horizon_01/` is a separate dataset for the new framework.
`sources/` holds read-only symlinks to LRL601, PAP success270, its provenance and
PAP start definitions. `episodes/live`, `induced` and `corrections` are empty
until collection. `split.json` freezes houses: PAP 340 train / 20 calibration /
40 development, and LRL 50 / 12. Calibration houses choose thresholds and
checkpoints. Not every listed PAP house has a usable start file. Induced failures
and corrections use train houses only. Rows record their `task`. Labels come from
simulator truth in hindsight; ambiguous moments are dropped. Failed PAP attempts
cannot supply failure data: their recordings were deleted and they were replays.

## Inputs and privileged information

| Consumer | Input origins |
| --- | --- |
| Native MolmoBot opening | Current head/left-wrist/right-wrist RGB, retained initial head RGB, native 22-value robot state, and push/pull text with an initial handle point. The point comes from a simulator mask and is retained, not re-predicted each step. |
| Qwen v2 | Head history at offsets 20/10/0 actions plus latest wrists, non-base joint observations, public instruction/description and its own issued-command history. No native arrival/success, phase IDs, reward, reference pose or world/base pose enters its packet. |
| NavDP experiment | Newly rendered RGB-D and the recorded relative approach goal. Ground-truth poses provide offline waypoint targets. Goal perception is not yet implemented. |
| Retired PAP pose predictor | Current RGB, non-base joints, push/pull type and current multi-view handle points/visibility; targets came from recorded expert grasp poses. Current points were simulator-derived, not predictions by DINOv2 or MolmoBot. |

The native sensor samples visible handle-mask pixels. Baseline point annotations
and formatted point prompts are the same information in different representations.
Neither the baseline nor retired predictor directly consumes a full mask. This
privileged localization must be declared rather than described as learned perception.

## Grasp measures and replay caveat

For the 270 matched original/replayed episodes, measured by first opening success:

| Contact criterion | Original MolmoBot recording | PAP nav + opening replay |
| --- | ---: | ---: |
| At least 30 cumulative frames | 267/270 | 258/270 |
| At least 30 consecutive frames before/by success | 261/270 | 190/270 |
| Contact at the first success frame | 261/270 | 229/270 |
| 30 consecutive frames ending at first success | 251/270 | 135/270 |

At 10 Hz, 30 frames represent three seconds. Cumulative frames may be separated
by contact loss. Even consecutive sampled contact is not a force/slip stability
certificate or proof of post-opening retention. These replay recordings end at
first success. The LRL 601 set was filtered using a cumulative grasp criterion;
an older audit found 558/601 qualified by first success, not continuous grasp for all.

Failed/superseded PAP raw attempts were removed in an earlier storage cleanup,
while outcomes and metadata were retained. Use the [raw-retention index](data/navigation_opening/provenance/generation400_20261122_01/raw_retention.csv)
to distinguish attempted episodes from currently available HDF5 payloads. The
success270 corpus uses hard links, so aliases share bytes and must stay read-only.

## Downloading or extending data

The official source is [allenai/molmobot-data](https://huggingface.co/datasets/allenai/molmobot-data).
Our existing door source is pinned to revision
`159a5aecaf2ba73855940ad325b477b27d85da73`; retain revisions and package checksums.

Relevant RB-Y1 families are `DoorOpeningDataGenConfig` (door opening),
`RBY1OpenDataGenConfig` (general opening), `RBY1PickDataGenConfig`, and
`RBY1PickAndPlaceDataGenConfig`. Door, pick and pick-and-place subsets are staged;
general-opening data is not listed as a staged corpus. Metadata catalogs describe
more data than we downloaded locally.

For another download, choose the robot/task and split first, inspect its package
catalog, then stage selected HDF5 **and all referenced MP4s** under
`datasets/molmobot/<task>/`. Record revision, checksums, houses and validity status.
Stage matching MolmoSpaces scene/robot/object packages separately when replay or
simulation is needed. Downloaded trajectories are not a substitute for those assets.

Pick/PnP Train downloads prioritized candidate numeric overlap with our door Train
houses. Their matching scene assets, object placements and chained terminal states
remain unverified. Same house ID alone does not make `nav → open → nav → pick`
executable. Return navigation/picking must begin from the actual opened terminal
state, with an explicit release/retraction policy and new phase labels.

Keep original demonstrations, benchmark definitions, generated mission outcomes,
prepared model inputs and model outputs in separate folders. Never change the
frozen split based on model outcomes. Compatibility aliases `interaction_pose_*`
and `current/` are historical paths; active jobs use explicit manifests.
