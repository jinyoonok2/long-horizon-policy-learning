# Working in this repository

Read `PROJECT_PLAN.md` first, then `DATASET.md`. They are the authoritative
project and data explanations; `README.md` is only the entry point.

## Two versions

- **Baseline (branch `baseline`, checkout `workspaces/baseline`)** is the active work.
  Write its data, models, recordings and evaluations only under
  `$PART_BASELINE_ROOT` (`/bigtemp/xna8aw/part-aware-policy-learning/baseline/`).
- **Course (tag `course-final`, checkout `workspaces/active`)** is completed. Do not
  change its code, and never rebuild or overwrite course data in the store's
  `datasets/`, `artifacts/` and `models/`; the baseline only reads it.

## Information policy (baseline)

- Model inputs, in training and in inference, may contain only realistic information
  (DATASET.md, Part 1, classes A–D).
- Simulator truth (class E) may drive the data-generating expert, training labels and
  scoring, but must never reach a model input. Episodes store inputs and privileged
  truth in separate files; model code reads only the input files.
- Results that use privileged inputs are diagnostic levels (O1–O3) and must be labelled
  as such.

## General rules

- Keep current architecture, results, decisions and next steps in `PROJECT_PLAN.md`.
- Keep the information policy, source origins, inventories, splits and preparation in
  `DATASET.md`.
- Use JSON/JSONL/CSV for per-run evidence. Do not create new Markdown reports,
  slide/media archives or package-level explanatory READMEs unless requested.
- Read live `jobs.json`, `status.json` and `summary.json` before reporting progress.
  A queued job, offline metric or scripted demo is not rollout success.
- Preserve frozen `source/` snapshots, manifests, checksums and adapter metadata.
  Some frozen Markdown files are checked by active source hashes; do not edit them.
- Source `env.sh`. Put large outputs in `/bigtemp/xna8aw/part-aware-policy-learning`.
  Keep the native, Qwen and NavDP environments separate.
- LRL is the `LRL_project/` sub-repository (submodule). Change LRL code in its own
  repository, then update the pin here; LRL demonstrations and shared model weights
  stay read-only. Do not modify Part2Action. Dependency documentation is not
  project prose.

The original proposal PDF and `doc/final_deliverables.md` belong to the course
version. The active scope is Part 1 of the current project plan.
