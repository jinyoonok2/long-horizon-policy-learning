# Working in this repository

Read `PROJECT_PLAN.md` first, then `DATASET.md`. They are the authoritative
project and data explanations; `README.md` is only the entry point.

- Keep current architecture, results, decisions and next steps in `PROJECT_PLAN.md`.
- Keep source origins, inventories, splits and preparation in `DATASET.md`.
- Use JSON/JSONL/CSV for per-run evidence. Do not create new Markdown reports,
  slide/media archives or package-level explanatory READMEs unless requested.
- Read live `jobs.json`, `status.json` and `summary.json` before reporting progress.
  A queued job, offline metric or scripted demo is not rollout success.
- Preserve frozen `source/` snapshots, manifests, checksums and adapter metadata.
  Some frozen Markdown files are checked by active source hashes; do not edit them.
- Source `env.sh`. Put large outputs in `/bigtemp/xna8aw/part-aware-policy-learning`.
  Keep the native, Qwen and NavDP environments separate.
- LRL demonstrations/shared model weights are read-only. Do not modify LRL or
  Part2Action as part of PAP work. Dependency documentation is not project prose.

The original proposal PDF in `doc/` is a historical input. The active scope is
the current project plan.
