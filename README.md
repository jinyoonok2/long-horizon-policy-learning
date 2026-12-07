# Part-aware policy learning

> **Course version (completed).** This checkout is the CS 6501 version, frozen at
> tag `course-final`. New work (baseline version for Yan's paper) continues on
> branch `baseline`, checked out at
> `/u/xna8aw/workspace/part-aware-policy-learning-baseline`; see its README.
>
> **Final report.** [report/](report/) holds the submitted PDF, its LaTeX source
> (`report/paper`; `make` builds it), and the scripts and result tables behind
> its numbers, tables and charts (`report/results`, `report/charts`, `report/frames`).

Course task: RB-Y1 navigation → door opening (→ traverse → pick) with a learned
skill supervisor and replaceable navigation/opening executors.

Start here:

- [PROJECT_PLAN.md](PROJECT_PLAN.md): architecture, verified findings, active runs,
  priorities, environment and code map.
- [DATASET.md](DATASET.md): source data, local inventory, LRL provenance, labels,
  preparation and future downloads.

```bash
cd /u/xna8aw/workspace/part-aware-policy-learning
source env.sh
"$PART_PYTHON" -m navigation_opening inspect
```

The workspace is a link to
`/bigtemp/xna8aw/part-aware-policy-learning/workspaces/active`.
Large data, models and caches stay in that project store. Live status and
provenance are in [artifacts/catalog.json](artifacts/catalog.json) and the
run-specific JSON files linked from the plan. Scripted demos are not model results.

`MolmoBot/` and `molmospaces/` are pinned dependencies. Frozen run snapshots and
model/source documentation under linked storage are reproducibility records,
not additional active project plans. Keep work separate from LRL and Part2Action.
