"""Door-and-navigate segments of door chains that failed only at the pick (no new simulation).

A door chain that failed in the pick stage had opened the door, driven to the object and reached the
approach pose. Its rows up to the pick start are a complete expert demonstration of
navigate>open_door>navigate ("open the door and go to the object"). This writes a manifest of those
segments: source trial record, h5 file and videos, the row range and a relabelled instruction. The
recordings themselves are not copied or changed.

  python -m chain_data.salvage --name chain_wave1_20261206          # writes datasets/<name>/salvage.json
"""
import argparse
import json
import os
from pathlib import Path
import re
import time

from chain_data.templates import DOOR_NAV_SEGMENT_TEMPLATE as SEGMENT_TEMPLATE, DOOR_TEMPLATE

INSTRUCTION = re.compile(r"^Open the door to the (?P<room>.+?) and pick up the (?P<object>.+)$")


def relative_h5(dataset: Path, h5_path: str) -> str:
    """Trial records keep the absolute path of the store at recording time; keep the part below the dataset."""
    parts = Path(h5_path).parts
    if dataset.name not in parts:
        raise ValueError(f"{h5_path} is not under a directory named {dataset.name}")
    return str(Path(*parts[parts.index(dataset.name) + 1:]))


def segments(dataset: Path, max_approach_error_m: float):
    rejected = {}

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    found = []
    for path in sorted(dataset.glob("house_*/chain_records/house_*/trial_*.json")):
        trial = json.loads(path.read_text())
        chain = trial.get("chain") or {}
        if trial["success"] or (trial.get("chain_template") or DOOR_TEMPLATE) != DOOR_TEMPLATE:
            continue
        if chain.get("failure_stage") != "pick":
            continue
        entry = (chain.get("stage_entry_step") or {}).get("pick")
        error = (chain.get("approach_error") or {}).get("distance_m")
        match = INSTRUCTION.match(trial.get("instruction") or "")
        if not (chain.get("door_result") or {}).get("opened"):
            reject("door_not_open")
        elif entry is None:
            reject("no_pick_entry_step")
        elif error is None or error > max_approach_error_m:
            reject("approach_error_above_limit")
        elif not trial.get("h5_saved") or not trial.get("h5_path"):
            reject("no_h5")
        elif match is None:
            reject("instruction_not_parsed")
        else:
            h5 = relative_h5(dataset, trial["h5_path"])
            checkpoint = re.search(r"(checkpoint_\d+)\.h5$", h5).group(1)
            videos = sorted(str(p.relative_to(dataset)) for p in (dataset / h5).parent.glob(f"*_{checkpoint}.*")
                            if p.suffix in (".mp4", ".mkv"))
            found.append(dict(
                template=SEGMENT_TEMPLATE, source_template=DOOR_TEMPLATE,
                trial_record=str(path.relative_to(dataset)), h5=h5, h5_group="traj_0", videos=videos,
                # Rows 0..pick_entry_step: the observation at row k follows k actions, so the last row is the
                # robot at the approach pose; its action is the noop sent when the pick stage began.
                rows=[0, int(entry) + 1], source_steps=trial.get("steps"),
                instruction=f"Open the door to the {match['room']} and go to the {match['object']}",
                source_instruction=trial["instruction"], house_index=trial["house_index"], trial=trial["trial"],
                pickup_obj_name=trial.get("pickup_obj_name"), approach_error_m=round(float(error), 4),
                success=True, success_rule="door opened and the approach pose reached before the pick stage"))
    return found, rejected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="dataset name under $PART_BASELINE_ROOT/datasets")
    parser.add_argument("--max-approach-error-m", type=float, default=0.10)
    args = parser.parse_args()
    dataset = Path(os.environ["PART_BASELINE_ROOT"]) / "datasets" / args.name
    found, rejected = segments(dataset, args.max_approach_error_m)
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), dataset=args.name, template=SEGMENT_TEMPLATE,
               max_approach_error_m=args.max_approach_error_m, segments=len(found), rejected=rejected,
               note="derived from door chains that failed at the pick; recordings are not copied or changed",
               items=found)
    path = dataset / "salvage.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1) + "\n")
    tmp.replace(path)
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
