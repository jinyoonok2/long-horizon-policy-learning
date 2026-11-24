"""Index observed skill decisions with an explicit observation-only input whitelist.

Labels imitate the fixed coordinator, not an optimal expert. Failed episodes and
terminal aborts remain distinct from successful completion. Evaluation examples
are written separately and must never be loaded for training.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import h5py

from .missions import digest, load, save


CAMERAS = ("head_camera", "wrist_camera_l", "wrist_camera_r")
JOINTS = ("torso", "left_arm", "right_arm", "left_gripper", "right_gripper", "head")
INPUT_PATHS = tuple("inputs/"+key for key in CAMERAS) + tuple("inputs/qpos/"+key for key in JOINTS)


def observation_indices(skills, *, stride=10):
    if stride < 1:
        raise ValueError("Stride must be positive")
    chosen = set(range(0, len(skills), stride)) | {len(skills)}
    for index in range(1, len(skills)):
        if skills[index] != skills[index-1]:
            chosen.update(range(max(0, index-3), min(len(skills)+1, index+4)))
    return sorted(chosen)


def build(run):
    run = Path(run).resolve()
    collection = json.loads((run/"collection.json").read_text())
    rows = {p:[] for p in ("train", "development", "evaluation")}
    episodes, excluded = [], []
    houses = {p:set() for p in rows}
    for case in collection["cases"]:
        partition = case["data_partition"]
        if partition not in rows:
            raise ValueError("Unknown data partition")
        if digest(case["path"]) != case["sha256"]:
            raise ValueError("Frozen planner-data case changed")
        mission, _ = load(case["path"])
        expected_role = "evaluation" if partition == "evaluation" else "development"
        if mission["purpose"] != expected_role or case["purpose"] != expected_role:
            raise ValueError("Training/evaluation source role mismatch")
        house = mission["house_index"]
        houses[partition].add(house)
        folder = run/"episodes"/case["case_id"]
        try:
            result = json.loads((folder/"result.json").read_text())
            with h5py.File(folder/"trajectory.h5", "r") as saved:
                transitions, observations = saved["transitions"], saved["observations"]
                if not saved.attrs.get("complete") or len(observations) != len(transitions)+1:
                    raise ValueError("Incomplete or misaligned recording")
                skills = [str(transitions[key].attrs["skill"]) for key in sorted(transitions)]
                if any(skill not in ("navigate", "open") for skill in skills):
                    raise ValueError("Unknown executed skill")
                samples = []
                for index in observation_indices(skills):
                    obs = observations[f"{index:06d}"]
                    if any(path not in obs for path in INPUT_PATHS):
                        raise ValueError("Planner input whitelist missing from recording")
                    label = skills[index] if index < len(skills) else (
                        "stop_success" if result["full_chain_success"] else "abort")
                    samples.append(dict(case_id=case["case_id"], data_partition=partition, house_index=house,
                        trajectory=str(folder/"trajectory.h5"), observation=index,
                        history=[max(0,index-10),max(0,index-5),index],
                        input_paths=list(INPUT_PATHS),
                        instruction="Navigate to the target door, then "+mission["instruction"][0].lower()+mission["instruction"][1:],
                        previous_skill=skills[index-1] if index else "none", elapsed_actions=index,
                        label=label, label_source="fixed_framework_state_coordinator"))
                rows[partition].extend(samples)
            episodes.append(dict(case_id=case["case_id"], data_partition=partition, house_index=house,
                full_chain_success=result["full_chain_success"], samples=len(samples),
                teacher_demonstration_optimal=False))
        except (FileNotFoundError, OSError, ValueError, KeyError) as error:
            excluded.append(dict(case_id=case["case_id"], data_partition=partition, reason=str(error)))
    if any(houses[a] & houses[b] for a,b in (("train","development"),("train","evaluation"),("development","evaluation"))):
        raise ValueError("House leakage in planner dataset")
    output = run/"planner_data"
    output.mkdir(exist_ok=False)
    for partition, samples in rows.items():
        (output/(partition+".jsonl")).write_text("".join(json.dumps(row)+"\n" for row in samples))
    summary = dict(training_target="high_level_skill_selection", episodes=episodes, excluded_from_index=excluded,
        samples={p:len(v) for p,v in rows.items()}, labels={p:dict(Counter(r["label"] for r in v)) for p,v in rows.items()},
        input_paths=list(INPUT_PATHS), success_filter_applied=False,
        simulator_state_in_model_inputs=False, world_base_pose_in_model_inputs=False,
        labels_use_privileged_teacher=True, low_level_teacher_remains_native_privileged_baseline=True,
        evaluation_used_for_training=False, collection_sha256=digest(run/"collection.json"))
    save(output/"summary.json", summary)
    return {k:v for k,v in summary.items() if k not in ("episodes", "excluded_from_index")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.run), indent=2))


if __name__ == "__main__":
    main()
