"""Index completed three-stage recordings; never open an active writer's HDF5."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from ..missions import digest, load as load_case, save
from ..planner_data import observation_indices
from ..sequences.pilot import load as load_run
from .observations import CAMERAS, JOINTS, INPUT_PATHS, visible
from .adapters import recorded_mission
from .contracts import decision_context
from ..sequences.core import Step

LABELS = {"navigate":"navigate", "align":"align", "replay_opening":"open"}


def build(run, output, *, partition, stride=10):
    if partition not in ("train", "development"):
        raise ValueError("Train-source generation supports train/development indexes, not official evaluation")
    run, plan = load_run(run)
    if plan["source_split"] != "train":
        raise ValueError("Expected a Train-only recorded-replay run")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve earlier index snapshots; choose a new output")
    samples, episodes, excluded = [], [], []
    houses = set()
    for case in plan["cases"]:
        house = case["source"]["house"]
        if house in houses:
            raise ValueError("This source index requires distinct houses")
        houses.add(house)
        folder = run/"episodes"/case["case_id"]
        status_path = folder/"status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {"state":"pending"}
        result_path = folder/"result.json"
        if status["state"] != "complete" or not result_path.exists():
            excluded.append(dict(case_id=case["case_id"], house=house, state=status["state"],
                                 reason="no_finalized_continuous_recording"))
            continue
        try:
            result = json.loads(result_path.read_text())
            case_path = folder/"inputs/mission/case.json"
            mission, _ = load_case(case_path)
            sequence = json.loads((folder/"inputs/sequence.json").read_text())
            specs = {step["id"]:step for step in sequence}
            symbolic = recorded_mission(mission, [Step(**step) for step in sequence])
            ordered_ids = [node.step.id for node in symbolic.nodes]
            path = folder/"mission/trajectory.h5"
            with h5py.File(path,"r") as saved:
                transitions, observations = saved["transitions"], saved["observations"]
                if not saved.attrs.get("complete") or len(observations) != len(transitions)+1:
                    raise ValueError("Incomplete or misaligned mission recording")
                keys = sorted(transitions)
                skills = [str(transitions[k].attrs["skill"]) for k in keys]
                ids = [str(transitions[k].attrs["stage_id"]) for k in keys]
                recorded_result = json.loads(saved.attrs["outcome_json"])
                if bool(recorded_result["success"]) != bool(result["full_chain_success"]):
                    raise ValueError("Recording outcome differs from episode result")
                order = [ordered_ids.index(step_id) for step_id in ids]
                if order != sorted(order):
                    raise ValueError("Recorded stages violate the declared sequence")
                for index, key in enumerate(keys):
                    attrs = transitions[key].attrs
                    if attrs["from_observation"] != index or attrs["to_observation"] != index+1:
                        raise ValueError("Recorded action/observation alignment differs")
                for skill, step_id in zip(skills, ids):
                    if skill not in LABELS or specs[step_id]["kind"] != skill:
                        raise ValueError("Executed stage differs from the declared sequence")
                selected = []
                for index in observation_indices(ids, stride=stride):
                    obs = observations[f"{index:06d}"]
                    if any(key not in obs for key in INPUT_PATHS):
                        raise ValueError("Planner camera/joint whitelist is missing")
                    final = index == len(skills)
                    label = ("finish" if result["full_chain_success"] else "stop") if final else LABELS[skills[index]]
                    step_id = label if final else ids[index]
                    if final:
                        prior = result["mission"]["steps"]
                        completed = {r["step_id"] for r in prior if r["success"]}
                        available = ["finish", "stop"] if result["full_chain_success"] else ["stop"]
                    else:
                        completed = set(ordered_ids[:ordered_ids.index(step_id)])
                        prior = [dict(step_id=key,success=True) for key in ordered_ids if key in completed]
                        available = [step_id, "stop"]
                    context = decision_context(symbolic, completed, prior, index, available,
                                               "framework_state_recorded_reference")
                    selected.append(dict(context=context,case_id=case["case_id"], house_index=house, data_partition=partition,
                        trajectory=str(path), observation=index, history=sorted({max(0,index-2),max(0,index-1),index}),
                        input_paths=list(INPUT_PATHS), label=label,
                        choice=dict(step_id=step_id,target=mission["target"]),
                        instruction=mission["instruction"], elapsed_actions=index,
                        previous_step=ids[index-1] if index else None,
                        outcome=bool(result["full_chain_success"]),
                        label_source="fixed_sequence_recorded_opening_teacher",
                        case_sha256=digest(case_path)))
            episode = dict(case_id=case["case_id"],house_index=house,
                samples=len(selected),full_chain_success=bool(result["full_chain_success"]),
                trajectory=str(path),trajectory_sha256=digest(path))
            samples.extend(selected)
            episodes.append(episode)
        except (FileNotFoundError,OSError,ValueError,KeyError) as error:
            excluded.append(dict(case_id=case["case_id"],house=house,state=status["state"],reason=str(error)))
    output.mkdir(parents=True)
    (output/(partition+".jsonl")).write_text("".join(json.dumps(row)+"\n" for row in samples))
    summary = dict(schema_version=1,run=str(run),plan_sha256=digest(run/"plan.json"),
        partition=partition,house_ids=sorted(houses),selected_cases=len(plan["cases"]),
        indexed_episodes=episodes,excluded=excluded,samples=len(samples),
        labels=dict(Counter(row["label"] for row in samples)),input_paths=list(INPUT_PATHS),
        data_sha256=digest(output/(partition+".jsonl")),success_filter_applied=False,
        recorded_replay_teacher=True,teacher_optimality_claim=False,
        raw_simulator_state_in_model_inputs=False,low_level_teacher_privileged=True,
        framework_feedback_in_model_context=True,observation_only_system=False,
        sampling="phase snapshots plus skill-switch boundaries; online decisions occur at boundaries",
        active_recordings_read=False,official_evaluation_used=False)
    save(output/"summary.json",summary)
    return summary


def read_sample(row):
    if row["input_paths"] != list(INPUT_PATHS):
        raise ValueError("Unrecognized model-input contract")
    if not row["history"] or any(type(i) is not int or i<0 or i>row["observation"] for i in row["history"]):
        raise ValueError("History must contain past/current observations only")
    frames=[]
    with h5py.File(row["trajectory"],"r") as source:
        if not source.attrs.get("complete"):
            raise ValueError("Cannot train from an active or partial recording")
        for index in row["history"]:
            obs=source[f"observations/{index:06d}/inputs"]
            payload={k:np.asarray(Image.open(io.BytesIO(obs[k][:].tobytes())).convert("RGB")) for k in CAMERAS}
            payload["qpos"]={k:obs["qpos"][k][:] for k in JOINTS}
            frames.append(dict(action_count=index,**visible(payload)))
    # Outcome/labels are returned separately and are never inserted into frames.
    return dict(context=row["context"],observation_history=frames),dict(row["choice"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--partition",choices=("train","development"),required=True)
    p.add_argument("--stride",type=int,default=10)
    a=p.parse_args();value=build(a.run,a.output,partition=a.partition,stride=a.stride)
    print(json.dumps({k:v for k,v in value.items() if k not in ("indexed_episodes","excluded","house_ids")},indent=2))


if __name__=="__main__":main()
