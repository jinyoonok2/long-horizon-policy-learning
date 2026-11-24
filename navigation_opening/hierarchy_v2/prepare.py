"""Freeze both teacher campaigns and export observation-grounded v2 decisions.

Stage identity is not used as the answer. Continue requires an unfinished
recorded state; open requires the audited physical alignment handoff; finish
requires native success at that observation. This is teacher imitation, not
validation of transfer from recorded commands to live MolmoBot.
"""
import argparse
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
from PIL import Image

from ..missions import digest, save
from ..curation import validate_clean
from ..hierarchy.phase_data import split_cases
from .data import SCHEMA, load_indices, validate_sample
from .observations import CAMERAS, JOINTS


PROFILE = "audited_recorded_teacher_decisions_v1"


def freeze(runs, parent_split, output, seed=20261122, *, successful_only=False, clean_recordings=None):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve existing v2 datasets")
    parent_split = Path(parent_split).resolve()
    original = json.loads(parent_split.read_text())
    if digest(parent_split) != json.loads((parent_split.parent / "receipt.json").read_text())["split_sha256"]:
        raise ValueError("Original house split changed")
    old = {c["house"]: c["partition"] for c in original["cases"]}
    cases, manifests, seen = [], [], set()
    for run in map(lambda p: Path(p).resolve(), runs):
        plan = json.loads((run / "plan.json").read_text())
        if plan["source_split"] != "train":
            raise ValueError("Only official Train-source recordings are allowed")
        fresh = [c for c in plan["cases"] if c["source"]["house"] not in old]
        # Select held-out houses from every attempted case, before reading outcomes.
        new_split = split_cases(fresh, seed=seed) if fresh else {}
        for c in plan["cases"]:
            source = c["source"]
            house = source["house"]
            if house in seen or source["source_split"] != "train":
                raise ValueError("Repeated house or non-Train source")
            seen.add(house)
            cases.append(dict(case_id=c["case_id"], house=house, run=str(run),
                instruction=source["task_description"],
                partition=old[house] if house in old else new_split[c["case_id"]],
                source_identity={k: source.get(k) for k in ("h5_sha256", "trajectory", "h5", "part")}))
        manifests.append(dict(run=str(run), plan_sha256=digest(run / "plan.json")))
    if not set(old).issubset(seen):
        raise ValueError("The original split must be preserved in full")
    assignments=[dict(case_id=c['case_id'],house=c['house'],partition=c['partition']) for c in cases]
    excluded=[]
    if successful_only:
        selected=[]
        for case in cases:
            folder=Path(case['run'])/'episodes'/case['case_id']
            status=json.loads((folder/'status.json').read_text())
            if status['state']!='complete':
                excluded.append(dict(case_id=case['case_id'],house=case['house'],reason=status['state']))
                continue
            result_path=folder/'result.json'
            result=json.loads(result_path.read_text())
            if result.get('full_chain_success') is not True:
                excluded.append(dict(case_id=case['case_id'],house=case['house'],reason='task_unsuccessful'))
                continue
            selected.append(dict(case,expected_success=True,selected_result_sha256=digest(result_path)))
        cases=selected
        if not cases:raise ValueError('No successful missions eligible')
    clean_root=None;clean_hash=None
    if clean_recordings is not None:
        if not successful_only:raise ValueError('A clean success corpus requires success-only selection')
        clean_root=Path(clean_recordings).resolve();clean=validate_clean(clean_root)
        by_id={c['case_id']:c for c in clean['cases']}
        if set(by_id)!={c['case_id'] for c in cases}:raise ValueError('Clean corpus differs from selected successes')
        for case in cases:
            curated=by_id[case['case_id']]
            if (curated['house']!=case['house'] or curated['partition']!=case['partition']
                    or curated['result_sha256']!=case['selected_result_sha256']):
                raise ValueError('Clean corpus changed source identity or house assignment')
            case['recording_directory']=str(clean_root/'episodes'/case['case_id'])
            case['expected_recording_identity']=curated['recording_identity']
        clean_hash=digest(clean_root/'manifest.json')
    value = dict(schema=SCHEMA, profile=PROFILE, runs=manifests, cases=cases, seed=seed,
        clean_recordings=str(clean_root) if clean_root else None,clean_manifest_sha256=clean_hash,
        parent_split=str(parent_split), parent_split_sha256=digest(parent_split),
        split_selected_before_outcomes=True, official_val_used=False,
        successful_only=successful_only,outcome_filter_applied=successful_only,
        house_assignments_before_outcome_filter=assignments,excluded_cases=excluded,
        case_selection='successful_missions_only' if successful_only else 'all_completed_recordings',
        expected_selected_recordings=len(cases) if successful_only else None,
        cadence=5, history_offsets=[20, 10, 0], command_history=8,
        image_max_side=640, boundary_supplements=True,
        alignment="recorded navigation preparation; physical aligned state required for open label",
        failure_terminals="unlabeled, not automatically stop or finish",
        live_molmobot_readiness_validated=False,
        teacher_commands="reconstructed from past executed stages and the declared query schedule" )
    output.mkdir(parents=True)
    save(output / "split.json", value)
    save(output / "receipt.json", dict(split_sha256=digest(output / "split.json")))
    return value


def decision_specs(skills, successes, steps, cadence=5):
    """Return targets and causal issued-command contexts, without images."""
    n = len(skills)
    if len(successes) != n + 1 or not n or successes[0]:
        raise ValueError("Invalid initial/transition scoring alignment")
    if any(s not in {"navigate", "align", "replay_opening"} for s in skills):
        raise ValueError("Unknown teacher action stage")
    ordering = {"navigate": 0, "align": 1, "replay_opening": 2}
    if skills[0] != "navigate" or any(ordering[b] < ordering[a] for a,b in zip(skills, skills[1:])):
        raise ValueError("Teacher task order differs")
    opening = next((i for i,s in enumerate(skills) if s == "replay_opening"), None)
    if opening is not None:
        alignment = next((s for s in steps if s["kind"] == "align"), None)
        if not alignment or not alignment["success"] or not all(s["success"] for s in steps if s["kind"] == "navigate"):
            raise ValueError("Opening label requires a successful physical navigation/alignment audit")
        metrics = alignment["metrics"]
        if metrics.get("stable_frames",0) < metrics["tolerances"]["stable_frames"]:
            raise ValueError("Opening handoff was not stably aligned")
    first_success = next((i for i,v in enumerate(successes) if v), None)
    if first_success is not None and (opening is None or first_success <= opening):
        raise ValueError("Success precedes opening execution")
    end = first_success if first_success is not None else n
    nav_end = opening if opening is not None else end
    schedule = [(i, "navigate" if i == 0 else "continue") for i in range(0, nav_end, cadence)]
    if opening is not None:
        schedule.append((opening, "open"))
        schedule.extend((i, "continue") for i in range(opening + cadence, end, cadence))
    if first_success is not None:
        schedule.append((first_success, "finish"))
    candidates = {i: (target, "cadence" if i % cadence == 0 else "exact_boundary") for i,target in schedule}
    # Real recorded near-boundary negatives. These are supplemental observations,
    # not claims that the online runtime queried at these extra instants.
    for boundary in [x for x in (opening, first_success) if x is not None]:
        for i in (boundary-2, boundary-1):
            if 0 < i < end and i != opening and not successes[i]:
                candidates.setdefault(i, ("continue", "boundary_negative"))
    result = []
    issued = [dict(action_count=i,command=c) for i,c in schedule]
    for i,(target,origin) in sorted(candidates.items()):
        current = "idle" if i == 0 else "open" if opening is not None and i > opening else "navigate"
        before = bisect_left([x["action_count"] for x in issued], i)
        result.append(dict(observation=i, target=target, sample_origin=origin,
            current_skill=current, skill_action_count=i-opening if current=="open" else i,
            recent_commands=issued[max(0,before-8):before]))
    return result


def export_episode(case, output):
    output = Path(output)
    folder = Path(case["recording_directory"]) if case.get("recording_directory") else Path(case["run"]) / "episodes" / case["case_id"]
    status = json.loads((folder / "status.json").read_text())
    if status["state"] != "complete":
        if case.get('expected_success'):raise ValueError('Selected successful recording is no longer complete')
        return dict(case_id=case["case_id"],house=case["house"],partition=case["partition"],excluded=status["state"])
    result = json.loads((folder / "result.json").read_text())
    if case.get('expected_success') and (result.get('full_chain_success') is not True
            or digest(folder/'result.json')!=case['selected_result_sha256']):
        raise ValueError('Selected successful outcome changed; do not export')
    path = folder / "mission/trajectory.h5"
    stat = path.stat()
    expected=case.get('expected_recording_identity')
    if expected:
        original=Path(case['run'])/'episodes'/case['case_id']/'mission/trajectory.h5'
        if (stat.st_size!=expected['bytes'] or stat.st_mtime_ns!=expected['mtime_ns']
                or (original.exists() and not os.path.samefile(original,path))):
            raise ValueError('Clean recording identity changed')
    rows, images = [], {}
    with h5py.File(path, "r") as source:
        transitions, observations = source["transitions"], source["observations"]
        metadata = json.loads(source.attrs["metadata_json"])
        identity = metadata["source"]
        if expected and hashlib.sha256(str(source.attrs['metadata_json']).encode()).hexdigest()!=expected['metadata_sha256']:
            raise ValueError('Clean recording metadata changed')
        if (not source.attrs["complete"] or len(observations) != len(transitions)+1
                or identity["house"] != case["house"] or identity["source_split"] != "train"):
            raise ValueError("Recording/source identity mismatch")
        for key, value in case["source_identity"].items():
            if value is not None and identity.get(key) != value:
                raise ValueError("Frozen official source changed: " + key)
        if float(identity.get("policy_dt_ms",100.)) != 100.:
            raise ValueError("The frozen history assumes a 100 ms control interval")
        outcome = json.loads(source.attrs["outcome_json"])
        if bool(outcome["success"]) != bool(result["full_chain_success"]):
            raise ValueError("Outcome receipts disagree")
        if case.get('expected_success') and not outcome['success']:
            raise ValueError('Failed mission forbidden by success-only selection')
        skills=[]
        for i in range(len(transitions)):
            t=transitions[f"{i:06d}"]
            if int(t.attrs["from_observation"])!=i or int(t.attrs["to_observation"])!=i+1:
                raise ValueError("Action/observation indices are misaligned")
            skills.append(str(t.attrs["skill"]))
        successes=[bool(observations[f"{i:06d}/scoring/native_opening_success"][()]) for i in range(len(observations))]
        if successes[-1] != bool(outcome["success"]):
            raise ValueError("Per-frame success differs from terminal outcome")
        specs=decision_specs(skills,successes,outcome["steps"])
        frames={}
        def frame(index, wrists):
            key=(index,wrists)
            if key in frames:return frames[key]
            obs=observations[f"{index:06d}/inputs"]
            cameras={}
            for camera in CAMERAS if wrists else CAMERAS[:1]:
                relative=f"images/{case['case_id']}/{index:06d}_{camera}.png"
                if relative not in images:
                    with Image.open(io.BytesIO(obs[camera][:].tobytes())) as raw:
                        image=raw.convert("RGB")
                    image.thumbnail((640,640),Image.Resampling.LANCZOS)
                    buffer=io.BytesIO();image.save(buffer,format="PNG")
                    encoded=buffer.getvalue();dest=output/relative
                    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(encoded)
                    images[relative]=dict(sha256=hashlib.sha256(encoded).hexdigest(),size=len(encoded))
                cameras[camera]=relative
            joints={name:np.asarray(obs["qpos"][name][:],dtype=float).tolist() for name in JOINTS}
            frames[key]=dict(action_count=index,cameras=cameras,joints=joints)
            return frames[key]
        for spec in specs:
            i=spec["observation"]
            indices=sorted({max(0,i-offset) for offset in (20,10,0)})
            packet=dict(schema=SCHEMA,instruction=case["instruction"],target_description="the target door to be opened",
                current_skill=spec["current_skill"],action_count=i,skill_action_count=spec["skill_action_count"],
                recent_commands=spec["recent_commands"],observation_history=[frame(j,j==i) for j in indices])
            row=dict(schema=SCHEMA,partition=case["partition"],house=case["house"],case_id=case["case_id"],
                observation=i,label_status="validated",label_source="simulator_training_label",
                label_profile=PROFILE,target={"command":spec["target"]},inputs=packet,
                provenance=dict(sample_origin=spec["sample_origin"],teacher_opening="recorded_absolute_actions",
                    live_molmobot_readiness_validated=False,commands_reconstructed=True,
                    success_used_only_as_training_target=True))
            validate_sample(row);rows.append(row)
        metadata_hash=hashlib.sha256(str(source.attrs["metadata_json"]).encode()).hexdigest()
    after=path.stat()
    if (stat.st_size,stat.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError("Source recording changed while exporting")
    index=output/"shards"/(case["case_id"]+".jsonl")
    index.parent.mkdir(exist_ok=True)
    index.write_text("".join(json.dumps(row,allow_nan=False)+"\n" for row in rows))
    image_index=index.with_suffix(".images.json");save(image_index,images)
    return dict(case_id=case["case_id"],house=case["house"],partition=case["partition"],
        success=bool(result["full_chain_success"]),samples=len(rows),labels=dict(Counter(r["target"]["command"] for r in rows)),
        index=str(index.relative_to(output)),image_index=str(image_index.relative_to(output)),
        images=len(images),image_bytes=sum(x["size"] for x in images.values()),source_recording=str(path),
        source_size=stat.st_size,source_mtime_ns=stat.st_mtime_ns,source_metadata_sha256=metadata_hash,
        source_result_sha256=digest(folder/"result.json"))


def materialize(output, workers=4):
    output=Path(output).resolve();plan=json.loads((output/"split.json").read_text())
    if digest(output/"split.json")!=json.loads((output/"receipt.json").read_text())["split_sha256"]:
        raise ValueError("V2 split changed")
    if (output/"dataset.json").exists():raise FileExistsError("Preserve existing dataset")
    for run in plan["runs"]:
        if digest(Path(run["run"])/"plan.json")!=run["plan_sha256"]:raise ValueError("Teacher plan changed")
    if plan.get('clean_recordings') and digest(Path(plan['clean_recordings'])/'manifest.json')!=plan['clean_manifest_sha256']:
        raise ValueError('Clean corpus manifest changed')
    save(output/"status.json",dict(state="materializing",workers=workers));began=time.perf_counter()
    reports=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(export_episode,c,str(output)) for c in plan["cases"]]
        for future in as_completed(futures):
            reports.append(future.result())
            save(output/"status.json",dict(state="materializing",cases_finished=len(reports),cases_total=len(futures),
                elapsed_seconds=time.perf_counter()-began))
            print(json.dumps(dict(cases_finished=len(reports),cases_total=len(futures))),flush=True)
    reports.sort(key=lambda r:r["case_id"])
    if plan.get('successful_only') and (len(reports)!=plan['expected_selected_recordings']
            or any(not r.get('success') or 'excluded' in r for r in reports)):
        raise ValueError('Success-only export must contain every selected successful mission and no failures')
    for partition in ("train","development"):
        with (output/(partition+".jsonl")).open("x") as stream:
            for r in reports:
                if r["partition"]==partition and "excluded" not in r:
                    stream.write((output/r["index"]).read_text())
    train,dev=load_indices(output/"train.jsonl",output/"development.jsonl")
    if not all(any(r["target"]["command"]==c for r in rows) for rows in (train,dev) for c in ("navigate","continue","open","finish")):
        raise ValueError("Both partitions require control boundaries and continuation")
    images={}
    for r in reports:
        if "excluded" not in r:images.update(json.loads((output/r["image_index"]).read_text()))
    save(output/"image_manifest.json",images)
    value=dict(schema=SCHEMA,profile=PROFILE,split_sha256=digest(output/"split.json"),episodes=reports,
        clean_recordings=plan.get('clean_recordings'),clean_manifest_sha256=plan.get('clean_manifest_sha256'),
        completed_recordings=sum("excluded" not in r for r in reports),
        successful_recordings=sum(r.get("success",False) for r in reports),
        partition_recordings={p:sum(r["partition"]==p and "excluded" not in r for r in reports) for p in ("train","development")},
        samples={"train":len(train),"development":len(dev)},
        labels={p:dict(Counter(r["target"]["command"] for r in rows)) for p,rows in [("train",train),("development",dev)]},
        houses={p:sorted({r["house"] for r in rows}) for p,rows in [("train",train),("development",dev)]},
        files_sha256={p:digest(output/p) for p in ("train.jsonl","development.jsonl","image_manifest.json")},
        prepared_images=len(images),prepared_image_bytes=sum(x["size"] for x in images.values()),
        all_completed_recordings_retained=not plan.get('successful_only',False),
        all_selected_recordings_retained=True,successful_only=plan.get('successful_only',False),
        outcome_filter_applied=plan.get('outcome_filter_applied',False),case_selection=plan.get('case_selection'),
        failed_terminal_stop_supervision=False,
        label_scope="recorded teacher decision imitation; live MolmoBot transfer unvalidated",
        control_history_reconstructed=True,exact_boundary_supplements=True,
        inputs_have_ground_truth=False,official_val_used=False,elapsed_seconds=time.perf_counter()-began)
    save(output/"dataset.json",value);save(output/"status.json",dict(state="ready",samples=value["samples"]))
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True);parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    try:value=materialize(args.dataset,args.workers)
    except BaseException as error:
        save(args.dataset/"status.json",dict(state="error",error_type=type(error).__name__,error=str(error)))
        raise
    print(json.dumps({k:v for k,v in value.items() if k not in ("episodes","houses")},indent=2))


if __name__=="__main__":main()
