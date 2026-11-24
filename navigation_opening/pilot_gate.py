"""Check that a pilot produced real, aligned navigation/opening recordings.

Mission failure is allowed. Missing opening actions or recording/reset errors
block expansion. This gate never filters cases by opening success.
"""

import argparse
import json
from pathlib import Path

import h5py


def check(run, case_id="development_000"):
    run = Path(run)
    if Path(case_id).name != case_id or case_id in ("", ".", ".."):
        raise ValueError("Expected a local collection case identifier")
    folder = run/"episodes"/case_id
    result = json.loads((folder/"result.json").read_text())
    if result.get("navigation_actions", 0) <= 0 or result.get("opening_actions", 0) <= 0:
        raise ValueError("Pilot did not execute both navigation and model opening actions")
    if result.get("task_reset_count") != 1 or not result.get("handoffs"):
        raise ValueError("Missing single-reset handoff audit")
    if not all(h.get("physics_preserved") is True for h in result["handoffs"]):
        raise ValueError("Physics was not preserved at handoff")
    with h5py.File(folder/"trajectory.h5", "r") as saved:
        actions = len(saved["transitions"])
        if not saved.attrs["complete"] or len(saved["observations"]) != actions+1:
            raise ValueError("Incomplete or misaligned trajectory")
        if actions != result["physical_actions"]:
            raise ValueError("Recorded actions differ from executed action count")
        skills = {step.attrs["skill"] for step in saved["transitions"].values()}
        if skills != {"navigate", "open"}:
            raise ValueError("Recorded trajectory does not contain both skills")
        for observation in saved["observations"].values():
            for camera in ("head_camera", "wrist_camera_l", "wrist_camera_r"):
                if observation[f"inputs/{camera}"].attrs["kind"] != "png":
                    raise ValueError("Camera frames were not recorded losslessly")
    return dict(state="passed", case_id=case_id, actions=actions, opening_success_required=False,
                pilot_full_chain_success=result["full_chain_success"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--case-id",action="append",help="Check each named pilot; may be repeated")
    args=parser.parse_args()
    try:
        results=[check(args.run, name) for name in (args.case_id or ["development_000"])]
        result=dict(state="passed", cases=results, opening_success_required=False)
    except Exception as error:
        (args.run/"pilot_gate.json").write_text(json.dumps(dict(state="blocked",error=str(error)),indent=2)+"\n")
        raise
    (args.run/"pilot_gate.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
