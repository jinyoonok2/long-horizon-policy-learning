"""Gate the ten-case replay pilot on recording integrity, then run the other nine."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

import h5py
import numpy as np

from navigation_opening.missions import digest, save
from navigation_opening.sequences.pilot import report


def finish(run):
    report(run)
    summary=json.loads((run/"summary.json").read_text())
    times={"generation_seconds":[],"cold_worker_wall_seconds":[]}
    for row in summary["cases"]:
        if row["state"]=="complete":
            for key in times:
                if row[key] is not None:times[key].append(row[key])
    summary["timing_summary"]={k:dict(count=len(v),minimum=float(min(v)),median=float(np.median(v)),
        p90=float(np.percentile(v,90)),maximum=float(max(v))) for k,v in times.items() if v}
    save(run/"summary.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="cases"},indent=2))


def advance(run):
    folder=run/"episodes/train_000"
    try:
        status=json.loads((folder/"status.json").read_text())
        value=json.loads((folder/"result.json").read_text())
        mission=value["mission"]
        reference=json.loads((folder/"reference/result.json").read_text())
        if status["state"]!="complete" or reference["actions"]<1 or mission["actions"]<1:
            raise ValueError("First case did not produce both reference and continuous physical execution")
        if mission["task_reset_count"]!=1 or mission["handoff_physics_preserved"] is not True:
            raise ValueError("Missing continuous-state handoff audit")
        with h5py.File(folder/"mission/trajectory.h5","r") as saved:
            count=len(saved["transitions"])
            if not saved.attrs["complete"] or len(saved["observations"])!=count+1 or count!=mission["actions"]:
                raise ValueError("Incomplete or misaligned first recording")
            if any("stage_id" not in node.attrs for node in saved["transitions"].values()):
                raise ValueError("Missing per-transition mission step identifiers")
        save(run/"integration_gate.json",dict(state="passed",requires_opening_success=False,
             first_full_chain_success=value["full_chain_success"],physical_failure_allowed=True))
    except Exception as error:
        save(run/"integration_gate.json",dict(state="blocked",error=str(error)))
        finish(run)
        raise
    jobs=json.loads((run/"jobs.json").read_text())
    if jobs.get("remaining_array"):
        raise FileExistsError("Remaining pilot already submitted")
    def submit(args):
        return subprocess.check_output(["sbatch","--parsable",*args],text=True).strip().split(";")[0]
    array=submit(["--array=1-9%2","--time=00:30:00","--constraint=rtx_4000_ada","--export=ALL,NAV_REPLAY_RUN="+str(run),
        "--output="+str(run/"logs/%A_%a.out"),"--error="+str(run/"logs/%A_%a.err"),
        str(run/"source/navigation_opening/slurm/replay_pilot.sh")])
    q=shlex.quote
    script=run/"tools/report.sh"
    script.write_text("#!/usr/bin/env bash\nset -euo pipefail\nsource /u/xna8aw/workspace/long-horizon-policy-learning/env.sh\n"
        +"export PYTHONPATH="+q(str(run/"source"))+':"$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces"\n'
        +'exec "$PART_PYTHON" '+q(str(run/"tools/advance_replay_pilot.py"))+" --report-only --run "+q(str(run))+"\n")
    final=submit(["--account=xna8aw_base","--partition=cpu","--cpus-per-task=1","--mem=8G","--time=00:10:00",
        "--dependency=afterany:"+array,"--job-name=replay10-report","--output="+str(run/"logs/report_%j.out"),
        "--error="+str(run/"logs/report_%j.err"),str(script)])
    jobs.update(remaining_array=array,remaining_indices=list(range(1,10)),concurrency=2,
                final_report_job=final,orchestrator_sha256=digest(run/"tools/advance_replay_pilot.py"))
    save(run/"jobs.json",jobs)
    finish(run)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--report-only",action="store_true")
    args=parser.parse_args();run=args.run.resolve()
    if args.report_only:finish(run)
    else:advance(run)


if __name__=="__main__":main()
