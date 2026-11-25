"""Review finished episodes and submit the next stage only if its conditions hold.

smoke    -> recovery test: all episodes technically complete, opening reached, queries on cadence
recovery -> collection:    at least 10 episodes used recover and at least half returned to a second opening
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def read(folder):
    values = []
    for e in json.loads((folder / "plan.json").read_text())["episodes"]:
        path = Path(e["args"][e["args"].index("--output") + 1])
        status = json.loads((path / "status.json").read_text()) if (path / "status.json").exists() else dict(state="missing")
        result = json.loads((path / "result.json").read_text()) if (path / "result.json").exists() else None
        values.append(dict(case_id=e["case_id"], arm=e["arm"], status=status, result=result))
    return values


def row(v):
    r = v["result"] or {}
    return dict(case_id=v["case_id"], arm=v["arm"], state=v["status"]["state"], error=v["status"].get("error"),
                control=r.get("status"), reason=r.get("reason"), actions=r.get("actions"), activations=r.get("activations"),
                evaluation=r.get("evaluation"), seconds=r.get("elapsed_seconds"))


def decide(stage, values):
    technical = [v for v in values if v["status"]["state"] != "complete" or not v["result"]]
    done = [v for v in values if v not in technical]
    used = lambda v, skill: v["result"]["activations"].get(skill, 0)
    if stage == "smoke":
        reached = sum(used(v, "open") > 0 for v in done)
        ok = not technical and reached >= 3
        return ok, dict(technical=len(technical), reached_opening=reached, required="0 technical, at least 3 reaching opening")
    recovered = [v for v in done if used(v, "recover") > 0]
    returned = [v for v in recovered if used(v, "open") >= 2]
    offset = [v for v in done if v["arm"] == "offset"]
    arrived = [v for v in offset if used(v, "open") > 0]
    ok = (len(recovered) >= 10 and len(returned) * 2 >= len(recovered) and len(technical) * 5 <= len(values)
          and len(arrived) * 3 >= len(offset) * 2)
    return ok, dict(offset=len(offset), offset_reached_opening=len(arrived), technical=len(technical), recover_used=len(recovered), returned_to_opening=len(returned),
                    opened_after_recovery=sum(bool(v["result"]["evaluation"]["recovered_success"]) for v in recovered),
                    required="at least 10 recoveries, half returning to opening, two thirds of offset episodes reaching opening, at most 20% technical")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("smoke", "recovery"), required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--next", action="append", default=[], help="shell command submitted when the gate passes")
    a = p.parse_args()
    values = read(a.run)
    ok, facts = decide(a.stage, values)
    record = dict(stage=a.stage, passed=ok, facts=facts, episodes=[row(v) for v in values], submitted=[])
    (a.run / "gate.json").write_text(json.dumps(record, indent=2) + "\n")
    if ok:
        for command in a.next:
            out = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
            record["submitted"].append(dict(command=command, code=out.returncode, output=(out.stdout + out.stderr)[-800:]))
            (a.run / "gate.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    sys.exit(0 if all(s["code"] == 0 for s in record["submitted"]) else 1)


if __name__ == "__main__":
    main()
