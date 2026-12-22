"""Closed-loop evaluation of the onboard system over many houses: plan, run on one machine, table.

    python -m onboard.evaluate plan --output DIR --split val --n 100 --pointer URL --supervisor URL [--local navdp]
    python -m onboard.evaluate run --output DIR --slots 0:4 1:4      # GPU:episodes at once; safe to start again
    python -m onboard.evaluate summary --output DIR [--also OTHER_DIR]

Houses are taken in one random order fixed by the seed. A house counts when the sampler finds a start for the chain
(navigate -> closed door -> navigate -> pick); houses without one ("no_start", for example no door between two rooms) are
passed over, and the run ends when `n` houses counted. So two systems with the same plan seed meet the same houses,
starts and objects. Every house runs in its own process. A technical error (crash, time limit, server gone) is run once
more; a second one counts as a failed episode and is listed.
"""
import argparse
from collections import Counter, deque
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

DOOR_ONLY = ["sampler.nav_pick_fallback=false"]  # the main chain; houses without a door are passed over


def episode(output: Path, house: int) -> dict | None:
    files = sorted((output / "onboard" / f"house_{house}").glob("episode_*.json"))
    return json.loads(files[-1].read_text()) if files else None


def outcome_path(output: Path, house: int) -> Path:
    return output / "outcomes" / f"house_{house}.json"


def judge(output: Path, house: int, code: int | None) -> tuple[str, str]:
    """(done | no_start | technical, note) of a finished house process; code None = stopped at the time limit."""
    record = episode(output, house)
    if record is not None:
        failed = record["result"]["status"] == "error"
        return ("technical", record["result"]["reason"]) if failed else ("done", record["result"]["reason"])
    if code is None:
        return "technical", "time limit"
    trials = [json.loads(p.read_text()) for p in
              (output / f"house_{house}" / "chain_records" / f"house_{house}").glob("trial_*.json")]
    errors = [f"{t['exception_type']}: {t['exception_message']}" for t in trials if t.get("exception_type")]
    if errors or code != 0:
        return "technical", errors[-1] if errors else f"exit code {code}"
    return "no_start", "the sampler found no start"


def plan(args):
    if (args.output / "plan.json").exists():
        raise FileExistsError(args.output / "plan.json")
    houses = args.houses or [int(h) for h in np.random.default_rng(args.seed).permutation(args.pool)]
    value = dict(name=args.output.name, purpose=args.purpose, split=args.split, houses=houses, count=args.n or len(houses),
                 samples_per_house=1, seed=args.seed, level=args.level, localization=args.localization,
                 map_level=args.map_level, pointer=args.pointer, supervisor=args.supervisor, local=args.local,
                 max_actions=args.max_actions, overrides=DOOR_ONLY + args.set, output=str(args.output))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "plan.json").write_text(json.dumps(value, indent=1) + "\n")
    print(f"{value['count']} houses to count, order {houses[:8]} ...")


def run(args):
    output = args.output
    settings = json.loads((output / "plan.json").read_text())
    (output / "logs").mkdir(exist_ok=True)
    (output / "outcomes").mkdir(exist_ok=True)
    egl = dict(pair.split(":") for pair in args.egl)  # renderers count GPUs in their own order
    slots = [gpu for spec in args.slots for gpu in [spec.split(":")[0]] * int(spec.split(":")[1])]
    known = {int(p.stem.split("_")[1]): json.loads(p.read_text()) for p in (output / "outcomes").glob("house_*.json")}
    waiting = deque(i for i, h in enumerate(settings["houses"]) if h not in known)
    running = {}  # slot -> dict(process, index, started, attempt, log)

    def counted():
        return sum(o["status"] != "no_start" for o in known.values()) + len(running)

    def start(slot, index, attempt):
        house = settings["houses"][index]
        folder = output / f"house_{house}"
        if folder.exists():  # an interrupted or failed attempt: kept beside, never mixed with the new one
            folder.rename(output / f"house_{house}_old_{int(time.time())}")
        old = output / "onboard" / f"house_{house}"
        if old.exists():
            old.rename(output / "onboard" / f"old_{house}_{int(time.time())}")
        log = open(output / "logs" / f"house_{house}_{attempt}.log", "w")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=slots[slot], MUJOCO_EGL_DEVICE_ID=egl.get(slots[slot], slots[slot]),
                   ONBOARD_GPU=slots[slot],
                   RBY1_CUROBO_SERVER_URLS="local", PYTHONUNBUFFERED="1")
        process = subprocess.Popen([sys.executable, "-u", "-m", "onboard.rollout", "run", "--plan",
                                    str(output / "plan.json"), "--index", str(index)],
                                   stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        running[slot] = dict(process=process, index=index, started=time.time(), attempt=attempt, log=log)

    def stop_all(*_):
        for item in running.values():
            os.killpg(item["process"].pid, signal.SIGTERM)
        raise SystemExit("stopped; start again to go on")

    signal.signal(signal.SIGTERM, stop_all)
    signal.signal(signal.SIGINT, stop_all)
    last_start = 0.0
    while True:
        for slot, item in list(running.items()):
            code, late = item["process"].poll(), time.time() - item["started"] > args.timeout
            if code is None and not late:
                continue
            if code is None:
                os.killpg(item["process"].pid, signal.SIGKILL)
                item["process"].wait()
            item["log"].close()
            del running[slot]
            house = settings["houses"][item["index"]]
            status, note = judge(output, house, code)
            print(json.dumps(dict(house=house, status=status, note=note, minutes=round((time.time() - item["started"]) / 60, 1),
                                  attempt=item["attempt"], time=time.strftime("%H:%M:%S"))), flush=True)
            if status == "technical" and item["attempt"] == 1:
                start(slot, item["index"], 2)
                continue
            known[house] = dict(house=house, index=item["index"], status=status, note=note, attempts=item["attempt"])
            outcome_path(output, house).write_text(json.dumps(known[house]) + "\n")
        # One start at a time: every process first reads the 20 GB MolmoBot file.
        free = [s for s in range(len(slots)) if s not in running]
        if free and waiting and counted() < settings["count"] and time.time() - last_start > args.gap:
            start(free[0], waiting.popleft(), 1)
            last_start = time.time()
        if not running and (not waiting or counted() >= settings["count"]):
            break
        time.sleep(2)
    print("finished", json.dumps(Counter(o["status"] for o in known.values())), flush=True)


def wilson(k: int, n: int, z: float = 1.96) -> str:
    if not n:
        return "-"
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = {100 * p:.0f} % ({100 * max(0, centre - half):.0f}-{100 * min(1, centre + half):.0f})"


def stages(record: dict) -> dict:
    score, result = record["score"], record["result"]
    acts, claimed, success = result["activations"], bool(result["claimed_complete"]), bool(score["success"])
    # "opened": 67 % of the hinge's range as the simulator's door task counts it, or wide enough that the robot got through
    return dict(door_tried=acts["open"] > 0, door_opened=bool(score["door_ever_open"] or score["entered_target_room"]),
                room_entered=bool(score["entered_target_room"]), pick_tried=acts["pick"] > 0,
                lifted_once=bool(score["lifted_ever"]), success=success, success_and_said_so=success and claimed,
                false_finish=claimed and not success, missed_finish=success and not claimed)


def direction(record: dict) -> bool | None:
    """Was the first push/pull choice right?"""
    if not record["door_tries"] or record["door_is_pushed"] is None:
        return None
    return (record["door_tries"][0] == "push") == record["door_is_pushed"]


def summarize(output: Path) -> dict:
    known = sorted((json.loads(p.read_text()) for p in (output / "outcomes").glob("house_*.json")), key=lambda o: o["index"])
    records = {o["house"]: episode(output, o["house"]) for o in known if o["status"] == "done"}
    technical = [o for o in known if o["status"] == "technical"]
    rows = {h: stages(r) for h, r in records.items()}
    n = len(rows) + len(technical)  # a technical error counts as failed at every stage
    names = list(next(iter(rows.values()))) if rows else []
    table = {name: wilson(sum(r[name] for r in rows.values()), n) for name in names}
    first = [d for d in map(direction, records.values()) if d is not None]
    return dict(name=output.name, counted=n, passed_over=sum(o["status"] == "no_start" for o in known), table=table,
                first_direction_right=wilson(sum(first), len(first)),
                ended=dict(Counter(r["result"]["reason"] for r in records.values()).most_common()),
                technical=[(o["house"], o["note"]) for o in technical],
                minutes_per_episode=round(float(np.mean([r["seconds"] for r in records.values()])) / 60, 1) if records else None,
                actions_per_episode=round(float(np.mean([r["result"]["actions"] for r in records.values()]))) if records else None,
                handovers=handover_errors(records.values()), rows=rows)


def handover_errors(records) -> dict:
    """Median errors where the robot stood when an open or pick began (records only; see onboard.rollout)."""
    out = {}
    for skill in ("open", "pick"):
        rows = [h for r in records for h in r.get("handovers") or [] if h.get("skill") == skill and "distance_error_m" in h]
        if rows:
            out[skill] = dict(n=len(rows), **{f"median_abs_{k}": round(float(np.median(
                [abs(h[k]) for h in rows if h.get(k) is not None] or [np.nan])), 3)
                for k in ("distance_error_m", "facing_error_rad", "target_error_m")})
    return out


def summary(args):
    results = [summarize(folder) for folder in [args.output, *args.also]]
    for result in results:
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
        (Path(args.output) / f"summary_{result['name']}.json").write_text(json.dumps(result, indent=1) + "\n")
    for other in results[1:]:  # same houses, two systems
        both = sorted(set(results[0]["rows"]) & set(other["rows"]))
        a, b = ([r["rows"][h]["success"] for h in both] for r in (results[0], other))
        print(json.dumps(dict(compared=[results[0]["name"], other["name"]], houses=len(both), first_only=sum(
            x and not y for x, y in zip(a, b)), second_only=sum(y and not x for x, y in zip(a, b)))))


def check():
    """The controller on fake house processes: order, passing over, one repeat of technical errors, going on later."""
    import tempfile
    global subprocess
    real = subprocess
    good = dict(result=dict(status="claimed_complete", reason="supervisor_claimed_complete", claimed_complete=True, actions=10,
                            activations=dict(open=1, pick=1)), seconds=60, door_tries=["push"], door_is_pushed=True,
                score=dict(success=True, door_ever_open=True, entered_target_room=True, lifted_ever=True),
                handovers=[dict(skill="open", distance_error_m=0.05, facing_error_rad=-0.1, target_error_m=0.02),
                           dict(skill="pick", distance_error_m=-0.2, facing_error_rad=0.3, target_error_m=None)])
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "eval"
        plan(argparse.Namespace(output=output, houses=list(range(10, 20)), seed=0, pool=0, purpose="check", split="val", n=4,
                                level="R", localization="base", map_level="base", pointer=None, supervisor="rule",
                                local="astar", max_actions=None, set=[]))

        class Fake:
            Popen, STDOUT = None, real.STDOUT

        def popen(command, **kwargs):  # house 11: no start; 12: crashes once; 13: crashes always
            house = 10 + int(command[-1])
            target = output / "onboard" / f"house_{house}" / "episode_0.json"
            again = len(list((output / "logs").glob(f"house_{house}_*.log"))) > 1
            code = {11: "", 12: "raise SystemExit(1)", 13: "raise SystemExit(1)"}.get(house)
            if code is None or (house == 12 and again):
                code = f"import pathlib; p = pathlib.Path({str(target)!r}); p.parent.mkdir(parents=True); p.write_text({json.dumps(good)!r})"
            return real.Popen([sys.executable, "-c", code], start_new_session=True)

        Fake.Popen = staticmethod(popen)
        subprocess = Fake
        try:
            run(argparse.Namespace(output=output, slots=["0:2"], egl=[], timeout=60, gap=0))
        finally:
            subprocess = real
        result = summarize(output)
        assert result["counted"] == 4 and result["passed_over"] == 1 and [t[0] for t in result["technical"]] == [13], result
        assert result["table"]["success"].startswith("3/4") and sorted(result["rows"]) == [10, 12, 14], result
        assert result["handovers"]["open"] == dict(n=3, median_abs_distance_error_m=0.05, median_abs_facing_error_rad=0.1,
                                                   median_abs_target_error_m=0.02), result["handovers"]
        assert result["handovers"]["pick"]["median_abs_distance_error_m"] == 0.2, result["handovers"]
    print("evaluate check passed")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", default="val", choices=("train", "val"))
    p.add_argument("--n", type=int, default=0, help="houses that must count; default all of --houses")
    p.add_argument("--houses", type=int, nargs="*", help="fixed list instead of the random order")
    p.add_argument("--pool", type=int, default=1000, help="house numbers 0 .. pool-1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--level", default="R", choices=("R", "O1", "O2"))
    p.add_argument("--localization", default="base")
    p.add_argument("--map-level", default="base")
    p.add_argument("--pointer", help="URL of pointing.serve; {gpu} = the house's GPU")
    p.add_argument("--supervisor", default="rule", help="rule, or the URL of supervisor.serve; {gpu} = the house's GPU")
    p.add_argument("--local", default="astar", choices=("astar", "navdp"))
    p.add_argument("--max-actions", type=int)
    p.add_argument("--purpose", default="closed-loop evaluation")
    p.add_argument("--set", action="append", default=[])
    r = sub.add_parser("run")
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--slots", nargs="+", required=True, help="GPU:episodes at once, for example 0:4 1:4")
    r.add_argument("--egl", nargs="*", default=[], help="GPU:EGL device where they differ")
    r.add_argument("--timeout", type=float, default=7200, help="seconds per house")
    r.add_argument("--gap", type=float, default=20, help="seconds between two starts")
    s = sub.add_parser("summary")
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--also", type=Path, nargs="*", default=[])
    sub.add_parser("check")
    args = parser.parse_args()
    {"plan": plan, "run": run, "summary": summary, "check": lambda _: check()}[args.cmd](args)


if __name__ == "__main__":
    main()
