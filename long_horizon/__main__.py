"""Inspect tasks, or run one native episode."""
import argparse
import json
from pathlib import Path
from .tasks import TASKS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect")
    r = commands.add_parser("run")
    r.add_argument("--case", type=Path, required=True)
    r.add_argument("--checkpoint", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--arm", choices=("teacher", "fixed", "early", "offset", "qwen", "schedule"), default="teacher")
    r.add_argument("--early-distance", type=float, default=1.2, help="metres from the approach pose")
    r.add_argument("--goal-offset", type=float, nargs=3, default=(-.45, .35, .6), metavar=("FORWARD", "LATERAL", "YAW"))
    r.add_argument("--opening-actions", type=int, default=400)
    r.add_argument("--perturb", choices=("none", "offset"), default="none",
                   help="environment perturbation for any supervisor: the first navigation parks at --goal-offset")
    r.add_argument("--arrival-handoff", action="store_true",
                   help="qwen arm: the navigation arrival report starts opening; Qwen decides everything else")
    r.add_argument("--navigation", choices=("astar", "navdp"), default="astar",
                   help="navigation skill: assisted A* (map) or pretrained NavDP (camera, no map)")
    r.add_argument("--navdp-model-root", type=Path, help="pinned NavDP download (required for --navigation navdp)")
    r.add_argument("--navdp-no-align", action="store_true",
                   help="NavDP stops inside its 0.5 m goal zone without the straight oracle-pose alignment")
    r.add_argument("--handle-locator", type=Path, help="locator.pt for --navdp-align learned")
    r.add_argument("--navdp-align", choices=("approach", "none", "handle", "learned"),
                   help="inside NavDP's 0.5 m zone: straight to the oracle approach pose (default), hold still "
                        "(= --navdp-no-align), or face the handle from 1.2-1.5 m (simulator handle position, or "
                        "'learned': located from the head camera by --handle-locator)")
    r.add_argument("--model")
    r.add_argument("--base-url")
    a = p.parse_args()
    if a.command == "inspect":
        print(json.dumps({n: dict(commands=t.commands, transitions=t.transitions, votes=t.votes, cadence=t.cadence,
                                  history_offsets=t.history_offsets) for n, t in TASKS.items()}, indent=2))
        return
    from .environment import run_case
    from .supervisor.qwen import QwenSupervisor
    from .supervisor.scripted import ArrivalHandoff, DoorTeacher, FixedSchedule

    def supervisor(truth):
        if a.arm == "qwen":
            qwen = QwenSupervisor(TASKS["nav_open_door"], a.model, a.base_url)
            return ArrivalHandoff(qwen, truth) if a.arrival_handoff else qwen
        if a.arm == "schedule":
            return FixedSchedule(truth, opening_actions=a.opening_actions)
        return DoorTeacher(truth, profile="door_" + a.arm, opening_actions=a.opening_actions,
                           recoveries=0 if a.arm == "fixed" else 2, dwell=0 if a.arm == "fixed" else 3,
                           early_distance_m=a.early_distance if a.arm == "early" else None,
                           accept_goal=a.arm == "offset")
    if a.navigation == "navdp" and a.navdp_model_root is None:
        raise SystemExit("--navigation navdp needs --navdp-model-root")
    result = run_case(a.case, a.checkpoint, a.output, supervisor, label=a.arm,
                      navdp_model_root=a.navdp_model_root if a.navigation == "navdp" else None,
                      handle_locator=a.handle_locator,
                      navdp_align={"approach": True, "none": False, "handle": "handle", "learned": "learned"}[
                          a.navdp_align or ("none" if a.navdp_no_align else "approach")],
                      goal_offset=tuple(a.goal_offset) if a.arm == "offset" or a.perturb == "offset" else None)
    print(json.dumps({k: v for k, v in result.items() if k != "events"}, indent=2, default=str))


if __name__ == "__main__":
    main()
