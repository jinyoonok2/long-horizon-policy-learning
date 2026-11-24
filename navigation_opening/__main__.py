"""Inspect/demo contracts, freeze a development case, or run the native adapter."""

import argparse
import json
from pathlib import Path
from .contracts import Evidence, Frame, Mission, Skill
from .coordinator import Coordinator
from .planners import FixedPlanner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect")
    commands.add_parser("demo")
    prepare = commands.add_parser("prepare", help="Freeze a native Train episode with a navigation start")
    prepare.add_argument("--episode", type=Path, required=True)
    prepare.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "YAW"), required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--purpose", choices=("development", "evaluation"), default="development")
    sample = commands.add_parser("sample-start", help="Prepare a farther Train start using closed-door geometry, without executing policies")
    sample.add_argument("--episode",type=Path,required=True)
    sample.add_argument("--output",type=Path,required=True)
    sample.add_argument("--seed",type=int,default=42)
    sample.add_argument("--purpose", choices=("development", "evaluation"), default="development")
    sample.add_argument("--minimum-path",type=float,default=2.)
    sample.add_argument("--maximum-path",type=float,default=8.)
    dataset = commands.add_parser("build-dataset", help="Freeze local Train/Val navigation-to-opening cases")
    dataset.add_argument("--inventory", type=Path, required=True)
    dataset.add_argument("--assets", type=Path, required=True)
    dataset.add_argument("--output", type=Path, required=True)
    dataset.add_argument("--train-count", type=int, default=20)
    dataset.add_argument("--eval-count", type=int, default=20)
    dataset.add_argument("--distance", type=float, default=1.)
    dataset.add_argument("--seed", type=int, default=42)
    stage = commands.add_parser("stage-dataset-scenes", help="Download official scene packages for unresolved selected cases")
    stage.add_argument("--dataset", type=Path, required=True)
    stage.add_argument("--assets", type=Path, required=True)
    stage.add_argument("--cache", type=Path, required=True)
    for name in ("preflight", "run"):
        command = commands.add_parser(name)
        command.add_argument("--case", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "run":
            command.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "sample-start":
        from .start_sampling import sample, SamplingLimits
        print(json.dumps(sample(args.episode,args.output,seed=args.seed,purpose=args.purpose,
                               limits=SamplingLimits(minimum_path_m=args.minimum_path,maximum_path_m=args.maximum_path)),indent=2))
        return
    if args.command == "stage-dataset-scenes":
        from .dataset import stage_scenes
        print(json.dumps(stage_scenes(args.dataset, args.assets, args.cache), indent=2))
        return
    if args.command == "build-dataset":
        from .dataset import build
        print(json.dumps(build(args.inventory, args.assets, args.output,
                               train_count=args.train_count, eval_count=args.eval_count,
                               distance=args.distance, seed=args.seed), indent=2))
        return
    if args.command == "prepare":
        from .missions import prepare
        print(json.dumps(prepare(args.episode, args.output, args.start, seed=args.seed,
                                 purpose=args.purpose), indent=2))
        return
    if args.command in ("preflight", "run"):
        from .runner import run
        print(json.dumps(run(args.case, args.output, checkpoint=getattr(args, "checkpoint", None),
                             preflight=args.command == "preflight"), indent=2))
        return
    config = json.loads((Path(__file__).parent / "configs/baseline.json").read_text())
    if args.command == "inspect":
        print(json.dumps(config, indent=2))
        return

    class ScriptedExecutor:
        def __init__(self, name):
            self.name = name

        def activate(self, target):
            self.target = target

        def action(self, observation):
            return {"scripted_skill": self.name, "target": self.target}

    runner = Coordinator(Mission("Navigate to door A and open it", "door_a"), FixedPlanner(),
                         {skill: ScriptedExecutor(skill.value) for skill in (Skill.NAVIGATE, Skill.OPEN)},
                         allowed_evidence_sources=("scripted_fixture",))
    actions = []
    for ready, opened in ((False, False), (True, False), (True, True)):
        action = runner.tick(Frame({}, Evidence(ready, opened, "scripted_fixture")))
        if action is not None:
            actions.append(action)
    print(json.dumps(dict(mode="scripted_contract_demo", simulator_executed=False,
                          llm_called=False, task_success_measured=False,
                          contract_status=runner.status, actions=actions, events=runner.events), indent=2))


if __name__ == "__main__":
    main()
