"""Inspect the hierarchy, run its scripted demo, or route existing native executors."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from ..sequences.core import Step,Check
from .contracts import Mission
from .observations import CAMERAS,JOINTS
from .planners import FixedPlanner
from .runtime import run


def demo():
    observation={key:np.zeros((2,3,3),dtype=np.uint8) for key in CAMERAS}
    observation['qpos']={key:np.zeros(1) for key in JOINTS}
    class Task:
        def __init__(self):self.done=set()
        def step(self,action):
            self.done.add(action['skill'])
            return [observation],0.,[False],[False],{}
        def reset(self):raise AssertionError('No reset at handoff')
    task=Task()
    class Controller:
        def __init__(self,step):self.step=step
        def activate(self):pass
        def check(self):
            done=self.step.kind in task.done
            return Check(done,done,'fixture_completed' if done else '')
        def action(self,obs):return {'skill':self.step.kind}
    mission=Mission.sequence('Navigate to door A and open it','door_a',[
        Step('approach_door','navigate',5),Step('align_to_demo','align',5),Step('open_door','open',5)])
    result,_=run(task,observation,mission,FixedPlanner(),
                 {key:Controller for key in ('navigate','align','open')},feedback_source='scripted_fixture')
    return dict(result,simulator_executed=False,learned_model_executed=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command")
    commands.add_parser("demo",help="Scripted interface demo, no learned model or simulator")
    commands.add_parser("inspect",help="Inspect architecture configuration")
    config_default=Path(__file__).with_name("config.json")
    native=commands.add_parser("run",help="Use existing native A* and MolmoBot with a high-level planner")
    native.add_argument("--case",type=Path,required=True)
    native.add_argument("--output",type=Path,required=True)
    native.add_argument("--checkpoint",type=Path,required=True)
    native.add_argument("--planner",choices=("fixed","local-vlm","local-phase-vlm"),default="fixed")
    native.add_argument("--config",type=Path,default=config_default)
    decision=commands.add_parser("plan-recording",help="Query a finalized indexed observation without robot actions")
    decision.add_argument("--index",type=Path,required=True)
    decision.add_argument("--row",type=int,default=0)
    decision.add_argument("--planner",choices=("fixed","local-vlm","local-phase-vlm"),default="fixed")
    decision.add_argument("--config",type=Path,default=config_default)
    args=parser.parse_args()
    if args.command in (None,"demo"):
        result=demo()
    elif args.command=="inspect":
        result=json.loads(config_default.read_text())
    else:
        config=json.loads(args.config.read_text())
        if args.planner in ("local-vlm","local-phase-vlm"):
            from .local_vlm import Config,planner as local_planner
            fields={k:v for k,v in config["high_level"].items() if k!="backend"}
            if args.planner=="local-phase-vlm":
                from .phase_planner import planner as local_planner
            planner=local_planner(Config(**fields))
        else:planner=FixedPlanner()
        if args.command=="plan-recording":
            from .data import read_sample
            rows=args.index.read_text().splitlines()
            if args.row<0 or args.row>=len(rows):raise ValueError("Index row is out of range")
            sample=json.loads(rows[args.row]);inputs,teacher=read_sample(sample)
            choice=planner.choose(inputs["context"],inputs["observation_history"])
            result=dict(choice=asdict(choice),teacher_choice=teacher,
                        planner_profile=planner.profile,robot_actions_executed=False)
        else:
            from ..runner import run as run_native
            from ..coordinator import Limits as NativeLimits
            limits=config["limits"]
            result=run_native(args.case,args.output,checkpoint=args.checkpoint,high_level_planner=planner,
                limits=NativeLimits(total_actions=limits["total_actions"],decisions=limits["decisions"],
                                    attempts_per_skill=limits["attempts_per_step"],history_frames=limits.get("history_frames",3)))
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
