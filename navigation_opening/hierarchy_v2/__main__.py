"""Inspect/demo v2, validate its labels or run native executors with Qwen."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from .backend import Config,QwenSupervisor,ScriptedSupervisor
from .contracts import Goal,Limits,StepResult
from .evaluation import score
from .observations import CAMERAS,JOINTS
from .runtime import run


def demo():
    observation={k:np.zeros((8,12,3),dtype=np.uint8) for k in CAMERAS}
    observation["qpos"]={k:np.zeros(1) for k in JOINTS}
    state=dict(actions=0,opening=0,activations=[],cancellations=[])
    class Actions:
        def __init__(self,name):self.name=name
        def activate(self):state["activations"].append(self.name)
        def action(self,obs):return {"fixture_skill":self.name}
        def cancel(self):state["cancellations"].append(self.name)
        def check(self):raise AssertionError("V2 must not ask executors when the task is complete")
    def advance(action,skill):
        state["actions"]+=1
        state["opening"]+=skill=="open"
        return StepResult(observation)
    supervisor=ScriptedSupervisor(["navigate","continue","open","continue","finish"])
    result=run(Goal("Navigate to the door and open it","The door in the supplied task"),observation,
        supervisor,{name:lambda name=name:Actions(name) for name in ("navigate","open")},advance)
    result["evaluation"]=score(result,state["opening"]>=7,min(1.,state["opening"]/10))
    result.update(simulator_executed=False,learned_model_executed=False,
        decision_action_counts=[p["action_count"] for p in supervisor.packets],fixture_state=state)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);commands=p.add_subparsers(dest="command")
    commands.add_parser("inspect");commands.add_parser("demo")
    native=commands.add_parser("run")
    native.add_argument("--case",type=Path,required=True);native.add_argument("--checkpoint",type=Path,required=True)
    native.add_argument("--output",type=Path,required=True);native.add_argument("--target-description",required=True)
    native.add_argument("--config",type=Path,default=Path(__file__).with_name("config.json"))
    validate=commands.add_parser("validate-data")
    validate.add_argument("--train",type=Path,required=True);validate.add_argument("--development",type=Path,required=True)
    args=p.parse_args()
    if args.command in (None,"demo"):result=demo()
    elif args.command=="inspect":result=json.loads(Path(__file__).with_name("config.json").read_text())
    elif args.command=="validate-data":
        from .data import load_indices
        train,dev=load_indices(args.train,args.development)
        result=dict(schema="supervisor_v2_decision",training_examples=len(train),development_examples=len(dev),house_overlap=0,
                    validation="decision schema, label provenance and house split; images/token budget checked by preprocessing")
    else:
        from .native_runner import run_native
        config=json.loads(args.config.read_text())
        result=run_native(args.case,args.checkpoint,args.output,QwenSupervisor(Config(**config["model"])),
            target_description=args.target_description,limits=Limits(**config["control"]),record=config["record_trajectories"])
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
