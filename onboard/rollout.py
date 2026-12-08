"""Simulator side of the baseline system (boundary file): run `onboard.runtime` episodes in chain scenes.

Scenes, robot starts and tasks come from the chain sampler, as in the training data. The robot is driven in
MolmoBot's command modes (relative base and arms, absolute grippers, torso height) without action noise, at
MolmoBot's 10 Hz. Per episode the rollout

1. turns raw observations into onboard observations (`Sensors`; levels R / O1 / O2),
2. turns the skills' map-frame base moves into body motion with the pose error (`Sensors.base_command`),
3. runs the course runtime (`long_horizon.core.runtime.run`) with the onboard system and a supervisor,
4. scores afterwards with simulator truth (door open, object lifted, judge_success); nothing is fed back.

Outputs per episode, next to the house's trajectories: `onboard/episode_<seed>.json` (runtime result, events,
skill status) and `onboard/episode_<seed>_truth.npz` (true and estimated pose per step; scoring only).

    python -m onboard.rollout cpu --house 1185 --level O1 --max-actions 400   # CPU plumbing check, no MolmoBot
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from long_horizon.core.contracts import Goal, StepResult
from long_horizon.core.runtime import run
from onboard import setup_map
from onboard.sensors import Sensors, unbatch, xyyaw

STORE = Path(os.environ.get("PART_BASELINE_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/baseline"))
MOLMOBOT = STORE.parent / "artifacts/models/pretrained/molmobot_rby1_multitask"
GEOMETRY = STORE / "prepared/approach/geometry.json"


def runtime_config(config, *, molmobot: bool):
    """Chain data-generation config -> the same scenes, driven like MolmoBot's evaluation config."""
    from chain_data.config import ChainPolicyConfig
    rc = config.robot_config
    rc.action_noise_config.enabled = False
    rc.command_mode.update(arm="joint_rel_position", gripper="joint_position",
                           base="holo_joint_rel_planar_position", torso="height")
    if config.policy_config is None:  # CPU: the sampler needs only the A* settings of the chain policy config
        config.policy_config = ChainPolicyConfig()
    object.__setattr__(config.policy_config, "policy_cls", OnboardPolicy)
    config.end_on_success = False
    OnboardPolicy.load_molmobot = molmobot
    return config


class OnboardPolicy:
    """Holds the loaded MolmoBot for the skills. Actions come from the runtime, not from get_action."""
    load_molmobot = False  # set by runtime_config (per worker process)

    def __init__(self, config, task=None):
        self.config, self.task, self.molmobot = config, task, None
        if self.load_molmobot:
            from olmo.eval.configure_molmo_spaces import MolmoBotRBY1DoorPlusOpenPolicyConfig
            policy_config = MolmoBotRBY1DoorPlusOpenPolicyConfig(checkpoint_path=str(MOLMOBOT))
            molmo_config = config.model_copy(update=dict(policy_config=policy_config))
            self.molmobot = policy_config.policy_cls(molmo_config, task)

    @staticmethod
    def add_auxiliary_objects(config, spec) -> None:
        """Same scene as the training chains: the chain expert's auxiliary bodies (pick grasp bodies)."""
        from chain_data.policy import ChainPolicy
        ChainPolicy.add_auxiliary_objects(config, spec)

    def reset(self):
        pass

    def get_action(self, observation):
        raise RuntimeError("OnboardPolicy acts only through onboard.rollout.run_episode")

    def get_info(self):
        return {}

    def get_phase(self):
        return "onboard"

    def get_all_phases(self):
        return {"onboard": 0}


def load_setup(house: int, split: str) -> dict:
    if not setup_map.store_path(house, split).exists():
        setup_map.save(setup_map.build(house, split))
    return setup_map.load(house, split)


def load_stand_rules():
    from onboard.skills import StandRule
    if not GEOMETRY.exists():
        return None
    values = json.loads(GEOMETRY.read_text())
    return {k: StandRule(**values[k]["rule"]) for k in ("door", "pick")}


def run_episode(task, molmobot, *, house: int, split: str, seed: int, level: str = "R",
                localization: str = "base", map_level: str = "base", pointer=None, supervisor="rule",
                output: Path | None = None, max_actions: int | None = None, skills_only=None):
    from onboard.runtime import TASK, OnboardSystem, RuleSupervisor
    from onboard.pointers import DiagnosticPointer
    raw, _ = task.reset()
    instruction = task.get_task_description()  # class A: what the user says
    sensors = Sensors(instruction, level=level, localization=localization, seed=seed,
                      dt=task.config.policy_dt_ms / 1000.0)
    obs = sensors.reset(raw)
    if pointer is None and level == "O2":
        pointer = DiagnosticPointer()
    system = OnboardSystem(obs, load_setup(house, split), map_level=map_level, seed=seed, pointer=pointer,
                           stand_rules=load_stand_rules(), molmobot=molmobot)
    spec = TASK
    if max_actions is not None:
        import dataclasses
        spec = dataclasses.replace(TASK, total_actions=max_actions)
    boss = RuleSupervisor(system) if supervisor == "rule" else supervisor(system)
    factories = system.factories()
    last = dict(raw=unbatch(raw))
    truth, statuses = [], []

    def advance(action, skill):
        command = dict(action)
        if "base" in command:
            command["base"] = sensors.base_command(command["base"], last["raw"])
        step_raw, _reward, _terminated, _truncated, _info = task.step(command)
        last["raw"] = unbatch(step_raw)
        observation = sensors.read(step_raw)
        system.observe(observation)
        truth.append(np.r_[xyyaw(last["raw"]["robot_base_pose"]), observation["pose_estimate"]])
        return StepResult(observation, truncated=bool(np.all(task.is_done())))

    def on_query(packet, info):
        statuses.append(dict(info, status=_plain(system.status())))

    started = time.time()
    result = run(spec, Goal(instruction, "the object named in the instruction"), obs, boss, factories, advance,
                 on_query=on_query)
    # Scoring with simulator truth, after the episode.
    score = dict(judge_success=bool(task.judge_success()) if hasattr(task, "judge_success") else None,
                 door_open=bool(task.door_open_now()) if getattr(task, "uses_door", False) else None,
                 object_lifted=bool(task.object_lifted()) if hasattr(task, "object_lifted") else None)
    record = dict(house=house, split=split, seed=seed, level=level, localization=localization,
                  map_level=map_level, instruction=instruction, parsed=system.parsed, rooms=system.rooms,
                  pointer=getattr(pointer, "name", None), seconds=round(time.time() - started, 1),
                  dropped_keys=sorted(sensors.dropped), score=score, result=_plain(result),
                  statuses=statuses)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / f"episode_{seed}.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
        np.savez_compressed(output / f"episode_{seed}_truth.npz", pose_true_and_estimate=np.asarray(truth))
    return record


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def cpu_check(args):
    """One episode on CPU without MolmoBot: sampler -> task -> onboard runtime until the action limit."""
    from molmo_spaces.renderer import opengl_rendering
    from chain_data.pilot import make_config

    original_init = opengl_rendering.MjOpenGLRenderer.__init__

    def cpu_init(self, *a, device_id=None, **kw):
        original_init(self, *a, device_id=int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0"))
                      if device_id is None else device_id, **kw)

    opengl_rendering.MjOpenGLRenderer.__init__ = cpu_init
    output = Path(args.output)
    config = runtime_config(make_config([args.house], 1, output, overrides=args.set), molmobot=False)
    sampler = config.task_sampler_config.task_sampler_class(config)
    np.random.seed(args.seed)
    task = sampler.sample_task(house_index=args.house)
    record = run_episode(task, None, house=args.house, split="train", seed=args.seed, level=args.level,
                         localization=args.localization, map_level=args.map_level, output=output / "onboard",
                         max_actions=args.max_actions)
    result = record["result"]
    print(json.dumps(dict(instruction=record["instruction"], parsed=record["parsed"], rooms=record["rooms"],
                          status=result["status"], reason=result["reason"], actions=result["actions"],
                          skill_actions=result["skill_actions"], last_status=record["statuses"][-1:],
                          score=record["score"], seconds=record["seconds"], dropped=record["dropped_keys"]),
                     indent=1, default=str))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cpu")
    c.add_argument("--house", type=int, required=True)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--level", default="O1", choices=("R", "O1", "O2"))
    c.add_argument("--localization", default="base")
    c.add_argument("--map-level", default="base")
    c.add_argument("--max-actions", type=int, default=400)
    c.add_argument("--set", action="append", default=[])
    c.add_argument("--output", default=str(STORE / "evaluations/onboard_cpu_check"))
    args = parser.parse_args()
    cpu_check(args)


if __name__ == "__main__":
    main()
