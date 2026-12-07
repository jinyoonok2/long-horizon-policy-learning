"""Pick-segment evaluation: does a supervisor finish when the object is lifted, and stop when it is not?

The chain evaluation rarely reaches a lifted object (the pretrained pick skill seldom succeeds at our chain pick
poses), so it cannot show that a supervisor reports a success when there is one. Here the same MolmoBot pick policy
starts from released RB-Y1 pick initial states (where it succeeds about half the time) in houses held out from all
supervisor training (the PAP development and calibration houses), and the supervisors judge the pick segment with
the chain's inputs: chain goal text, previous skills navigate/open/traverse, current skill pick, 450 pick actions.

A supervisor cannot change the pick policy's actions; it can only end the segment (finish or stop, with the
runtime's two consecutive votes). So each rollout is recorded once for the whole budget, with the supervisor inputs
at every query, and every supervisor is applied to the same query sequence: the teacher and the schedule live, Qwen
by replaying the recorded inputs to the served adapter. An arm's outcome is the simulator truth at its commit.

    python -m long_horizon.chain.pick_segment select --out ROWS
    python -m long_horizon.chain.pick_segment run --rows ROWS --index I --output RUNS [--seed-offset S]
    python -m long_horizon.chain.pick_segment replay --runs RUNS --model NAME [--base-url URL]
    python -m long_horizon.chain.pick_segment summarize --runs RUNS
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import time

import numpy as np

from ..core.contracts import CONTINUE, FINISH, STOP, Goal, InvalidDecision
from ..core.packet import History, build, sensor_frame
from ..tasks.nav_open_pick import PICK, TASK
from .episode import LIFT_M, ChainSchedule, ChainTeacher, ChainTruth

STORE = Path("/bigtemp/xna8aw/long-horizon-policy-learning")
SPLIT = STORE / "datasets/long_horizon/long_horizon_01/split.json"
PICK_ROWS = STORE / "datasets/molmobot/pick"
PREVIOUS = ["navigate", "open", "traverse"]
DOOR = "Push the door open"     # the chain evaluation cases are push doors
ARMS = ("teacher", "schedule", "qwen")
BUDGET = TASK.skill(PICK).max_actions


def select(out):
    """Every valid recorded-success released pick row in a PAP development or calibration house whose scene is
    cached. Those houses are excluded from the chain episodes and the pick demonstrations used for training."""
    from .pick_baseline import export_pick
    split = json.loads(SPLIT.read_text())
    held = set(split["pap"]["development"]) | set(split["pap"]["calibration"])
    rows = [json.loads(l) for l in open(PICK_ROWS / "train_trajectories.jsonl")]
    rows = [r for r in rows if r.get("valid_trajectory_mask") and r.get("recorded_success") and r["house"] in held]
    chosen = []
    for r in sorted(rows, key=lambda r: (r["house"], r["h5"], r["trajectory"])):
        try:
            export_pick(r)
        except Exception as error:
            print("skip", r["house"], r["trajectory"], type(error).__name__, str(error)[:80])
            continue
        chosen.append(dict(r, segment_id=f"h{r['house']}_{Path(r['h5']).stem}_{r['trajectory']}"))
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in chosen))
    print(f"selected {len(chosen)} rows from {len({r['house'] for r in chosen})} held-out houses -> {out}")


class PickTruth:
    """Simulator truth for the pick object, with the chain's definition of a pick."""

    def __init__(self, task, name):
        model, data = task.env.mj_model, task.env.mj_datas[0]
        self.task, self.object = task, model.body(name).id
        self.z0 = float(data.xpos[self.object][2])
        self.robot_bodies = {b for b in range(model.nbody) if (model.body(b).name or "").startswith("robot_0")}
        self.object_bodies = {b for b in range(model.nbody) if ChainTruth._under(model, b, self.object)}
        if not self.robot_bodies:
            raise ValueError("No robot bodies found")

    def read(self):
        model, data = self.task.env.mj_model, self.task.env.mj_datas[0]
        lift = float(data.xpos[self.object][2] - self.z0)
        robot = other = False
        for c in data.contact[:data.ncon]:
            if c.dist > 0:
                continue
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            for mine, theirs in ((b1, b2), (b2, b1)):
                if mine in self.object_bodies and theirs not in self.object_bodies:
                    robot |= theirs in self.robot_bodies
                    other |= theirs not in self.robot_bodies
        return dict(object_lift_m=lift, object_robot_contact=bool(robot), object_other_contact=bool(other),
                    picked=bool(lift >= LIFT_M and robot and not other))


def goal_for(description):
    words = description.strip().rstrip(".").removeprefix("Pick up the ").strip()
    return Goal(f"{DOOR}, go through, and pick up the {words}", f"the door, then the {words}")


def run_segment(row, output, seed):
    import torch
    from molmo_spaces.evaluation.benchmark_schema import EpisodeSpec
    from molmo_spaces.tasks.json_eval_task_sampler import JsonEvalTaskSampler
    from molmo_spaces.tasks.task import BaseMujocoTask
    from navigation_opening.missions import save
    from navigation_opening.native import physics_identity, select_allocated_egl_device
    from olmo.eval.configure_molmo_spaces import MolmoBotRBY1PickPnPEvalConfig
    from ..dataset.recorder import EpisodeRecorder, Video
    from .pick_baseline import CHECKPOINT, export_pick
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "status.json", dict(state="loading"))
    spec_dict, scene = export_pick(row, seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = select_allocated_egl_device()
    (output / "episode.json").write_text(json.dumps(spec_dict))
    spec = EpisodeSpec.model_validate(spec_dict)
    config = MolmoBotRBY1PickPnPEvalConfig()
    config.seed, config.task_horizon, config.terminate_upon_success = seed, BUDGET + 1, False
    config.num_workers, config.use_wandb, config.output_dir = 1, False, output / "native"
    config.scene_dataset, config.data_split = spec.scene_dataset, spec.data_split
    config.task_sampler_config.house_inds = [spec.house_index]
    for flag in ("randomize_lighting", "randomize_textures", "randomize_dynamics"):
        setattr(config.task_sampler_config, flag, False)
    config.policy_config.checkpoint_path = str(CHECKPOINT)
    began = time.perf_counter()
    sampler = JsonEvalTaskSampler(config, spec)
    recorder = video = None
    try:
        task = sampler.sample_task(house_index=spec.house_index)
        if task is None:
            raise RuntimeError("Native sampler did not create the pick episode")
        policy = config.policy_config.policy_cls(config, task)
        policy.reset()
        BaseMujocoTask.register_policy(task, policy)
        observations, _ = task.reset()
        observation = observations[0]
        description = task.get_task_description()
        goal = goal_for(description)
        truth = PickTruth(task, spec_dict["task"]["pickup_obj_name"])
        recorder = EpisodeRecorder(output)
        video = Video(output / "steps/head_camera.mp4", np.asarray(observation["head_camera"]).shape)
        video.add(np.asarray(observation["head_camera"]))
        state = dict(value=truth.read())
        supervisors = dict(teacher=ChainTeacher(lambda: state["value"]), schedule=ChainSchedule(lambda: state["value"]))
        save(output / "receipt.json", dict(
            task=TASK.name, segment="pick", row=row, scene=scene, seed=seed, device=device, checkpoint=str(CHECKPOINT),
            instruction=goal.instruction, target_description=goal.target_description, pick_prompt=description,
            previous_skills=PREVIOUS, budget=BUDGET, policy="pretrained MolmoBot RB-Y1 pick configuration",
            supervisors_live=list(supervisors), qwen="replayed from inputs/queries.jsonl"))
        save(output / "status.json", dict(state="running"))
        history = History(TASK)
        history.add(sensor_frame(observation), 0)
        decisions = (output / "decisions.jsonl").open("x")
        actions = 0
        while actions < BUDGET:
            action = policy.get_action(observation)
            recorder.command(actions, PICK, action)
            observations, _, terminated, truncated, _ = task.step(action)
            observation = observations[0]
            actions += 1
            video.add(np.asarray(observation["head_camera"]))
            if any(terminated) or any(truncated):
                raise RuntimeError("Physical episode ended before the pick budget")
            if actions % TASK.cadence:
                continue
            # A query exactly as the runtime builds it once pick is the active skill.
            history.add(sensor_frame(observation), actions)
            packet = build(TASK, goal, history.selected(), PICK, actions, PREVIOUS)
            value = dict(truth.read(), molmobot_success=bool(task.judge_success()))
            state["value"] = value
            meta = dict(decision=actions // TASK.cadence - 1, action_count=actions, skill=PICK, skill_actions=actions)
            recorder.query(packet, meta)
            recorder.state(actions, PICK, value, physics_identity(task)[:3])
            chosen = {arm: s.choose(packet).command for arm, s in supervisors.items()}
            decisions.write(json.dumps(dict(action_count=actions, picked=value["picked"], **chosen)) + "\n")
            decisions.flush()
        decisions.close()
        truths = [json.loads(l) for l in open(output / "privileged/truth.jsonl")]
        result = dict(state="complete", queries=len(truths), elapsed_seconds=time.perf_counter() - began,
                      picked_ever=any(t["picked"] for t in truths), picked_final=truths[-1]["picked"],
                      first_picked_action=next((t["action_count"] for t in truths if t["picked"]), None),
                      molmobot_success_ever=any(t["molmobot_success"] for t in truths),
                      max_lift_m=max(t["object_lift_m"] for t in truths))
        save(output / "result.json", result)
        save(output / "status.json", dict(state="complete"))
        print(json.dumps(result))
    except BaseException as error:
        save(output / "status.json", dict(state="technical_error", error_type=type(error).__name__, error=str(error)))
        raise
    finally:
        if video is not None:
            video.close()
        if recorder is not None:
            recorder.close()
        sampler.close()


def complete(folder):
    try:
        return json.loads((Path(folder) / "status.json").read_text())["state"] == "complete"
    except (OSError, ValueError, KeyError):
        return False


def replay(runs, model, base_url):
    """Qwen decisions on every recorded query, in order (stateless client; the votes are applied in `commit`)."""
    from PIL import Image
    from ..supervisor.qwen import QwenSupervisor
    supervisor = QwenSupervisor(TASK, model, base_url)
    for folder in sorted(p for p in Path(runs).iterdir() if p.is_dir()):
        target = folder / "qwen_decisions.jsonl"
        if target.exists() or not complete(folder):
            continue
        lines, began = [], time.perf_counter()
        for line in open(folder / "inputs/queries.jsonl"):
            query = json.loads(line)
            packet = query["packet"]
            for frame in packet["observation_history"]:
                frame["cameras"] = {n: np.asarray(Image.open(folder / "inputs" / p).convert("RGB"))
                                    for n, p in frame["cameras"].items()}
            try:
                command, error = supervisor.choose(packet).command, None
            except InvalidDecision as invalid:
                command, error = None, str(invalid)
            lines.append(dict(action_count=query["meta"]["action_count"], qwen=command, error=error))
        partial = folder / "qwen_decisions.jsonl.partial"
        partial.write_text("".join(json.dumps(l) + "\n" for l in lines))
        os.replace(partial, target)
        print(folder.name, len(lines), Counter(l["qwen"] for l in lines), f"{time.perf_counter() - began:.0f}s", flush=True)


def commit(commands):
    """The runtime's handling of decisions while pick is active: re-selecting pick or continue keeps going, finish
    and stop need TASK.votes consecutive requests, any other command is rejected (and resets the votes)."""
    pending, votes, invalid = None, 0, 0
    allowed = set(TASK.transitions[PICK]) | {CONTINUE, STOP}
    for i, command in enumerate(commands):
        if command == PICK:
            command = CONTINUE
        if command not in allowed:
            invalid += 1
            pending, votes = None, 0
            if invalid >= TASK.max_consecutive_invalid:
                return i, "invalid"
            continue
        invalid = 0
        if command == CONTINUE:
            pending, votes = None, 0
            continue
        votes = votes + 1 if pending == command else 1
        pending = command
        if votes >= TASK.votes.get(command, 1):
            return i, command
    return None, "budget"


def outcome(how, picked):
    if how == FINISH:
        return "correct_finish" if picked else "false_finish"
    if how == STOP:
        return "missed_finish_stop" if picked else "correct_stop"
    if how == "budget":
        return "missed_finish_silent" if picked else "silent_failure"
    return "invalid"


# Which simulator signal counts as "the object is picked". The chain's contact rule (lift >= 5 cm, robot contact,
# no other contact) did not register gripper contacts in the released pick scenes (objects lifted 0.3 m show no
# robot contact), so the segment is scored on MolmoBot's own success judge -- the criterion that labelled `finish`
# in the training demonstrations -- with lift >= 5 cm (no contact test) and the contact rule as secondary views.
TRUTHS = dict(molmobot=lambda t: bool(t["molmobot_success"]), lift=lambda t: t["object_lift_m"] >= LIFT_M,
              contact=lambda t: bool(t["picked"]))


def scripted(truth, positive):
    """Teacher and schedule recomputed on the recorded query sequence for a given truth (their pick decisions
    depend only on the query count and the truth's `picked`)."""
    state = dict(value=None)
    arms = dict(teacher=ChainTeacher(lambda: state["value"]), schedule=ChainSchedule(lambda: state["value"]))
    commands = {arm: [] for arm in arms}
    for t in truth:
        state["value"] = dict(t, picked=positive(t))
        for arm, supervisor in arms.items():
            commands[arm].append(supervisor.choose(dict(current_skill=PICK)).command)
    return commands


def score(rows, truths, commands_by_run, positive):
    per_run, table = [], {}
    for name in rows:
        truth, commands = truths[name], dict(commands_by_run[name])
        commands.update(scripted(truth, positive))
        flags = [positive(t) for t in truth]
        row = dict(run=name, positive_ever=any(flags), positive_final=flags[-1],
                   first_positive_action=next((t["action_count"] for t, f in zip(truth, flags) if f), None))
        for arm, sequence in commands.items():
            index, how = commit(sequence)
            at = index if index is not None else len(truth) - 1
            row[arm] = dict(how=how, action_count=truth[at]["action_count"], positive=flags[at],
                            outcome=outcome(how, flags[at]))
            if how == FINISH and flags[at]:
                begin = at
                while begin > 0 and flags[begin - 1]:
                    begin -= 1
                row[arm]["finish_delay_actions"] = truth[at]["action_count"] - truth[begin]["action_count"]
        per_run.append(row)
    for arm in ARMS:
        cells = [(r, r[arm]) for r in per_run if arm in r]
        if not cells:
            continue
        count = Counter(c["outcome"] for _, c in cells)
        ever = sum(r["positive_ever"] for r, _ in cells)
        finishes = count["correct_finish"] + count["false_finish"]
        delays = sorted(c["finish_delay_actions"] for _, c in cells if "finish_delay_actions" in c)
        table[arm] = dict(runs=len(cells), **{k: count[k] for k in (
            "correct_finish", "false_finish", "correct_stop", "missed_finish_stop", "missed_finish_silent",
            "silent_failure", "invalid")},
            correct_report=count["correct_finish"] + count["correct_stop"],
            finish_precision=round(count["correct_finish"] / finishes, 3) if finishes else None,
            finish_recall_over_positive=round(count["correct_finish"] / ever, 3) if ever else None,
            median_finish_delay_actions=delays[len(delays) // 2] if delays else None)
    return per_run, table


def summarize(runs):
    names, skipped, truths, commands = [], [], {}, {}
    for folder in sorted(p for p in Path(runs).iterdir() if p.is_dir()):
        if not complete(folder):
            skipped.append(folder.name)
            continue
        truth = [json.loads(l) for l in open(folder / "privileged/truth.jsonl")]
        qwen_path = folder / "qwen_decisions.jsonl"
        commands[folder.name] = {}
        if qwen_path.exists():
            replayed = [json.loads(l) for l in open(qwen_path)]
            if [l["action_count"] for l in replayed] != [t["action_count"] for t in truth]:
                raise ValueError("Qwen decisions do not match the queries: " + folder.name)
            commands[folder.name]["qwen"] = [l["qwen"] for l in replayed]
        names.append(folder.name)
        truths[folder.name] = truth
    summary = dict(runs=len(names), skipped=skipped, qwen_replayed=sum("qwen" in c for c in commands.values()),
                   primary_truth="molmobot", truths={})
    lines = []
    for key, positive in TRUTHS.items():
        per_run, table = score(names, truths, commands, positive)
        summary["truths"][key] = dict(positive_ever=sum(r["positive_ever"] for r in per_run),
                                      positive_final=sum(r["positive_final"] for r in per_run), table=table)
        lines += [dict(r, truth=key) for r in per_run]
    (Path(runs).parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (Path(runs).parent / "per_run.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select"); s.add_argument("--out", required=True)
    r = sub.add_parser("run"); r.add_argument("--rows", required=True); r.add_argument("--index", type=int, required=True)
    r.add_argument("--output", required=True, help="runs folder; the run goes to OUTPUT/<segment_id>_s<seed offset>")
    r.add_argument("--seed", type=int, default=20261202); r.add_argument("--seed-offset", type=int, default=0)
    q = sub.add_parser("replay"); q.add_argument("--runs", required=True); q.add_argument("--model", required=True)
    q.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    m = sub.add_parser("summarize"); m.add_argument("--runs", required=True)
    a = p.parse_args()
    if a.cmd == "select":
        select(a.out)
    elif a.cmd == "run":
        row = [json.loads(l) for l in open(a.rows)][a.index]
        run_segment(row, Path(a.output) / f"{row['segment_id']}_s{a.seed_offset}", a.seed + a.seed_offset)
    elif a.cmd == "replay":
        replay(a.runs, a.model, a.base_url)
    else:
        summarize(a.runs)


if __name__ == "__main__":
    main()
