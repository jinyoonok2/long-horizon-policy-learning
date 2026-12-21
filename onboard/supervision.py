"""The trained supervisor on the robot: Qwen3.5-9B + our LoRA (`supervisor.train`), asked through `supervisor.serve`.

Asked every 5 actions (the runtime's cadence) with exactly the inputs of its training examples: instruction, current
skill, coarse time in it, earlier skills, the skill's own report as text (`report`), and the head, wrist and gripper
history of the runtime's packet. Its line `status, reason, next command[, push|pull]` gives the command; push/pull goes to
the system (`OnboardSystem.hear_direction`), which chooses the door prompt and the standing pose from it.

Two rules are outside the model, both logged in `answers` as `rule`: a skill that is almost out of its action budget while the
model still says "in progress" is ended with a recovery, and a skill without activations left stops the episode (its
training labels stop after two recoveries as well).
"""
from collections import Counter

import numpy as np

from long_horizon.core.contracts import CONTINUE, IDLE, STOP, Decision
from supervisor import prompt

DRIVING, APPROACHING = "navigate", ("approach_door", "approach_object")
BUDGET_MARGIN = 3  # questions left when the budget rule acts (a switch needs up to 2 votes)


def report(skill: str, status: dict) -> str:
    """The skill's own status as one of the report codes the model was trained with (`prompt.REPORTS`)."""
    if skill == DRIVING:
        if status.get("stuck") or status.get("no_path"):
            return "stuck"
        if status.get("door_closed") is not None:
            return "doorway_blocked"
        return "arrived" if status.get("arrived") else "driving"
    if skill in APPROACHING:
        if status.get("at_pose"):
            return "at_pose"
        return "stuck" if status.get("stalled") or status.get("scanned_rad", 0.0) > 2 * np.pi else "moving"
    if skill == "recover":
        return "done" if status.get("done") else "recovering"
    return "no_own_check"


class LearnedSupervisor:
    profile, model_called, privileged = "qwen35_9b_lora", True, False

    def __init__(self, system, client, task):
        self.system, self.client, self.task = system, client, task
        self.skill, self.queries, self.activations, self.answers = IDLE, 0, Counter(), []

    def choose(self, packet):
        skill = packet["current_skill"]
        if skill != self.skill:  # the runtime never restarts the running skill, so a new name = a new activation
            self.skill, self.queries = skill, 0
            self.activations[skill] += 1
        if skill == IDLE:
            return Decision("navigate")
        self.queries += 1
        steps = self.queries * self.task.cadence
        code = report(skill, self.system.status())
        answer = self.client.ask(packet["instruction"], skill, steps, packet["previous_skills"], code,
                                 packet["observation_history"])
        said = prompt.parse(answer["line"])
        if said["door"]:
            self.system.hear_direction(skill, said["door"])
        command, rule = said["command"], None
        if command == CONTINUE and steps > self.task.skill(skill).max_actions - BUDGET_MARGIN * self.task.cadence:
            command, rule = ("navigate" if skill == "recover" else "recover"), "budget"
        if command not in (CONTINUE, STOP, "finish") and \
                self.activations[command] >= self.task.skill(command).max_activations:
            command, rule = STOP, "no activations left"
        # The robot's own checks are recorded beside the answers to compare them later; they never change the command.
        own = None
        if skill == "open":
            own = self.system.door_passable()
        elif skill == "pick" and command == "recover":
            own = self.system.pick_check()
        self.answers.append(dict(skill=skill, steps=steps, report=code, line=answer["line"], command=command, rule=rule,
                                 own_check=own, seconds=answer.get("seconds")))
        return Decision(command)


def check() -> None:
    """Every command the model can give is allowed by the runtime's task, and every report code exists."""
    from onboard.runtime import LEARNED_TASK as task
    for skill in prompt.SKILLS:
        for line in prompt.answers(skill):
            command = prompt.parse(line)["command"]
            if command not in (CONTINUE, STOP) and command not in task.transitions[skill]:
                raise AssertionError(f"{skill} -> {command} is not a transition of the runtime")
    states = [dict(), dict(stuck=True), dict(no_path=True), dict(door_closed=0), dict(arrived=True), dict(at_pose=True),
              dict(stalled=True), dict(scanned_rad=7.0), dict(done=True)]
    codes = {report(skill, s) for skill in prompt.SKILLS for s in states}
    assert codes <= set(prompt.REPORTS), codes - set(prompt.REPORTS)

    class System:
        heard = []

        def status(self):
            return {}

        def door_passable(self):
            return None

        def hear_direction(self, skill, direction):
            self.heard.append((skill, direction))

    class Client:
        def ask(self, instruction, skill, steps, previous, code, history):
            return dict(line="in_progress, none, continue" + (", push" if skill in prompt.DOOR_SKILLS else ""))

    boss = LearnedSupervisor(System(), Client(), task)
    packet = dict(current_skill="open", instruction="x", previous_skills=[], observation_history=[])
    limit = task.skill("open").max_actions // task.cadence
    commands = [boss.choose(packet).command for _ in range(limit)]
    assert commands[0] == CONTINUE and commands[-1] == commands[-2] == "recover" and boss.answers[-1]["rule"] == "budget"
    assert System.heard[0] == ("open", "push")
    print("supervision check passed; reports used:", ", ".join(sorted(codes)))


if __name__ == "__main__":
    check()
