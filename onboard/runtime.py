"""The baseline system as one supervised episode: task definition, skills wired to the robot's own memory, and
a rule supervisor on realistic information (PROJECT_PLAN, Planned system).

Runs on the course runtime (`long_horizon.core.runtime.run`): the supervisor alone switches skills or finishes;
skills only act. `OnboardSystem` holds what the robot remembers during the episode (instruction parse, target
room, the doorway found closed) and builds the skill factories. Everything here sees
`onboard.sensors.Observation` only; the simulator side is `onboard.rollout`.

Instruction templates (chain_data.task): "Open the door to the {room} and pick up the {object}" and
"Pick up the {object} in the {room}". Room words are matched to the setup map's room names ("bedroom",
"bedroom 2"); with several matches the nearest by A* path is tried first.
"""
import re

import numpy as np

from long_horizon.core.contracts import CONTINUE, FINISH, IDLE, STOP, Decision, SkillSpec, TaskSpec
from onboard import perception as pc
from onboard.planner import SetupMapPlanner
from onboard.skills import Approach, Body, MolmoBotSkill, Navigate, Recover

NAVIGATE, APPROACH_DOOR, OPEN, RECOVER, APPROACH_OBJECT, PICK = (
    "navigate", "approach_door", "open", "recover", "approach_object", "pick")
DOOR_QUERY = "the door handle"

TASK = TaskSpec(
    name="onboard_chain",
    instructions=(
        "You supervise a home robot that must carry out one spoken instruction: go to a room, open a closed door "
        "on the way if needed, and pick up the named object. Inspect the camera history, joints, instruction, "
        "current skill and earlier skills. current_skill names the skill you commanded; it does not say that it "
        "succeeded. You are asked at a fixed rate, not because anything was detected."),
    skills=(
        SkillSpec(NAVIGATE, "arms home, then drive through the house to the next doorway or the target room", 1500),
        SkillSpec(APPROACH_DOOR, "find the door handle and stand where door opening starts", 400),
        SkillSpec(OPEN, "grasp the handle and open the door", 500, 3),
        SkillSpec(RECOVER, "open the grippers, back off and bring the arms home", 150, 3),
        SkillSpec(APPROACH_OBJECT, "find the object and stand where picking starts", 400),
        SkillSpec(PICK, "grasp the object and lift it", 450, 2),
    ),
    transitions={IDLE: (NAVIGATE, APPROACH_OBJECT, STOP),
                 NAVIGATE: (APPROACH_DOOR, APPROACH_OBJECT, RECOVER, STOP),
                 APPROACH_DOOR: (OPEN, NAVIGATE, STOP),
                 OPEN: (NAVIGATE, RECOVER, STOP),
                 RECOVER: (APPROACH_DOOR, APPROACH_OBJECT, NAVIGATE, STOP),
                 APPROACH_OBJECT: (PICK, NAVIGATE, STOP),
                 PICK: (FINISH, RECOVER, STOP)},
    votes={OPEN: 2, PICK: 2, FINISH: 2, STOP: 2},
    total_actions=3600,
    max_decisions=900,
)
TEMPLATES = (re.compile(r"^open the door to the (?P<room>.+?) and pick up the (?P<object>.+?)\.?$", re.I),
             re.compile(r"^pick up the (?P<object>.+?) in the (?P<room>.+?)\.?$", re.I))


def parse_instruction(text: str) -> dict:
    for pattern in TEMPLATES:
        m = pattern.match(text.strip())
        if m:
            return dict(room=m["room"].lower(), object=m["object"], door=text.lower().startswith("open the door"))
    raise ValueError("Instruction outside the known templates: " + text)


class OnboardSystem:
    def __init__(self, first_obs, setup: dict, *, map_level: str, seed: int, pointer, stand_rules: dict,
                 molmobot=None):
        self.parsed = parse_instruction(first_obs["instruction"])
        self.instruction = first_obs["instruction"]
        self.planner = SetupMapPlanner(setup, level=map_level, seed=seed)
        self.body = Body(first_obs)
        self.pointer, self.stand_rules, self.seed = pointer, stand_rules, seed
        self.shared = dict(molmobot=molmobot)
        self.current = None
        self.latest = first_obs
        self.rooms = self._rooms(first_obs["pose_estimate"])

    def _rooms(self, pose):
        """Candidate target rooms, nearest by A* path first."""
        names = [n for n in self.planner.setup["room_names"]
                 if n == self.parsed["room"] or re.fullmatch(re.escape(self.parsed["room"]) + r" \d+", n)]
        ranked = []
        for name in names:
            goal = self.planner.room_goal(name)
            path = None if goal is None else self.planner.plan(pose[:2], goal)
            if path is not None:
                ranked.append((float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()), name))
        return [n for _, n in sorted(ranked)]

    def nav_goal(self, obs):
        return None if not self.rooms else self.planner.room_goal(self.rooms[0])

    def observe(self, obs):
        self.latest = obs

    def status(self) -> dict:
        return {} if self.current is None else self.current.status()

    def _track(self, make):
        def factory():
            self.current = make()
            return self.current
        return factory

    def factories(self) -> dict:
        query = "the " + self.parsed["object"]
        return {
            NAVIGATE: self._track(lambda: Navigate(self.planner, self.body, self.nav_goal)),
            APPROACH_DOOR: self._track(lambda: Approach(self.pointer, DOOR_QUERY, self.stand_rules["door"],
                                                        self.body)),
            OPEN: self._track(lambda: MolmoBotSkill(self.shared, "door", self.instruction, pointer=self.pointer,
                                                    query=DOOR_QUERY, seed=self.seed)),
            RECOVER: self._track(lambda: Recover(self.body)),
            APPROACH_OBJECT: self._track(lambda: Approach(self.pointer, query, self.stand_rules["pick"],
                                                          self.body)),
            PICK: self._track(lambda: MolmoBotSkill(self.shared, "pick", self.instruction, seed=self.seed)),
        }

    def door_passable(self) -> bool | None:
        """Own judgement after opening: is the corridor through the nearest leafed doorway free in head depth?"""
        pose = self.latest["pose_estimate"]
        doors = [d for d in self.planner.setup.get("doorways", []) if d.get("has_leaf")]
        if not doors:
            return None
        door = min(doors, key=lambda d: np.linalg.norm(np.asarray(d["xy"]) - pose[:2]))
        return pc.passage_free(self.latest, door["xy"], pose)


class RuleSupervisor:
    """Non-learned baseline supervisor on realistic information only: the skills' own status (class D) and the
    time in skill. Pick success has no own check yet (a gripper-opening rule needs measured thresholds), so
    after the pick budget it claims completion; scoring shows false finishes."""
    profile, model_called, privileged = "rule_realistic", False, False

    def __init__(self, system: OnboardSystem, *, dwell: int = 2, open_queries: int = 80, pick_queries: int = 80,
                 door_retries: int = 2):
        self.system, self.dwell = system, dwell
        self.open_queries, self.pick_queries, self.door_retries = open_queries, pick_queries, door_retries
        self.skill, self.queries, self.hold, self.recoveries = IDLE, 0, 0, 0
        self.after_recover = APPROACH_DOOR

    def choose(self, packet):
        skill = packet["current_skill"]
        if skill != self.skill:
            self.skill, self.queries, self.hold = skill, 0, 0
        self.queries += 1
        st = self.system.status()
        if skill == IDLE:
            return Decision(NAVIGATE)
        if skill == NAVIGATE:
            if st.get("no_path"):
                return Decision(STOP)
            if st.get("door_closed") is not None:
                return self._after_dwell(APPROACH_DOOR)
            if st.get("arrived"):
                return self._after_dwell(APPROACH_OBJECT)
            return Decision(CONTINUE)
        if skill in (APPROACH_DOOR, APPROACH_OBJECT):
            if st.get("at_pose"):
                return self._after_dwell(OPEN if skill == APPROACH_DOOR else PICK)
            if st.get("scanned_rad", 0.0) > 2 * np.pi:
                return Decision(STOP)
            return Decision(CONTINUE)
        if skill == OPEN:
            if self.queries < self.open_queries:
                return Decision(CONTINUE)
            if self.system.door_passable():
                return Decision(NAVIGATE)
            self.after_recover = APPROACH_DOOR
            return Decision(RECOVER if self.recoveries < self.door_retries else STOP)
        if skill == RECOVER:
            if st.get("done"):
                self.recoveries += 1
                return Decision(self.after_recover)
            return Decision(CONTINUE)
        if skill == PICK:
            return Decision(CONTINUE if self.queries < self.pick_queries else FINISH)
        return Decision(STOP)

    def _after_dwell(self, command):
        self.hold += 1
        return Decision(command if self.hold > self.dwell else CONTINUE)
