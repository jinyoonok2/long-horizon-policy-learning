"""The baseline system as one supervised episode: task definition, skills wired to the robot's own memory, and
a rule supervisor on realistic information (PROJECT_PLAN, Planned system).

Runs on the course runtime (`long_horizon.core.runtime.run`): the supervisor alone switches skills or finishes;
skills only act. `OnboardSystem` holds what the robot remembers during the episode (instruction parse, target
room, the doorway found closed) and builds the skill factories. Everything here sees
`onboard.sensors.Observation` only; the simulator side is `onboard.rollout`.

Instruction templates (chain_data.task): "Open the door to the {room} and pick up the {object}" and
"Pick up the {object} in the {room}". Room words are matched to the setup map's room names ("bedroom",
"bedroom 2"); with several matches the nearest by A* path is tried first.

Push or pull is unknown to the robot. MolmoBot's door prompt names it ("Pull the door open" / "Push the door
open"). The trained supervisor says push or pull with every answer at a door: the first attempt takes the majority of
its answers during the approach, the second the majority during the failed opening, the third the direction tried less.
Without those answers (rule supervisor) the robot tries pull first (52 % of the training door chains: 874 pull, 791
push) and then alternates. The approach uses the standing rule measured for the current direction.
"""
from collections import Counter
import dataclasses
import re

import numpy as np

from long_horizon.core.contracts import CONTINUE, FINISH, IDLE, STOP, Decision, SkillSpec, TaskSpec
from onboard import checks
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
        SkillSpec(APPROACH_DOOR, "find the door handle and stand where door opening starts", 600),
        SkillSpec(OPEN, "grasp the handle and open the door", 500, 3),
        SkillSpec(RECOVER, "open the grippers, back off and bring the arms home", 150, 5),
        SkillSpec(APPROACH_OBJECT, "find the object and stand where picking starts", 600),
        SkillSpec(PICK, "grasp the object and lift it", 450, 2),
    ),
    transitions={IDLE: (NAVIGATE, APPROACH_OBJECT, STOP),
                 NAVIGATE: (APPROACH_DOOR, APPROACH_OBJECT, RECOVER, STOP),
                 APPROACH_DOOR: (OPEN, NAVIGATE, RECOVER, STOP),
                 OPEN: (NAVIGATE, RECOVER, STOP),
                 RECOVER: (APPROACH_DOOR, APPROACH_OBJECT, NAVIGATE, STOP),
                 APPROACH_OBJECT: (PICK, NAVIGATE, RECOVER, STOP),
                 PICK: (FINISH, RECOVER, STOP)},
    votes={OPEN: 2, PICK: 2, FINISH: 2, STOP: 2},
    total_actions=3600,
    max_decisions=900,
)
# For the trained supervisor every switch needs two equal answers in a row (a single answer is wrong more often: 6.5 %
# false "opened"), and a pick may be tried three times like the door.
LEARNED_TASK = dataclasses.replace(
    TASK,
    skills=tuple(dataclasses.replace(s, max_activations={PICK: 3}.get(s.name, s.max_activations))
                 for s in TASK.skills),
    votes=dict(TASK.votes, **{NAVIGATE: 2, RECOVER: 2, APPROACH_DOOR: 2, APPROACH_OBJECT: 2}),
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
                 molmobot=None, local=None):
        self.parsed = parse_instruction(first_obs["instruction"])
        self.instruction = first_obs["instruction"]
        self.planner = SetupMapPlanner(setup, level=map_level, seed=seed)
        self.body = Body(first_obs)
        self.pointer, self.stand_rules, self.seed, self.local = pointer, stand_rules, seed, local
        self.shared = dict(molmobot=molmobot)
        self.door_tries, self.heard = [], {APPROACH_DOOR: Counter(), OPEN: Counter()}  # directions used / answered
        self.height_before, self.pick_checks = None, []  # of the object, before the pick
        self.current = None
        self.latest = first_obs
        self.door_checks = []  # door_passable() results, for the episode record
        self.rooms = self._rooms(first_obs["pose_estimate"])

    def _rooms(self, pose):
        """Candidate target rooms, nearest by A* path first. "Open the door to the bedroom" leads out of the room
        the robot stands in, so that room is left out when another one matches (house 1126: start in "bedroom 2",
        target "bedroom"; the nearest match was the start room)."""
        names = [n for n in self.planner.setup["room_names"]
                 if n == self.parsed["room"] or re.fullmatch(re.escape(self.parsed["room"]) + r" \d+", n)]
        if self.parsed["door"]:
            here = self.planner.room_at(pose[:2])
            names = [n for n in names if n != here] or names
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
        if self.local is not None:
            self.local.observe(obs)

    def status(self) -> dict:
        return {} if self.current is None else self.current.status()

    def _track(self, make):
        def factory():
            self.current = make()
            return self.current
        return factory

    def hear_direction(self, skill: str, direction: str):
        """The supervisor's push/pull answer while `skill` runs."""
        if skill in self.heard:
            self.heard[skill][direction] += 1

    def door_direction(self) -> str:
        """push/pull for the next opening attempt (module docstring)."""
        tried = self.door_tries
        votes = self.heard[APPROACH_DOOR] if not tried else self.heard[OPEN] if len(tried) == 1 else Counter()
        if votes["push"] != votes["pull"]:
            return max(votes, key=votes.get)
        if not tried:
            return "pull"
        if len(tried) == 1 or tried.count("push") == tried.count("pull"):
            return "push" if tried[-1] == "pull" else "pull"
        return min(("pull", "push"), key=tried.count)

    def door_prompt(self) -> str:
        direction = self.door_direction()
        self.door_tries.append(direction)
        self.heard[OPEN].clear()  # the next attempt listens to the answers during this one
        return f"{direction.capitalize()} the door open"

    def door_rule(self):
        return self.stand_rules["door_" + self.door_direction()]

    def object_query(self) -> str:
        return "the " + self.parsed["object"]

    def pick_prompt(self) -> str:
        """MolmoBot's pick prompt; the object's height is measured now, for the check after the pick."""
        self.height_before = checks.target_height(self.latest, self.pointer, self.object_query())
        return "Pick up the " + self.parsed["object"]

    def pick_check(self) -> dict:
        """The robot's own judgement of the pick (`onboard.checks`): fingers, and the object pointed at again."""
        found = checks.pick_check(self.latest, self.pointer, self.object_query(), self.height_before)
        self.pick_checks.append(found)
        return found

    def doorway_normal(self, target_xy, within_m: float = 1.5):
        """Normal of the leafed doorway nearest to a target (the handle), from the setup map; None if none near."""
        doors = self.planner.leafed_doorways()
        if not doors:
            return None
        door = min(doors, key=lambda d: np.linalg.norm(self.planner.doorway_centre(d) - target_xy[:2]))
        if np.linalg.norm(self.planner.doorway_centre(door) - target_xy[:2]) > within_m or not door.get("normal"):
            return None
        return np.asarray(door["normal"], dtype=float)

    def factories(self) -> dict:
        query = self.object_query()
        if self.stand_rules is None:
            raise RuntimeError("Standing rules missing: run python -m onboard.approach_geometry measure")
        return {
            NAVIGATE: self._track(lambda: Navigate(self.planner, self.body, self.nav_goal, local=self.local)),
            APPROACH_DOOR: self._track(lambda: Approach(self.pointer, DOOR_QUERY, self.door_rule, self.body,
                                                        normal_fn=self.doorway_normal, planner=self.planner)),
            OPEN: self._track(lambda: MolmoBotSkill(self.shared, "door", self.door_prompt, pointer=self.pointer,
                                                    query=DOOR_QUERY, seed=self.seed)),
            RECOVER: self._track(lambda: Recover(self.body)),
            APPROACH_OBJECT: self._track(lambda: Approach(self.pointer, query, lambda: self.stand_rules["pick"],
                                                          self.body, planner=self.planner)),
            PICK: self._track(lambda: MolmoBotSkill(self.shared, "pick", self.pick_prompt, seed=self.seed)),
        }

    def door_passable(self) -> bool | None:
        """Own judgement after opening: is the corridor through the nearest leafed doorway free in head depth?"""
        pose = self.latest["pose_estimate"]
        doors = self.planner.leafed_doorways()
        if not doors:
            return None
        door = min(doors, key=lambda d: np.linalg.norm(self.planner.doorway_centre(d) - pose[:2]))
        free = pc.passage_free(self.latest, self.planner.doorway_centre(door), pose)
        self.door_checks.append(dict(free=free, pose=[round(float(v), 3) for v in pose],
                                     doorway=[round(float(v), 3) for v in self.planner.doorway_centre(door)]))
        return free


class RuleSupervisor:
    """Non-learned baseline supervisor on realistic information only: the skills' own status (class D), the time in
    skill and the robot's own checks. Opening ends as soon as the doorway is seen free twice in a row (house 1185: the
    base followed the open door for 2.7 m until the budget ended). The pick ends as soon as the object is seen held and
    raised twice in a row (house 1126: MolmoBot held the bowl for 145 steps, then put it down before the budget ended). At
    the end of the budget the same check (`OnboardSystem.pick_check`) decides: not held -> recover and pick again; unknown
    counts as held."""
    profile, model_called, privileged = "rule_realistic", False, False

    def __init__(self, system: OnboardSystem, *, dwell: int = 2, open_queries: int = 80, pick_queries: int = 80,
                 door_retries: int = 2, nav_retries: int = 3, pick_retries: int = 1, open_from: int = 20,
                 pick_from: int = 10):
        self.system, self.dwell = system, dwell
        self.open_queries, self.pick_queries, self.door_retries = open_queries, pick_queries, door_retries
        self.nav_retries, self.pick_retries, self.pick_held = nav_retries, pick_retries, None
        self.open_from, self.passable_run, self.pick_from, self.held_run = open_from, 0, pick_from, 0
        self.skill, self.queries, self.hold = IDLE, 0, 0
        # Recoveries by the skill they came from, counted when the recovery starts (an answer may be asked for twice).
        self.recoveries, self.recover_from = Counter(), OPEN
        self.opens = 0  # "open" activations; a door found closed again after door_retries + 1 of them stops

    def choose(self, packet):
        skill = packet["current_skill"]
        if skill != self.skill:
            if skill == RECOVER:
                self.recover_from = self.skill
                self.recoveries[self.skill] += 1
            self.skill, self.queries, self.hold, self.passable_run, self.pick_held = skill, 0, 0, 0, None
            self.held_run = 0
            self.opens += skill == OPEN
        self.queries += 1
        st = self.system.status()
        if skill == IDLE:
            return Decision(NAVIGATE)
        if skill == NAVIGATE:
            if st.get("no_path"):
                return Decision(STOP)
            if st.get("door_closed") is not None:
                if self.opens > self.door_retries:
                    return Decision(STOP)
                return self._after_dwell(APPROACH_DOOR)
            if st.get("arrived"):
                return self._after_dwell(APPROACH_OBJECT)
            if st.get("stuck"):  # no progress or too many replans: back off, then plan again
                return self._after_dwell(self._recover_or_stop(self.nav_retries))
            return Decision(CONTINUE)
        if skill in (APPROACH_DOOR, APPROACH_OBJECT):
            if st.get("at_pose"):
                return self._after_dwell(OPEN if skill == APPROACH_DOOR else PICK)
            if st.get("scanned_rad", 0.0) > 2 * np.pi:
                return Decision(STOP)
            if st.get("stalled"):  # still far from the standing pose (near it the skill reports at_pose): back off
                return self._after_dwell(self._recover_or_stop(self.nav_retries))
            return Decision(CONTINUE)
        if skill == OPEN:
            if self.queries < self.open_queries:
                if self.queries < self.open_from:
                    return Decision(CONTINUE)
                self.passable_run = self.passable_run + 1 if self.system.door_passable() is True else 0
                return Decision(NAVIGATE if self.passable_run >= 2 else CONTINUE)
            # None = the doorway is outside the head depth view (after opening the robot faces the handle beside
            # the opening: both door chains of smoke 7141326, door open, recovered instead). Navigation faces the
            # crossing and looks before it passes; a door still closed sends it back here (capped by opens).
            if self.system.door_passable() in (True, None):
                return Decision(NAVIGATE)
            return Decision(self._recover_or_stop(self.door_retries))
        if skill == RECOVER:
            if st.get("done"):
                return Decision({OPEN: APPROACH_DOOR, PICK: APPROACH_OBJECT}.get(self.recover_from, self.recover_from))
            return Decision(CONTINUE)
        if skill == PICK:
            if self.queries < self.pick_queries and self.pick_held is None:
                if self.queries < self.pick_from or not checks.fingers_hold(self.system.latest):
                    self.held_run = 0
                    return Decision(CONTINUE)
                self.held_run = self.held_run + 1 if self.system.pick_check()["verdict"] is True else 0
                if self.held_run < 2:
                    return Decision(CONTINUE)
                self.pick_held = True
            if self.pick_held is None:  # judged once; the runtime asks again until its votes are in
                self.pick_held = self.system.pick_check()["verdict"] is not False
            if self.pick_held:
                return Decision(FINISH)
            return Decision(self._recover_or_stop(self.pick_retries))
        return Decision(STOP)

    def _recover_or_stop(self, limit):
        """Recover at most `limit` times from this skill, and never more often than the task allows in total."""
        total = next(s.max_activations for s in TASK.skills if s.name == RECOVER)
        return RECOVER if self.recoveries[self.skill] < limit and sum(self.recoveries.values()) < total else STOP

    def _after_dwell(self, command):
        self.hold += 1
        return Decision(command if self.hold > self.dwell else CONTINUE)
