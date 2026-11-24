"""Bounded skill switching; no physics, pose servo, training or model imports."""

from dataclasses import dataclass
from .contracts import Frame, Mission, Skill


@dataclass(frozen=True)
class Limits:
    navigation_steps: int = 500
    opening_steps: int = 400
    total_actions: int = 1200
    decisions: int = 12
    attempts_per_skill: int = 2
    history_frames: int = 3

    def __post_init__(self):
        if any(type(value) is not int or value <= 0 for value in vars(self).values()):
            raise ValueError("All limits must be positive integers")


class Coordinator:
    def __init__(self, mission: Mission, planner, executors, *, limits=Limits(),
                 allowed_evidence_sources=("observation",)):
        if set(executors) != {Skill.NAVIGATE, Skill.OPEN}:
            raise ValueError("Provide navigation and opening executors")
        self.mission, self.planner, self.executors = mission, planner, executors
        self.limits = limits
        self.allowed_evidence_sources = frozenset(allowed_evidence_sources)
        self.active = None
        self.skill_steps = self.actions = self.decisions = 0
        self.attempts = {Skill.NAVIGATE: 0, Skill.OPEN: 0}
        self.status = "running"
        self.events = []

    def _event(self, kind, **fields):
        self.events.append(dict(event=kind, action_count=self.actions, **fields))

    def _finish(self, status, reason):
        self.status = status
        self.active = None
        self._event(status, reason=reason)

    def allowed_skills(self, evidence):
        available = [Skill.STOP]
        if self.attempts[Skill.NAVIGATE] < self.limits.attempts_per_skill:
            available.append(Skill.NAVIGATE)
        if evidence.ready_to_open and self.attempts[Skill.OPEN] < self.limits.attempts_per_skill:
            available.append(Skill.OPEN)
        if evidence.door_open and self.attempts[Skill.OPEN]:
            available.append(Skill.VERIFY)
        return available

    def tick(self, frame: Frame):
        """Return one native action or None. The caller owns the single live env.

        None means no physics action, including verification, stop and failure.
        Model exceptions propagate to the caller as execution errors.
        """
        if self.status != "running":
            return None
        evidence = frame.evidence
        if evidence.source not in self.allowed_evidence_sources:
            self._finish("error", "Disallowed evidence source")
            return None
        if self.active is not None:
            complete = (self.active == Skill.NAVIGATE and evidence.ready_to_open) or (
                self.active == Skill.OPEN and evidence.door_open)
            budget = self.limits.navigation_steps if self.active == Skill.NAVIGATE else self.limits.opening_steps
            if complete or self.skill_steps >= budget:
                self._event("skill_complete" if complete else "skill_timeout", skill=self.active.value)
                self.active = None
        if self.active is None:
            if self.decisions >= self.limits.decisions:
                self._finish("failed", "Decision budget exhausted")
                return None
            allowed = self.allowed_skills(evidence)
            context = dict(instruction=self.mission.instruction, target=self.mission.target,
                           allowed_skills=[skill.value for skill in allowed],
                           ready_to_open=evidence.ready_to_open, door_open=evidence.door_open,
                           actions=self.actions, history=list(self.events))
            self.decisions += 1
            decision = self.planner.decide(context, frame.planner_observation)
            if decision.target != self.mission.target or decision.skill not in allowed:
                self._finish("error", "Invalid target or skill for current evidence")
                return None
            self._event("decision", skill=decision.skill.value, target=decision.target)
            if decision.skill == Skill.STOP:
                self._finish("stopped", "Planner stopped without verified completion")
                return None
            if decision.skill == Skill.VERIFY:
                self._finish("succeeded", "Monitor reports target door open after opening execution")
                return None
            if self.actions >= self.limits.total_actions:
                self._finish("failed", "Action budget exhausted")
                return None
            self.active, self.skill_steps = decision.skill, 0
            self.attempts[self.active] += 1
            self.executors[self.active].activate(decision.target)
        if self.actions >= self.limits.total_actions:
            self._finish("failed", "Action budget exhausted")
            return None
        action = self.executors[self.active].action(frame.executor_observation)
        self.actions += 1
        self.skill_steps += 1
        return action
