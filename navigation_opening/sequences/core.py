"""A bounded step runner; adapters own controls, while this loop owns stepping."""

from dataclasses import dataclass, field
import time
from typing import Any, Protocol


@dataclass(frozen=True)
class Step:
    id: str
    kind: str
    budget: int
    parameters: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.id or not self.kind or type(self.budget) is not int or self.budget < 1:
            raise ValueError("Each step needs an identifier, kind and positive action budget")


@dataclass(frozen=True)
class Check:
    done: bool = False
    success: bool = False
    reason: str = ""
    metrics: dict = field(default_factory=dict)


class Skill(Protocol):
    def activate(self) -> None: ...
    def check(self) -> Check: ...
    def action(self, observation: Any) -> dict: ...


def run_sequence(task, observation, steps, factories, *, on_transition=None,
                 event_sink=None, guard=None, total_budget=2000):
    """Execute arbitrary registered step kinds in one environment, without reset.

    Adding a second navigate step or a new registered skill does not change this
    loop. Completion applies to the full sequence, including post-opening steps.
    """
    if not steps or len({s.id for s in steps}) != len(steps):
        raise ValueError("Mission must have uniquely identified steps")
    if total_budget < 1 or any(s.kind not in factories for s in steps):
        raise ValueError("Unknown skill or invalid total budget")
    outcomes, count = [], 0
    began = time.perf_counter()
    def event(value):
        if event_sink:
            event_sink(dict(action_count=count, **value))
    for spec in steps:
        started = time.perf_counter()
        skill = factories[spec.kind](spec)
        if guard:
            guard(lambda: skill.activate())
        else:
            skill.activate()
        event(dict(event="step_started", step_id=spec.id, kind=spec.kind))
        actions, step_seconds, recording_seconds = 0, 0., 0.
        ended = False
        while True:
            status = guard(skill.check) if guard else skill.check()
            if status.done:
                break
            if ended:
                status = Check(True, False, "native_task_terminated", status.metrics)
                break
            if actions >= spec.budget or count >= total_budget:
                status = Check(True, False, "action_budget_exhausted", status.metrics)
                break
            command = guard(lambda: skill.action(observation)) if guard else skill.action(observation)
            if not isinstance(command, dict) or command.get("done", False):
                raise ValueError("A skill cannot terminate the shared environment")
            tick = time.perf_counter()
            obs, reward, terminated, truncated, info = task.step(command)
            step_seconds += time.perf_counter()-tick
            observation = obs[0]
            actions += 1
            count += 1
            if on_transition:
                tick = time.perf_counter()
                on_transition(command, spec, reward, terminated, truncated, info, observation)
                recording_seconds += time.perf_counter()-tick
            event(dict(event="action", step_id=spec.id, kind=spec.kind,
                       step_actions=actions, metrics=status.metrics))
            ended = bool(any(terminated) or any(truncated))
        outcome = dict(step_id=spec.id, kind=spec.kind, success=status.success,
            reason=status.reason, actions=actions, metrics=status.metrics,
            wall_seconds=time.perf_counter()-started,
            task_step_seconds=step_seconds, recording_seconds=recording_seconds)
        outcomes.append(outcome)
        event(dict(event="step_finished", **outcome))
        if not status.success:
            break
    return dict(success=len(outcomes)==len(steps) and all(x["success"] for x in outcomes),
                actions=count, steps=outcomes, wall_seconds=time.perf_counter()-began), observation
