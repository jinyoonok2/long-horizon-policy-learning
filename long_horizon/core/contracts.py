"""Shared vocabulary. Tasks declare skills; executors never report success."""
from dataclasses import dataclass, field
import json
from typing import Callable, Protocol

CONTINUE, FINISH, STOP = "continue", "finish", "stop"
CONTROL = (CONTINUE, FINISH, STOP)
IDLE = "idle"


class InvalidDecision(ValueError):
    """The supervisor answered outside the task's command schema."""


@dataclass(frozen=True)
class Decision:
    command: str

    @classmethod
    def parse(cls, text, task):
        try:
            value = json.loads(text)
        except (TypeError, ValueError) as error:
            raise InvalidDecision("Answer is not JSON") from error
        if not isinstance(value, dict) or set(value) != {"command"} or value["command"] not in task.commands:
            raise InvalidDecision("Expected one command from the task schema")
        return cls(value["command"])

    def answer(self):
        return json.dumps({"command": self.command}, separators=(",", ":"))


@dataclass(frozen=True)
class SkillSpec:
    """Budget and public meaning of one skill inside a task."""
    name: str
    description: str
    max_actions: int
    max_activations: int = 1000

    def __post_init__(self):
        if self.name in CONTROL or self.name == IDLE:
            raise ValueError("Reserved skill name: " + self.name)
        if min(self.max_actions, self.max_activations) < 1:
            raise ValueError("Positive skill budgets required")


@dataclass(frozen=True)
class TaskSpec:
    """Everything the shared runtime needs to know about one task."""
    name: str
    instructions: str
    skills: tuple
    transitions: dict            # active skill (or idle) -> commands that may follow
    votes: dict = field(default_factory=dict)   # command -> consecutive votes required
    cadence: int = 5
    history_offsets: tuple = (60, 30, 10, 0)
    total_actions: int = 2400
    max_decisions: int = 600
    max_consecutive_invalid: int = 5

    def __post_init__(self):
        names = [s.name for s in self.skills]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate skill")
        if set(self.transitions) != {IDLE, *names}:
            raise ValueError("Every skill and idle needs a transition entry")
        for source, allowed in self.transitions.items():
            if set(allowed) - set(names) - {FINISH, STOP}:
                raise ValueError("Unknown transition target from " + source)
        offsets = tuple(self.history_offsets)
        # Off-cadence history would let timing reveal the label; forbid it here.
        if (offsets != tuple(sorted(set(offsets), reverse=True)) or offsets[-1] != 0
                or any(o % self.cadence for o in offsets)):
            raise ValueError("History offsets must descend to zero on the decision cadence")
        if set(self.votes) - set(self.commands) or any(v < 1 for v in self.votes.values()):
            raise ValueError("Invalid vote requirement")

    @property
    def commands(self):
        return (*(s.name for s in self.skills), *CONTROL)

    def skill(self, name):
        return next(s for s in self.skills if s.name == name)

    def schema(self):
        return dict(type="object", properties={"command": {"type": "string", "enum": list(self.commands)}},
                    required=["command"], additionalProperties=False)


@dataclass(frozen=True)
class Goal:
    instruction: str
    target_description: str

    def __post_init__(self):
        if not self.instruction.strip() or not self.target_description.strip():
            raise ValueError("Instruction and target description are required")


@dataclass(frozen=True)
class StepResult:
    observation: dict
    terminated: bool = False
    truncated: bool = False


class Executor(Protocol):
    """One activation of a skill. Supplies actions only; no completion flag."""
    def activate(self, observation: dict) -> None: ...
    def action(self, observation: dict) -> dict: ...
    def cancel(self) -> None: ...


class Supervisor(Protocol):
    profile: str
    model_called: bool
    def choose(self, packet: dict) -> Decision: ...


ExecutorFactory = Callable[[], Executor]
