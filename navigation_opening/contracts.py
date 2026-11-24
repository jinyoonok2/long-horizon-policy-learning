"""Interfaces between observation monitoring, planning and native executors."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Protocol


class Skill(str, Enum):
    NAVIGATE = "navigate"
    OPEN = "open"
    VERIFY = "verify"
    STOP = "stop"


@dataclass(frozen=True)
class Mission:
    instruction: str
    target: str

    def __post_init__(self):
        if not self.instruction.strip() or not self.target.strip():
            raise ValueError("Mission instruction and target must be nonempty")


@dataclass(frozen=True)
class Evidence:
    ready_to_open: bool = False
    door_open: bool = False
    source: str = "observation"

    def __post_init__(self):
        if type(self.ready_to_open) is not bool or type(self.door_open) is not bool:
            raise ValueError("Monitor evidence requires boolean values")


@dataclass(frozen=True)
class Frame:
    executor_observation: Any
    evidence: Evidence
    planner_observation: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    skill: Skill
    target: str


class Planner(Protocol):
    def decide(self, context: dict, observation: Mapping[str, Any]) -> Decision: ...


class Executor(Protocol):
    def activate(self, target: str) -> None: ...

    def action(self, observation: Any) -> Any: ...
