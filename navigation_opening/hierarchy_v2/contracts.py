"""Public decisions and executor contracts; no simulator completion signals."""
from dataclasses import dataclass
from enum import Enum
import json
from typing import Protocol


class Command(str, Enum):
    NAVIGATE = "navigate"
    CONTINUE = "continue"
    OPEN = "open"
    FINISH = "finish"
    STOP = "stop"


@dataclass(frozen=True)
class Decision:
    command: Command

    def __post_init__(self):
        if not isinstance(self.command, Command):
            raise ValueError("Decision command must use the v2 schema")

    @classmethod
    def parse(cls, text):
        value = json.loads(text)
        if not isinstance(value, dict) or set(value) != {"command"}:
            raise ValueError("Expected exactly one v2 command field")
        return cls(Command(value["command"]))

    def answer(self):
        return json.dumps({"command": self.command.value}, separators=(",", ":"))


@dataclass(frozen=True)
class Goal:
    instruction: str
    target_description: str

    def __post_init__(self):
        if not self.instruction.strip() or not self.target_description.strip():
            raise ValueError("Instruction and public target description are required")


@dataclass(frozen=True)
class Limits:
    actions_per_decision: int = 5
    total_actions: int = 1400
    navigation_actions: int = 1000
    opening_actions: int = 400
    decisions: int = 300
    history_offsets: tuple[int, ...] = (20, 10, 0)
    command_history: int = 8

    def __post_init__(self):
        for key in ("actions_per_decision", "total_actions", "navigation_actions", "opening_actions", "decisions", "command_history"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError("Positive integer action/history limits required")
        offsets = tuple(self.history_offsets)
        if (len(offsets) != 3 or any(type(x) is not int or x < 0 for x in offsets)
                or offsets != tuple(sorted(set(offsets), reverse=True)) or offsets[-1] != 0):
            raise ValueError("Three descending history offsets ending in zero required")
        object.__setattr__(self, "history_offsets", offsets)


@dataclass(frozen=True)
class StepResult:
    observation: dict
    terminated: bool = False
    truncated: bool = False


class Executor(Protocol):
    """Executors supply actions and cancellation, never a semantic done flag."""
    def activate(self) -> None: ...
    def action(self, observation: dict) -> dict: ...
    def cancel(self) -> None: ...


class Supervisor(Protocol):
    def choose(self, packet: dict) -> Decision: ...
