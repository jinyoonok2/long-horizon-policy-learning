"""A symbolic mission describes goals and dependencies, never motor commands."""
from dataclasses import dataclass
from ..sequences.core import Step


@dataclass(frozen=True)
class Node:
    step: Step
    requires: tuple[str, ...] = ()
    target: str | None = None


@dataclass(frozen=True)
class Mission:
    instruction: str
    target: str
    nodes: tuple[Node, ...]

    def __post_init__(self):
        if any(node.target is not None and (not isinstance(node.target,str) or not node.target.strip()) for node in self.nodes):
            raise ValueError("Each explicit skill target must be nonempty")
        ids = [node.step.id for node in self.nodes]
        if not self.instruction.strip() or not self.target.strip() or not ids:
            raise ValueError("A mission needs an instruction, target and steps")
        if len(set(ids)) != len(ids) or set(ids) & {"finish", "stop"}:
            raise ValueError("Unique nonterminal step IDs required")
        unresolved = {node.step.id: set(node.requires) for node in self.nodes}
        if any(not deps <= set(ids) for deps in unresolved.values()):
            raise ValueError("Unknown prerequisite")
        completed = set()
        while unresolved:
            available = {key for key, deps in unresolved.items() if deps <= completed}
            if not available:
                raise ValueError("Cyclic mission dependencies")
            completed.update(available)
            unresolved = {key: deps for key, deps in unresolved.items() if key not in available}

    @classmethod
    def sequence(cls, instruction, target, steps):
        return cls(instruction, target, tuple(Node(step, (steps[i-1].id,) if i else ())
                                             for i, step in enumerate(steps)))


@dataclass(frozen=True)
class Choice:
    step_id: str
    target: str


def decision_context(mission, completed, outcomes, actions, available, feedback_source):
    """One online/offline contract without control parameters or score metrics."""
    return dict(instruction=mission.instruction, target=mission.target,
        steps=[dict(step_id=n.step.id, skill=n.step.kind, target=n.target or mission.target, requires=list(n.requires)) for n in mission.nodes],
        available_steps=list(available), completed_steps=sorted(completed),
        previous_outcomes=[dict(step_id=x["step_id"], success=x["success"]) for x in outcomes],
        elapsed_actions=actions, feedback_source=feedback_source)
