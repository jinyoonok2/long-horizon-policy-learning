"""Fixed switching baseline and provider-independent LLM/VLM decisions."""

import json
from .contracts import Decision, Skill


def parse_decision(text: str) -> Decision:
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != {"skill", "target"}:
        raise ValueError("Expected exactly skill and target")
    if not isinstance(value["target"], str) or not value["target"].strip():
        raise ValueError("Decision target must be nonempty")
    return Decision(Skill(value["skill"]), value["target"])


class FixedPlanner:
    """Rules for a matched comparison with an LLM/VLM coordinator."""

    def decide(self, context, observation):
        available = context["allowed_skills"]
        skill = next((skill for skill in ("verify", "open", "navigate") if skill in available), "stop")
        return Decision(Skill(skill), context["target"])


class JsonPlanner:
    """Wrap generate(context, planner_observation) -> JSON text.

    A model/provider implementation supplies the callback. No provider, API
    credentials, copied LRL client or model download is assumed here.
    """

    def __init__(self, generate):
        self.generate = generate

    def decide(self, context, observation):
        return parse_decision(self.generate(context, observation))
