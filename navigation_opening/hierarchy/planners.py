"""Deterministic baseline and a strict, interchangeable language-model boundary."""
import json
from .contracts import Choice


class FixedPlanner:
    profile = "fixed_dependency_order"
    model_called = False

    def choose(self, context, observation_history):
        step_id = context["available_steps"][0]
        target = next((s["target"] for s in context["steps"] if s["step_id"]==step_id),context["target"])
        return Choice(step_id, target)


class JsonPlanner:
    """generate(context, RGB/joint history) -> strict JSON text.

    A local VLM or API client implements generate. No provider, credentials,
    model downloads or network request are silently selected by this adapter.
    """
    profile = "structured_model_callback"
    model_called = True

    def __init__(self, generate):
        self.generate = generate
        self.calls = 0

    def choose(self, context, observation_history):
        self.calls += 1
        value = json.loads(self.generate(context, observation_history))
        if (not isinstance(value, dict) or set(value) != {"step_id", "target"}
                or any(not isinstance(v, str) or not v.strip() for v in value.values())):
            raise ValueError("Expected exactly nonempty step_id and target strings")
        return Choice(**value)
