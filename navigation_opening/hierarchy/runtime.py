"""Plan at skill boundaries; controllers alone advance one continuous environment."""
from dataclasses import dataclass, replace
from ..sequences.core import run_sequence
from .observations import History
from .contracts import decision_context


@dataclass(frozen=True)
class Limits:
    total_actions: int = 2000
    decisions: int = 16
    attempts_per_step: int = 1
    history_frames: int = 3

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in vars(self).values()):
            raise ValueError("Positive integer hierarchy limits required")


def run(task, observation, mission, planner, factories, *, limits=Limits(),
        guard=None, on_transition=None, event_sink=None, feedback_source="framework_state"):
    unknown = {node.step.kind for node in mission.nodes}-set(factories)
    if unknown:
        raise ValueError("Unregistered low-level skills: "+", ".join(sorted(unknown)))
    history = History(limits.history_frames)
    history.add(observation, 0)
    completed, attempts, outcomes, events = set(), {}, [], []
    actions = decisions = 0
    native_ended = False
    status, reason = "failed", "decision_budget_exhausted"

    def emit(value):
        value = dict(value, action_count=actions)
        events.append(value)
        if event_sink:
            event_sink(value)

    for _ in range(limits.decisions):
        available = [node.step.id for node in mission.nodes
                     if node.step.id not in completed and set(node.requires) <= completed
                     and attempts.get(node.step.id, 0) < limits.attempts_per_step]
        all_done = len(completed) == len(mission.nodes)
        available = (["finish"] if all_done else available) + ["stop"]
        # Only symbolic descriptions and completed-controller feedback cross the
        # model boundary. No step parameters, routes, reference poses or metrics.
        context = decision_context(mission, completed, outcomes, actions, available, feedback_source)
        choice = planner.choose(context, history.packet())
        decisions += 1
        emit(dict(event="high_level_decision", step_id=choice.step_id, target=choice.target))
        selected_node = next((n for n in mission.nodes if n.step.id == choice.step_id), None)
        expected_target = (selected_node.target or mission.target) if selected_node else mission.target
        if choice.target != expected_target or choice.step_id not in available:
            status, reason = "error", "invalid_target_or_unavailable_step"
            break
        if choice.step_id == "stop":
            status, reason = "stopped", "planner_stopped"
            break
        if choice.step_id == "finish":
            status, reason = "succeeded", "all_required_skills_completed"
            break
        if native_ended or actions >= limits.total_actions:
            reason = "native_task_terminated" if native_ended else "action_budget_exhausted"
            break
        spec = replace(selected_node.step, parameters=dict(selected_node.step.parameters, target_id=expected_target))
        attempts[spec.id] = attempts.get(spec.id, 0)+1

        def transition(command, step, reward, terminated, truncated, info, obs):
            nonlocal actions, native_ended
            actions += 1
            history.add(obs, actions)
            native_ended = bool(any(terminated) or any(truncated))
            if on_transition:
                on_transition(command, step, reward, terminated, truncated, info, obs)

        result, observation = run_sequence(task, observation, [spec], factories,
            guard=guard, total_budget=limits.total_actions-actions,
            on_transition=transition, event_sink=lambda e: emit(dict(e, event="low_level_"+e["event"])))
        outcomes.extend(result["steps"])
        if result["success"]:
            completed.add(spec.id)
        emit(dict(event="low_level_result", step_id=spec.id, success=result["success"]))
    emit(dict(event="mission_finished", status=status, reason=reason))
    return dict(status=status, reason=reason, success=status == "succeeded", actions=actions,
        decisions=decisions, steps=outcomes, events=events, feedback_source=feedback_source,
        planner_profile=planner.profile, model_called=planner.model_called,
        task_reset_at_handoff=False, privileged_parameters_in_model_inputs=False), observation
