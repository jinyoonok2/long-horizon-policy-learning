"""Adapters for recorded absolute teachers and native learned relative policies."""
from ..sequences.core import Step, Check
from ..sequences.skills import factories as recorded_factories
from ..native import FrameworkStateMonitor, validate_controls
from .contracts import Mission


def recorded_mission(case, steps):
    """Expose opening as a skill while retaining recorded replay provenance."""
    converted = [Step(s.id, "open" if s.kind == "replay_opening" else s.kind, s.budget, s.parameters)
                 for s in steps]
    return Mission.sequence(case["instruction"], case["target"], converted)


def recorded_registry(task, demonstration):
    registry = recorded_factories(task, demonstration)
    registry["open"] = registry.pop("replay_opening")
    return registry


class PolicySkill:
    def __init__(self, executor, target, check):
        self.executor, self.target, self.assess = executor, target, check

    def activate(self):
        self.executor.activate(self.target)

    def check(self):
        return self.assess()

    def action(self, observation):
        return self.executor.action(observation)


def native_mission(case, *, navigation_budget=500, opening_budget=400):
    # MolmoBot learns from the reached observation, rather than replaying a
    # recorded reference. Its existing relative-command profile stays separate.
    return Mission.sequence(case["instruction"], case["target"], [
        Step("approach_door", "navigate", navigation_budget),
        Step("open_door", "open", opening_budget)])


def native_registry(task, case, navigator, opener):
    validate_controls(task)
    monitor = FrameworkStateMonitor(task, case["target"], case["approach_pose"])
    def assess_navigation():
        done = monitor.frame({}).evidence.ready_to_open
        if task.env.check_robot_collision_in_current_pose():
            return Check(True, False, "navigation_collision")
        return Check(done, done, "approach_reached" if done else "")
    def assess_opening():
        done = monitor.score()["native_opening_success"]
        return Check(done, done, "native_opening_success" if done else "")
    def opening(spec):
        if monitor.score()["native_opening_success"]:
            raise ValueError("Target is already open before learned opening execution")
        return PolicySkill(opener, case["target"], assess_opening)
    return {"navigate":lambda spec:PolicySkill(navigator, case["target"], assess_navigation),
            "open":opening}


def drive_native(task, observation, case, checkpoint, planner, *, seed=42, **kwargs):
    """Use an already initialized native relative-command task; never reset it.

    A caller loads one native task and owns its lifetime/recording. This is the
    original inference integration profile, not the recorded-reference teacher.
    """
    from ..native import AStarExecutor, MolmoBotExecutor
    navigator = AStarExecutor(task, case["target"], case["approach_pose"])
    opener = MolmoBotExecutor(task, case["target"], checkpoint, seed)
    return drive_with_executors(task, observation, case, navigator, opener, planner, **kwargs)


def drive_with_executors(task, observation, case, navigator, opener, planner, *,
                         navigation_budget=500, opening_budget=400, **kwargs):
    """Keep existing native executors, action semantics and live task ownership."""
    from ..sequences.environment import nonmutating
    from .runtime import run
    result, observation = run(task, observation, native_mission(case,navigation_budget=navigation_budget,opening_budget=opening_budget), planner,
        native_registry(task, case, navigator, opener),
        guard=lambda operation:nonmutating(task, operation),
        feedback_source="framework_state", **kwargs)
    monitor = FrameworkStateMonitor(task, case["target"], case["approach_pose"])
    navigation_actions = sum(step["actions"] for step in result["steps"] if step["kind"] == "navigate")
    opening_actions = sum(step["actions"] for step in result["steps"] if step["kind"] == "open")
    result.update(low_level_profile="native_molmobot_relative", recorded_opening_replay=False,
        observation_only_system=False, score=monitor.score(), monitor_profile="framework_state",
        observation_only=False, navigation_actions=navigation_actions, opening_actions=opening_actions,
        physical_actions=result["actions"], handoffs=getattr(opener,"handoffs",[]),
        full_chain_success=bool(result["success"] and navigation_actions>0 and opening_actions>0
                                and monitor.score()["native_opening_success"]))
    return result, observation


def drive_recorded(task, observation, case, steps, demonstration, planner, **kwargs):
    from ..sequences.environment import nonmutating
    from .runtime import run
    mode = task.config.robot_config.command_mode.get("base")
    if mode != "holo_joint_planar_position":
        raise ValueError("Recorded skills require their absolute-command environment")
    result, observation = run(task, observation, recorded_mission(case, steps), planner,
        recorded_registry(task, demonstration), guard=lambda operation:nonmutating(task, operation),
        feedback_source="framework_state_recorded_reference", **kwargs)
    result.update(low_level_profile="recorded_absolute_teacher", recorded_opening_replay=True,
                  observation_only_system=False)
    return result, observation
