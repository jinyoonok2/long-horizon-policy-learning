"""Native adapters registered with the generic sequence runner."""

import numpy as np

from .core import Check
from .controls import AlignmentLimits, absolute_base_target, alignment, posture_commands
from ..native import AStarExecutor, angle_delta, base_xyyaw
from ..start_sampling import block_boxes, collision_probe, live_door_boxes, pose_probes, SamplingLimits
from ..heading_paths import PosePathFollower


class Navigate:
    def __init__(self, task, spec):
        self.task, self.spec = task, spec
        self.goal = np.asarray(spec.parameters["goal"], dtype=float)

    def activate(self):
        current = base_xyyaw(self.task)
        view = self.task.env.robots[0].robot_view
        self.hold = {k:view.get_move_group(k).joint_pos.copy() for k in
                     ("left_arm", "right_arm", "torso", "left_gripper", "right_gripper", "head")}
        route = self.spec.parameters.get("waypoints")
        self.pose_follower=None
        if "pose_waypoints" in self.spec.parameters:
            poses=np.asarray(self.spec.parameters["pose_waypoints"],dtype=float)
            self.pose_follower=PosePathFollower(poses)
            if (np.linalg.norm(poses[0,:2]-current[:2])>.03
                    or abs(angle_delta(poses[0,2],current[2]))>1e-5
                    or np.linalg.norm(poses[-1,:2]-self.goal[:2])>1e-6
                    or abs(angle_delta(poses[-1,2],self.goal[2]))>1e-6):
                raise ValueError("Pose route endpoints differ from mission state/goal")
            return
        self.navigator = AStarExecutor(self.task, "mission_waypoint", self.goal,
                                      planned_path=route, align_before_translation=True)
        if route is None:
            # A navigation step after opening gets a fresh map and live door
            # geometry, rather than reversing a route validated with a closed door.
            block_boxes(self.navigator.planner, live_door_boxes(self.task))
        self.navigator.activate("mission_waypoint")
        if route is None:
            free = collision_probe(self.task)
            for pose in pose_probes(self.navigator.path, current[2], self.goal[2], SamplingLimits()):
                if not free(pose):
                    raise ValueError("Live route fails current-posture robot clearance")

    def check(self):
        current = base_xyyaw(self.task)
        position = float(np.linalg.norm(current[:2]-self.goal[:2]))
        heading = abs(angle_delta(self.goal[2], current[2]))
        if self.task.env.check_robot_collision_in_current_pose():
            return Check(True,False,"robot_environment_contact_during_navigation",
                         dict(position_m=position,heading_rad=heading))
        follower=getattr(self,"pose_follower",None)
        ready = position <= .08 and heading <= .12 and (follower is None or follower.finished)
        return Check(ready, ready, "approach_reached" if ready else "",
                     dict(position_m=position, heading_rad=heading))

    def action(self, observation):
        current = base_xyyaw(self.task)
        if self.pose_follower is not None:
            velocity=self.task.env.robots[0].robot_view.get_move_group("base").joint_vel
            target=self.pose_follower.target(current,velocity)
            return dict(posture_commands(self.task,self.hold),base=absolute_base_target(current,target))
        delta = self.navigator.action(observation)["base"]
        return dict(posture_commands(self.task, self.hold),
                    base=absolute_base_target(current, current+delta))


class Align:
    def __init__(self, task, spec, reference, door_fraction=0.):
        self.task, self.spec, self.reference = task, spec, reference
        self.goal = np.asarray(spec.parameters["goal"], dtype=float)
        self.limits = AlignmentLimits(**spec.parameters.get("tolerances", {}))
        self.door_fraction = door_fraction

    def activate(self):
        self.stable = 0

    def check(self):
        ready, metrics = alignment(self.task, self.reference, self.goal, self.limits)
        metrics["door_fraction_error"] = abs(float(self.task.get_door_open_percentage())-self.door_fraction)
        if metrics["door_fraction_error"] > .02:
            return Check(True,False,"door_state_changed_before_replay",metrics)
        if self.task.env.check_robot_collision_in_current_pose():
            return Check(True,False,"robot_environment_contact_during_alignment",metrics)
        self.stable = self.stable+1 if ready else 0
        metrics["stable_frames"] = self.stable
        done = self.stable >= self.limits.stable_frames
        return Check(done, done, "reference_state_aligned" if done else "", metrics)

    def action(self, observation):
        return dict(posture_commands(self.task, self.reference),
                    base=absolute_base_target(base_xyyaw(self.task), self.goal))


class ReplayOpening:
    def __init__(self, task, spec, demonstration):
        self.task, self.spec, self.demo = task, spec, demonstration
        self.maximum_endpoint_holds=spec.parameters.get('endpoint_hold_steps',0)
        if type(self.maximum_endpoint_holds) is not int or not 0<=self.maximum_endpoint_holds<=20:
            raise ValueError('Endpoint hold budget must be an integer from 0 to 20')

    def activate(self):
        self.index = 0
        self.endpoint_holds=0
        self.preopened = bool(self.task.judge_success())

    def check(self):
        metrics = dict(source_commands_executed=self.index,
                       source_commands_available=len(self.demo.commands),
                       endpoint_holds_executed=self.endpoint_holds,
                       endpoint_hold_budget=self.maximum_endpoint_holds,
                       opening_fraction=float(self.task.get_door_open_percentage()))
        if self.preopened:
            return Check(True, False, "door_already_open_before_replay", metrics)
        if self.index and self.task.judge_success():
            return Check(True, True, "native_opening_success_after_endpoint_hold" if self.endpoint_holds else "native_opening_success", metrics)
        if self.index >= len(self.demo.commands) and self.endpoint_holds>=self.maximum_endpoint_holds:
            return Check(True, False, "source_and_endpoint_hold_exhausted_without_success" if self.maximum_endpoint_holds else "source_commands_exhausted_without_success", metrics)
        return Check(metrics=metrics)

    def action(self, observation):
        if self.index<len(self.demo.commands):
            _, source = self.demo.commands[self.index]
            self.index += 1
        else:
            if self.endpoint_holds>=self.maximum_endpoint_holds:
                raise RuntimeError('Opening endpoint hold budget exhausted')
            _,source=self.demo.commands[-1]
            self.endpoint_holds+=1
        controllers = self.task.env.robots[0].controllers
        unsupported = set(source)-set(controllers)
        if unsupported-{"head"}:
            raise ValueError(f"Unsupported source command groups: {unsupported}")
        if "head" in unsupported and self.task.config.robot_config.command_mode.get("head") is not None:
            raise ValueError("Unexpected actuated head in source replay")
        # The source emits head commands with head actuation explicitly disabled.
        # Preserve the original commands in the source artifact, while applying
        # exactly the native supported actuator groups to this shared task.
        action = {k:np.asarray(v, dtype=float) for k,v in source.items() if k in controllers}
        return action


def factories(task, demonstration):
    """Future skills register another factory; repeated navigate steps work now."""
    return {"navigate":lambda spec:Navigate(task,spec),
            "align":lambda spec:Align(task,spec,demonstration.initial_qpos,
                float(demonstration.initial_door["opening_percentage"][0])),
            "replay_opening":lambda spec:ReplayOpening(task,spec,demonstration)}
