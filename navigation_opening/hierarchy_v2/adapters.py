"""Action-only native adapters; semantic completion belongs to Qwen."""
import numpy as np
from ..native import AStarExecutor,MolmoBotExecutor,base_xyyaw,relative_base_action,validate_controls
from ..heading_paths import PosePathFollower


class NavigationActions:
    def __init__(self,task,target,approach,route=None):
        self.task,self.target,self.approach,self.route=task,target,approach,route
        self.executor=self.follower=None

    def activate(self):
        if self.route and self.route.get("navigation_heading_mode")=="path_then_final_alignment":
            poses=np.asarray(self.route["pose_waypoints"],dtype=float)
            current=base_xyyaw(self.task)
            if (np.linalg.norm(poses[0,:2]-current[:2])>.03
                    or abs(np.arctan2(np.sin(poses[0,2]-current[2]),np.cos(poses[0,2]-current[2])))>1e-5):
                raise ValueError("Frozen A* pose route differs from the actual start")
            self.follower=PosePathFollower(poses)
        else:
            self.executor=AStarExecutor(self.task,self.target,self.approach,
                planned_path=self.route["waypoints"] if self.route else None,
                align_before_translation=bool(self.route))
            self.executor.activate(self.target)

    def action(self,observation):
        if self.follower is not None:
            current=base_xyyaw(self.task)
            velocity=self.task.env.robots[0].robot_view.get_move_group("base").joint_vel
            target=self.follower.target(current,velocity)
            return relative_base_action(current,target)
        if self.executor is None:raise RuntimeError("Navigation not activated")
        return self.executor.action(observation)

    def cancel(self):
        # No hidden action suffix can execute after a model-directed switch.
        if self.executor is not None:self.executor.path=None
        self.executor=self.follower=None


class OpeningActions:
    def __init__(self,task,target,checkpoint,seed):
        self.executor=MolmoBotExecutor(task,target,checkpoint,seed)
        self.target=target

    def activate(self):
        # Deliberately no reached-pose or task-success precondition here.
        self.executor.activate(self.target)

    def action(self,observation):return self.executor.action(observation)

    def cancel(self):
        if self.executor.policy is not None:self.executor.policy.reset()


def native_factories(task,case,checkpoint,route=None):
    validate_controls(task)
    return {"navigate":lambda:NavigationActions(task,case["target"],case["approach_pose"],route),
            "open":lambda:OpeningActions(task,case["target"],checkpoint,case["seed"])}
