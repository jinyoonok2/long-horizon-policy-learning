"""Navigate to a door and open it, recovering from failed opening attempts."""
from ..core.contracts import FINISH, IDLE, STOP, SkillSpec, TaskSpec

NAVIGATE, OPEN, RECOVER = "navigate", "open", "recover"

TASK = TaskSpec(
    name="nav_open_door",
    instructions=(
        "You supervise a mobile robot that must reach a specified door and open it. "
        "Inspect the RGB history, joints, task, current skill and earlier skills. "
        "current_skill names the skill you commanded; it does not say that it succeeded. "
        "You are asked at a fixed rate, not because anything was detected."),
    skills=(
        SkillSpec(NAVIGATE, "drive to the door until the robot is placed to manipulate it", 1000),
        SkillSpec(OPEN, "grasp the handle and open the door", 500),
        SkillSpec(RECOVER, "after a failed opening, release the handle, back away and reset the arms", 300, 2),
    ),
    transitions={IDLE: (NAVIGATE, STOP), NAVIGATE: (OPEN, STOP),
                 OPEN: (FINISH, RECOVER, STOP), RECOVER: (NAVIGATE, STOP)},
    votes={OPEN: 2, FINISH: 2, RECOVER: 2, STOP: 2},
)
