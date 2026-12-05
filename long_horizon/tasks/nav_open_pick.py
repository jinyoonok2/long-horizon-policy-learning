"""Open a door, go through it, and pick up an object in the next room."""
from ..core.contracts import FINISH, IDLE, STOP, SkillSpec, TaskSpec

NAVIGATE, OPEN, RECOVER, TRAVERSE, PICK = "navigate", "open", "recover", "traverse", "pick"

TASK = TaskSpec(
    name="nav_open_pick",
    instructions=(
        "You supervise a mobile robot that must open a specified door, go through it, and pick up a specified "
        "object in the next room. Inspect the RGB history, joints, task, current skill and earlier skills. "
        "current_skill names the skill you commanded; it does not say that it succeeded. "
        "You are asked at a fixed rate, not because anything was detected."),
    skills=(
        SkillSpec(NAVIGATE, "drive to the door until the robot is placed to manipulate it", 1000),
        SkillSpec(OPEN, "grasp the handle and open the door", 500),
        SkillSpec(RECOVER, "after a failed opening, release the handle, back away and reset the arms", 300, 2),
        SkillSpec(TRAVERSE, "release the door, reset the arms, drive through the doorway and stop in front of the object", 900),
        SkillSpec(PICK, "grasp the object and lift it", 450),
    ),
    transitions={IDLE: (NAVIGATE, STOP), NAVIGATE: (OPEN, STOP), OPEN: (TRAVERSE, RECOVER, STOP),
                 RECOVER: (NAVIGATE, STOP), TRAVERSE: (PICK, STOP), PICK: (FINISH, STOP)},
    votes={OPEN: 2, TRAVERSE: 2, PICK: 2, FINISH: 2, RECOVER: 2, STOP: 2},
    total_actions=3600,
    max_decisions=900,
)
