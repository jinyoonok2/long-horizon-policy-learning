"""What the supervisor model reads and answers, the same in training and on the robot.

Input: the instruction, the current skill, a coarse time in it, the earlier skills, the skill's own report (text), and
four moments (6, 3, 1 and 0 s ago) with the gripper openings and the head image; both wrist images for now.
Exact step counts are never given: they would tell when a recorded switch is coming. Arm joints are not given either:
the expert always moves the same way, so its arm poses alone answer 97 % of the pick and door questions on expert
chains, and that does not carry over to MolmoBot (`supervisor.reference`).

Answer: one line, `status, reason, next command[, push|pull]`, for example `failed, door_not_open, recover, pull`.
`answers(skill)` lists every valid line for a skill (its allowed next commands), so the model only chooses among them.
The start of an episode (no skill yet) always goes to `navigate` and is not asked.
"""
import json

HISTORY = (60, 30, 10, 0)  # steps of 0.1 s before now
ARMS = ("left_arm", "right_arm")
GRIPPERS = ("left_gripper", "right_gripper")
WRISTS = ("wrist_camera_l", "wrist_camera_r")
TIMES = ((50, "under 5 s"), (150, "5-15 s"), (300, "15-30 s"), (600, "30-60 s"), (None, "over 60 s"))
MAX_PREVIOUS = 6

SKILLS = {
    "navigate": "arms home, then drive through the house to the next doorway or the target room",
    "approach_door": "find the door handle and stand where door opening starts",
    "open": "grasp the handle and open the door",
    "recover": "open the grippers, back off and bring the arms home after a failed attempt",
    "approach_object": "find the object and stand where picking starts",
    "pick": "grasp the object and lift it",
}
REPORTS = {  # the skill's own status text (class D): codes of supervisor.export -> words
    "driving": "driving", "doorway_blocked": "stopped at a doorway that is not passable", "arrived": "arrived",
    "stuck": "stuck, no progress", "moving": "moving to the standing pose", "at_pose": "at the standing pose",
    "recovering": "recovering", "done": "done", "no_own_check": "this skill has no check of its own",
}
NEXT = {  # skill -> commands after success, reason of a failure
    "navigate": (("approach_door", "approach_object"), "blocked"),
    "approach_door": (("open",), "blocked"),
    "open": (("navigate",), "door_not_open"),
    "approach_object": (("pick",), "blocked"),
    "pick": (("finish",), "object_not_held"),
}
DOOR_SKILLS = ("approach_door", "open")

SYSTEM = (
    "You supervise a home robot that carries out one spoken instruction: go to a room, open a closed door on the way if "
    "needed, and pick up the named object. Skills: "
    + " ".join(f"{name}: {text}." for name, text in SKILLS.items())
    + " You are asked at a fixed rate, not because anything was detected. The current skill was commanded by you; that "
      "does not mean it succeeded. Look at the images: is the door open, is the named object in the gripper, did the "
      "attempt fail? Answer with one line: status, reason, next command. Status: in_progress, succeeded or failed. "
      "Reason: none, blocked, door_not_open, object_not_held or object_dropped. Next command: continue to keep the "
      "current skill running, a skill name to switch, recover after a failed attempt, stop when a third attempt has "
      "failed or the object fell, finish when the named object is held. At a door add push or pull, the way the door "
      "opens.")


def time_text(steps: int) -> str:
    return next(text for limit, text in TIMES if limit is None or steps < limit)


def answer(status: str, reason: str, command: str, door: str | None = None) -> str:
    return ", ".join([status, reason, command] + ([door] if door else []))


def parse(line: str) -> dict:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) not in (3, 4):
        raise ValueError(f"not an answer: {line!r}")
    return dict(status=parts[0], reason=parts[1], command=parts[2], door=parts[3] if len(parts) == 4 else None)


def answers(skill: str) -> list[str]:
    """Every valid answer line while `skill` is running."""
    if skill == "recover":
        rows = [("in_progress", "none", "continue"), ("succeeded", "none", "navigate"),
                ("succeeded", "none", "approach_door"), ("succeeded", "none", "approach_object"),
                ("failed", "object_dropped", "stop")]
    else:
        following, reason = NEXT[skill]
        rows = [("in_progress", "none", "continue")] + [("succeeded", "none", c) for c in following] \
            + [("failed", reason, "recover"), ("failed", reason, "stop")]
    doors = ("push", "pull") if skill in DOOR_SKILLS else (None,)
    return [answer(*row, door) for row in rows for door in doors]


def grippers_text(joints: dict) -> str:
    """Opening of both grippers in cm (both fingers; fully open is 10 to 12); `joints[name]` holds the finger positions (m)."""
    return ", ".join(f"{name.replace('_', ' ')} {100 * float(abs(joints[name][0]) + abs(joints[name][1])):.1f} cm open"
                     for name in GRIPPERS)


def messages(instruction: str, skill: str, steps: int, previous: list[str], report: str, moments: list[dict],
             wrists: dict) -> list[dict]:
    """Chat messages. `moments`: oldest first, dict(age=steps before now, joints=grippers, image); `wrists`: camera -> image."""
    state = dict(instruction=instruction, current_skill=skill, time_in_skill=time_text(steps),
                 earlier_skills=list(previous)[-MAX_PREVIOUS:], skill_report=REPORTS[report])
    content = [dict(type="text", text=json.dumps(state))]
    for moment in moments:
        when = "now" if moment["age"] == 0 else f"{moment['age'] / 10:.0f} s ago"
        content += [dict(type="text", text=f"{when}: {grippers_text(moment['joints'])}; head camera:"),
                    dict(type="image", image=moment["image"])]
    for name in WRISTS:
        content += [dict(type="text", text=f"now, {'left' if name.endswith('l') else 'right'} wrist camera:"),
                    dict(type="image", image=wrists[name])]
    return [dict(role="system", content=[dict(type="text", text=SYSTEM)]), dict(role="user", content=content)]
