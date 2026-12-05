"""Hindsight labels for recorded live episodes of nav_open_door and nav_open_pick.

Simulator truth is read here and nowhere near the model inputs. Ambiguous
moments return None and are dropped rather than guessed.
"""
from dataclasses import dataclass
from ..core.contracts import CONTINUE, FINISH, STOP


@dataclass(frozen=True)
class Rules:
    progress_fraction: float = .01   # door movement that counts as progress
    # Calibrated on 189 successful MolmoBot openings: 8.5% stall longer than 150
    # actions and 6.3% show no progress by 150 (at 40 and 100: 100% and 16%).
    stall_margin: int = 150          # actions after last progress before `recover`
    minimum_opening: int = 150       # never label a young attempt as failed
    minimum_observed: int = 350      # a failed attempt must have been given this long
    near_ready_scale: float = 2.0    # ambiguous band just outside readiness
    ready_m: float = .08
    ready_rad: float = .12
    max_recoveries: int = 2
    regrasp_gap: int = 20            # ungrasped actions before contact counts as new
    # nav_open_pick only. A failed pick is still `continue` while young and `stop` once it has had the
    # released pick budget (400 actions); in between the outcome is not yet evident.
    pick_young: int = 250
    pick_give_up: int = 400


def last_progress(states, rules):
    """Last action where the door advanced or a new grasp began."""
    best, last = states[0]["opening_fraction"], states[0]["action_count"]
    free = rules.regrasp_gap
    for s in states:
        if s["opening_fraction"] >= best + rules.progress_fraction:
            best, last = s["opening_fraction"], s["action_count"]
        # A fresh grasp is progress; holding a stuck handle, or flickering
        # contact, is not.
        if s["grasped"]:
            if free >= rules.regrasp_gap:
                last = s["action_count"]
            free = 0
        else:
            free += 1
    return last


def label_episode(queries, truth, rules=Rules(), after_open=FINISH):
    """Return (command or None, reason) per query, in order.

    after_open is the command once the door is open: `finish` for nav_open_door, `traverse` for nav_open_pick.
    """
    by_action = {s["action_count"]: s for s in truth}
    segments = {}
    for q in queries:
        m = q["meta"]
        segments.setdefault(m["activation"], dict(skill=m["skill"], start=m["action_count"] - m["skill_actions"]))
        segments[m["activation"]]["end"] = m["action_count"]
    last_activation = max(segments)
    for key, seg in segments.items():
        end = segments[key + 1]["start"] if key + 1 in segments else truth[-1]["action_count"]
        seg["states"] = [s for s in truth if seg["start"] <= s["action_count"] <= end]
        seg["length"] = end - seg["start"]
        if seg["skill"] == "open":
            seg["succeeded"] = any(s["success"] for s in seg["states"])
            seg["progress"] = last_progress(seg["states"], rules)
        if seg["skill"] == "traverse":
            seg["arrived"] = any(s["at_pick_pose"] for s in seg["states"])
        if seg["skill"] == "pick":
            seg["succeeded"] = any(s["picked"] for s in seg["states"])
        if seg["skill"] == "navigate":
            # Did this leg arrive anywhere, or was it cut short by a hand-over?
            seg["arrived"] = key + 1 in segments or any(s["ready"] or s["at_goal"] for s in seg["states"])
    recoveries, seen, labels = 0, set(), []
    for q in queries:
        m, skill = q["meta"], q["meta"]["skill"]
        if skill == "recover" and m["activation"] not in seen:
            recoveries += 1
        seen.add(m["activation"])
        state, seg = by_action[m["action_count"]], segments[m["activation"]]
        if skill == "idle":
            labels.append(("navigate", "start"))
        elif skill == "navigate":
            scale = rules.near_ready_scale
            if state["ready"]:
                labels.append(("open", "at_approach_pose"))
            elif (state["approach_distance_m"] <= rules.ready_m * scale
                  and state["approach_yaw_error"] <= rules.ready_rad * scale):
                labels.append((None, "almost_ready"))
            elif not seg["arrived"]:
                labels.append((None, "navigation_never_arrived"))
            elif state["at_goal"]:
                labels.append((None, "stopped_at_wrong_goal"))
            else:
                labels.append((CONTINUE, "still_driving"))
        elif skill == "open":
            if state["success"]:
                labels.append((after_open, "door_open"))
            elif seg["succeeded"]:
                labels.append((CONTINUE, "attempt_succeeds_later"))
            elif seg["length"] < rules.minimum_observed:
                labels.append((None, "failed_attempt_observed_too_briefly"))
            elif m["action_count"] <= seg["progress"]:
                labels.append((CONTINUE, "still_progressing"))
            elif (m["action_count"] >= seg["progress"] + rules.stall_margin
                  and m["skill_actions"] >= rules.minimum_opening):
                labels.append(("recover" if recoveries < rules.max_recoveries else STOP, "attempt_failed"))
            else:
                labels.append((None, "failure_not_yet_evident"))
        elif skill == "recover":
            if state["recovered"]:
                labels.append(("navigate", "recovered"))
            elif any(s["recovered"] for s in seg["states"]):
                labels.append((CONTINUE, "recovering"))
            else:
                labels.append((None, "recovery_never_completed"))
        elif skill == "traverse":
            if state["at_pick_pose"]:
                labels.append(("pick", "at_pick_pose"))
            elif seg["arrived"]:
                labels.append((CONTINUE, "still_traversing"))
            else:
                labels.append((None, "traverse_never_arrived"))
        elif skill == "pick":
            if state["picked"]:
                labels.append((FINISH, "object_picked"))
            elif seg["succeeded"]:
                labels.append((CONTINUE, "pick_succeeds_later"))
            elif m["skill_actions"] < rules.pick_young:
                labels.append((CONTINUE, "pick_still_young"))
            elif m["skill_actions"] >= rules.pick_give_up:
                labels.append((STOP, "pick_failed"))
            else:
                labels.append((None, "pick_failure_not_yet_evident"))
        else:
            raise ValueError("Unlabelled skill: " + skill)
    return labels
