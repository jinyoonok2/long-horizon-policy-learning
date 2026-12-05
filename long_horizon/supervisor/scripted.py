"""Non-learned supervisors: fixtures, privileged teacher, and simple baselines."""
from ..core.contracts import CONTINUE, FINISH, IDLE, STOP, Decision


class ScriptedSupervisor:
    """Replays a command list; for interface tests only."""
    profile, model_called, privileged = "scripted_fixture", False, False

    def __init__(self, commands):
        self.commands = iter(commands)
        self.packets = []

    def choose(self, packet):
        self.packets.append(packet)
        return Decision(next(self.commands))


class DoorTeacher:
    """Privileged door-task supervisor for data collection and the fixed baseline.

    `monitor()` returns simulator truth: dict(ready, success, at_goal, approach_distance_m, recovered).
    Never report its results as learned performance.
    """
    model_called, privileged = False, True

    def __init__(self, monitor, *, opening_actions=400, recoveries=2, dwell=3,
                 early_distance_m=None, accept_goal=False, profile="door_teacher"):
        self.monitor, self.profile = monitor, profile
        self.opening_queries, self.recoveries, self.dwell = opening_actions // 5, recoveries, dwell
        self.early_distance_m, self.accept_goal = early_distance_m, accept_goal
        self.skill, self.queries, self.hold, self.recovered = IDLE, 0, 0, 0
        self.first_opening = True

    def choose(self, packet):
        skill = packet["current_skill"]
        if skill != self.skill:
            if skill == "recover":
                self.recovered += 1
            if skill == "open":
                self.first_opening = False
            self.skill, self.queries, self.hold = skill, 0, 0
        self.queries += 1
        state = self.monitor()
        if skill == IDLE:
            return Decision("navigate")
        if skill == "navigate":
            # Induced failures apply to the first attempt; retries are clean.
            if self.first_opening and self.early_distance_m is not None:
                if state["approach_distance_m"] <= self.early_distance_m:
                    return Decision("open")
            ready = state["ready"] or (self.accept_goal and self.first_opening and state["at_goal"])
            # Waiting a few queries yields several genuine handoff observations.
            self.hold = self.hold + 1 if ready else 0
            return Decision("open" if self.hold > self.dwell else CONTINUE)
        if skill == "open":
            self.hold = self.hold + 1 if state["success"] else 0
            if self.hold:
                return Decision(FINISH if self.hold > self.dwell else CONTINUE)
            if self.queries <= self.opening_queries:
                return Decision(CONTINUE)
            return Decision("recover" if self.recovered < self.recoveries else STOP)
        return Decision("navigate" if state["recovered"] else CONTINUE)


class FixedSchedule:
    """Fixed baseline without success knowledge: open on arrival, then finish after a set time.

    Reads only `at_goal` (base pose at the navigation goal), the arrival signal any navigation
    stack has about its own goal. With an offset goal it therefore opens at the wrong pose.
    It never reads door state or success and never recovers.
    """
    model_called, privileged = False, "navigation_arrival_only"
    profile = "fixed_schedule"

    def __init__(self, monitor, *, opening_actions=400):
        self.monitor, self.opening_queries = monitor, opening_actions // 5
        self.skill, self.queries = IDLE, 0

    def choose(self, packet):
        skill = packet["current_skill"]
        if skill != self.skill:
            self.skill, self.queries = skill, 0
        self.queries += 1
        if skill == IDLE:
            return Decision("navigate")
        if skill == "navigate":
            state = self.monitor()
            return Decision("open" if state.get("arrival_at_goal", state["at_goal"]) else CONTINUE)
        if skill == "open":
            return Decision(CONTINUE if self.queries <= self.opening_queries else FINISH)
        return Decision(STOP)


class ArrivalHandoff:
    """Wrap a supervisor: the navigation skill's own arrival report starts opening.

    While navigating, opening starts when the base reaches the current navigation goal
    (`at_goal` for the first, possibly offset, leg; `ready` for a later clean leg); otherwise
    navigation continues and the wrapped supervisor is not asked. Every other decision
    (recover, navigate again, finish, stop) belongs to the wrapped supervisor.
    """
    privileged = "navigation_arrival_only"

    def __init__(self, inner, monitor):
        self.inner, self.monitor = inner, monitor
        self.profile = inner.profile + "+arrival_handoff"
        self.model_called = inner.model_called

    def choose(self, packet):
        if packet["current_skill"] == "navigate":
            state = self.monitor()
            arrived = (state.get("arrival_at_goal", state["at_goal"])
                       or state.get("arrival_ready", state["ready"]))
            return Decision("open" if arrived else CONTINUE)
        return self.inner.choose(packet)
