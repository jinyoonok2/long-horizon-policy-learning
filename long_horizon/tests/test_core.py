import json
import unittest
import numpy as np
from long_horizon.core.contracts import Decision, Goal, InvalidDecision, SkillSpec, StepResult, TaskSpec
from long_horizon.core.packet import CAMERAS, JOINTS, SCHEMA, validate
from long_horizon.core.runtime import run
from long_horizon.supervisor.prompt import messages
from long_horizon.supervisor.scripted import ArrivalHandoff, DoorTeacher, FixedSchedule, ScriptedSupervisor
from long_horizon.tasks.nav_open_door import TASK

GOAL = Goal("Push the door open", "the door")


def observation():
    value = {k: np.zeros((8, 12, 3), dtype=np.uint8) for k in CAMERAS}
    value["qpos"] = {k: np.zeros(6) for k in JOINTS}
    return value


class Fake:
    def __init__(self, log, name): self.log, self.name = log, name
    def activate(self, obs): self.log.append("start " + self.name)
    def action(self, obs): return {"skill": self.name}
    def cancel(self): self.log.append("cancel " + self.name)


def execute(commands, task=TASK, **kwargs):
    log, packets = [], []
    supervisor = commands if not isinstance(commands, list) else ScriptedSupervisor(commands)
    factories = {s.name: (lambda n=s.name: Fake(log, n)) for s in task.skills}
    result = run(task, GOAL, observation(), supervisor, factories, lambda a, s: StepResult(observation()),
                 on_query=lambda p, m: packets.append((p, m)), **kwargs)
    return result, log, packets


class RuntimeTests(unittest.TestCase):
    def test_full_chain_with_recovery(self):
        result, log, packets = execute(["navigate", "open", "open", "recover", "recover", "navigate",
                                        "open", "open", "finish", "finish"])
        self.assertEqual(result["status"], "claimed_complete")
        self.assertEqual(result["activations"], dict(navigate=2, open=2, recover=1))
        self.assertEqual(log, ["start navigate", "cancel navigate", "start open", "cancel open", "start recover",
                               "cancel recover", "start navigate", "cancel navigate", "start open", "cancel open"])
        self.assertEqual(packets[-1][0]["previous_skills"], ["navigate", "open", "recover", "navigate"])

    def test_single_vote_does_not_switch(self):
        result, log, _ = execute(["navigate", "open", "continue", "open", "continue", "stop", "stop"])
        self.assertEqual(result["activations"]["open"], 0)
        self.assertEqual(result["status"], "stopped")

    def test_every_query_is_on_cadence_and_hides_counts(self):
        _, _, packets = execute(["navigate"] + ["continue"] * 30 + ["open", "open", "finish", "finish"])
        for packet, meta in packets:
            self.assertEqual(meta["action_count"] % TASK.cadence, 0)
            validate(packet, TASK)
            text = json.dumps({k: v for k, v in packet.items() if k != "observation_history"})
            self.assertNotIn("action_count", text)
            self.assertNotIn("success", text)
        self.assertEqual([f["age_actions"] for f in packets[0][0]["observation_history"]], [0])
        self.assertEqual([f["age_actions"] for f in packets[20][0]["observation_history"]], [60, 30, 10, 0])

    def test_disallowed_commands_are_rejected_not_executed(self):
        result, log, _ = execute(["navigate", "finish", "recover", "open", "open", "finish", "finish"])
        self.assertEqual(result["invalid_decisions"], 2)
        self.assertNotIn("start recover", log)
        self.assertEqual(result["status"], "claimed_complete")

    def test_repeated_invalid_ends_episode(self):
        result, _, _ = execute(["navigate"] + ["finish"] * 5)
        self.assertEqual(result["status"], "invalid_decision")

    def test_recovery_limit(self):
        cycle = ["open", "open", "recover", "recover", "navigate"]
        result, _, _ = execute(["navigate"] + cycle * 2 + ["open", "open", "recover", "recover", "stop", "stop"])
        self.assertEqual(result["activations"]["recover"], 2)
        self.assertEqual(result["invalid_decisions"], 2)

    def test_invalid_answer_is_not_a_crash_but_infrastructure_failure_is(self):
        class Bad:
            profile, model_called, privileged = "bad", True, False
            def __init__(self, error): self.error, self.n = error, 0
            def choose(self, packet):
                self.n += 1
                if self.n == 1: return Decision("navigate")
                raise self.error
        self.assertEqual(execute(Bad(InvalidDecision("x")))[0]["status"], "invalid_decision")
        self.assertEqual(execute(Bad(RuntimeError("server down")))[0]["status"], "error")

    def test_budget_ends_on_cadence(self):
        result, _, packets = execute(["navigate"] + ["continue"] * 400)
        self.assertEqual(result["reason"], "navigate_action_budget_exhausted")
        self.assertEqual(result["actions"], 1000)

    def test_safety_abort(self):
        result, _, _ = execute(["navigate", "continue"], safety_abort=lambda skill: skill == "navigate")
        self.assertEqual(result["status"], "aborted")

    def test_second_task_needs_no_runtime_change(self):
        task = TaskSpec("toy", "Toy.", (SkillSpec("pick", "pick it", 50),),
                        {"idle": ("pick",), "pick": ("finish",)})
        result, _, packets = execute(["pick", "finish"], task=task)
        self.assertEqual(result["status"], "claimed_complete")
        self.assertIn("pick", messages(packets[-1][0], task)[0]["content"])

    def test_off_cadence_history_is_refused(self):
        with self.assertRaises(ValueError):
            TaskSpec("bad", "x", (SkillSpec("a", "a", 10),), {"idle": ("a",), "a": ()}, history_offsets=(7, 0))

    def test_packet_rejects_extra_fields(self):
        _, _, packets = execute(["navigate", "stop", "stop"])
        with self.assertRaises(ValueError):
            validate(dict(packets[0][0], success=True), TASK)


class RetreatTests(unittest.TestCase):
    def test_prefers_straight_back_then_turns_then_shortens(self):
        from long_horizon.skills.recover import choose_retreat
        pose = np.array([0., 0., 0.])
        np.testing.assert_allclose(choose_retreat(pose, lambda p: True), [-.45, 0, 0], atol=1e-9)
        wall = choose_retreat(pose, lambda p: p[0] > -.40)
        self.assertAlmostEqual(float(np.hypot(*wall[:2])), .45)
        self.assertGreater(abs(wall[1]), .1)
        near = choose_retreat(pose, lambda p: abs(p[1]) < .05 and p[0] > -.2)
        np.testing.assert_allclose(near, [-.15, 0, 0], atol=1e-9)
        self.assertIsNone(choose_retreat(pose, lambda p: False))


class TeacherTests(unittest.TestCase):
    def test_teacher_recovers_then_finishes(self):
        world = dict(skill="idle", n=0, attempts=0)
        state = dict(ready=False, success=False, at_goal=False, handle_distance_m=5., recovered=False)
        teacher = DoorTeacher(lambda: dict(state), opening_actions=50)
        log = []
        class Skill(Fake):
            def activate(self, obs):
                world["skill"], world["n"] = self.name, 0
                world["attempts"] += self.name == "open"
            def action(self, obs):
                world["n"] += 1
                state["ready"] = self.name == "navigate" and world["n"] > 20
                state["success"] = self.name == "open" and world["attempts"] == 2 and world["n"] > 20
                state["recovered"] = self.name == "recover" and world["n"] > 20
                return {"a": 1}
        result = run(TASK, GOAL, observation(), teacher, {s.name: (lambda n=s.name: Skill(log, n)) for s in TASK.skills},
                     lambda a, s: StepResult(observation()))
        self.assertEqual(result["status"], "claimed_complete")
        self.assertEqual(result["activations"], dict(navigate=2, open=2, recover=1))
        self.assertTrue(result["ground_truth_used_for_control"])



class ScheduleTests(unittest.TestCase):
    def test_schedule_opens_on_arrival_then_finishes_blind(self):
        world = dict(skill="idle", n=0)
        reads = []
        class Truth(dict):
            def __getitem__(self, key):
                reads.append(key)
                return dict.__getitem__(self, key)
        def monitor():
            return Truth(at_goal=world["skill"] == "navigate" and world["n"] > 20, ready=False, success=False)
        class Skill(Fake):
            def activate(self, obs): world["skill"], world["n"] = self.name, 0
            def action(self, obs):
                world["n"] += 1
                return {"a": 1}
        result = run(TASK, GOAL, observation(), FixedSchedule(monitor, opening_actions=50),
                     {s.name: (lambda n=s.name: Skill([], n)) for s in TASK.skills}, lambda a, s: StepResult(observation()))
        self.assertEqual(result["status"], "claimed_complete")
        self.assertEqual(result["activations"], dict(navigate=1, open=1, recover=0))
        self.assertEqual(set(reads), {"at_goal"})


class HandoffTests(unittest.TestCase):
    def test_arrival_opens_and_inner_decides_the_rest(self):
        state = dict(at_goal=False, ready=False)
        inner = ScriptedSupervisor(["navigate", "recover", "recover", "navigate", "finish", "finish"])
        inner.profile = "fixture"
        world = dict(skill="idle", n=0, legs=0)
        class Skill(Fake):
            def activate(self, obs):
                world["skill"], world["n"] = self.name, 0
                world["legs"] += self.name == "navigate"
            def action(self, obs):
                world["n"] += 1
                arrived = world["skill"] == "navigate" and world["n"] > 20
                state["at_goal"] = arrived and world["legs"] == 1
                state["ready"] = arrived and world["legs"] == 2
                return {"a": 1}
        supervisor = ArrivalHandoff(inner, lambda: dict(state))
        result = run(TASK, GOAL, observation(), supervisor, {s.name: (lambda n=s.name: Skill([], n)) for s in TASK.skills},
                     lambda a, s: StepResult(observation()))
        self.assertEqual(result["status"], "claimed_complete")
        self.assertEqual(result["activations"], dict(navigate=2, open=2, recover=1))
        self.assertEqual(supervisor.profile, "fixture+arrival_handoff")

if __name__ == "__main__":
    unittest.main()
