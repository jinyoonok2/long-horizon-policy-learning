import json
import unittest

from navigation_opening.contracts import Evidence, Frame, Mission, Skill
from navigation_opening.coordinator import Coordinator, Limits
from navigation_opening.executors import NativePolicyExecutor
from navigation_opening.planners import FixedPlanner, JsonPlanner, parse_decision


class Policy:
    def __init__(self):
        self.resets = 0
        self.observations = []

    def reset(self):
        self.resets += 1

    def get_action(self, observation):
        self.observations.append(observation)
        return {"native_action": len(self.observations)}


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.nav, self.open = Policy(), Policy()
        self.executors = {
            skill: NativePolicyExecutor(policy, observation_adapter=lambda obs, target: (obs, target))
            for skill, policy in ((Skill.NAVIGATE, self.nav), (Skill.OPEN, self.open))
        }
        self.mission = Mission("Go to door A and open it", "door_a")

    def runner(self, planner=None, **kwargs):
        return Coordinator(self.mission, planner or FixedPlanner(), self.executors, **kwargs)

    def test_continuous_handoff_uses_reached_observation_and_verifies(self):
        runner = self.runner()
        runner.tick(Frame({"frame": "start"}, Evidence()))
        reached = {"frame": "actual_navigation_result"}
        runner.tick(Frame(reached, Evidence(ready_to_open=True)))
        self.assertIs(self.open.observations[0][0], reached)
        self.assertEqual((self.nav.resets, self.open.resets), (1, 1))
        self.assertEqual(runner.status, "running")
        self.assertIsNone(runner.tick(Frame({}, Evidence(True, True))))
        self.assertEqual(runner.status, "succeeded")
        self.assertEqual(runner.actions, 2)

    def test_model_cannot_open_before_readiness(self):
        planner = JsonPlanner(lambda context, observation: '{"skill":"open","target":"door_a"}')
        runner = self.runner(planner)
        self.assertIsNone(runner.tick(Frame({}, Evidence())))
        self.assertEqual(runner.status, "error")
        self.assertEqual((self.nav.resets, self.open.resets), (0, 0))

    def test_target_drift_is_rejected(self):
        planner = JsonPlanner(lambda context, observation: '{"skill":"navigate","target":"door_b"}')
        runner = self.runner(planner)
        runner.tick(Frame({}, Evidence()))
        self.assertEqual(runner.status, "error")
        self.assertEqual(runner.actions, 0)

    def test_stop_and_unearned_verify_cannot_claim_success(self):
        for skill, expected in (("stop", "stopped"), ("verify", "error")):
            planner = JsonPlanner(lambda context, observation: json.dumps(dict(skill=skill, target="door_a")))
            runner = self.runner(planner)
            runner.tick(Frame({}, Evidence(True, True)))
            self.assertEqual(runner.status, expected)

    def test_timeout_does_not_retry_forever(self):
        runner = self.runner(limits=Limits(navigation_steps=2, attempts_per_skill=1))
        for _ in range(6):
            runner.tick(Frame({}, Evidence()))
        self.assertEqual(runner.status, "stopped")
        self.assertEqual(runner.actions, 2)
        self.assertEqual(self.nav.resets, 1)
        self.assertIn("skill_timeout", [event["event"] for event in runner.events])

    def test_total_budget_caps_actions(self):
        runner = self.runner(limits=Limits(total_actions=1))
        runner.tick(Frame({}, Evidence()))
        self.assertIsNone(runner.tick(Frame({}, Evidence())))
        self.assertEqual(runner.status, "failed")
        self.assertEqual(len(self.nav.observations), 1)

    def test_privileged_monitor_labels_are_not_silently_accepted(self):
        runner = self.runner()
        runner.tick(Frame({}, Evidence(True, True, "simulator_ground_truth")))
        self.assertEqual(runner.status, "error")
        self.assertEqual(runner.actions, 0)

    def test_planner_does_not_receive_executor_payload(self):
        seen = []

        def generate(context, observation):
            seen.append((context, observation))
            return '{"skill":"navigate","target":"door_a"}'

        runner = self.runner(JsonPlanner(generate))
        runner.tick(Frame({"simulator_internal": "executor_only"}, Evidence(), {"rgb": "selected_view"}))
        self.assertEqual(seen[0][1], {"rgb": "selected_view"})
        self.assertNotIn("simulator_internal", json.dumps(seen))

    def test_execution_errors_propagate(self):
        def broken(context, observation):
            raise RuntimeError("provider unavailable")
        runner = self.runner(JsonPlanner(broken))
        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            runner.tick(Frame({}, Evidence()))
        self.assertEqual(runner.actions, 0)

    def test_strict_command_schema(self):
        for text in ('{"skill":"teleport","target":"door_a"}',
                     '{"skill":"navigate","target":"door_a","success":true}',
                     '{"skill":"open","target":""}'):
            with self.assertRaises(ValueError):
                parse_decision(text)


if __name__ == "__main__":
    unittest.main()
