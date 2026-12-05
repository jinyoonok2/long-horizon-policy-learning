import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from long_horizon.core.contracts import Goal, StepResult
from long_horizon.core.runtime import run
from long_horizon.dataset.build import episode_rows
from long_horizon.dataset.labels import label_episode
from long_horizon.dataset.recorder import EpisodeRecorder
from long_horizon.evaluation.score import score
from long_horizon.supervisor.prompt import messages
from long_horizon.supervisor.scripted import ScriptedSupervisor
from long_horizon.tasks.nav_open_door import TASK
from long_horizon.tests.test_core import Fake, observation


def state(a, **kw):
    base = dict(action_count=a, ready=False, at_goal=False, approach_distance_m=3., approach_yaw_error=1.,
                success=False, opening_fraction=0., grasped=False, recovered=False)
    return dict(base, **kw)


def query(a, skill, skill_actions, activation):
    return dict(meta=dict(decision=a // 5, action_count=a, skill=skill, skill_actions=skill_actions, activation=activation))


class LabelTests(unittest.TestCase):
    def opening(self, length, truth):
        return [query(a, "open", a, 1) for a in range(0, length + 1, 5)], truth

    def test_slow_success_is_never_recover(self):
        truth = [state(a, opening_fraction=0., success=a >= 380) for a in range(0, 401)]
        labels = label_episode(*self.opening(400, truth))
        self.assertEqual({c for c, _ in labels}, {"continue", "finish"})

    def test_failed_attempt_labels_recover_only_after_margin(self):
        truth = [state(a, opening_fraction=min(a, 100) / 1000) for a in range(0, 401)]
        labels = label_episode(*self.opening(400, truth))
        by = {a: c for a, (c, _) in zip(range(0, 401, 5), labels)}
        self.assertEqual(by[50], "continue")
        self.assertIsNone(by[200])
        self.assertEqual(by[300], "recover")

    def test_holding_a_stuck_handle_is_not_progress(self):
        truth = [state(a, grasped=a >= 60) for a in range(0, 401)]
        by = {a: c for a, (c, _) in zip(range(0, 401, 5), label_episode(*self.opening(400, truth)))}
        self.assertEqual(by[55], "continue")
        self.assertIsNone(by[200])
        self.assertEqual(by[300], "recover")
        flicker = [state(a, grasped=a >= 60 and a % 3 == 0) for a in range(0, 401)]
        by = {a: c for a, (c, _) in zip(range(0, 401, 5), label_episode(*self.opening(400, flicker)))}
        self.assertEqual(by[300], "recover")

    def test_chain_open_traverse_pick(self):
        # open succeeds at 100, traverse reaches the pick pose at 300, the object is held from 600 on.
        truth = [state(a, success=a >= 100, at_pick_pose=300 <= a < 400, picked=a >= 600) for a in range(0, 701)]
        queries = ([query(a, "open", a, 1) for a in range(0, 101, 5)]
                   + [query(a, "traverse", a - 100, 2) for a in range(105, 301, 5)]
                   + [query(a, "pick", a - 300, 3) for a in range(305, 601, 5)])
        by = {q["meta"]["action_count"]: c for q, (c, _) in zip(queries, label_episode(queries, truth, after_open="traverse"))}
        self.assertEqual((by[95], by[100]), ("continue", "traverse"))
        self.assertEqual((by[295], by[300]), ("continue", "pick"))
        self.assertEqual((by[595], by[600]), ("continue", "finish"))

    def test_failed_pick_continues_then_stops(self):
        truth = [state(a, at_pick_pose=True, picked=False) for a in range(0, 501)]
        queries = [query(a, "pick", a, 1) for a in range(0, 501, 5)]
        by = {q["meta"]["action_count"]: c for q, (c, _) in zip(queries, label_episode(queries, truth, after_open="traverse"))}
        self.assertEqual(by[100], "continue")
        self.assertIsNone(by[300])
        self.assertEqual(by[400], "stop")

    def test_short_failed_attempt_is_dropped(self):
        truth = [state(a) for a in range(0, 101)]
        self.assertEqual({c for c, _ in label_episode(*self.opening(100, truth))}, {None})

    def test_third_failure_is_stop(self):
        queries, truth, a, act = [], [], 0, 0
        for _ in range(3):
            for skill, n in (("navigate", 50), ("open", 400), ("recover", 100)):
                act += 1
                for k in range(0, n, 5): queries.append(query(a + k, skill, k, act))
                truth += [state(a + k) for k in range(n)]
                a += n
        truth.append(state(a))
        labels = label_episode(queries, truth)
        final = [c for (c, _), q in zip(labels, queries) if q["meta"]["skill"] == "open" and q["meta"]["activation"] == 8]
        self.assertIn("stop", final)
        self.assertNotIn("recover", final)

    def test_stuck_navigation_teaches_nothing(self):
        qs = [query(a, "navigate", a, 1) for a in range(0, 100, 5)]
        self.assertEqual({c for c, _ in label_episode(qs, [state(a) for a in range(0, 100)])}, {None})

    def test_failed_recovery_teaches_nothing(self):
        qs = [query(a, "recover", a, 1) for a in range(0, 50, 5)]
        self.assertEqual({c for c, _ in label_episode(qs, [state(a) for a in range(0, 50)])}, {None})
        done = [state(a, recovered=a >= 40) for a in range(0, 50)]
        self.assertEqual([c for c, _ in label_episode(qs, done)], ["continue"] * 8 + ["navigate"] * 2)

    def test_navigation_labels(self):
        qs = [query(a, "navigate", a, 1) for a in (0, 5, 10)]
        truth = [state(0), state(5, approach_distance_m=.12, approach_yaw_error=.1), state(10, ready=True, approach_distance_m=.05)]
        self.assertEqual([c for c, _ in label_episode(qs, truth)], ["continue", None, "open"])


class RoundTripTests(unittest.TestCase):
    def test_recorded_packets_become_rows_identical_to_live_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "episode"
            recorder, log, live = EpisodeRecorder(folder), [], []
            n = dict(a=0)
            recorder.state(0, "idle", state(0), (0., np.zeros(3), np.zeros(3)))
            def advance(action, skill):
                n["a"] += 1
                recorder.state(n["a"], skill, state(n["a"], ready=skill == "navigate" and n["a"] >= 15,
                               success=skill == "open"), (0., np.zeros(3), np.zeros(3)))
                return StepResult(observation())
            def on_query(packet, meta):
                live.append(packet)
                recorder.query(packet, meta)
            result = run(TASK, Goal("Push the door open", "the door"), observation(),
                         ScriptedSupervisor(["navigate", "continue", "continue", "open", "open", "finish", "finish"]),
                         {s.name: (lambda k=s.name: Fake(log, k)) for s in TASK.skills}, advance,
                         on_query=on_query, event_sink=recorder.event)
            recorder.close()
            (folder / "receipt.json").write_text(json.dumps(dict(house=1)))
            (folder / "status.json").write_text(json.dumps(dict(state="complete")))
            rows, _ = episode_rows(folder, TASK, "train", origin="live")
            self.assertEqual(len(rows), len(live))
            self.assertEqual([r["target"]["command"] for r in rows][:1] + [rows[-1]["target"]["command"]], ["navigate", "finish"])
            for row, packet in zip(rows, live):
                a = messages(row["inputs"], TASK, root=folder / "inputs")[1]["content"]
                b = messages(packet, TASK)[1]["content"]
                self.assertEqual([x.get("text") for x in a], [x.get("text") for x in b])
            self.assertTrue(score(result, True, 1.)["full_success"])
            self.assertTrue(score(result, False, 0.)["false_finish"])


if __name__ == "__main__":
    unittest.main()
