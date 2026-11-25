from pathlib import Path
import tempfile
import unittest
import numpy as np
from long_horizon.dataset.recorder import EpisodeRecorder
from long_horizon.skills.recover import choose_retreat
from long_horizon.dataset.mix import limit_opening_only
from long_horizon.skills.clearance import choose_offset, clear, motion
from long_horizon.skills.navigate import entry_path


class ClearanceTests(unittest.TestCase):
    def test_motion_respects_step_limits_and_arrives(self):
        poses = motion([0, 0, 0], [[.5, 0, .4]])
        steps = np.diff(np.vstack([[0, 0, 0], poses]), axis=0)
        self.assertLessEqual(np.linalg.norm(steps[:, :2], axis=1).max(), .0501)
        self.assertLessEqual(np.abs(steps[:, 2]).max(), .1001)
        np.testing.assert_allclose(poses[-1], [.5, 0, .4], atol=2e-3)

    def test_wall_rejects_the_path(self):
        self.assertFalse(clear([0, 0, 0], [[1, 0, 0]], lambda p: not .4 < p[0] < .6))
        self.assertTrue(clear([0, 0, 0], [[1, 0, 0]], lambda p: True))

    def test_touching_robot_may_leave_but_not_stay(self):
        free = lambda p: p[0] > .1
        self.assertTrue(clear([0, 0, 0], [[.5, 0, 0]], free))
        self.assertFalse(clear([0, 0, 0], [[-.5, 0, 0]], free))

    def test_offset_mirrors_away_from_a_wall(self):
        goal, used = choose_offset([0, 0, 0], (-.4, -.35, -.4), lambda p: p[1] > -.1)
        self.assertGreater(goal[1], 0)
        self.assertEqual(used[0], -.4)
        self.assertEqual(choose_offset([0, 0, 0], (-.4, -.35, -.4), lambda p: False), (None, None))

    def test_entry_path_goes_around(self):
        path = np.array([[.5, 0.], [2., 0.]])
        blocked = lambda p: not (.2 < p[0] < .4 and abs(p[1]) < .1)
        result = entry_path(np.zeros(3), path, 0., blocked)
        self.assertEqual(len(result), 3)
        self.assertEqual(len(entry_path(np.array([.45, 0, 0]), path, 0., blocked)), 2)
        with self.assertRaises(RuntimeError):
            entry_path(np.array([-2., 0, 0]), path, 0., blocked)


class RetreatTests(unittest.TestCase):
    def test_pressed_robot_finds_a_way_out_sideways(self):
        # Walls everywhere except far enough along +y; straight back is blocked.
        goal = choose_retreat(np.zeros(3), lambda p: p[1] > .1 and abs(p[0]) < .05)
        self.assertGreater(goal[1], .1)
        self.assertIsNone(choose_retreat(np.zeros(3), lambda p: False))


class RecorderTests(unittest.TestCase):
    def test_steps_keep_commands_sensors_and_video(self):
        import h5py
        with tempfile.TemporaryDirectory() as tmp:
            r = EpisodeRecorder(Path(tmp) / "e")
            image = np.zeros((32, 48, 3), np.uint8)
            obs = lambda n: dict(head_camera=image, qpos=dict(arm=np.full(7, n)), label="text",
                                 points=np.zeros((n + 1, 2)))
            r.observe(obs(0), np.zeros(3))
            r.command(0, "open", dict(base=np.ones(3)))
            r.observe(obs(1), np.ones(3))
            r.close()
            with h5py.File(Path(tmp) / "e/steps/sensors.h5") as h:
                self.assertEqual(h.attrs["steps"], 2)
                self.assertEqual(h["qpos.arm/value_0"].shape, (2, 7))
                self.assertEqual(h["ctrl/value_0"][1].tolist(), [1, 1, 1])
                self.assertEqual(list(h["points"]), ["index_0", "index_1", "value_0", "value_1"])
                self.assertNotIn("head_camera", h)
                self.assertNotIn("label", h)
            self.assertIn('"command": {"base": [1.0', (Path(tmp) / "e/steps/actions.jsonl").read_text())
            self.assertGreater((Path(tmp) / "e/steps/head_camera.mp4").stat().st_size, 0)


class OpeningShareTests(unittest.TestCase):
    def test_trims_opening_only_but_keeps_failures(self):
        row = lambda o, c: dict(origin=o, target=dict(command=c))
        rows = ([row("live", "continue")] * 70 + [row("lrl_rollouts", "recover")] * 10
                + [row("lrl_rollouts", "continue")] * 40 + [row("molmobot_demos", "finish")] * 20)
        out = limit_opening_only(rows, .3)
        only = [r for r in out if r["origin"] != "live"]
        self.assertLessEqual(len(only), 30)
        self.assertEqual(sum(r["target"]["command"] == "recover" for r in only), 10)
        self.assertEqual({r["target"]["command"] for r in only}, {"recover", "continue", "finish"})
