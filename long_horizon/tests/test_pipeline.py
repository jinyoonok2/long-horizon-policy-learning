import unittest
from long_horizon.dataset.demos import live_instruction, specs, subsample
from long_horizon.dataset.mix import choose
from long_horizon.slurm.gate import decide
import random


class DemoTests(unittest.TestCase):
    def test_every_query_sits_on_one_grid_per_phase(self):
        for opening, success, post in ((224, 526, 20), (223, 527, 0), (7, 31, 20), (101, 133, 0)):
            rows = specs(opening, success, success + 30, post_success=post)
            nav = [r for r in rows if r["skill"] == "navigate"]
            # Elapsed actions are multiples of five for every label, so timing cannot reveal a switch.
            self.assertTrue(all(r["skill_actions"] % 5 == 0 for r in rows))
            self.assertEqual([r["frame"] for r in nav if r["command"] == "open"], [opening])
            finishes = [r["frame"] for r in rows if r["command"] == "finish"]
            self.assertTrue(finishes and min(finishes) >= success and min(finishes) - success < 5)
            if not post:
                self.assertEqual(finishes, [success])

    def test_ambiguous_arrival_frames_are_unlabelled(self):
        frames = [r["frame"] for r in specs(200, 400, 430, post_success=20) if r["skill"] == "navigate"]
        self.assertNotIn(195, frames)
        self.assertNotIn(190, frames)
        self.assertIn(185, frames)

    def test_instruction_matches_live_wording(self):
        self.assertEqual(live_instruction("Navigate to the visible door and pull the door open"), "Pull the door open")
        self.assertEqual(live_instruction("Push the door open"), "Push the door open")

    def test_subsample_keeps_switches(self):
        rows = specs(500, 900, 930, post_success=20)
        kept = subsample(rows, 14, random.Random(0))
        self.assertEqual([r for r in kept if r["command"] != "continue"], [r for r in rows if r["command"] != "continue"])
        self.assertLess(len(kept), 40)


class OpeningDemoTests(unittest.TestCase):
    def test_queries_are_on_grid_with_full_history(self):
        from long_horizon.dataset.openings import demo_queries
        for success in (61, 99, 123, 200):
            rows = demo_queries(success)
            self.assertTrue(all(e % 5 == 0 and e >= 60 and f >= 60 for f, e, _, _ in rows))
            self.assertEqual([f for f, _, c, _ in rows if c == "finish"], [success])


class MixTests(unittest.TestCase):
    def test_caps_share_across_origins(self):
        rows = [dict(target=dict(command=c), origin=o, episode=f"{o}{i % 50}", query=i)
                for c in ("continue", "open") for o, n in (("a", 1000), ("b", 100)) for i in range(n)]
        chosen = choose(rows, 150, 400, 1)
        count = lambda c, o: sum(r["target"]["command"] == c and r["origin"] == o for r in chosen)
        self.assertEqual((count("continue", "a"), count("continue", "b")), (300, 100))
        self.assertEqual((count("open", "a"), count("open", "b")), (75, 75))


class PerturbationTests(unittest.TestCase):
    def test_settings_are_stable_and_parse(self):
        from long_horizon.slurm.queue import perturbation
        self.assertEqual(perturbation("a", "early", "1"), perturbation("a", "early", "1"))
        self.assertEqual(perturbation("a", "teacher", "1"), [])
        self.assertEqual(len(perturbation("a", "offset", "1")), 4)


class GateTests(unittest.TestCase):
    def episode(self, recover=0, opens=1, state="complete"):
        result = dict(activations=dict(navigate=1, open=opens, recover=recover), evaluation=dict(recovered_success=False))
        return dict(case_id="x", arm="early", status=dict(state=state), result=result if state == "complete" else None)

    def test_smoke(self):
        self.assertTrue(decide("smoke", [self.episode()] * 4)[0])
        self.assertFalse(decide("smoke", [self.episode()] * 3 + [self.episode(state="technical_error")])[0])
        self.assertFalse(decide("smoke", [self.episode(opens=0)] * 4)[0])

    def test_recovery(self):
        self.assertTrue(decide("recovery", [self.episode(1, 2)] * 5 + [self.episode(1, 1)] * 5)[0])
        self.assertFalse(decide("recovery", [self.episode(1, 2)] * 4 + [self.episode(1, 1)] * 6)[0])
        self.assertFalse(decide("recovery", [self.episode(1, 2)] * 9)[0])


if __name__ == "__main__":
    unittest.main()
