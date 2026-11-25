import unittest
from long_horizon.dataset.mix import limit_per_episode


def row(episode, query, command="recover", origin="live"):
    return dict(episode=episode, query=query, origin=origin, target=dict(command=command))


class EpisodeLimit(unittest.TestCase):
    def test_long_runs_cannot_dominate(self):
        rows = [row("a", q) for q in range(57)] + [row("b", q) for q in range(3)]
        kept = limit_per_episode(rows, 6, ("recover",))
        a = [r["query"] for r in kept if r["episode"] == "a"]
        self.assertEqual((len(a), a[0], a[-1], len(set(a))), (6, 0, 56, 6))
        self.assertEqual(sum(r["episode"] == "b" for r in kept), 3)

    def test_other_commands_and_origins_are_separate(self):
        rows = [row("a", q) for q in range(9)] + [row("a", q, origin="induced") for q in range(9)]
        rows += [row("a", q, "continue") for q in range(9)]
        kept = limit_per_episode(rows, 2, ("recover",))
        self.assertEqual(sum(r["target"]["command"] == "recover" for r in kept), 4)
        self.assertEqual(sum(r["target"]["command"] == "continue" for r in kept), 9)

    def test_limit_never_repeats_a_row(self):
        for n in range(1, 60):
            kept = limit_per_episode([row("a", q) for q in range(n)], 6, ("recover",))
            self.assertEqual(len({r["query"] for r in kept}), min(6, n))


if __name__ == "__main__":
    unittest.main()
