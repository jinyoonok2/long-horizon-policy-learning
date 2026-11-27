import unittest
from navigation_opening.navdp_training.pap import legs

def row(skill, goal=False):
    return dict(skill=skill, at_goal=goal, ready=False)

class LegTests(unittest.TestCase):
    def test_leg_starts_one_row_before_first_navigate_row(self):
        rows = [row('idle')] + [row('navigate')] * 3 + [row('navigate', True), row('open'), row('recover'), row('navigate'), row('navigate')]
        found = legs(rows)
        self.assertEqual([(l['start'], l['end'], l['arrived']) for l in found], [(0, 4, True), (6, 8, False)])

if __name__ == '__main__':
    unittest.main()
