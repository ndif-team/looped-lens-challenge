"""Offline checks for Phase 2 visit comparisons."""
import unittest

from phase2_visits import compare


class VisitTests(unittest.TestCase):
    def test_distractor_first_counts_for_coverage_but_loses_pair(self):
        rows = [dict(id=style, family="color", pair=1, style=style,
                     intermediate="red", options=["blue", "red"])
                for style in ("plain", "chat")]
        readouts = {
            "plain": [dict(layer=46, tokens=["red"])],
            "chat": [dict(layer=46, tokens=["blue", "red"])],
        }
        self.assertEqual(compare(rows, readouts, (46,)), (0.5, 0, 1, 1.0))
        self.assertEqual(compare(rows[:1], readouts, (46,)), (1.0, 0, 0, 1.0))
        readouts["chat"][0]["tokens"].reverse()
        self.assertEqual(compare(rows, readouts, (46,)), (1.0, 1, 1, 1.0))
        with self.assertRaises(ValueError):
            compare(rows, readouts, (45, 46))
