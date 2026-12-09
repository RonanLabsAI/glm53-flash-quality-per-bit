import unittest

from analyze_core import calibration, paired
from eval_core import COMMON, grade, read_rows


class FixturesAndScoring(unittest.TestCase):
    def test_frozen_counts(self):
        items = read_rows(COMMON / "battery.jsonl")
        self.assertEqual(len({row["id"] for row in items}), 120)
        self.assertEqual({task: sum(r["task"] == task for r in items)
                          for task in ("math", "code", "reasoning", "metar")},
                         dict(math=30, code=30, reasoning=30, metar=30))
        self.assertEqual(len(read_rows(COMMON / "calibration.jsonl")), 32)

    def test_scoring_exact_type(self):
        self.assertTrue(grade("1,024", 1024))
        self.assertFalse(grade("1,024 km", 1024))
        self.assertTrue(grade('{"wind": 1}', {"wind": 1}))
        self.assertFalse(grade('{"wind": true}', {"wind": 1}))

    def test_pairs_and_logprob_alignment(self):
        left = {"x": {"answer": "2", "correct": True}}
        right = {"x": {"answer": "3", "correct": False}}
        self.assertEqual(paired(left, right)["worsened"], 1)
        row = dict(first_token_text=" x", offset=1,
                   scores=[None, dict(target=10, logprob=-0.5, top={"10": -0.5})])
        summary = calibration({"x": row}, {"x": row})
        self.assertEqual(summary["teacher_forced_nll_n"], 1)
        self.assertEqual(summary["mean_shared_top20_plus_tail_kl"], 0)


if __name__ == "__main__":
    unittest.main()
