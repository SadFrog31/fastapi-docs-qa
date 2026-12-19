import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "paired_interval", ROOT / "tools" / "paired_interval.py"
)
assert spec and spec.loader
paired_interval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired_interval)

# Reference values were computed independently of the script: Wilson limits by
# bisection on the score-interval definition (p - x)^2 = z^2 x (1 - x) / n, then
# Newcombe (1998) method 10 with the phi correlation from the 2x2 table.


class PairedIntervalTests(unittest.TestCase):
    def test_published_headline_reference(self):
        out = paired_interval.paired_interval(100, 41, 67, 2, 28)
        self.assertEqual(out["both_correct"], 39)
        self.assertEqual(out["neither_correct"], 31)
        self.assertEqual(out["difference"], 0.26)
        self.assertEqual(out["newcombe_ci95"], [0.162, 0.348])

    def test_small_sample_reference(self):
        out = paired_interval.paired_interval(20, 10, 14, 1, 5)
        self.assertEqual(out["difference"], 0.2)
        self.assertEqual(out["newcombe_ci95"], [-0.023, 0.393])

    def test_symmetric_discordant_is_centred_on_zero(self):
        out = paired_interval.paired_interval(100, 50, 50, 5, 5)
        self.assertEqual(out["difference"], 0)
        self.assertEqual(out["newcombe_ci95"], [-0.061, 0.061])

    def test_zero_discordant(self):
        out = paired_interval.paired_interval(100, 50, 50, 0, 0)
        self.assertEqual(out["difference"], 0)
        self.assertEqual(out["newcombe_ci95"], [0, 0])

    def test_bounds_and_difference(self):
        for args in [(10, 0, 10, 0, 10), (10, 10, 0, 10, 0), (30, 3, 27, 0, 24)]:
            out = paired_interval.paired_interval(*args)
            low, high = out["newcombe_ci95"]
            self.assertGreaterEqual(low, -1)
            self.assertLessEqual(high, 1)
            self.assertLessEqual(low, out["difference"])
            self.assertLessEqual(out["difference"], high)

    def test_inconsistent_counts_rejected(self):
        for args in [
            (100, 41, 67, 50, 28),  # only.default above default success
            (100, 41, 67, 2, 80),  # only.strict above strict success
            (100, 41, 130, 2, 28),  # success above n
            (100, 41, 67, 2, 27),  # strict success != both + only.strict
        ]:
            with self.assertRaises(ValueError):
                paired_interval.paired_interval(*args)

    def test_published_aggregate_is_consistent(self):
        with (ROOT / "results" / "heldout-aggregate.json").open() as f:
            aggregate = json.load(f)
        out = paired_interval.from_aggregate(aggregate)
        self.assertEqual(out["n"], 100)
        self.assertEqual(out["both_correct"] + out["only_default"], 41)
        self.assertEqual(out["both_correct"] + out["only_strict"], 67)
        self.assertEqual(
            out["mcnemar_p_published"], aggregate["human_paired"]["mcnemar_p"]
        )
        # Exact two-sided sign test on 2 vs 28 discordant pairs:
        # 2 * (1 + 30 + 435) / 2**30 = 8.68e-7, shown as 0.0 once rounded.
        self.assertAlmostEqual(out["mcnemar_p_exact_recomputed"], 8.68e-7, places=9)


if __name__ == "__main__":
    unittest.main()
