"""Optional exercise. Summarize voluntary ratings independently of QA scores."""


def helpful_fraction(ratings):
    """Return the helpful fraction among rated responses, or None if empty.

    Accept a sequence of 'helpful' and 'unhelpful' strings. Raise ValueError
    for other values. Count each already-deduplicated rating once.
    """
    raise NotImplementedError("Implement helpful_fraction")


if __name__ == "__main__":
    import unittest

    class Contract(unittest.TestCase):
        def test_rated_only(self):
            self.assertIsNone(helpful_fraction([]))
            self.assertEqual(helpful_fraction(["unhelpful"]), 0)
            self.assertAlmostEqual(
                helpful_fraction(["helpful", "unhelpful", "helpful"]), 2 / 3
            )
            with self.assertRaises(ValueError):
                helpful_fraction(["unknown"])

    unittest.main()
