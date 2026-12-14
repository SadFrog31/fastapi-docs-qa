"""Optional exercise on how deep a multi-passage search needs to go."""


def first_complete_rank(required, ranked):
    """Return the smallest 1-based cutoff giving complete coverage, else None.

    Reuse exercise.complete_at_k. Return None if no evidence is required.
    Never count two copies of one passage as two different evidence spans.
    """
    raise NotImplementedError("Implement first_complete_rank to run this exercise")


if __name__ == "__main__":
    import unittest

    class Contract(unittest.TestCase):
        def test_late_second_source(self):
            need = ["body:21-23", "metadata:95-99"]
            rows = ["body:20-25", "body:20-25", "metadata:94-101", "body:30-34"]
            self.assertEqual(first_complete_rank(need, rows), 3)
            self.assertIsNone(first_complete_rank(need, rows[:2]))
            self.assertIsNone(first_complete_rank([], rows))

        def test_one_passage(self):
            self.assertEqual(
                first_complete_rank(["body:3-4", "body:7-8"], ["body:2-10"]), 1
            )

    unittest.main()
