"""Check complete evidence coverage for the top k retrieved passages."""

from evaluation import recall_at_k


def complete_at_k(required, ranked, k):
    """Return whether every required span is covered by the first k passages.

    A single passage can cover multiple required spans. A partial overlap
    does not count. Return None for a question without required evidence.
    Use the same cutoff validation and containment rules as recall_at_k.
    """
    recall = recall_at_k(required, ranked, k)
    return None if recall is None else recall == 1


if __name__ == "__main__":
    import unittest

    class Contract(unittest.TestCase):
        def test_coverage(self):
            need = ["body:21-23", "body:36-36"]
            ranked = ["body:20-25", "body:20-25", "body:36-42"]
            self.assertIs(complete_at_k(need, ranked, 2), False)
            self.assertIs(complete_at_k(need, ranked, 3), True)
            self.assertIs(complete_at_k(need, ["body:20-40"], 1), True)
            self.assertIs(complete_at_k(need, ["body:22-40"], 1), False)
            self.assertIs(complete_at_k(need, ["metadata:20-40"], 1), False)
            self.assertIsNone(complete_at_k([], [], 1))

        def test_invalid_cutoff(self):
            for k in (0, -1, True, 1.5):
                with self.assertRaises(ValueError):
                    complete_at_k([], [], k)

    unittest.main()
