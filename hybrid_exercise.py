"""Optional exercise. Reproduce the hybrid ranking independently."""


def weighted_rrf(dense, lexical, k):
    """Return up to k unique refs from two lists of distinct passage refs.

    Start ranks at 1. Add 1/(1+rank) for dense and 0.5/(1+rank) for
    lexical. Break ties by first appearance, reading dense first.
    """
    raise NotImplementedError("Implement weighted_rrf")


if __name__ == "__main__":
    import unittest

    class Contract(unittest.TestCase):
        def test_agreement(self):
            self.assertEqual(weighted_rrf(["a", "b"], ["b", "c"], 2), ["b", "a"])

        def test_tie(self):
            self.assertEqual(
                weighted_rrf(["a", "b", "c"], ["d"], 4), ["a", "b", "c", "d"]
            )

        def test_empty(self):
            self.assertEqual(weighted_rrf([], ["b"], 5), ["b"])
            self.assertEqual(weighted_rrf([], [], 5), [])

    unittest.main()
