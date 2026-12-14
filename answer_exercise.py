"""Optional exercise. Check citations independently of answer quality."""


def citations_valid(refs, ranked, k=5):
    """Require nonempty citations, each contained in one of the first k hits.

    Use evaluation.contains. Malformed references must return False.
    A valid range alone cannot establish that the text supports a claim.
    """
    raise NotImplementedError("Implement citations_valid")


if __name__ == "__main__":
    import unittest

    class Contract(unittest.TestCase):
        def test_bounds_and_cutoff(self):
            hits = ["body:4-8", "body:12-15"]
            self.assertTrue(citations_valid(["body:5-7", "body:12-12"], hits))
            self.assertFalse(citations_valid(["body:5-7", "body:12-12"], hits, 1))
            self.assertFalse(citations_valid(["body:7-13"], hits))
            self.assertFalse(citations_valid(["invalid"], hits))
            self.assertFalse(citations_valid([], hits))

    unittest.main()
