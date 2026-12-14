"""Optional exercise. Interpret a per-route latency window."""


def p95_ms(observations):
    """Use the last 256 elapsed times in milliseconds, in arrival order.

    Return None for no samples. Use the nearest-rank definition, rounding
    the rank up before indexing the sorted window. Do not mutate the input.
    """
    raise NotImplementedError("Implement p95_ms")


if __name__ == "__main__":
    import unittest

    class Contract(unittest.TestCase):
        def test_empty_and_small_windows(self):
            self.assertIsNone(p95_ms([]))
            self.assertEqual(p95_ms([1, 3, 2]), 3)
            self.assertEqual(p95_ms(list(range(1, 21))), 19)

        def test_old_slow_calls_expire(self):
            times = [999] * 100 + list(range(256, 0, -1))
            self.assertEqual(p95_ms(times), 244)
            self.assertEqual(times[0], 999)

    unittest.main()
