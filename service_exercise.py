"""Optional exercise. Decide how an API client should handle service responses."""


def retry_delay(status, headers):
    """Return seconds to wait for a busy worker, or None to stop.

    Only retry 503 when Retry-After contains nonnegative integer seconds.
    Treat header names case-insensitively. Limit the wait to 30 seconds.
    Never retry a 504 automatically because the original work can still run.
    """
    raise NotImplementedError("Implement retry_delay")


if __name__ == "__main__":
    import unittest

    class Contract(unittest.TestCase):
        def test_busy(self):
            self.assertEqual(retry_delay(503, {"retry-after": "1"}), 1)
            self.assertEqual(retry_delay(503, {"Retry-After": "60"}), 30)
            self.assertEqual(retry_delay(503, {"Retry-After": "0"}), 0)

        def test_stop(self):
            for status in (200, 400, 422, 500, 504):
                self.assertIsNone(retry_delay(status, {"Retry-After": "1"}))
            for headers in ({}, {"retry-after": "-1"}, {"Retry-After": "later"}):
                self.assertIsNone(retry_delay(503, headers))

    unittest.main()
