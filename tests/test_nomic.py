import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi_docs_qa.nomic import load_encoder


class LocalModelTests(unittest.TestCase):
    def test_refuse_wrong_weights_before_loading(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "fake.gguf"
            path.write_bytes(b"GGUF")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_encoder(path)

    @unittest.skipUnless(os.getenv("NOMIC_GGUF"), "requires local Nomic weights")
    def test_real_model(self):
        import math

        encode = load_encoder(Path(os.environ["NOMIC_GGUF"]))
        sample = "search_query: How do I upload a photo?"
        a, b, c = encode(
            [
                sample,
                "search_document: Send images to the server as files.",
                "search_document: Bananas grow on plants in warm, tropical climates near the equator.",
            ]
        )
        self.assertEqual(len(a), 768)
        self.assertAlmostEqual(math.hypot(*a), 1, places=5)
        self.assertGreater(math.sumprod(a, b), math.sumprod(a, c))
        self.assertGreater(math.sumprod(a, encode([sample])[0]), 0.99999)
