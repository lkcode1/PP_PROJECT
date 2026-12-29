import tempfile
import unittest
from pathlib import Path

import pp


class DataQualityTests(unittest.TestCase):
    def test_prompt_based_domain_inference_overrides_bad_math_label(self):
        self.assertEqual(
            pp.normalize_category("math", "Write a Python function to sort a list"),
            "programming",
        )

    def test_networking_domain_inference(self):
        self.assertEqual(
            pp.normalize_category("general", "Explain how DNS resolves a domain over TCP"),
            "networking",
        )

    def test_unknown_label_falls_back_to_inferred_domain(self):
        self.assertEqual(
            pp.normalize_category("misc", "Explain the Linux kernel process scheduler"),
            "operating_systems",
        )

    def test_exact_deduplicator_distinguishes_unique_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "dedup.sqlite3"
            dedup = pp.ExactDeduplicator(db)
            self.assertTrue(dedup.add_if_new(b"a" * 32))
            self.assertFalse(dedup.add_if_new(b"a" * 32))
            self.assertTrue(dedup.add_if_new(b"b" * 32))
            dedup.close()
            self.assertFalse(db.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
