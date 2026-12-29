import gzip
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import pp
import pp_synthetic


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

    def test_synthetic_generator_covers_all_ten_domains(self):
        import random
        self.assertEqual(len(pp_synthetic.DOMAINS), 10)
        for domain in pp_synthetic.DOMAINS:
            record = pp_synthetic.make_record(domain, 17, random.Random(17))
            self.assertEqual(record["category"], domain)
            self.assertGreaterEqual(len(record["instruction"]), 8)
            self.assertGreaterEqual(len(record["output"]), 12)

    def test_synthetic_percent_answer_is_arithmetically_correct(self):
        import random
        rng = random.Random(9)
        a, b = rng.randint(11, 997), rng.randint(3, 97)
        record = pp_synthetic.make_record("math", 2, random.Random(9))
        self.assertIn(f"{a*b/10:g}", record["output"])
        self.assertIn(f"{b}% of {a*10}", record["instruction"])

    def test_audit_preserves_all_accepted_records_and_writes_balanced_copy(self):
        domains = list(pp_synthetic.DOMAINS)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            source_dir = data_dir / "source"
            out_dir = root / "artifacts"
            processed_dir = out_dir / "processed"
            report_dir = out_dir / "reports"
            source_dir.mkdir(parents=True)
            processed_dir.mkdir(parents=True)
            report_dir.mkdir(parents=True)

            source = source_dir / "records.jsonl"
            with source.open("w", encoding="utf-8") as f:
                for domain in domains:
                    for i in range(100):
                        row = {
                            "category": domain,
                            "instruction": f"Explain task {domain} number {i:04d} in detail.",
                            "output": f"Verified unique response for domain {domain}, record {i:04d}, with enough explanatory detail.",
                        }
                        f.write(json.dumps(row) + "\\n")

            with patch.object(pp, "ROOT", root), \\
                 patch.object(pp, "DATA_DIR", data_dir), \\
                 patch.object(pp, "OUT_DIR", out_dir), \\
                 patch.object(pp, "PROCESSED_DIR", processed_dir), \\
                 patch.object(pp, "REPORT_DIR", report_dir):
                report = pp.audit_and_clean()

            self.assertTrue(report["quality_gate"]["passed"])
            self.assertEqual(report["counts"]["accepted"], 1000)
            all_count = 0
            balanced_count = 0
            for path in (processed_dir / "cleaned_train.jsonl.gz",
                         processed_dir / "cleaned_val.jsonl.gz"):
                with gzip.open(path, "rt", encoding="utf-8") as f:
                    all_count += sum(1 for _ in f)
            for path in (processed_dir / "cleaned_train_balanced.jsonl.gz",
                         processed_dir / "cleaned_val_balanced.jsonl.gz"):
                with gzip.open(path, "rt", encoding="utf-8") as f:
                    balanced_count += sum(1 for _ in f)
            self.assertEqual(all_count, 1000)
            self.assertEqual(balanced_count, 1000)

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
