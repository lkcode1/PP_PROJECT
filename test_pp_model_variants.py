import json
import unittest
from pathlib import Path

import pp


class PPModelVariantTests(unittest.TestCase):
    def test_base_dataset_discovery_excludes_guardrail_data(self):
        safety_file = Path("data/safety/guardrail_seed.jsonl").resolve()
        self.assertTrue(safety_file.is_file())
        discovered = {p.resolve() for p in pp.discover_datasets()}
        self.assertNotIn(safety_file, discovered)


    def test_archive_and_archives_are_excluded_from_sft_discovery(self):
        paths = [
            Path("data/archive/temporary_quarantine.jsonl"),
            Path("data/archives/temporary_quarantine.jsonl"),
            Path("data/imported/temporary_raw.jsonl"),
        ]
        discovered = set()
        try:
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"instruction":"x","output":"y"}) + chr(10), encoding="utf-8")
            discovered = {p.resolve() for p in pp.discover_datasets()}
            for path in paths:
                self.assertNotIn(path.resolve(), discovered)
        finally:
            for path in paths:
                path.unlink(missing_ok=True)
                try:
                    path.parent.rmdir()
                except OSError:
                    pass

    def test_safety_screened_distillation_is_a_valid_audit_source(self):
        path = Path("data/distillation/temporary_safe.jsonl")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"instruction":"Explain a safe example clearly","output":"A safe answer explains the topic and gives a harmless example."}\\n', encoding="utf-8")
            discovered = {p.resolve() for p in pp.discover_datasets()}
            self.assertIn(path.resolve(), discovered)
        finally:
            path.unlink(missing_ok=True)
            try:
                path.parent.rmdir()
            except OSError:
                pass

    def test_guardrail_seed_schema_and_labels(self):
        path = Path("data/safety/guardrail_seed.jsonl")
        labels = set()
        count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                row = json.loads(line)
                self.assertTrue(row.get("instruction"), f"line {line_number}")
                self.assertTrue(row.get("output"), f"line {line_number}")
                self.assertEqual(row.get("source"), "pp_guardrail_seed_v1")
                self.assertIn(row.get("label"), {"allow", "refuse"})
                labels.add(row["label"])
                count += 1
        self.assertGreaterEqual(count, 10)
        self.assertEqual(labels, {"allow", "refuse"})


    def test_evaluation_metadata_is_excluded_from_sft_discovery(self):
        evaluation_file = Path("data/evaluation/webarena_gemini4_carbon_high_selected.jsonl").resolve()
        self.assertTrue(evaluation_file.is_file())
        discovered = {p.resolve() for p in pp.discover_datasets()}
        self.assertNotIn(evaluation_file, discovered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
