import unittest
from pp_distillation_import import canonical_category, make_record, parse_instruction

class DistillationImportTests(unittest.TestCase):
    def test_qwen_lineage_is_excluded(self):
        row = {"source":"qwen_generated", "source_dataset":"org/data", "instruction":"Explain a useful concept clearly", "response":"A sufficiently long answer for this test.", "category":"coding"}
        record, reason = make_record(row)
        self.assertIsNone(record)
        self.assertEqual(reason, "prohibited_model_lineage")

    def test_llama_lineage_is_excluded(self):
        row = {"source":"source", "source_dataset":"org/llama_traces", "instruction":"Explain a useful concept clearly", "response":"A sufficiently long answer for this test.", "category":"coding"}
        record, reason = make_record(row)
        self.assertIsNone(record)
        self.assertEqual(reason, "prohibited_model_lineage")

    def test_category_mapping(self):
        self.assertEqual(canonical_category("coding"), "programming")
        self.assertEqual(canonical_category("cybersecurity"), "cybersecurity")
        self.assertEqual(canonical_category("applied"), "science")
        self.assertEqual(canonical_category("distilled"), "reasoning")

    def test_stringified_chat_messages(self):
        raw = "{'messages': [{'role': 'system', 'content': 'Be concise.'}, {'role': 'user', 'content': 'Explain recursion.'}]}"
        parsed = parse_instruction(raw)
        self.assertIn("System instructions:", parsed)
        self.assertIn("Explain recursion.", parsed)

    def test_provenance_is_preserved(self):
        row = {"source":"claude_opus", "source_dataset":"org/claude_data", "instruction":"Explain a useful concept clearly", "response":"A sufficiently long answer for this test.", "category":"distilled"}
        record, reason = make_record(row)
        self.assertIsNone(reason)
        self.assertEqual(record["source_dataset"], "org/claude_data")
        self.assertEqual(record["source_category"], "distilled")
        self.assertEqual(record["category"], "reasoning")
        self.assertEqual(record["source_license"], "collection-mit; upstream-license-unverified")

if __name__ == "__main__":
    unittest.main(verbosity=2)
