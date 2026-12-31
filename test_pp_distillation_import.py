import unittest
from pp_distillation_import import canonical_category, make_record, parse_instruction, _iter_jsonl_shard

class DistillationImportTests(unittest.TestCase):
    def test_qwen_named_source_text_is_allowed(self):
        row = {"source":"qwen_generated", "source_dataset":"org/data", "instruction":"Explain a useful concept clearly", "response":"A sufficiently long answer for this test.", "category":"coding"}
        record, reason = make_record(row)
        self.assertIsNotNone(record)
        self.assertIsNone(reason)

    def test_llama_named_dataset_text_is_allowed(self):
        row = {"source":"source", "source_dataset":"org/llama_traces", "instruction":"Explain a useful concept clearly", "response":"A sufficiently long answer for this test.", "category":"coding"}
        record, reason = make_record(row)
        self.assertIsNotNone(record)
        self.assertIsNone(reason)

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
        self.assertEqual(record["source_license"], "MIT (collection card declaration); upstream-license-unverified")
        self.assertTrue(record["provenance_review_required"])


    def test_large_shard_reader_parses_jsonl_incrementally(self):
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def raise_for_status(self): pass
            def iter_lines(self, **kwargs):
                yield b'{"instruction":"Explain a useful concept","response":"A long enough response for testing.","category":"coding"}'
                yield b'not-json'
                yield b'{"instruction":"Second useful question","response":"Another long enough response.","category":"science"}'
        class FakeSession:
            def get(self, *args, **kwargs): return FakeResponse()
        rows = list(_iter_jsonl_shard(FakeSession(), "data/test/shard-00000.jsonl"))
        self.assertEqual(len(rows), 3)
        self.assertIn("instruction", rows[0])
        self.assertEqual(rows[1]["_pp_import_error"], "invalid_json")
        self.assertIn("instruction", rows[2])

if __name__ == "__main__":
    unittest.main(verbosity=2)
