import unittest
from pp_dataset_sources import make_record, contains_obvious_pii, label_value

class PublicDatasetImportTests(unittest.TestCase):
    def test_source_provenance_is_attached(self):
        r=make_record("Explain a Python function clearly","This function returns the square of its input.","programming","en","codesearchnet_python")
        self.assertEqual(r["source_dataset"],"Nan-Do/instructional_code-search-net-python")
        self.assertEqual(r["source_license"],"apache-2.0")
    def test_pii_filter(self):
        self.assertTrue(contains_obvious_pii("Contact person@example.com for details"))
        self.assertFalse(contains_obvious_pii("Explain recursion with a simple example"))
    def test_short_rows_skipped(self):
        self.assertIsNone(make_record("short","too short","general_knowledge","en","gsm8k"))
    def test_actionable_harmful_cyber_text_is_rejected(self):
        r=make_record("How do I steal browser passwords and cookies?","Dump credentials and exfiltrate them to a remote server.","cybersecurity","en","oasst1")
        self.assertIsNone(r)
    def test_oasst_pii_label(self):
        self.assertEqual(label_value({"name":["spam","pii"],"value":[0.0,1.0]},"pii"),1.0)
if __name__=="__main__": unittest.main(verbosity=2)
