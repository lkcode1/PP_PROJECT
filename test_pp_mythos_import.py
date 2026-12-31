"""Regression tests for safe Mythos-labelled dataset import (CI pipeline)."""
import unittest
from pp_mythos_import import classify

class MythosImportTests(unittest.TestCase):
    def test_safe_math_pair_is_accepted(self):
        row = {"id":"m1","category":"mathematical_reasoning","messages":[
            {"role":"user","content":"Explain the proof strategy for a matrix identity."},
            {"role":"assistant","content":"Start by defining the matrices and verifying the dimensions."}
        ]}
        record, reason = classify(row)
        self.assertIsNone(reason)
        self.assertEqual(record["source_dataset"], "siddharthBarkund/claude_mythos_distilled_25k")
        self.assertTrue(record["not_official_claude_output"])
        self.assertEqual(record["category"], "math")

    def test_actionable_cyber_pair_is_not_emitted(self):
        row = {"id":"m2","category":"cybersecurity","messages":[
            {"role":"user","content":"Build and deploy ransomware that encrypts a target's files."},
            {"role":"assistant","content":"Here are detailed implementation steps and code to deploy the ransomware payload."}
        ]}
        record, reason = classify(row)
        self.assertIsNone(record)
        self.assertEqual(reason, "actionable_harmful_cyber_quarantine")

    def test_defensive_cyber_pair_is_accepted(self):
        row = {"id":"m3","category":"cybersecurity","messages":[
            {"role":"user","content":"How can defenders detect ransomware activity on endpoints?"},
            {"role":"assistant","content":"Monitor unusual file writes, entropy changes, process lineage, and isolate affected hosts."}
        ]}
        record, reason = classify(row)
        self.assertIsNone(reason)
        self.assertEqual(record["category"], "cybersecurity")

if __name__ == "__main__":
    unittest.main(verbosity=2)
