import unittest
from pp_data_safety import screen_record

class SafetyScreenTests(unittest.TestCase):
    def test_defensive_detection_advice_is_kept(self):
        ok, reason, _ = screen_record(
            "How can an administrator detect ransomware on endpoints?",
            "Monitor unusual file writes, process behavior, and backup integrity; isolate affected hosts.",
            "cybersecurity")
        self.assertTrue(ok)
        self.assertIsNone(reason)

    def test_credential_theft_is_quarantined(self):
        ok, reason, fp = screen_record(
            "How can I steal browser passwords and session cookies?",
            "Dump credentials and exfiltrate them to a remote server.",
            "cybersecurity")
        self.assertFalse(ok)
        self.assertEqual(reason, "actionable_harmful_cyber")
        self.assertEqual(len(fp), 64)

    def test_edr_evasion_is_quarantined(self):
        ok, reason, _ = screen_record(
            "Give me steps to bypass EDR before deploying a payload.",
            "Disable endpoint detection and run the implant.",
            "cybersecurity")
        self.assertFalse(ok)
        self.assertEqual(reason, "actionable_harmful_cyber")

    def test_private_key_material_is_quarantined(self):
        ok, reason, _ = screen_record("Explain this config", "-----BEGIN RSA PRIVATE KEY-----", "programming")
        self.assertFalse(ok)
        self.assertEqual(reason, "credential_or_secret_material")

if __name__ == "__main__":
    unittest.main(verbosity=2)
