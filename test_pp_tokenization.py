import unittest

import pp


class TokenizationTests(unittest.TestCase):
    def test_special_tokens_are_integer_ids_not_bytes(self):
        record = {
            "instruction": "Explain a simple Python function",
            "output": "It returns the square of a number.",
            "category": "programming",
        }

        tokens = pp.record_to_bytes(record)

        self.assertIsInstance(tokens, list)
        self.assertEqual(tokens[0], pp.SPECIAL["BOS"])
        self.assertEqual(tokens[-1], pp.SPECIAL["EOS"])
        self.assertTrue(all(isinstance(token, int) for token in tokens))
        self.assertTrue(all(0 <= token <= 255 for token in tokens[1:-1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
