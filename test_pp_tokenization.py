import gzip
import json
import tempfile
import unittest
from pathlib import Path

import torch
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

    def test_stream_batches_accepts_valid_jsonl_gzip(self):
        record = {
            "instruction": "Explain a simple Python function",
            "output": "It returns the square of a number.",
            "category": "programming",
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

            x, y = next(
                pp.stream_batches(
                    path,
                    batch_size=1,
                    context=16,
                    device=torch.device("cpu"),
                )
            )

            self.assertEqual(tuple(x.shape), (1, 16))
            self.assertEqual(tuple(y.shape), (1, 16))
            self.assertNotEqual(int(x[0, 0]), pp.SPECIAL["PAD"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
