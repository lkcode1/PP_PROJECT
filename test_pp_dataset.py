import json,tempfile,unittest
from pathlib import Path
import pp_dataset

class DatasetBuilderTests(unittest.TestCase):
    def test_korean_record(self):
        r,e=pp_dataset.normalize({"instruction":"파이썬 코드를 설명해 줘","output":"문자열을 출력하는 코드입니다.","category":"programming","language":"ko","provider":"chatgpt"},Path("chatgpt.jsonl"))
        self.assertIsNone(e); self.assertEqual(r["language"],"ko")
    def test_missing_answer_rejected(self):
        r,e=pp_dataset.normalize({"instruction":"Explain this task"},Path("x.jsonl"))
        self.assertIsNone(r); self.assertEqual(e,"missing_output")
    def test_invalid_language_rejected(self):
        r,e=pp_dataset.normalize({"instruction":"Explain this task","output":"A sufficiently long answer.","language":"bad tag"},Path("x.jsonl"))
        self.assertIsNone(r); self.assertEqual(e,"invalid_language_tag")
    def test_dedup_and_source_immutable(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); src=root/"chatgpt.jsonl"
            item={"instruction":"Explain a simple Python function","output":"It returns the square of a number.","category":"programming","language":"en","provider":"chatgpt"}
            src.write_text(json.dumps(item)+"\n"+json.dumps(item)+"\n",encoding="utf-8"); before=src.read_bytes()
            result=pp_dataset.build([src],root/"out.jsonl.gz",root/"report.json")
            self.assertEqual(result["accepted_unique_records"],1); self.assertEqual(result["exact_duplicates_removed"],1)
            self.assertEqual(src.read_bytes(),before)
if __name__=="__main__": unittest.main(verbosity=2)
