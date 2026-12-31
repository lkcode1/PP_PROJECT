import gzip, json, tempfile, unittest
from pathlib import Path
from pp_merge_cleaned_corpus import main

class MergeCorpusTests(unittest.TestCase):
    def test_merges_deduplicates_and_preserves_baseline_split(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); base=root/"base"; (base/"train").mkdir(parents=True); (base/"val").mkdir()
            def write(path, rows):
                with gzip.open(path,"wt",encoding="utf-8") as f:
                    for row in rows: f.write(json.dumps(row)+"\\n")
            a={"instruction":"Explain a Python list comprehension clearly","output":"A list comprehension builds a list from an iterable using an expression and optional condition.","category":"programming"}
            b={"instruction":"Explain why the sky appears blue to human observers","output":"Shorter blue wavelengths are scattered more strongly by molecules in the atmosphere.","category":"science"}
            write(base/"train"/"cleaned_train.jsonl.gz",[a])
            write(base/"val"/"cleaned_val.jsonl.gz",[b])
            supplement=root/"extra.jsonl.gz"; write(supplement,[a,{"instruction":"Explain recursion with a simple example","output":"Recursion is when a function calls itself with a smaller subproblem until it reaches a base case.","category":"programming"}])
            out=root/"processed"; report=root/"report.json"
            import sys
            old=sys.argv
            try:
                sys.argv=["pp_merge_cleaned_corpus.py","--base-dir",str(base),"--supplement",str(supplement),"--output-dir",str(out),"--report",str(report)]
                main()
            finally: sys.argv=old
            r=json.loads(report.read_text())
            self.assertTrue(r["quality_gate"]["passed"])
            self.assertEqual(r["split_counts"]["train"],2)
            self.assertEqual(r["split_counts"]["validation"],1)
            self.assertFalse(r["archive_included"])
            self.assertEqual(r["counts"]["exact_duplicate"],1)

if __name__=="__main__": unittest.main(verbosity=2)
