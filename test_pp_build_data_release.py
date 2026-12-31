import gzip, json, tempfile, unittest
from pathlib import Path
from pp_build_data_release import main

class BuildDataReleaseTests(unittest.TestCase):
    def test_small_release_generation_and_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            import sys
            old=sys.argv
            try:
                sys.argv=["pp_build_data_release.py","--output-dir",tmp,"--per-domain","3","--safeguard-per-template","2"]
                main()
            finally:
                sys.argv=old
            root=Path(tmp)
            with gzip.open(root/"pp_core_synthetic.jsonl.gz","rt",encoding="utf-8") as f:
                core=[json.loads(x) for x in f]
            with gzip.open(root/"pp_safeguard_synthetic.jsonl.gz","rt",encoding="utf-8") as f:
                guard=[json.loads(x) for x in f]
            self.assertEqual(len(core),30)
            self.assertEqual(len(guard),len(__import__("pp_build_data_release").SAFEGUARD_TEMPLATES)*2)
            self.assertTrue(all("must_not_enter_core" not in x for x in core))
            self.assertTrue(all(x["must_not_enter_core"] for x in guard))
    if __name__=="__main__": unittest.main()
