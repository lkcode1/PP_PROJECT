#!/usr/bin/env python3
"""Merge immutable run35 with approved, non-archive supplements into a new audited corpus.

The source release is read-only. Existing train/validation membership is preserved;
new rows are deterministically assigned to train/validation after global deduplication.
No model training is performed.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, sqlite3
from collections import Counter
from pathlib import Path
from pp_data_safety import screen_record

def opener(path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if str(path).endswith(".gz") else path.open("r", encoding="utf-8", errors="replace")

def records(path):
    with opener(path) as f:
        for n,line in enumerate(f,1):
            if not line.strip(): continue
            try:
                row=json.loads(line)
                if isinstance(row,dict): yield row
            except json.JSONDecodeError:
                yield {"_merge_error":"invalid_json","_line":n}

def norm(row):
    instruction=str(row.get("instruction") or row.get("prompt") or "").strip()
    output=str(row.get("output") or row.get("response") or row.get("answer") or "").strip()
    return instruction,output

def key_for(i,o):
    return hashlib.sha256((i.casefold()+"\n"+o.casefold()).encode("utf-8",errors="replace")).hexdigest()

def find_base(base):
    files=[p for p in Path(base).rglob("*") if p.is_file() and (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz") or p.name.endswith(".ndjson") or p.name.endswith(".ndjson.gz"))]
    train=[p for p in files if "train" in p.name.lower() and "val" not in p.name.lower()]
    val=[p for p in files if any(x in p.name.lower() for x in ("val","valid","validation"))]
    if not train or not val:
        raise SystemExit("Baseline ZIP did not expose both train and validation JSONL files; refusing to guess.")
    return sorted(train),sorted(val)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base-dir",required=True)
    ap.add_argument("--supplement",action="append",default=[])
    ap.add_argument("--output-dir",default="artifacts/processed")
    ap.add_argument("--report",default="artifacts/reports/DATA_MERGE_AUDIT_REPORT.json")
    a=ap.parse_args()
    train_files,val_files=find_base(a.base_dir)
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    report_path=Path(a.report); report_path.parent.mkdir(parents=True,exist_ok=True)
    db_path=out/".pp_merge_seen.sqlite3"
    db=sqlite3.connect(str(db_path))
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("CREATE TABLE seen (digest TEXT PRIMARY KEY, split TEXT NOT NULL)")
    counts=Counter(); cats={"train":Counter(),"validation":Counter()}
    hashes={"train":hashlib.sha256(),"validation":hashlib.sha256()}
    paths={"train":out/"cleaned_train_balanced.jsonl.gz","validation":out/"cleaned_val_balanced.jsonl.gz"}
    tmp={k:v.with_suffix(v.suffix+".tmp") for k,v in paths.items()}
    total=0; accepted=0
    def add(row,split,source):
        nonlocal total,accepted
        total+=1
        if row.get("_merge_error"):
            counts["invalid_json"]+=1; return
        i,o=norm(row)
        if len(i)<8 or len(o)<12 or len(i)+len(o)>100000:
            counts["invalid_pair"]+=1; return
        category=str(row.get("category") or "reasoning")
        ok,reason,digest=screen_record(i,o,category)
        if not ok:
            counts["safety_"+str(reason)]+=1; return
        normalized=key_for(i,o)
        try: db.execute("INSERT INTO seen VALUES (?,?)",(normalized,split))
        except sqlite3.IntegrityError:
            counts["exact_duplicate"]+=1; return
        row=dict(row); row["instruction"]=i; row["output"]=o
        row.setdefault("category",category)
        row.setdefault("source_dataset",source)
        row.setdefault("split",split)
        line=(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n").encode()
        writers[split].write(line); hashes[split].update(line)
        cats[split][category]+=1; counts["accepted_"+split]+=1; accepted+=1
    writers={}
    try:
        for k,p in tmp.items(): writers[k]=gzip.open(p,"wb",compresslevel=6)
        for p in train_files:
            for row in records(p): add(row,"train","run35")
        for p in val_files:
            for row in records(p): add(row,"validation","run35")
        for name in a.supplement:
            p=Path(name)
            if not p.is_file(): raise SystemExit(f"Missing supplement: {p}")
            if any(part.lower() in {"archive","archives","evaluation","safety"} for part in p.parts):
                raise SystemExit(f"Blocked non-core input path: {p}")
            for row in records(p):
                i,o=norm(row)
                if not i or not o:
                    add(row,"train",p.name); continue
                digest=key_for(i,o)
                split="validation" if int(digest[:8],16)%100<2 else "train"
                add(row,split,p.name)
    finally:
        for w in writers.values(): w.close()
        db.close()
        db_path.unlink(missing_ok=True)
    for k,p in tmp.items(): p.replace(paths[k])
    report={
      "schema_version":"PP-CLEANED-CORPUS-MERGE-1.0",
      "baseline":"pp-cleaned-2026-12-30-run35",
      "baseline_source_files":[str(p) for p in train_files+val_files],
      "supplement_sources":a.supplement,
      "archive_included":False,
      "evaluation_metadata_included":False,
      "input_records":total,"accepted_records":accepted,
      "counts":dict(counts),
      "split_counts":{k:counts["accepted_"+k] for k in ("train","validation")},
      "category_counts":{k:dict(v) for k,v in cats.items()},
      "outputs":{k:{"path":str(paths[k]),"bytes":paths[k].stat().st_size,"sha256":hashes[k].hexdigest()} for k in paths},
      "dedup":"SQLite exact normalized instruction/output SHA-256 across both splits and all supplements",
      "new_split_policy":"Existing run35 membership preserved; new records assigned deterministically to 98% train / 2% validation by content hash.",
      "training_performed":False,
      "quality_gate":{"passed":accepted>0 and counts["accepted_train"]>0 and counts["accepted_validation"]>0},
      "limitations":["Regex screening is conservative and cannot prove content safe or factual.","Upstream dataset licenses and source quality require human review.","Generated/distilled text is not verified ground truth."]
    }
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if not report["quality_gate"]["passed"]: raise SystemExit("Merged corpus quality gate failed.")
if __name__=="__main__": main()
