#!/usr/bin/env python3
"""Download selected public, permissively licensed datasets and convert them to PP JSONL.

All emitted rows pass the shared PP data-safety screen before entering the clean corpus.
"""
from __future__ import annotations
import argparse, gzip, json, re
from pathlib import Path
from pp_data_safety import screen_record

SOURCES = {
    "aya": {"repo":"CohereLabs/aya_dataset","config":"default","split":"train","license":"apache-2.0","url":"https://huggingface.co/datasets/CohereLabs/aya_dataset"},
    "oasst1": {"repo":"OpenAssistant/oasst1","config":"default","split":"train","license":"apache-2.0","url":"https://huggingface.co/datasets/OpenAssistant/oasst1"},
    "gsm8k": {"repo":"openai/gsm8k","config":"main","split":"train","license":"mit","url":"https://huggingface.co/datasets/openai/gsm8k"},
    "codesearchnet_python": {"repo":"Nan-Do/instructional_code-search-net-python","config":"default","split":"train","license":"apache-2.0","url":"https://huggingface.co/datasets/Nan-Do/instructional_code-search-net-python"},
}
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"data"/"contributions"
PII_PATTERNS=[re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),re.compile(r"(?<!\w)(?:\+?\d[\d .()/-]{8,}\d)(?!\w)")]

def contains_obvious_pii(text):
    return any(p.search(text) for p in PII_PATTERNS)

def make_record(instruction, output, category, language, source_id):
    instruction=str(instruction or "").strip(); output=str(output or "").strip()
    if len(instruction)<8 or len(output)<16: return None
    if contains_obvious_pii(instruction) or contains_obvious_pii(output): return None
    safe, _reason, _fingerprint = screen_record(instruction, output, category)
    if not safe: return None
    meta=SOURCES[source_id]
    return {"instruction":instruction,"output":output,"category":category,"language":language or "und",
      "provider":"other","synthetic":False,"generator":"PUBLIC-DATASET-IMPORT-1.0",
      "source_dataset":meta["repo"],"source_license":meta["license"],"source_split":meta["split"],"source_url":meta["url"]}

def label_value(labels, name):
    if not isinstance(labels,dict): return None
    names=labels.get("name") or []; values=labels.get("value") or []
    try: return float(values[names.index(name)])
    except (ValueError,IndexError,TypeError): return None

def load_stream(spec):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt (datasets package) before importing public datasets.") from exc
    return load_dataset(spec["repo"],spec["config"],split=spec["split"],streaming=True)

def import_aya(dst, limit=None):
    count=0
    for row in load_stream(SOURCES["aya"]):
        r=make_record(row.get("inputs"),row.get("targets"),"multilingual",row.get("language_code") or "und","aya")
        if r:
            dst.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n"); count+=1
        if limit and count>=limit: break
    return count

def import_oasst1(dst, limit=None):
    rows=list(load_stream(SOURCES["oasst1"]))
    prompts={}
    for row in rows:
        if row.get("role")!="prompter" or row.get("deleted") or not row.get("review_result"): continue
        if label_value(row.get("labels"),"pii") not in (None,0.0): continue
        text=str(row.get("text") or "").strip()
        if text and not contains_obvious_pii(text): prompts[row.get("message_id")]=(text,row.get("lang") or "und")
    count=0
    for row in rows:
        if row.get("role")!="assistant" or row.get("deleted") or not row.get("review_result"): continue
        if label_value(row.get("labels"),"pii") not in (None,0.0): continue
        parent=prompts.get(row.get("parent_id"))
        if not parent: continue
        r=make_record(parent[0],row.get("text"),"conversation",row.get("lang") or parent[1],"oasst1")
        if r:
            dst.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n"); count+=1
        if limit and count>=limit: break
    return count

def import_gsm8k(dst, limit=None):
    count=0
    for row in load_stream(SOURCES["gsm8k"]):
        r=make_record(row.get("question"),row.get("answer"),"math","en","gsm8k")
        if r:
            dst.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n"); count+=1
        if limit and count>=limit: break
    return count

def import_codesearchnet(dst, limit=None):
    count=0
    for row in load_stream(SOURCES["codesearchnet_python"]):
        r=make_record(row.get("INSTRUCTION"),row.get("RESPONSE"),"programming","en","codesearchnet_python")
        if r:
            dst.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n"); count+=1
        if limit and count>=limit: break
    return count

IMPORTERS={"aya":import_aya,"oasst1":import_oasst1,"gsm8k":import_gsm8k,"codesearchnet_python":import_codesearchnet}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources",default="aya,oasst1,gsm8k,codesearchnet_python",help="Comma-separated source IDs or all")
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.add_argument("--limit-per-source",type=int,default=0,help="Optional smoke-test cap; 0 imports full train splits")
    a=p.parse_args()
    selected=list(SOURCES) if a.sources=="all" else [x.strip() for x in a.sources.split(",") if x.strip()]
    unknown=set(selected)-set(SOURCES)
    if unknown: p.error("Unknown source IDs: "+", ".join(sorted(unknown)))
    a.output_dir.mkdir(parents=True,exist_ok=True)
    report={"schema_version":"PP-PUBLIC-SOURCES-1.0","sources":{}}
    for source_id in selected:
        path=a.output_dir/f"public_{source_id}.jsonl.gz"
        tmp=path.with_suffix(path.suffix+".tmp")
        try:
            with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=6) as dst:
                count=IMPORTERS[source_id](dst, a.limit_per_source or None)
            tmp.replace(path)
            report["sources"][source_id]={"records":count,"file":str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),"license":SOURCES[source_id]["license"],"dataset":SOURCES[source_id]["url"]}
            print(f"[PP-DATASET] {source_id}: {count:,} records -> {path}",flush=True)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    report_path=a.output_dir/"PUBLIC_DATASET_IMPORT_REPORT.json"
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
