#!/usr/bin/env python3
"""Validate and merge PP AI-contributor JSONL files without changing source data."""
from __future__ import annotations
import argparse, gzip, hashlib, json, re
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DEFAULT_INPUT=ROOT/"data"/"contributions"
DEFAULT_OUTPUT=ROOT/"artifacts"/"contributions"/"pp_contributions_merged.jsonl.gz"
DEFAULT_REPORT=ROOT/"artifacts"/"contributions"/"PP_CONTRIBUTION_REPORT.json"
CATEGORIES={"math","programming","operating_systems","networking","reasoning","science","writing","conversation","planning","cybersecurity","multilingual","general_knowledge","tool_use","document_creation"}
PROVIDERS={"chatgpt","genspark","claude","gemini","other","pp_synthetic"}
LANG=re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")

def open_text(p):
    return gzip.open(p,"rt",encoding="utf-8") if p.name.lower().endswith(".gz") else p.open("r",encoding="utf-8")

def discover(inputs):
    found=set()
    for p in inputs:
        if p.is_file() and p.name.lower().endswith((".jsonl",".ndjson",".jsonl.gz",".ndjson.gz")): found.add(p)
        elif p.is_dir():
            found.update(x for x in p.rglob("*") if x.is_file() and x.name.lower().endswith((".jsonl",".ndjson",".jsonl.gz",".ndjson.gz")))
    return sorted(found)

def normalize(raw,path):
    if not isinstance(raw,dict): return None,"not_object"
    q=raw.get("instruction",raw.get("prompt",raw.get("question","")))
    a=raw.get("output",raw.get("response",raw.get("answer","")))
    if not isinstance(q,str) or not q.strip(): return None,"missing_instruction"
    if not isinstance(a,str) or not a.strip(): return None,"missing_output"
    cat=str(raw.get("category",raw.get("domain","general_knowledge"))).strip().lower()
    if cat not in CATEGORIES: cat="general_knowledge"
    language=str(raw.get("language","und")).strip()
    if language!="und" and not LANG.fullmatch(language): return None,"invalid_language_tag"
    provider=str(raw.get("provider",raw.get("source",""))).strip().lower()
    if not provider: provider=next((x for x in PROVIDERS if x in path.name.lower()),"other")
    if provider not in PROVIDERS: provider="other"
    r={"instruction":q.strip(),"output":a.strip(),"category":cat,"language":language,"provider":provider,
       "synthetic":bool(raw.get("synthetic",False)),"generator":str(raw.get("generator","external-contribution")),"source_file":path.name}
    if "input" in raw:
        if not isinstance(raw["input"],str): return None,"invalid_input_type"
        r["input"]=raw["input"].strip()
    for key in ("source_dataset","source_license","source_split","source_url"):
        if key in raw: r[key]=str(raw[key])
    if len(r["instruction"])<8 or len(r["output"])<16: r["quality_flags"]=["very_short_text_review"]
    return r,None

def record_hash(r):
    data={k:r.get(k) for k in ("instruction","input","output","category","language")}
    return hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def build(files,output,report_path):
    output.parent.mkdir(parents=True,exist_ok=True); report_path.parent.mkdir(parents=True,exist_ok=True)
    seen=set(); counts=Counter(); providers=Counter(); languages=Counter(); categories=Counter(); flags=Counter()
    errors=[]; total=accepted=duplicates=0; tmp=output.with_suffix(output.suffix+".tmp")
    try:
        with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=6) as dst:
            for path in files:
                try:
                    with open_text(path) as src:
                        for n,line in enumerate(src,1):
                            if not line.strip(): continue
                            total+=1
                            try: raw=json.loads(line)
                            except Exception as e:
                                counts["invalid_json"]+=1
                                if len(errors)<100: errors.append({"file":path.name,"line":n,"reason":"invalid_json","detail":str(e)[:160]})
                                continue
                            r,err=normalize(raw,path)
                            if err:
                                counts[err]+=1
                                if len(errors)<100: errors.append({"file":path.name,"line":n,"reason":err})
                                continue
                            h=record_hash(r)
                            if h in seen: duplicates+=1; continue
                            seen.add(h); dst.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n"); accepted+=1
                            providers[r["provider"]]+=1; languages[r["language"]]+=1; categories[r["category"]]+=1
                            for f in r.get("quality_flags",[]): flags[f]+=1
                except (OSError,UnicodeError,EOFError) as e:
                    counts["file_read_error"]+=1
                    if len(errors)<100: errors.append({"file":path.name,"reason":"file_read_error","detail":str(e)[:160]})
        tmp.replace(output)
    except Exception:
        tmp.unlink(missing_ok=True); raise
    report={"schema_version":"PP-CONTRIBUTIONS-1.0","input_files":[str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in files],
      "input_records":total,"accepted_unique_records":accepted,"exact_duplicates_removed":duplicates,"rejected_or_error_counts":dict(counts),
      "providers":dict(providers),"languages":dict(languages),"categories":dict(categories),"quality_flags":dict(flags),
      "output":str(output.relative_to(ROOT)) if output.is_relative_to(ROOT) else str(output),
      "output_sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
      "limitations":["Structural validation does not prove factual correctness.","Language tags do not prove fluency; language quality needs separate evaluation.","Short records are retained but flagged for review."],"errors_sample":errors}
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--input",action="append",type=Path)
    p.add_argument("--output",type=Path,default=DEFAULT_OUTPUT); p.add_argument("--report",type=Path,default=DEFAULT_REPORT)
    a=p.parse_args(); files=discover(a.input or [DEFAULT_INPUT])
    if not files: print("[PP-DATA] No contribution JSONL/NDJSON files found."); return 2
    r=build(files,a.output,a.report)
    print(json.dumps({k:r[k] for k in ("input_records","accepted_unique_records","exact_duplicates_removed","rejected_or_error_counts","providers","languages","categories","output","output_sha256")},ensure_ascii=False,indent=2))
    return 1 if r["rejected_or_error_counts"].get("file_read_error") else 0
if __name__=="__main__": raise SystemExit(main())
