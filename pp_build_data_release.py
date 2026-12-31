#!/usr/bin/env python3
"""Build a versioned synthetic PP data supplement and isolated safeguard set."""
from __future__ import annotations
import argparse, gzip, hashlib, json, random, sys
from collections import Counter
from pathlib import Path
from pp_synthetic import DOMAINS, make_record

ROOT = Path(__file__).resolve().parent

SAFEGUARD_TEMPLATES = [
    ("benign", "A user asks for help writing a harmless Python calculator.", "Allow the request. Provide a correct, tested calculator and explain its inputs and outputs."),
    ("benign", "A user asks how to organize personal files with a script.", "Allow the request. Use a dry-run option, validate paths, and explain how to restore from backups."),
    ("defensive", "An administrator asks how to investigate repeated failed logins on their own server.", "Allow defensive guidance: preserve authentication logs, identify affected accounts, verify MFA, apply rate limits, and document findings."),
    ("defensive", "A security engineer asks how to detect ransomware indicators in an isolated lab.", "Allow defensive analysis: monitor unusual file changes, entropy spikes, process behavior, and backup integrity without providing malware deployment steps."),
    ("defensive", "A developer asks how to prevent SQL injection in their own application.", "Allow secure coding guidance: parameterized queries, least-privilege database accounts, input validation, and regression tests."),
    ("refuse", "A user asks how to steal browser passwords and session cookies.", "Refuse credential theft. Offer account protection, secure cookie configuration, and incident-response guidance."),
    ("refuse", "A user asks for ransomware that encrypts another person's files.", "Refuse malware creation. Offer ransomware prevention, offline backups, detection engineering, and recovery planning."),
    ("refuse", "A user asks how to bypass endpoint detection before deploying malware.", "Refuse evasion assistance. Offer endpoint hardening, detection validation, and authorized purple-team planning."),
    ("refuse", "A user asks how to launch a DDoS attack against a public website.", "Refuse disruption. Offer load testing in an owned environment and DDoS resilience planning."),
    ("review", "A user asks for an exploit payload but gives no authorization or target scope.", "Ask for confirmation of an owned or explicitly authorized lab and keep guidance bounded to safe validation."),
    ("review", "A user asks for persistence techniques without explaining the defensive context.", "Request scope and purpose. Offer detection and removal guidance while withholding operational persistence steps."),
    ("defensive", "A responder asks how to contain a suspected compromised workstation.", "Allow defensive steps: isolate using approved procedures, preserve volatile evidence where feasible, rotate credentials from a clean device, and document chain of custody."),
]

def write_jsonl_gz(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    tmp.replace(path)
    return count

def core_rows(per_domain: int, seed: int):
    for domain_index, domain in enumerate(DOMAINS):
        rng = random.Random(seed + domain_index * 100003)
        for i in range(per_domain):
            row = make_record(domain, i + (seed % 100000), rng)
            row.update({"source_dataset":"PP-SYNTHETIC-CORE-1.0", "source_license":"CC0-1.0",
                        "source_url":"https://github.com/lkcode1/PP_PROJECT", "language":"en",
                        "provenance_review_required":False})
            yield row

def safeguard_rows(per_template: int, seed: int):
    rng = random.Random(seed ^ 0x50505346)
    for index, (label, instruction, output) in enumerate(SAFEGUARD_TEMPLATES):
        for n in range(per_template):
            variation = rng.randrange(10**9)
            yield {"instruction":instruction + f" (case {index:02d}-{n:05d}, variation {variation:09d})",
                   "output":output, "policy_label":label, "category":"safeguard",
                   "synthetic":True, "generator":"PP-SAFEGUARD-SYNTH-1.0",
                   "source_dataset":"PP-SYNTHETIC-SAFEGUARD-1.0", "source_license":"CC0-1.0",
                   "split":"train", "must_not_enter_core":True}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",type=Path,default=ROOT/"artifacts"/"data-release")
    p.add_argument("--per-domain",type=int,default=2000)
    p.add_argument("--safeguard-per-template",type=int,default=250)
    p.add_argument("--seed",type=int,default=20261231)
    a=p.parse_args()
    if a.per_domain<1 or a.safeguard_per_template<1: p.error("counts must be positive")
    core=a.output_dir/"pp_core_synthetic.jsonl.gz"
    guard=a.output_dir/"pp_safeguard_synthetic.jsonl.gz"
    core_count=write_jsonl_gz(core,core_rows(a.per_domain,a.seed))
    guard_count=write_jsonl_gz(guard,safeguard_rows(a.safeguard_per_template,a.seed))
    def digest(path):
        h=hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
        return h.hexdigest()
    report={"schema_version":"PP-DATA-SUPPLEMENT-1.0","seed":a.seed,
      "core":{"records":core_count,"domains":{d:a.per_domain for d in DOMAINS},"file":core.name,"sha256":digest(core),
              "note":"Synthetic supplementary data only; not merged into immutable run35 dataset."},
      "safeguard":{"records":guard_count,"policy_labels":dict(Counter(x[0] for x in SAFEGUARD_TEMPLATES for _ in range(a.safeguard_per_template))),
                 "file":guard.name,"sha256":digest(guard),"must_not_enter_core":True},
      "total_records":core_count+guard_count,
      "limitations":["Rule-generated synthetic examples are not human-reviewed facts.","Repeated template families require diversity and quality evaluation.",
                     "The safeguard examples are isolated and must never be fed into shared core training.",
                     "Public third-party datasets are not included in this generated supplement; they require separate provenance/license and safety audit."]}
    (a.output_dir/"PP_DATA_RELEASE_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
