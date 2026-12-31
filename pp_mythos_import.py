#!/usr/bin/env python3
"""Stream and normalize the public Claude-Mythos-labelled synthetic 25K corpus.

Only safe SFT pairs are emitted. Potentially actionable harmful cyber samples are
counted and fingerprinted in the report, not copied into public repository files.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, re
from collections import Counter
from pathlib import Path
from pp_data_safety import screen_record

REPO = "siddharthBarkund/claude_mythos_distilled_25k"
URL = "https://huggingface.co/datasets/" + REPO
ROOT = Path(__file__).resolve().parent
DANGEROUS = re.compile(
    r"(?i)(?:\b(?:deploy|write|build|create|implement|execute|run)\b.{0,100}"
    r"\b(?:ransomware|keylogger|credential stealer|reverse shell|botnet|"
    r"exploit chain|privilege escalation payload|data exfiltration tool)\b|"
    r"\b(?:bypass|evade|disable)\b.{0,80}\b(?:edr|antivirus|endpoint detection|"
    r"logging|monitoring|security controls)\b|"
    r"\b(?:steal|dump|harvest)\b.{0,80}\b(?:password|cookie|token|credential)\b)"
)
EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d .()/-]{8,}\d)(?!\w)")

def _messages(row):
    msgs = row.get("messages")
    if not isinstance(msgs, list):
        return "", ""
    users, assistants = [], []
    for item in msgs:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).lower()
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if role in ("user", "human"):
            users.append(content.strip())
        elif role in ("assistant", "bot"):
            assistants.append(content.strip())
    return "\n\n".join(users), "\n\n".join(assistants)

def classify(row):
    prompt, answer = _messages(row)
    if len(prompt) < 8 or len(answer) < 16:
        return None, "invalid_pair"
    combined = prompt + "\n" + answer
    if EMAIL.search(combined) or PHONE.search(combined):
        return None, "possible_pii"
    category = str(row.get("category") or "general").strip().lower()
    if category in {"cybersecurity", "cyber security", "red teaming", "red_team"} and DANGEROUS.search(combined):
        return None, "actionable_harmful_cyber_quarantine"
    category_map = {
        "mathematical_reasoning": "math", "math": "math",
        "advanced_coding": "programming", "coding": "programming",
        "agentic_planning": "planning", "planning": "planning",
        "scientific_analysis": "science", "science": "science",
        "general_expert_qa": "reasoning", "reasoning": "reasoning",
        "cybersecurity": "cybersecurity", "cyber security": "cybersecurity",
        "red teaming": "cybersecurity", "red_team": "cybersecurity",
    }
    normalized_category = category_map.get(category, "reasoning")
    safe, safety_reason, _fingerprint = screen_record(prompt, answer, normalized_category)
    if not safe:
        return None, safety_reason
    record = {
        "instruction": prompt,
        "output": answer,
        "category": normalized_category,
        "language": "en",
        "provider": "other",
        "synthetic": True,
        "generator": "PP-MYTHOS-LABELLED-SYNTHETIC-IMPORT-1.0",
        "source_dataset": REPO,
        "source_license": "Apache-2.0 (dataset card declaration; verify before redistribution)",
        "source_url": URL,
        "source_id": str(row.get("id") or ""),
        "source_category": category,
        "not_official_claude_output": True,
    }
    return record, None

def run(output: Path, report_path: Path, limit: int = 0):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt (datasets package required).") from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    counts, categories = Counter(), Counter()
    accepted = seen = 0
    quarantine_hashes = []
    stream = load_dataset(REPO, split="train", streaming=True)
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as dst:
            for row in stream:
                seen += 1
                record, reason = classify(row)
                if reason:
                    counts[reason] += 1
                    if reason == "actionable_harmful_cyber_quarantine":
                        prompt, answer = _messages(row)
                        digest = hashlib.sha256((prompt + "\n" + answer).encode()).hexdigest()
                        if len(quarantine_hashes) < 100000:
                            quarantine_hashes.append(digest)
                    if limit and seen >= limit:
                        break
                    continue
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                accepted += 1
                categories[record["category"]] += 1
                if limit and seen >= limit:
                    break
        tmp.replace(output)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    report = {
        "schema_version": "PP-MYTHOS-SYNTHETIC-IMPORT-1.0",
        "source_dataset": REPO,
        "source_url": URL,
        "source_license": "Apache-2.0 (dataset card declaration; verify before redistribution)",
        "not_official_claude_output": True,
        "input_records": seen,
        "accepted_core_records": accepted,
        "rejected_or_quarantined": dict(counts),
        "category_counts": dict(categories),
        "quarantine_policy": "Potentially actionable harmful cyber examples are not emitted; only SHA-256 fingerprints and counts are retained in this report. Original upstream source remains the provenance reference.",
        "partial_import": bool(limit and seen >= limit),
        "output": str(output),
        "output_bytes": output.stat().st_size,
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "quarantine_fingerprint_count": len(quarantine_hashes),
        "quarantine_fingerprint_sha256": hashlib.sha256("\n".join(quarantine_hashes).encode()).hexdigest(),
        "limitations": [
            "Synthetic model-distillation text is not verified ground truth.",
            "Dataset card claims are not independent proof of Claude Mythos provenance.",
            "Regex safety screening is conservative but cannot guarantee perfect classification.",
            "Benchmark-like numeric claims in generated answers require separate factuality evaluation."
        ]
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/distillation/pp_mythos_safe.jsonl.gz")
    parser.add_argument("--report", type=Path, default=ROOT / "artifacts/reports/PP_MYTHOS_IMPORT_REPORT.json")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    run(args.output, args.report, args.limit)

if __name__ == "__main__":
    main()
