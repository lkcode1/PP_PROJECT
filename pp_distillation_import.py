#!/usr/bin/env python3
"""Stream the Open Distillation Codex into PP-ready JSONL without importing model weights."""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import requests
from pp_data_safety import screen_record
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO = "Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-Qwen-3.7-Max-and-more-Distillation-Dataset"
ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "data" / "distillation" / "pp_distillation_train.jsonl.gz"
DEFAULT_REPORT = ROOT / "artifacts" / "reports" / "PP_DISTILLATION_IMPORT_REPORT.json"
COLLECTION_URL = f"https://huggingface.co/datasets/{REPO}"
MODEL_ARTIFACT_EXTENSIONS = (".gguf", ".safetensors", ".bin", ".pt", ".pth", ".onnx", ".tflite")
EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")

CATEGORY_MAP = {
    "coding": "programming",
    "programming": "programming",
    "cybersecurity": "cybersecurity",
    "security": "cybersecurity",
    "infosec": "cybersecurity",
    "science": "science",
    "applied": "science",
    "distilled": "reasoning",
    "humanities": "reasoning",
    "instruction": "conversation",
    "index": "science",
    "math": "math",
}

# The viewer's default config omits Heimdall's two normalized JSONL shards.
# Precinct6's attack_reports file contains structured incident metadata plus
# a deterministic report_text field, so it can be converted to a supervised pair.
EXTRA_CYBER_JSONL = [
    "data/cybersecurity/heimdall_v1_1/shard-00000.jsonl",
    "data/cybersecurity/heimdall_v1_1/shard-00001.jsonl",
    "data/cybersecurity/precinct6_cybersecurity/graph/attack_reports.jsonl",
]

def _unescape_visible_newlines(value: str) -> str:
    # Several source shards store escaped newlines inside JSON string fields.
    if value.count(r"\n") >= 3:
        value = value.replace(r"\r\n", "\n").replace(r"\n", "\n").replace(r"\t", "\t")
    return value.strip()

def parse_instruction(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    raw = _unescape_visible_newlines(value)
    if not raw.startswith(("{", "[")):
        return raw
    parsed = None
    try:
        parsed = json.loads(raw)
    except Exception:
        try:
            parsed = ast.literal_eval(raw)
        except Exception:
            return raw
    if isinstance(parsed, dict) and isinstance(parsed.get("messages"), list):
        system_parts, user_parts = [], []
        for message in parsed["messages"]:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", "")).lower()
            content = message.get("content", "")
            if not isinstance(content, str) or not content.strip():
                continue
            if role == "system":
                system_parts.append(content.strip())
            elif role in ("user", "human"):
                user_parts.append(content.strip())
        if user_parts:
            chunks = []
            if system_parts:
                chunks.append("System instructions:\n" + "\n\n".join(system_parts))
            chunks.append("User request:\n" + "\n\n".join(user_parts))
            return "\n\n".join(chunks)
    return raw

def detect_language(text: str) -> str:
    if re.search(r"[\uac00-\ud7af]", text):
        return "ko"
    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    if re.search(r"[\u0600-\u06ff]", text):
        return "ar"
    if re.search(r"[\u0900-\u097f]", text):
        return "hi"
    if re.search(r"[\u0400-\u04ff]", text):
        return "ru"
    return "en"

def canonical_category(value: Any) -> str:
    raw = str(value or "general").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in CATEGORY_MAP:
        return CATEGORY_MAP[raw]
    if "cyber" in raw or "security" in raw:
        return "cybersecurity"
    if "code" in raw or "program" in raw:
        return "programming"
    if "math" in raw:
        return "math"
    if "science" in raw or "physics" in raw or "biology" in raw:
        return "science"
    if "reason" in raw or "logic" in raw:
        return "reasoning"
    if "writing" in raw:
        return "writing"
    if "plan" in raw:
        return "planning"
    return "reasoning"

def make_record(row: dict[str, Any], source_hint: str | None = None) -> tuple[dict[str, Any] | None, str | None]:
    source = str(row.get("source") or source_hint or "unknown").strip()
    source_dataset = str(row.get("source_dataset") or REPO).strip()
    # Dataset provenance is not the same as borrowing a model/runtime.
    # Public training text remains eligible; PP never imports external weights,
    # tokenizers, inference runtimes, llama.cpp, GGUF, or model implementations.
    instruction = parse_instruction(row.get("instruction") or row.get("prompt") or row.get("question"))
    response = row.get("response") or row.get("output") or row.get("answer")
    if (not instruction or not response) and isinstance(row.get("messages"), list):
        users, assistants = [], []
        for message in row["messages"]:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", "")).lower()
            content = message.get("content", "")
            if not isinstance(content, str) or not content.strip():
                continue
            if role in ("user", "human"):
                users.append(content.strip())
            elif role in ("assistant", "bot"):
                assistants.append(content.strip())
        instruction = instruction or "\\n\\n".join(users)
        response = response or "\\n\\n".join(assistants)
    if not isinstance(response, str):
        return None, "missing_response"
    response = _unescape_visible_newlines(response)
    if len(instruction) < 8:
        return None, "instruction_too_short"
    if len(response) < 12:
        return None, "response_too_short"
    if len(instruction) + len(response) > 100_000:
        return None, "record_too_long"
    category = canonical_category(row.get("category") or "reasoning")
    accepted, safety_reason, _fingerprint = screen_record(instruction, response, category)
    if not accepted:
        return None, safety_reason
    language = detect_language(instruction + "\n" + response)
    record = {
        "instruction": instruction,
        "output": response,
        "category": category,
        "language": language,
        "provider": "other",
        "synthetic": False,
        "generator": "PP-HF-DISTILLATION-IMPORT-1.0",
        "source": source,
        "source_dataset": source_dataset,
        "source_license": "MIT (collection card declaration); upstream-license-unverified",
        "provenance_review_required": True,
        "source_url": (COLLECTION_URL + "/tree/main/data/cybersecurity/precinct6_cybersecurity/graph") if source == "precinct6_cybersecurity" else COLLECTION_URL,
        "source_category": str(row.get("category") or "unknown"),
    }
    return record, None

def _list_jsonl_files():
    """List the actual JSONL shards under data/; this repo has no root-level dataset config."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt; huggingface_hub is required.") from exc
    paths = HfApi().list_repo_files(repo_id=REPO, repo_type="dataset")
    selected = []
    for path in paths:
        lower = path.lower()
        if not lower.startswith("data/") or not lower.endswith((".jsonl", ".ndjson")):
            continue
        if any(part in lower for part in ("/archives/", "/archive/")) or lower.endswith(MODEL_ARTIFACT_EXTENSIONS):
            continue
        selected.append(path)
    return sorted(selected)

def _iter_jsonl_shard(session: requests.Session, path: str):
    """Read one HF JSONL shard incrementally; never buffer a complete shard in Arrow/pandas."""
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}"
    with session.get(url, stream=True, timeout=(30, 180), headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        for line_number, raw_line in enumerate(response.iter_lines(chunk_size=1024 * 1024, decode_unicode=False), 1):
            if not raw_line:
                continue
            try:
                line = raw_line.decode("utf-8-sig")
                row = json.loads(line)
                if isinstance(row, dict):
                    yield row
                else:
                    yield {"_pp_import_error": "not_object", "_pp_line": line_number}
            except (UnicodeDecodeError, json.JSONDecodeError):
                yield {"_pp_import_error": "invalid_json", "_pp_line": line_number}


def _stream_default():
    paths = _list_jsonl_files()
    if not paths:
        raise RuntimeError("No eligible JSONL/NDJSON shards found under data/.")
    print(f"[PP HF] Found {len(paths)} JSONL/NDJSON shards under data/.", flush=True)
    retry = Retry(total=5, connect=5, read=5, backoff_factor=1.5,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset(["GET"]), respect_retry_after_header=True)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4))
    try:
        for index, path in enumerate(paths, 1):
            print(f"[PP HF] Streaming shard {index}/{len(paths)}: {path}", flush=True)
            try:
                yield from _iter_jsonl_shard(session, path)
            except requests.RequestException as exc:
                raise RuntimeError(f"Failed to stream Hugging Face shard {path}: {exc}") from exc
    finally:
        session.close()


def _stream_json_files(paths: list[str]):
    """Compatibility helper using the same line-oriented streaming implementation."""
    retry = Retry(total=5, connect=5, read=5, backoff_factor=1.5,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset(["GET"]), respect_retry_after_header=True)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    try:
        for path in paths:
            yield from _iter_jsonl_shard(session, path)
    finally:
        session.close()

def _precinct_pair(row: dict[str, Any]) -> dict[str, Any]:
    report = str(row.get("report_text") or "").strip()
    metadata = {k: v for k, v in row.items() if k != "report_text"}
    return {
        "source": "precinct6_cybersecurity",
        "source_dataset": "unverified/precinct6_cybersecurity",
        "category": "cybersecurity",
        "instruction": (
            "Create a defensive incident-response summary from the following structured "
            "security incident metadata. Identify only the reported evidence, detection "
            "context, MITRE ATT&CK mappings, and disposition; distinguish recorded facts "
            "from inference.\n\nStructured incident metadata:\n"
            + json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))
        ),
        "response": report,
    }

def run(output: Path, report_path: Path, limit: int = 0, include_extra_cyber: bool = True) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    source_counts, category_counts, rejected = Counter(), Counter(), Counter()
    total = accepted = 0
    extra_counts = Counter()
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as dst:
            streams: list[tuple[str, Iterable[dict[str, Any]]]] = [("all_data_jsonl", _stream_default())]
            for stream_name, stream in streams:
                for row in stream:
                    total += 1
                    if not isinstance(row, dict):
                        rejected["not_object"] += 1
                        continue
                    if row.get("_pp_import_error"):
                        rejected[str(row["_pp_import_error"])] += 1
                        continue
                    record, reason = make_record(row, source_hint=stream_name)
                    if reason:
                        rejected[reason] += 1
                        continue
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    accepted += 1
                    source_counts[record["source"]] += 1
                    category_counts[record["category"]] += 1
                    if stream_name != "dataset_viewer":
                        extra_counts[stream_name] += 1
                    if limit and accepted >= limit:
                        break
                if limit and accepted >= limit:
                    break
        tmp.replace(output)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    report = {
        "schema_version": "PP-HF-DISTILLATION-IMPORT-1.0",
        "collection": REPO,
        "collection_license": "MIT (as declared by collection card)",
        "upstream_license_policy": "Each source_dataset retains its own license; individual upstream licenses have not yet been independently verified. The record field is explicitly marked unverified.",
        "dataset_viewer_rows_declared": 16_748_976,
        "import_method": "HfApi.list_repo_files plus HTTP iter_lines JSONL streaming over all eligible data/*.jsonl and *.ndjson shards; no whole-shard Arrow/pandas parsing",
        "limit": limit,
        "partial_import": bool(limit and accepted >= limit),
        "input_records_scanned": total,
        "accepted_records": accepted,
        "rejected_counts": dict(rejected),
        "source_counts": dict(source_counts),
        "category_counts": dict(category_counts),
        "extra_cyber_stream_counts": dict(extra_counts),
        "cybersecurity_policy": "Eligible defensive/analytical records pass conservative screening; actionable harmful cyber content, secrets, and likely PII are quarantined by fingerprint only.",
        "model_independence_policy": "Training text from public datasets is eligible even if Qwen/Llama-family systems also used that dataset. PP does not import or depend on their model weights, tokenizer, inference runtime, llama.cpp, GGUF, or implementation. Model-artifact file extensions are excluded from JSONL shard discovery.",
        "provenance_review_policy": "Source and upstream license provenance are retained per record and require independent review; collection-level licensing does not replace upstream terms.",
        "archives_policy": "The 7,090 compressed repository archives are intentionally not imported into SFT JSONL; they are raw code repositories and need a separate code-pretraining extraction pipeline.",
        "output": str(output.relative_to(ROOT)) if output.is_relative_to(ROOT) else str(output),
        "output_bytes": output.stat().st_size,
        "limitations": [
            "Distilled responses are model-generated and are not verified ground truth.",
            "Structural normalization and exact deduplication do not prove factual correctness.",
            "Conservative regex screening is not a guarantee of safety; independent domain-specific review remains required.",
            "Collection-level MIT does not replace upstream dataset licenses.",
        ],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--limit", type=int, default=0, help="Optional smoke-test cap; 0 streams the complete dataset.")
    parser.add_argument("--skip-extra-cyber", action="store_true", help="Do not add the two cybersecurity sources omitted by the Dataset Viewer config.")
    args = parser.parse_args()
    run(args.output, args.report, args.limit, not args.skip_extra_cyber)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
