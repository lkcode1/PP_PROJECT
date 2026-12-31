
#!/usr/bin/env python3
# ============================================================
# PP Native AI Training Pipeline
# Version: PP-TRAIN-2.2
#
# No Qwen / Llama / llama.cpp / GGUF / external pretrained model.
# Original datasets are read-only. Processed files are separate.
# ============================================================

from __future__ import annotations

import argparse
import gzip
import hashlib
import math
import json
import os
import random
import struct
import sys
import time
import sqlite3
import re
from collections import Counter
from pathlib import Path

VERSION = "PP-TRAIN-2.5"

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

OUT_DIR = ROOT / "artifacts"
PROCESSED_DIR = OUT_DIR / "processed"
MODEL_DIR = OUT_DIR / "models"
REPORT_DIR = OUT_DIR / "reports"

SPECIAL = {
    "PAD": 258,
    "BOS": 256,
    "EOS": 257,
}

VOCAB_SIZE = 259

# Fixed PP tiers. Every target is checked against the exact model parameter
# formula and the instantiated PyTorch parameter count before training/export.
# Never shrink a tier to fit available hardware.
TIERS = {
    "SMALL": {"target_parameters": 700_000_000, "layers": 21, "hidden": 1664, "heads": 16, "ffn": 6656, "context": 1024},
    "MEDIUM": {"target_parameters": 1_500_000_000, "layers": 19, "hidden": 2560, "heads": 16, "ffn": 10259, "context": 1024},
    "BIG": {"target_parameters": 3_000_000_000, "layers": 47, "hidden": 2304, "heads": 16, "ffn": 9216, "context": 1024},
    "ULTRA": {"target_parameters": 7_000_000_000, "layers": 37, "hidden": 3968, "heads": 16, "ffn": 15872, "context": 1024},
    "MAX": {"target_parameters": 10_000_000_000, "layers": 64, "hidden": 4096, "heads": 32, "ffn": 10866, "context": 1024},
    "TITAN": {"target_parameters": 15_000_000_000, "layers": 41, "hidden": 5248, "heads": 16, "ffn": 24338, "context": 1024},
    "APEX": {"target_parameters": 20_000_000_000, "layers": 52, "hidden": 5760, "heads": 16, "ffn": 21848, "context": 1024},
    "FRONTIER": {"target_parameters": 23_000_000_000, "layers": 67, "hidden": 5504, "heads": 16, "ffn": 20161, "context": 1024},
    "OMNI": {"target_parameters": 27_000_000_000, "layers": 54, "hidden": 6016, "heads": 16, "ffn": 29505, "context": 1024},
    "SUPREME": {"target_parameters": 30_000_000_000, "layers": 64, "hidden": 7040, "heads": 16, "ffn": 19196, "context": 1024},
}

GENERIC_MARKERS = (
    "here is an example",
    "this is an example",
    "in conclusion",
    "the answer is",
    "follow best practices",
    "use appropriate tools",
    "problem evidence example limitations",
)


# ============================================================
# UTILITIES
# ============================================================

def log(message):
    print(f"[PP] {message}", flush=True)


def ensure_dirs():
    for path in (
        DATA_DIR,
        OUT_DIR,
        PROCESSED_DIR,
        MODEL_DIR,
        REPORT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def sha256_bytes(data):
    return hashlib.sha256(data).digest()


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


# ============================================================
# DATASET DISCOVERY
# ============================================================

def discover_datasets():
    ignored_names = {
        "cleaned_train.jsonl.gz",
        "cleaned_val.jsonl.gz",
    }

    ignored_dirs = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "artifacts",
        ".pytest_cache",
        "safety",
        "evaluation",  # benchmark metadata is never an SFT training source
        "archive",      # quarantined/archive material is never an SFT training source
        "archives",     # raw archived source material is never an SFT training source
        "distillation", # importer staging files are not canonical audited training data
        "imported",     # raw imported source files are not canonical audited training data
    }

    found = []

    for path in ROOT.rglob("*"):

        if not path.is_file():
            continue

        if path.name in ignored_names:
            continue

        if any(part in ignored_dirs for part in path.parts):
            continue

        name = path.name.lower()
        if (
            name.endswith(".jsonl")
            or name.endswith(".ndjson")
            or name.endswith(".jsonl.gz")
            or name.endswith(".ndjson.gz")
        ):
            found.append(path)

    return sorted(found)


def open_text(path):
    if path.suffix.lower() == ".gz":
        return gzip.open(
            path,
            "rt",
            encoding="utf-8",
            errors="replace",
        )

    return open(
        path,
        "rt",
        encoding="utf-8",
        errors="replace",
    )


def count_records(files):
    total = 0

    for path in files:

        log(f"Counting: {path}")

        with open_text(path) as f:
            for _ in f:
                total += 1

    return total


# ============================================================
# DATA NORMALIZATION
# ============================================================

def normalize_category(value, prompt):
    """Normalize source labels and infer a domain from prompt content."""
    raw = str(value or "general").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "maths": "math", "mathematics": "math", "algebra": "math",
        "coding": "programming", "software": "programming", "development": "programming",
        "os": "operating_systems", "linux": "operating_systems", "windows": "operating_systems",
        "net": "networking", "network": "networking",
        "logic": "reasoning", "critical_thinking": "reasoning",
        "physics": "science", "chemistry": "science", "biology": "science",
        "infosec": "cybersecurity", "security": "cybersecurity",
    }
    raw = aliases.get(raw, raw)
    known = {"math", "programming", "operating_systems", "networking",
             "reasoning", "science", "writing", "conversation",
             "planning", "cybersecurity"}
    text = str(prompt).lower()
    rules = [
        ("programming", r"\b(python|javascript|java|rust|kotlin|function|class|debug|code|algorithm|api|compiler|sql)\b"),
        ("operating_systems", r"\b(linux|windows|kernel|process|filesystem|systemd|powershell|bash|terminal|driver)\b"),
        ("networking", r"\b(tcp|udp|dns|http|https|router|subnet|ipv[46]|firewall|vpn|packet|socket)\b"),
        ("cybersecurity", r"\b(vulnerability|threat|malware|encryption|authentication|penetration|cve|incident|forensics)\b"),
        ("science", r"\b(physics|chemistry|biology|molecule|cell|gravity|energy|experiment|hypothesis)\b"),
        ("writing", r"\b(essay|rewrite|proofread|caption|story|paragraph|email|translate|summarize)\b"),
        ("planning", r"\b(plan|schedule|roadmap|timeline|budget|project|prioriti[sz]e)\b"),
        ("reasoning", r"\b(reason|deduce|infer|compare|evaluate|evidence|logic|explain why)\b"),
        ("math", r"\b(calculate|equation|algebra|probability|integral|derivative|fraction|percent|solve|\d+\s*[+*/=-])\b"),
    ]
    for name, pattern in rules:
        if re.search(pattern, text):
            return name
    return raw if raw in known else "general"


def extract_pair(obj):

    if not isinstance(obj, dict):
        return None

    prompt_keys = (
        "instruction",
        "prompt",
        "question",
        "input",
        "user",
        "query",
        "task",
    )

    answer_keys = (
        "output",
        "answer",
        "response",
        "completion",
        "assistant",
        "target",
    )

    prompt = next(
        (
            obj.get(key)
            for key in prompt_keys
            if isinstance(obj.get(key), str)
            and obj.get(key).strip()
        ),
        "",
    )

    answer = next(
        (
            obj.get(key)
            for key in answer_keys
            if isinstance(obj.get(key), str)
            and obj.get(key).strip()
        ),
        "",
    )

    if not prompt or not answer:

        messages = obj.get("messages")

        if isinstance(messages, list):

            user_parts = []
            assistant_parts = []

            for message in messages:

                if not isinstance(message, dict):
                    continue

                role = str(
                    message.get("role", "")
                ).lower()

                content = message.get(
                    "content",
                    "",
                )

                if not isinstance(content, str):
                    continue

                if role in ("user", "human"):
                    user_parts.append(content)

                elif role in ("assistant", "bot"):
                    assistant_parts.append(content)

            prompt = prompt or "\n".join(user_parts)
            answer = answer or "\n".join(assistant_parts)

    if not prompt.strip() or not answer.strip():
        return None

    category = obj.get("category", obj.get("domain", obj.get("topic", "general")))
    category = normalize_category(category, prompt)
    record = {
        "instruction": prompt.strip(),
        "output": answer.strip(),
        "category": category,
    }

    # Preserve source attribution and review metadata through the audit split.
    for key in (
        "source", "source_dataset", "source_license", "source_url",
        "source_category", "language", "provider", "synthetic", "generator",
    ):
        if key in obj:
            record[key] = obj[key]

    return record


# ============================================================
# DATA QUALITY
# ============================================================

def quality_check(record):

    prompt = record["instruction"]
    answer = record["output"]

    combined = prompt + "\n" + answer

    if len(prompt) < 8:
        return False, "prompt_too_short"

    if len(answer) < 12:
        return False, "answer_too_short"

    if len(combined) > 100_000:
        return False, "record_too_long"

    if prompt.strip().lower() == answer.strip().lower():
        return False, "same_prompt_answer"

    lines = [
        line.strip()
        for line in answer.splitlines()
        if line.strip()
    ]

    if len(lines) >= 4:

        unique_ratio = (
            len(set(lines)) / len(lines)
        )

        if unique_ratio < 0.35:
            return False, "repeated_lines"

    low = answer.lower()

    marker_count = sum(
        marker in low
        for marker in GENERIC_MARKERS
    )

    if marker_count >= 3:
        return False, "template_like"

    if len(set(answer)) < 5:
        return False, "low_character_diversity"

    return True, "accepted"


# ============================================================
# EXACT DISK-BACKED DUPLICATE FILTER (NO BLOOM FALSE POSITIVES)
# ============================================================

class ExactDeduplicator:
    """SQLite-backed exact SHA-256 deduplication with bounded RAM use."""

    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=OFF")
        self.conn.execute("PRAGMA synchronous=OFF")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        self.conn.execute("PRAGMA cache_size=-65536")
        self.conn.execute("CREATE TABLE IF NOT EXISTS seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
        self.pending = 0

    def add_if_new(self, digest):
        cur = self.conn.execute("INSERT OR IGNORE INTO seen(digest) VALUES (?)", (sqlite3.Binary(digest),))
        self.pending += 1
        if self.pending >= 50000:
            self.conn.commit()
            self.pending = 0
        return cur.rowcount == 1

    def close(self):
        self.conn.commit()
        self.conn.close()
        try:
            self.db_path.unlink()
        except FileNotFoundError:
            pass


# ============================================================
# DATA AUDIT AND CLEANING
# ============================================================

def audit_and_clean():

    files = discover_datasets()

    if not files:

        raise RuntimeError(
            "No JSONL dataset found. "
            "Put the original dataset in the repository "
            "or a data/ subfolder."
        )

    log(f"Found {len(files)} dataset files.")

    total = count_records(files)

    log(f"Input records: {total:,}")

    dedup = ExactDeduplicator(OUT_DIR / "dedup_exact.sqlite3")

    counts = Counter()
    categories = Counter()

    # Bounded sample only.
    answer_fingerprints = Counter()
    answer_sample_limit = 100_000

    train_path = PROCESSED_DIR / "cleaned_train.jsonl.gz"
    val_path = PROCESSED_DIR / "cleaned_val.jsonl.gz"
    balanced_train_path = PROCESSED_DIR / "cleaned_train_balanced.jsonl.gz"
    balanced_val_path = PROCESSED_DIR / "cleaned_val_balanced.jsonl.gz"

    # Keep every accepted unique source record in the complete split files.
    # Also create a separate capped-per-domain subset for more balanced training.
    balanced_categories = Counter()
    balanced_limit_per_category = 10_000

    with gzip.open(train_path, "wt", encoding="utf-8", compresslevel=6) as train_out, \
         gzip.open(val_path, "wt", encoding="utf-8", compresslevel=6) as val_out, \
         gzip.open(balanced_train_path, "wt", encoding="utf-8", compresslevel=6) as balanced_train_out, \
         gzip.open(balanced_val_path, "wt", encoding="utf-8", compresslevel=6) as balanced_val_out:

        for path in files:

            log(f"Processing: {path}")

            with open_text(path) as f:

                for line_number, line in enumerate(
                    f,
                    start=1,
                ):

                    counts["seen"] += 1

                    try:
                        obj = json.loads(line)

                    except Exception:
                        counts["invalid_json"] += 1
                        continue

                    record = extract_pair(obj)

                    if not record:
                        counts["invalid_schema"] += 1
                        continue

                    accepted, reason = quality_check(
                        record
                    )

                    if not accepted:
                        counts[reason] += 1
                        continue

                    category_name = record["category"]

                    canonical = (
                        record["instruction"]
                        .strip()
                        .lower()
                        + "\n<PP-ANSWER>\n"
                        + record["output"]
                        .strip()
                        .lower()
                    )

                    digest = sha256_bytes(
                        canonical.encode(
                            "utf-8",
                            errors="replace",
                        )
                    )

                    if not dedup.add_if_new(digest):
                        counts["exact_duplicate"] += 1
                        continue

                    split_value = (
                        int.from_bytes(
                            digest[:8],
                            "big",
                        )
                        % 100
                    )

                    record["_source"] = path.name
                    record["_hash"] = digest.hex()

                    encoded = (
                        json.dumps(
                            record,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )

                    if split_value < 2:
                        val_out.write(encoded)
                        counts["validation"] += 1
                        split_output = balanced_val_out
                    else:
                        train_out.write(encoded)
                        counts["training"] += 1
                        split_output = balanced_train_out

                    # Balanced subset is additional; complete train/validation
                    # files above always retain every accepted unique record.
                    if balanced_categories[category_name] < balanced_limit_per_category:
                        split_output.write(encoded)
                        balanced_categories[category_name] += 1
                        counts["balanced_training_pool"] += 1

                    counts["accepted"] += 1
                    categories[category_name] += 1

                    if (
                        counts["accepted"]
                        <= answer_sample_limit
                    ):

                        fingerprint = (
                            sha256_bytes(
                                record["output"]
                                .lower()
                                .encode(
                                    "utf-8",
                                    errors="replace",
                                )
                            )
                            .hex()[:16]
                        )

                        answer_fingerprints[
                            fingerprint
                        ] += 1

                    if (
                        counts["seen"] % 1_000_000
                        == 0
                    ):

                        log(
                            f"Scanned "
                            f"{counts['seen']:,}/"
                            f"{total:,}"
                        )

    dedup.close()

    repeated_groups = sum(1 for count in answer_fingerprints.values() if count > 1)
    category_total = sum(categories.values())
    largest_category_share = max(categories.values()) / category_total if category_total else 1.0
    required_domains = {
        "math", "programming", "operating_systems", "networking",
        "reasoning", "science", "writing", "conversation",
        "planning", "cybersecurity"
    }
    domain_minimum = 100
    small_domains = {
        name: categories.get(name, 0)
        for name in sorted(required_domains)
        if categories.get(name, 0) < domain_minimum
    }
    domains_meeting_threshold = sum(1 for name in required_domains if categories.get(name, 0) >= domain_minimum)
    sampled_answer_records = sum(answer_fingerprints.values())
    repeated_answer_records = sum(max(0, value - 1) for value in answer_fingerprints.values())
    repeated_answer_ratio = repeated_answer_records / sampled_answer_records if sampled_answer_records else 1.0
    quality_gate = {
        "passed": (
            category_total >= 1000
            and domains_meeting_threshold == len(required_domains)
            and repeated_answer_ratio <= 0.10
        ),
        "minimum_total_records": 1000,
        "minimum_records_per_domain": domain_minimum,
        "minimum_domains_meeting_threshold": len(required_domains),
        "largest_category_share": round(largest_category_share, 6),
        "largest_category_share_is_warning_only": True,
        "required_domain_count": len(required_domains),
        "domains_meeting_threshold": domains_meeting_threshold,
        "sampled_answer_records": sampled_answer_records,
        "repeated_answer_records_in_sample": repeated_answer_records,
        "repeated_answer_ratio_in_sample": round(repeated_answer_ratio, 6),
        "maximum_repeated_answer_ratio": 0.10,
        "small_or_missing_domains": small_domains,
        "scope": "Structural coverage and repetition gate only; all ten required domains must each have at least 100 accepted records. It does not prove factual correctness. Category share is reported as a warning and does not delete otherwise valid records."
    }

    report = {
        "version": VERSION,
        "created_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ",
            time.gmtime(),
        ),
        "source_files": [
            str(path.relative_to(ROOT))
            for path in files
        ],
        "input_records": total,
        "counts": dict(counts),
        "categories": dict(
            categories.most_common()
        ),
        "answer_fingerprint_sample": {
            "sample_size": min(
                counts["accepted"],
                answer_sample_limit,
            ),
            "repeated_fingerprint_groups": (
                repeated_groups
            ),
            "note": (
                "This is a sample statistic, "
                "not an exact count for the full dataset."
            ),
        },
        "category_balancing": {
            "algorithm": "preserve all accepted unique records; create separate first-valid-record balanced subset",
            "maximum_records_per_category": None,
            "note": "All accepted unique records are retained in the complete train/validation outputs. A separate balanced subset is created for training; no source records are discarded."
        },
        "duplicate_detection": {
            "algorithm": "SQLite exact SHA-256 unique index",
            "false_positive_rate": 0,
            "count_key": "normalized instruction + normalized answer",
            "note": "Exact pair duplicates are removed; paraphrases are not automatically considered duplicates."
        },
        "quality_gate": quality_gate,
        "outputs": {
            "train_all_accepted": str(train_path.relative_to(ROOT)),
            "validation_all_accepted": str(val_path.relative_to(ROOT)),
            "train_balanced": str(balanced_train_path.relative_to(ROOT)),
            "validation_balanced": str(balanced_val_path.relative_to(ROOT)),
        },
        "training_balance": {
            "method": "separate deterministic first-10000-per-domain balanced subset",
            "maximum_per_domain": balanced_limit_per_category,
            "domain_counts": dict(balanced_categories),
            "complete_dataset_preserved": True,
        },
        "warning": (
            "Filtering does not establish factual correctness. "
            "Review samples and use a trusted independent "
            "evaluation dataset."
        ),
    }

    report_path = (
        REPORT_DIR
        / "DATA_AUDIT_REPORT.json"
    )

    save_json(
        report_path,
        report,
    )

    log(
        f"Accepted records: "
        f"{counts['accepted']:,}"
    )

    log(
        f"Training records: "
        f"{counts['training']:,}"
    )

    log(
        f"Validation records: "
        f"{counts['validation']:,}"
    )

    log(f"Report: {report_path}")
    log(f"DATA QUALITY GATE: {'PASS' if quality_gate['passed'] else 'FAIL'}")
    if not quality_gate["passed"]:
        log("Training is blocked until domain balance and minimum coverage pass.")

    return report


# ============================================================
# PYTORCH
# ============================================================

def require_torch():

    try:

        import torch
        import torch.nn as nn

    except ImportError as error:

        raise RuntimeError(
            "PyTorch is missing."
        ) from error

    return torch, nn


# ============================================================
# PP TRANSFORMER ARCHITECTURE
# ============================================================

def build_model_class(torch, nn):

    class PPBlock(nn.Module):

        def __init__(
            self,
            hidden,
            heads,
            ffn,
        ):

            super().__init__()

            self.norm1 = nn.LayerNorm(hidden)

            self.attn = nn.MultiheadAttention(
                hidden,
                heads,
                batch_first=True,
            )

            self.norm2 = nn.LayerNorm(hidden)

            self.ff = nn.Sequential(
                nn.Linear(hidden, ffn),
                nn.GELU(),
                nn.Linear(ffn, hidden),
            )

        def forward(self, x, mask):

            h = self.norm1(x)

            a, _ = self.attn(
                h,
                h,
                h,
                attn_mask=mask,
                need_weights=False,
                is_causal=True,
            )

            x = x + a

            x = x + self.ff(
                self.norm2(x)
            )

            return x

    class PPModel(nn.Module):

        def __init__(self, cfg):

            super().__init__()

            self.context = cfg["context"]

            hidden = cfg["hidden"]

            self.token = nn.Embedding(
                VOCAB_SIZE,
                hidden,
            )

            self.position = nn.Embedding(
                cfg["context"],
                hidden,
            )

            self.blocks = nn.ModuleList(
                [
                    PPBlock(
                        hidden,
                        cfg["heads"],
                        cfg["ffn"],
                    )
                    for _ in range(cfg["layers"])
                ]
            )

            self.norm = nn.LayerNorm(hidden)

            self.head = nn.Linear(
                hidden,
                VOCAB_SIZE,
                bias=False,
            )

            self.head.weight = self.token.weight

        def forward(self, ids):

            batch, length = ids.shape

            positions = torch.arange(
                length,
                device=ids.device,
            ).unsqueeze(0)

            x = (
                self.token(ids)
                + self.position(positions)
            )

            mask = torch.triu(
                torch.ones(
                    length,
                    length,
                    device=ids.device,
                    dtype=torch.bool,
                ),
                diagonal=1,
            )

            for block in self.blocks:

                x = block(
                    x,
                    mask,
                )

            return self.head(
                self.norm(x)
            )

    return PPModel


# ============================================================
# TOKENIZATION
#
# Byte-level tokenization.
# This is an initial functional tokenizer, not a mature
# multilingual subword tokenizer.
# ============================================================

def record_to_bytes(obj):

    pair = extract_pair(obj)

    if not pair:
        return None

    text = (
        "### Instruction\n"
        + pair["instruction"]
        + "\n### Response\n"
        + pair["output"]
    )

    raw = text.encode(
        "utf-8",
        errors="replace",
    )

    # Token IDs are not all byte values: BOS/EOS are 256/257.
    # Keep the sequence as integer token IDs instead of forcing special
    # tokens through bytes(), which only accepts values in [0, 255].
    return (
        [SPECIAL["BOS"]]
        + list(raw)
        + [SPECIAL["EOS"]]
    )


# ============================================================
# STREAMING BATCH GENERATOR
# ============================================================

def stream_batches(
    path,
    batch_size,
    context,
    device,
    seed=1234,
):

    import torch

    rng = random.Random(seed)

    with gzip.open(
        path,
        "rt",
        encoding="utf-8",
        errors="replace",
    ) as f:

        valid_rows_in_pass = 0

        while True:

            rows = []

            for line in f:

                try:

                    obj = json.loads(line)

                    raw = record_to_bytes(obj)

                    if not raw or len(raw) < 3:
                        continue

                    if len(raw) > context + 1:

                        start = rng.randrange(
                            0,
                            len(raw) - context,
                        )

                        raw = raw[
                            start:start + context + 1
                        ]

                    rows.append(raw)
                    valid_rows_in_pass += 1

                    if len(rows) >= batch_size:
                        break

                except Exception:
                    continue

            if not rows:

                if valid_rows_in_pass == 0:
                    raise RuntimeError(
                        f"No valid training records found in {path}. "
                        "Check the audited JSONL data."
                    )

                f.seek(0)
                valid_rows_in_pass = 0
                continue

            x = torch.full(
                (len(rows), context),
                SPECIAL["PAD"],
                dtype=torch.long,
                device=device,
            )

            y = torch.full(
                (len(rows), context),
                -100,
                dtype=torch.long,
                device=device,
            )

            for i, row in enumerate(rows):

                ids = list(row)

                n = min(
                    len(ids) - 1,
                    context,
                )

                if n > 0:

                    x[i, :n] = torch.tensor(
                        ids[:n],
                        dtype=torch.long,
                        device=device,
                    )

                    y[i, :n] = torch.tensor(
                        ids[1:n + 1],
                        dtype=torch.long,
                        device=device,
                    )

            yield x, y


# ============================================================
# GPU REQUIREMENTS
# ============================================================

def estimate_min_vram_gb(tier, config=None):
    # Full FP32 parameters + gradients + Adam moments use about 16 bytes/parameter.
    # Add a 25% planning margin for activations, CUDA workspaces and fragmentation.
    target = int(TIERS[tier]["target_parameters"])
    # FP32 weights + gradients + Adam states plus a 25% planning margin.
    return math.ceil((target * 20) / (1024 ** 3))


def resolve_tier_config(tier, vram_bytes=None):
    # Tier sizes are fixed. Hardware availability may stop training, but must
    # never change the architecture or target parameter count.
    return dict(TIERS[tier])


def count_expected_parameters(cfg):
    hidden = cfg["hidden"]
    ffn = cfg["ffn"]
    layers = cfg["layers"]
    context = cfg["context"]
    block = 4 * hidden * hidden + 2 * hidden * ffn + ffn + 9 * hidden
    return layers * block + (VOCAB_SIZE + context + 2) * hidden


def validate_tier_configs():
    order = ["SMALL", "MEDIUM", "BIG", "ULTRA", "MAX", "TITAN", "APEX", "FRONTIER", "OMNI", "SUPREME"]
    results = {}
    for tier in order:
        cfg = TIERS[tier]
        if cfg["hidden"] % cfg["heads"] != 0:
            raise RuntimeError(f"{tier}: hidden size must be divisible by attention heads.")
        actual = count_expected_parameters(cfg)
        target = int(cfg["target_parameters"])
        error = abs(actual - target) / target
        if error > 0.001:
            raise RuntimeError(
                f"{tier}: configured parameter count {actual:,} differs from "
                f"target {target:,} by {error:.4%}; required tolerance is 0.1%."
            )
        results[tier] = (actual, target, error)
    return results


# ============================================================
# VALIDATION
# ============================================================

def evaluate(
    model,
    val_file,
    batch_size,
    context,
    device,
    max_batches=50,
):

    import torch
    import torch.nn as nn

    model.eval()

    iterator = stream_batches(
        val_file,
        batch_size,
        context,
        device,
        seed=9876,
    )

    losses = []

    with torch.no_grad():

        for _ in range(max_batches):

            x, y = next(iterator)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):

                logits = model(x)

                loss = nn.functional.cross_entropy(
                    logits.reshape(
                        -1,
                        VOCAB_SIZE,
                    ),
                    y.reshape(-1),
                    ignore_index=-100,
                )

            losses.append(
                float(loss.detach().cpu())
            )

    model.train()

    if not losses:
        raise RuntimeError(
            "Validation did not produce any batches."
        )

    return sum(losses) / len(losses)


# ============================================================
# PPMD2 WRITER
#
# Format:
#   6 bytes: PPMD2\\0
#   8 bytes: metadata length, big endian
#   N bytes: UTF-8 JSON metadata
#   Remaining bytes: safetensors payload
# ============================================================

def write_ppmd(
    safe_path,
    ppmd_path,
    metadata,
):

    metadata = dict(metadata)

    metadata["weights_sha256"] = sha256_file(
        safe_path
    )

    metadata_bytes = json.dumps(
        metadata,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    with ppmd_path.open("wb") as dst:

        dst.write(b"PPMD2\x00")

        dst.write(
            struct.pack(
                ">Q",
                len(metadata_bytes),
            )
        )

        dst.write(metadata_bytes)

        with safe_path.open("rb") as src:

            while True:

                chunk = src.read(
                    8 * 1024 * 1024
                )

                if not chunk:
                    break

                dst.write(chunk)

    return sha256_file(ppmd_path)


# ============================================================
# TRAINING
# ============================================================

def train(
    tier,
    steps,
    batch_size,
    learning_rate,
    resume=True,
):

    torch, nn = require_torch()

    if not torch.cuda.is_available():

        raise RuntimeError(
            "Training requires an NVIDIA CUDA GPU. "
            "CPU execution is not silently substituted."
        )

    device = torch.device("cuda")

    props = torch.cuda.get_device_properties(0)
    free_memory_bytes, total_memory_bytes = torch.cuda.mem_get_info(device)
    total_vram_gb = total_memory_bytes / (1024 ** 3)
    free_vram_gb = free_memory_bytes / (1024 ** 3)

    cfg = resolve_tier_config(tier, free_memory_bytes)
    required = estimate_min_vram_gb(tier, cfg)

    log(f"GPU: {props.name}")
    log(f"Total VRAM: {total_vram_gb:.2f} GB")
    log(f"Free VRAM before model allocation: {free_vram_gb:.2f} GB")
    log(f"Tier: {tier}")
    log(f"Estimated minimum free VRAM: {required} GB")

    if free_vram_gb < required:
        raise RuntimeError(
            f"Insufficient free VRAM for {tier}: available {free_vram_gb:.2f} GB; "
            f"conservative minimum estimate {required} GB. "
            "The target parameter count will not be reduced."
        )

    train_file = PROCESSED_DIR / "cleaned_train_balanced.jsonl.gz"
    val_file = PROCESSED_DIR / "cleaned_val_balanced.jsonl.gz"

    if not train_file.exists():
        raise RuntimeError(
            "Balanced training dataset is missing. Run audit first."
        )

    if not val_file.exists():
        raise RuntimeError(
            "Balanced validation dataset is missing. Run audit first."
        )

    cfg = dict(cfg)

    cfg.update({
        "tier": tier,
        "vocab_size": VOCAB_SIZE,
        "special_tokens": SPECIAL,
        "architecture": "PP-Decoder-Transformer",
        "pretrained_weights": False,
    })

    Model = build_model_class(
        torch,
        nn,
    )

    model = Model(cfg).to(device)

    params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    expected_params = count_expected_parameters(cfg)
    log(f"Actual parameter count: {params:,}")
    log(f"Architecture formula count: {expected_params:,}")
    if params != expected_params:
        raise RuntimeError(
            f"Internal parameter-count mismatch: model={params:,}, "
            f"formula={expected_params:,}."
        )

    target_params = int(cfg.get("target_parameters", expected_params))
    relative_error = abs(params - target_params) / target_params
    if relative_error > 0.001:
        raise RuntimeError(
            f"{tier} parameter target mismatch: actual={params:,}, "
            f"target={target_params:,}, error={relative_error:.4%}. "
            "Training stopped; model size was not silently changed."
        )
    log(f"Target parameter count: {target_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=True,
    )

    checkpoint_path = (
        MODEL_DIR
        / f"PP_{tier}_checkpoint.pt"
    )

    start_step = 0

    if resume and checkpoint_path.exists():

        log(
            f"Resuming: {checkpoint_path}"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )

        if checkpoint.get("config") != cfg:

            raise RuntimeError(
                "Checkpoint architecture does not match "
                "the selected tier configuration."
            )

        model.load_state_dict(
            checkpoint["model"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        start_step = int(
            checkpoint.get("step", 0)
        )

    model.train()

    batch_iterator = stream_batches(
        train_file,
        batch_size,
        cfg["context"],
        device,
    )

    history = []

    started = time.time()

    for step in range(
        start_step,
        steps,
    ):

        x, y = next(
            batch_iterator
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):

            logits = model(x)

            loss = nn.functional.cross_entropy(
                logits.reshape(
                    -1,
                    VOCAB_SIZE,
                ),
                y.reshape(-1),
                ignore_index=-100,
            )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite training loss detected."
            )

        scaler.scale(loss).backward()

        scaler.unscale_(
            optimizer
        )

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
        )

        scaler.step(
            optimizer
        )

        scaler.update()

        loss_value = float(
            loss.detach().cpu()
        )

        history.append(
            loss_value
        )

        if (
            (step + 1) % 25 == 0
            or step == start_step
        ):

            log(
                f"step={step + 1}/{steps} "
                f"loss={loss_value:.5f} "
                f"elapsed={time.time() - started:.1f}s"
            )

        if (
            (step + 1) % 100 == 0
            or step + 1 == steps
        ):

            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step + 1,
                    "config": cfg,
                },
                checkpoint_path,
            )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    log("Starting held-out validation.")

    validation_loss = evaluate(
        model,
        val_file,
        batch_size,
        cfg["context"],
        device,
        max_batches=50,
    )

    log(
        f"Validation loss: {validation_loss:.5f}"
    )

    # --------------------------------------------------------
    # WEIGHT EXPORT
    # --------------------------------------------------------

    try:

        from safetensors.torch import save_file

    except ImportError as error:

        raise RuntimeError(
            "safetensors is required."
        ) from error

    safe_path = (
        MODEL_DIR
        / f"PP_{tier}.safetensors"
    )

    state = {
        key: value.detach().cpu().contiguous()
        for key, value in model.state_dict().items()
    }

    save_file(
        state,
        str(safe_path),
    )

    metadata = {
        "format": "PPMD2",
        "format_version": 2,
        "model_name": f"PP_{tier}",
        "tier": tier,
        "architecture": cfg,
        "parameter_count": params,
        "target_parameter_count": target_params,
        "parameter_count_error": (params - target_params),
        "training_steps": steps,
        "starting_step": start_step,
        "final_loss": (
            history[-1]
            if history
            else None
        ),
        "validation_loss": validation_loss,
        "validation_status": "COMPLETED",
        "weights_created": True,
        "pretrained_weights": False,
        "weights_format": "safetensors",
        "created_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ",
            time.gmtime(),
        ),
    }

    ppmd_path = (
        MODEL_DIR
        / f"PP_{tier}.ppmd"
    )

    ppmd_hash = write_ppmd(
        safe_path,
        ppmd_path,
        metadata,
    )

    # Remove separate safetensors only after PPMD write succeeds.
    safe_path.unlink()

    report = {
        "version": VERSION,
        "tier": tier,
        "gpu": props.name,
        "total_vram_gb": round(total_vram_gb, 2),
        "free_vram_before_training_gb": round(free_vram_gb, 2),
        "parameter_count": params,
        "target_parameter_count": target_params,
        "parameter_count_error": (params - target_params),
        "steps_requested": steps,
        "initial_checkpoint_step": start_step,
        "final_loss": (
            history[-1]
            if history
            else None
        ),
        "validation_loss": validation_loss,
        "validation_batches": 50,
        "validation_status": "COMPLETED",
        "training_performed": True,
        "weights_created": True,
        "pretrained_weights": False,
        "ppmd_file": str(
            ppmd_path.relative_to(ROOT)
        ),
        "ppmd_sha256": ppmd_hash,
        "generalization_warning": (
            "Validation loss alone does not prove factual accuracy "
            "or generalization. Use independent task-specific tests."
        ),
    }

    report_path = (
        REPORT_DIR
        / f"TRAIN_{tier}_REPORT.json"
    )

    save_json(
        report_path,
        report,
    )

    log(
        f"PPMD created: {ppmd_path}"
    )

    log(
        f"PPMD SHA256: {ppmd_hash}"
    )

    log(
        f"Training report: {report_path}"
    )

    # Release model/optimizer allocations before the next tier starts.
    del state, model, optimizer, scaler, batch_iterator
    import gc
    gc.collect()
    torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================

def main():

    ensure_dirs()

    parser = argparse.ArgumentParser(
        description=(
            "PP independent from-scratch training pipeline"
        )
    )

    parser.add_argument(
        "--mode",
        choices=[
            "audit",
            "train",
            "all",
        ],
        default="audit",
    )

    parser.add_argument(
        "--tier",
        choices=list(TIERS.keys()),
        default="SMALL",
    )

    parser.add_argument(
        "--all-tiers",
        action="store_true",
        help="Train all ten fixed PP tiers sequentially from SMALL 700M through SUPREME 30B.",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--no-resume",
        action="store_true",
    )

    args = parser.parse_args()

    if args.steps < 1:
        raise ValueError(
            "--steps must be at least 1"
        )

    if args.batch_size < 1:
        raise ValueError(
            "--batch-size must be at least 1"
        )

    log(f"PP pipeline {VERSION}")
    for tier, (actual, target, error) in validate_tier_configs().items():
        log(
            f"CONFIG OK {tier}: actual={actual:,}, target={target:,}, "
            f"error={error:.4%}"
        )

    log(
        "External pretrained models are disabled."
    )

    log(
        "Original dataset files will not be modified."
    )

    if args.mode in (
        "audit",
        "all",
    ):

        audit_report = audit_and_clean()
        if not audit_report.get("quality_gate", {}).get("passed", False):
            raise RuntimeError(
                "DATA AUDIT FAILED QUALITY GATE. "
                "The report was saved; training must not proceed."
            )

    if args.mode in (
        "train",
        "all",
    ):

        audit_report_path = REPORT_DIR / "DATA_AUDIT_REPORT.json"
        if not audit_report_path.exists():
            raise RuntimeError("DATA_AUDIT_REPORT.json is missing; run audit before training.")
        audit_report = json.loads(audit_report_path.read_text(encoding="utf-8"))
        if not audit_report.get("quality_gate", {}).get("passed", False):
            raise RuntimeError(
                "TRAINING BLOCKED: data quality gate failed. "
                "Fix domain balance and quality before training."
            )

        selected_tiers = (
            ["SMALL", "MEDIUM", "BIG", "ULTRA", "MAX", "TITAN", "APEX", "FRONTIER", "OMNI", "SUPREME"]
            if args.all_tiers else [args.tier]
        )
        for selected_tier in selected_tiers:
            log(f"========== START {selected_tier} ==========")
            train(
                tier=selected_tier,
                steps=args.steps,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                resume=not args.no_resume,
            )
            log(f"========== FINISHED {selected_tier} ==========")

    log(
        "Requested stages completed."
    )


if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        log("Interrupted by user.")
        sys.exit(130)

    except Exception as error:

        log(
            f"FATAL: {type(error).__name__}: {error}"
        )

        sys.exit(1)
