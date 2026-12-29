
#!/usr/bin/env python3
# PP - independent from-scratch training pipeline
# No Qwen, Llama, llama.cpp, GGUF, or external pretrained weights.

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import struct
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "PP-TRAIN-2.0"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "artifacts"
PROCESSED_DIR = OUT_DIR / "processed"
MODEL_DIR = OUT_DIR / "models"
REPORT_DIR = OUT_DIR / "reports"

SPECIAL = {"PAD": 258, "BOS": 256, "EOS": 257}
VOCAB_SIZE = 259

# These are architecture configurations, not claims about trained models.
TIERS = {
    "SMALL":  {"layers": 12, "hidden": 768,  "heads": 12, "ffn": 2048, "context": 1024},
    "MEDIUM": {"layers": 18, "hidden": 1024, "heads": 16, "ffn": 2816, "context": 1024},
    "BIG":    {"layers": 24, "hidden": 2048, "heads": 16, "ffn": 5632, "context": 1024},
    "MAX":    {"layers": 24, "hidden": 2048, "heads": 16, "ffn": 5632, "context": 1024},
    "ULTRA":  {"layers": 32, "hidden": 3072, "heads": 24, "ffn": 8192, "context": 1024},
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

def ensure_dirs():
    for p in (DATA_DIR, OUT_DIR, PROCESSED_DIR, MODEL_DIR, REPORT_DIR):
        p.mkdir(parents=True, exist_ok=True)

def log(msg):
    print(f"[PP] {msg}", flush=True)

def sha(text):
    return hashlib.sha256(text.encode("utf-8", errors="replace")).digest()

def discover_datasets():
    ignored = {
        "cleaned_train.jsonl.gz",
        "cleaned_val.jsonl.gz",
    }
    found = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if p.name in ignored or ".git" in p.parts:
            continue
        if "artifacts" in p.parts or "venv" in p.parts or "__pycache__" in p.parts:
            continue
        if p.suffix.lower() in (".jsonl", ".ndjson"):
            found.append(p)
    return sorted(found)

def extract_pair(obj):
    if not isinstance(obj, dict):
        return None

    prompt_keys = (
        "instruction", "prompt", "question", "input",
        "user", "query", "task"
    )
    answer_keys = (
        "output", "answer", "response", "completion",
        "assistant", "target"
    )

    prompt = next(
        (obj.get(k) for k in prompt_keys
         if isinstance(obj.get(k), str) and obj.get(k).strip()),
        ""
    )
    answer = next(
        (obj.get(k) for k in answer_keys
         if isinstance(obj.get(k), str) and obj.get(k).strip()),
        ""
    )

    if not prompt or not answer:
        messages = obj.get("messages")
        if isinstance(messages, list):
            user_parts, assistant_parts = [], []
            for m in messages:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role", "")).lower()
                content = m.get("content", "")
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
    if not isinstance(category, str):
        category = "general"

    return {
        "instruction": prompt.strip(),
        "output": answer.strip(),
        "category": category.strip().lower()[:80] or "general",
    }

def quality_check(record):
    prompt = record["instruction"]
    answer = record["output"]
    combined = (prompt + "\n" + answer).strip()

    if len(prompt) < 8 or len(answer) < 12:
        return False, "too_short"

    if len(combined) > 100_000:
        return False, "too_long"

    if prompt.lower() == answer.lower():
        return False, "same_prompt_answer"

    lines = [x.strip() for x in answer.splitlines() if x.strip()]
    if len(lines) >= 4:
        unique_ratio = len(set(lines)) / len(lines)
        if unique_ratio < 0.35:
            return False, "repeated_lines"

    low = answer.lower()
    if sum(marker in low for marker in GENERIC_MARKERS) >= 3:
        return False, "template_like"

    if len(set(answer)) < 5:
        return False, "low_character_diversity"

    return True, "accepted"

def count_lines(files):
    total = 0
    for path in files:
        log(f"Counting records: {path}")
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as f:
            for _ in f:
                total += 1
    return total

class Bloom:
    """Memory-bounded approximate duplicate detector."""
    def __init__(self, expected, bits_per_item=12):
        self.nbits = max(8, expected * bits_per_item)
        self.buf = bytearray((self.nbits + 7) // 8)
        self.k = 7

    def _positions(self, digest):
        a = int.from_bytes(digest[:8], "big")
        b = int.from_bytes(digest[8:16], "big") | 1
        for i in range(self.k):
            yield (a + i * b) % self.nbits

    def add_if_new(self, digest):
        positions = list(self._positions(digest))
        exists = all(
            self.buf[p >> 3] & (1 << (p & 7))
            for p in positions
        )
        if not exists:
            for p in positions:
                self.buf[p >> 3] |= 1 << (p & 7)
        return not exists

def audit_and_clean():
    files = discover_datasets()
    if not files:
        raise RuntimeError(
            "No JSONL dataset found. Put the original dataset in the repository "
            "or in a data/ subfolder."
        )

    log(f"Found {len(files)} JSONL file(s).")
    total = count_lines(files)
    log(f"Input records: {total:,}")

    bloom = Bloom(max(total, 1))
    counts = Counter()
    categories = Counter()
    answer_fingerprints = Counter()
    train_path = PROCESSED_DIR / "cleaned_train.jsonl.gz"
    val_path = PROCESSED_DIR / "cleaned_val.jsonl.gz"

    # Original dataset files are read-only. Cleaned output is separate.
    with gzip.open(train_path, "wt", encoding="utf-8", compresslevel=6) as train_out, \
         gzip.open(val_path, "wt", encoding="utf-8", compresslevel=6) as val_out:

        for path in files:
            opener = gzip.open if path.suffix == ".gz" else open
            log(f"Processing: {path}")

            with opener(path, "rt", encoding="utf-8", errors="replace") as f:
                for line_no, line in enumerate(f, 1):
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

                    accepted, reason = quality_check(record)
                    if not accepted:
                        counts[reason] += 1
                        continue

                    canonical = (
                        record["instruction"].strip().lower()
                        + "\n<PP-ANSWER>\n"
                        + record["output"].strip().lower()
                    )
                    digest = sha(canonical)

                    if not bloom.add_if_new(digest):
                        counts["duplicate_or_bloom_match"] += 1
                        continue

                    # Stable split: same record always goes to the same set.
                    split_value = int.from_bytes(digest[:8], "big") % 100
                    record["_source"] = path.name
                    record["_hash"] = digest.hex()

                    encoded = json.dumps(
                        record, ensure_ascii=False, separators=(",", ":")
                    ) + "\n"

                    if split_value < 2:
                        val_out.write(encoded)
                        counts["validation"] += 1
                    else:
                        train_out.write(encoded)
                        counts["training"] += 1

                    categories[record["category"]] += 1
                    answer_fingerprints[sha(record["output"].lower()).hex()[:16]] += 1
                    counts["accepted"] += 1

                    if counts["seen"] % 1_000_000 == 0:
                        log(f"Scanned {counts['seen']:,}/{total:,}")

    repeated_answers = sum(1 for n in answer_fingerprints.values() if n > 1)
    report = {
        "version": VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_files": [str(p.relative_to(ROOT)) for p in files],
        "input_records": total,
        "counts": dict(counts),
        "categories": dict(categories.most_common()),
        "unique_answer_fingerprints": len(answer_fingerprints),
        "repeated_answer_fingerprint_groups": repeated_answers,
        "duplicate_detection": (
            "Bloom filter, 12 bits/item, 7 hash probes; "
            "possible small false-positive rate"
        ),
        "outputs": {
            "train": str(train_path.relative_to(ROOT)),
            "validation": str(val_path.relative_to(ROOT)),
        },
        "warning": (
            "Filtering and deduplication do not verify factual correctness. "
            "Review samples and use a separate trusted evaluation set."
        ),
    }

    report_path = REPORT_DIR / "DATA_AUDIT_REPORT.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    log(f"Accepted: {counts['accepted']:,}")
    log(f"Training: {counts['training']:,}")
    log(f"Validation: {counts['validation']:,}")
    log(f"Report: {report_path}")
    return report

def require_torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as e:
        raise RuntimeError(
            "PyTorch is missing. Install torch on the GPU runner."
        ) from e
    return torch, nn

def build_model_class(torch, nn):
    class PPBlock(nn.Module):
        def __init__(self, hidden, heads, ffn, dropout=0.0):
            super().__init__()
            self.norm1 = nn.LayerNorm(hidden)
            self.attn = nn.MultiheadAttention(
                hidden, heads, dropout=dropout, batch_first=True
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
                h, h, h, attn_mask=mask,
                need_weights=False, is_causal=True
            )
            x = x + a
            x = x + self.ff(self.norm2(x))
            return x

    class PPModel(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.context = cfg["context"]
            self.token = nn.Embedding(VOCAB_SIZE, cfg["hidden"])
            self.position = nn.Embedding(cfg["context"], cfg["hidden"])
            self.blocks = nn.ModuleList([
                PPBlock(
                    cfg["hidden"], cfg["heads"], cfg["ffn"]
                )
                for _ in range(cfg["layers"])
            ])
            self.norm = nn.LayerNorm(cfg["hidden"])
            self.head = nn.Linear(cfg["hidden"], VOCAB_SIZE, bias=False)
            self.head.weight = self.token.weight

        def forward(self, ids):
            batch, length = ids.shape
            pos = torch.arange(length, device=ids.device).unsqueeze(0)
            x = self.token(ids) + self.position(pos)
            mask = torch.triu(
                torch.ones(length, length, device=ids.device, dtype=torch.bool),
                diagonal=1
            )
            for block in self.blocks:
                x = block(x, mask)
            return self.head(self.norm(x))

    return PPModel

def record_to_bytes(obj):
    pair = extract_pair(obj)
    if not pair:
        return None
    text = (
        "### Instruction\n" + pair["instruction"]
        + "\n### Response\n" + pair["output"]
    )
    raw = text.encode("utf-8", errors="replace")
    return bytes([SPECIAL["BOS"]]) + raw + bytes([SPECIAL["EOS"]])

def stream_batches(path, batch_size, context, device, seed=1234):
    rng = random.Random(seed)
    while True:
        rows = []
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    raw = record_to_bytes(obj)
                    if not raw or len(raw) < 3:
                        continue
                    if len(raw) > context + 1:
                        start = rng.randrange(0, len(raw) - context)
                        raw = raw[start:start + context + 1]
                    rows.append(raw)
                    if len(rows) >= batch_size:
                        break
                except Exception:
                    continue

        if not rows:
            raise RuntimeError(f"No usable training rows in {path}")

        x = torch_full = None
        import torch
        x = torch.full(
            (len(rows), context), SPECIAL["PAD"],
            dtype=torch.long, device=device
        )
        y = torch.full(
            (len(rows), context), -100,
            dtype=torch.long, device=device
        )
        for i, row in enumerate(rows):
            ids = list(row)
            n = min(len(ids) - 1, context)
            if n > 0:
                x[i, :n] = torch.tensor(ids[:n], device=device)
                y[i, :n] = torch.tensor(ids[1:n + 1], device=device)
        yield x, y

def estimate_min_vram_gb(tier):
    # Conservative rough screening only, not a guarantee.
    return {
        "SMALL": 12,
        "MEDIUM": 24,
        "BIG": 48,
        "MAX": 48,
        "ULTRA": 80,
    }[tier]

def train(tier, steps, batch_size, learning_rate, resume=True):
    torch, nn = require_torch()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Training requires an NVIDIA CUDA GPU. "
            "Audit can run on CPU, but model training will not pretend to run."
        )

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    required = estimate_min_vram_gb(tier)

    log(f"GPU: {props.name}")
    log(f"VRAM: {vram_gb:.1f} GB")
    log(f"Tier: {tier}; rough VRAM screening: {required} GB")

    if vram_gb < required:
        raise RuntimeError(
            f"Insufficient GPU VRAM for the selected tier. "
            f"Detected {vram_gb:.1f} GB; screening threshold {required} GB. "
            "Choose a smaller tier or a larger GPU."
        )

    train_file = PROCESSED_DIR / "cleaned_train.jsonl.gz"
    val_file = PROCESSED_DIR / "cleaned_val.jsonl.gz"
    if not train_file.exists() or not val_file.exists():
        raise RuntimeError("Run audit first to create processed datasets.")

    cfg = dict(TIERS[tier])
    cfg["tier"] = tier
    cfg["vocab_size"] = VOCAB_SIZE
    cfg["special_tokens"] = SPECIAL
    cfg["architecture"] = "PP-Decoder-Transformer"
    cfg["pretrained_weights"] = False

    Model = build_model_class(torch, nn)
    model = Model(cfg).to(device)
    params = sum(p.numel() for p in model.parameters())
    log(f"Actual parameter count: {params:,}")

    # AdamW states consume substantial additional VRAM.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, betas=(0.9, 0.95),
        weight_decay=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    ckpt_path = MODEL_DIR / f"PP_{tier}_checkpoint.pt"
    start_step = 0
    if resume and ckpt_path.exists():
        log(f"Resuming checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))

    model.train()
    batch_iter = stream_batches(
        train_file, batch_size, cfg["context"], device
    )
    history = []
    started = time.time()

    for step in range(start_step, steps):
        x, y = next(batch_iter)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                y.reshape(-1),
                ignore_index=-100
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        value = float(loss.detach().cpu())
        history.append(value)

        if (step + 1) % 25 == 0 or step == start_step:
            log(
                f"step={step + 1}/{steps} "
                f"loss={value:.5f} "
                f"elapsed={time.time() - started:.1f}s"
            )

        if (step + 1) % 100 == 0:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step + 1,
                "config": cfg,
            }, ckpt_path)

    # Save final weights using safetensors (non-pickle weight format).
    try:
        from safetensors.torch import save_file
    except ImportError as e:
        raise RuntimeError("Install safetensors before training.") from e

    safe_path = MODEL_DIR / f"PP_{tier}.safetensors"
    state = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
    }
    save_file(state, str(safe_path))

    weight_bytes = safe_path.read_bytes()
    weight_hash = hashlib.sha256(weight_bytes).hexdigest()

    metadata = {
        "format": "PPMD2",
        "format_version": 2,
        "model_name": f"PP_{tier}",
        "tier": tier,
        "architecture": cfg,
        "parameter_count": params,
        "training_steps": steps,
        "starting_step": start_step,
        "final_loss": history[-1] if history else None,
        "weights_created": True,
        "pretrained_weights": False,
        "weights_format": "safetensors",
        "weights_sha256": weight_hash,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_note": (
            "PPMD2 container. The PP inference runtime must implement "
            "this metadata + safetensors payload format."
        ),
    }

    meta_bytes = json.dumps(
        metadata, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")

    ppmd_path = MODEL_DIR / f"PP_{tier}.ppmd"
    with ppmd_path.open("wb") as f:
        f.write(b"PPMD2\x00")
        f.write(struct.pack(">Q", len(meta_bytes)))
        f.write(meta_bytes)
        f.write(weight_bytes)

    report = {
        "version": VERSION,
        "tier": tier,
        "gpu": props.name,
        "vram_gb": round(vram_gb, 2),
        "parameter_count": params,
        "steps": steps,
        "initial_checkpoint_step": start_step,
        "final_loss": history[-1] if history else None,
        "loss_samples": history[-20:],
        "weights": str(safe_path.relative_to(ROOT)),
        "ppmd": str(ppmd_path.relative_to(ROOT)),
        "weights_sha256": weight_hash,
        "training_performed": True,
        "weights_created": True,
        "validation_status": "NOT_RUN",
        "note": (
            "A falling training loss is not proof of generalization. "
            "Run an independent held-out evaluation before calling this model validated."
        ),
    }

    report_path = REPORT_DIR / f"TRAIN_{tier}_REPORT.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    log(f"Created: {safe_path}")
    log(f"Created: {ppmd_path}")
    log(f"Report: {report_path}")

def main():
    ensure_dirs()

    parser = argparse.ArgumentParser(description="PP independent training pipeline")
    parser.add_argument("--mode", choices=["audit", "train", "all"], default="audit")
    parser.add_argument(
        "--tier", choices=list(TIERS.keys()), default="SMALL"
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.steps < 1:
        raise ValueError("--steps must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")

    log(f"PP pipeline {VERSION}")
    log("No external pretrained model will be downloaded or loaded.")

    if args.mode in ("audit", "all"):
        audit_and_clean()

    if args.mode in ("train", "all"):
        train(
            args.tier,
            args.steps,
            args.batch_size,
            args.lr,
            resume=not args.no_resume
        )

    log("Requested pipeline stages completed.")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"FATAL: {type(exc).__name__}: {exc}")
        sys.exit(1)
