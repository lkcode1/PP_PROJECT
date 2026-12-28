
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PP FINAL PROJECT BUILDER
Version: 1.0

1. Generate synthetic dataset until 1.5GB free space remains.
2. Create SMALL / MEDIUM / BIG / MAX / ULTRA PPMD configs.
3. Configure PP-native model training from scratch.
4. Configure adaptive hardware and memory management.

No Qwen, Llama, llama.cpp, GGUF or external model weights.
"""

import os
import sys
import json
import time
import random
import shutil
import hashlib
import argparse
import platform
import subprocess

from pathlib import Path

VERSION = "PP_FINAL_1.0"

GIB = 1024 ** 3
MIB = 1024 ** 2

FREE_SPACE_GB = 1.5
TARGET_UTILIZATION = 80
RANDOM_SEED = 20261228

# ==========================================
# PP PARAMETER CONFIGURATION
# ==========================================

TIERS = {

    "SMALL": {
        "parameters": "100M-300M",
        "min_parameters": 100_000_000,
        "max_parameters": 300_000_000,
        "layers": 12,
        "hidden_size": 768,
        "attention_heads": 12,
        "kv_heads": 4,
        "ffn_size": 2048,
        "context_length": 2048,
        "precision": ["FP16", "BF16", "INT8", "INT4"]
    },

    "MEDIUM": {
        "parameters": "300M-1B",
        "min_parameters": 300_000_000,
        "max_parameters": 1_000_000_000,
        "layers": 18,
        "hidden_size": 1024,
        "attention_heads": 16,
        "kv_heads": 4,
        "ffn_size": 2816,
        "context_length": 4096,
        "precision": ["BF16", "FP16", "INT8", "INT4"]
    },

    "BIG": {
        "parameters": "1B-3B",
        "min_parameters": 1_000_000_000,
        "max_parameters": 3_000_000_000,
        "layers": 24,
        "hidden_size": 2048,
        "attention_heads": 16,
        "kv_heads": 4,
        "ffn_size": 5632,
        "context_length": 8192,
        "precision": ["BF16", "FP16", "INT8", "INT4"]
    },

    "MAX": {
        "parameters": "HARDWARE_ADAPTIVE",
        "min_parameters": None,
        "max_parameters": None,
        "layers": "AUTO",
        "hidden_size": "AUTO",
        "attention_heads": "AUTO",
        "kv_heads": "AUTO",
        "ffn_size": "AUTO",
        "context_length": "DYNAMIC",
        "precision": [
            "BF16", "FP16", "INT8", "INT4", "INT2"
        ]
    },

    "ULTRA": {
        "parameters": "3B-7B",
        "min_parameters": 3_000_000_000,
        "max_parameters": 7_000_000_000,
        "layers": 32,
        "hidden_size": 3072,
        "attention_heads": 24,
        "kv_heads": 8,
        "ffn_size": 8192,
        "context_length": 16384,
        "precision": ["BF16", "FP16", "INT8", "INT4"]
    }
}


# ==========================================
# DATA DOMAINS
# ==========================================

DOMAINS = {

    "math": [
        "algebra", "geometry", "calculus",
        "probability", "statistics", "number theory"
    ],

    "reasoning": [
        "logical reasoning", "deduction",
        "induction", "multi-step reasoning"
    ],

    "programming": [
        "Python", "Rust", "Kotlin",
        "Java", "C", "algorithms"
    ],

    "planning": [
        "task planning", "dependency analysis",
        "resource management"
    ],

    "operating_systems": [
        "memory management", "processes",
        "scheduling", "filesystems", "syscalls"
    ],

    "networking": [
        "TCP/IP", "DNS", "routing",
        "TLS", "network diagnostics"
    ],

    "cybersecurity": [
        "defensive security", "access control",
        "logging", "secure configuration"
    ],

    "science": [
        "physics", "chemistry", "biology",
        "scientific reasoning"
    ],

    "writing": [
        "technical writing", "documentation",
        "explanations", "summarization"
    ],

    "conversation": [
        "instruction following", "clarification",
        "context retention", "helpful responses"
    ]
}


# ==========================================
# SYNTHETIC DATA GENERATOR
# ==========================================

def generate_record(index, rng):

    domain_names = list(DOMAINS)

    domain = domain_names[index % len(domain_names)]

    topic = rng.choice(DOMAINS[domain])

    difficulty = rng.choice([
        "beginner",
        "intermediate",
        "advanced"
    ])

    a = rng.randint(2, 999)
    b = rng.randint(2, 999)

    if domain == "math":

        instruction = (
            f"Explain {topic} using {a} and {b}. "
            "Show the reasoning and verify the answer."
        )

        output = (
            f"First identify the mathematical operation. "
            f"{a} multiplied by {b} equals {a*b}. "
            f"Verify by dividing {a*b} by {a}, obtaining {b}. "
            "Explain the method and its assumptions."
        )

    elif domain == "programming":

        instruction = (
            f"Explain {topic} at {difficulty} level. "
            "Provide an example, tests and edge cases."
        )

        output = (
            "Define inputs, outputs and failure conditions.\n"
            "Use a small reproducible example.\n"
            "Test normal input, empty input and invalid input.\n"
            "Explain expected behavior and error handling."
        )

    elif domain == "cybersecurity":

        instruction = (
            f"Explain defensive practices for {topic}."
        )

        output = (
            "1. Inventory assets.\n"
            "2. Apply security updates.\n"
            "3. Enforce least privilege.\n"
            "4. Monitor logs.\n"
            "5. Maintain tested backups.\n"
            "6. Verify controls in authorized environments."
        )

    else:

        instruction = (
            f"Explain {topic} at {difficulty} level. "
            "Include examples, reasoning and limitations."
        )

        output = (
            "Define the problem precisely.\n"
            "Identify relevant evidence.\n"
            "Separate assumptions from facts.\n"
            "Work through an example.\n"
            "Check the result independently.\n"
            "Explain limitations."
        )

    return {
        "id": f"PP-{index:012d}",
        "domain": domain,
        "topic": topic,
        "difficulty": difficulty,
        "instruction": instruction,
        "input": "",
        "output": output,
        "source": "PP_SYNTHETIC",
        "version": VERSION
    }


# ==========================================
# HARDWARE DETECTION
# ==========================================

def detect_hardware():

    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_bytes": None,
        "gpu": [],
        "npu": "not_detected"
    }

    try:

        import psutil

        info["ram_bytes"] = psutil.virtual_memory().total

    except ImportError:

        pass

    try:

        import torch

        if torch.cuda.is_available():

            for i in range(torch.cuda.device_count()):

                info["gpu"].append({
                    "name": torch.cuda.get_device_name(i),
                    "memory": torch.cuda.get_device_properties(i).total_memory
                })

        if hasattr(torch.backends, "mps"):

            info["apple_mps"] = torch.backends.mps.is_available()

    except ImportError:

        pass

    return info


# ==========================================
# PPMD CONFIGURATION GENERATOR
# ==========================================

def generate_ppmd(output_dir, dataset_path, dataset_count, hardware):

    files = []

    for tier, parameters in TIERS.items():

        config = {

            "format": "PPMD",
            "format_version": 2,
            "project": "PP",
            "version": VERSION,

            "tier": tier,

            "model": {

                "family": "PP_NATIVE_TRANSFORMER",

                "architecture": "PP_NATIVE",

                "external_model": False,

                "external_weights": False,

                "train_from_scratch": True,

                "parameters": parameters,

                "attention": "GROUPED_QUERY_ATTENTION",

                "feed_forward": "GATED_MLP",

                "position_encoding": "ROTARY",

                "tokenizer": "PP_NATIVE_TOKENIZER",

                "context_policy": "DYNAMIC_CHUNKED_CONTEXT"

            },

            "training": {

                "dataset": str(dataset_path),

                "dataset_records": dataset_count,

                "dataset_format": "JSONL",

                "shuffle": True,

                "streaming": True,

                "optimizer": "AdamW",

                "learning_rate": 0.0003,

                "weight_decay": 0.1,

                "warmup_ratio": 0.03,

                "gradient_clip": 1.0,

                "mixed_precision": "AUTO",

                "gradient_accumulation": "AUTO",

                "checkpoint_interval": 500,

                "resume_training": True

            },

            "hardware": {

                "detected": hardware,

                "device": "AUTO_CPU_GPU_NPU",

                "target_utilization": TARGET_UTILIZATION,

                "adaptive_allocation": True,

                "strict_memory_watchdog": True,

                "thermal_monitoring": True,

                "memory_pressure_actions": [
                    "PAUSE",
                    "RELEASE_TEMP_MEMORY",
                    "WAIT",
                    "NOTIFY",
                    "RESUME_WHEN_SAFE"
                ]

            },

            "runtime": {

                "long_task_execution": True,

                "dynamic_context": True,

                "streaming": True,

                "memory_retrieval": True,

                "checkpoint_recovery": True,

                "no_fixed_global_context_limit": True

            },

            "compatibility": {

                "qwen": False,

                "llama": False,

                "llama_cpp": False,

                "gguf": False,

                "external_base_model": False

            },

            "status": {

                "configuration_created": True,

                "trained_weights_created": False,

                "runtime_implementation_required": True

            }

        }

        path = output_dir / f"PP_{tier}.ppmd"

        path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        files.append(path.name)

    return files


# ==========================================
# MAIN BUILD
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project",
        default="PP_PROJECT"
    )

    parser.add_argument(
        "--free-gb",
        type=float,
        default=FREE_SPACE_GB
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--max-records",
        type=int,
        default=0
    )

    args = parser.parse_args()

    project = Path(args.project).resolve()

    project.mkdir(
        parents=True,
        exist_ok=True
    )

    output_dir = project / "training_data_final"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = output_dir / "pp_master.jsonl"

    report = output_dir / "PP_FINAL_REPORT.json"

    if dataset.exists() and not args.resume:

        print("[ERROR] Dataset already exists. Use --resume.")

        return 1

    existing = 0

    if dataset.exists():

        with dataset.open(
            "r",
            encoding="utf-8"
        ) as f:

            existing = sum(
                1 for line in f if line.strip()
            )

    rng = random.Random(
        RANDOM_SEED + existing
    )

    added = 0

    free_limit = args.free_gb * GIB

    print("=" * 55)
    print("PP FINAL BUILDER")
    print("=" * 55)

    print("Dataset generation started.")

    mode = "a" if args.resume else "w"

    with dataset.open(
        mode,
        encoding="utf-8",
        buffering=1
    ) as f:

        index = existing

        while True:

            free = shutil.disk_usage(
                output_dir
            ).free

            if free <= free_limit + 96 * MIB:

                print(
                    f"[STOP] Free space: {free / GIB:.3f} GB"
                )

                break

            if (
                args.max_records
                and existing + added >= args.max_records
            ):

                break

            record = generate_record(
                index,
                rng
            )

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

            index += 1
            added += 1

            if added % 1000 == 0:

                f.flush()
                os.fsync(f.fileno())

            if added % 5000 == 0:

                free = shutil.disk_usage(
                    output_dir
                ).free

                print(
                    f"[DATA] {existing + added:,} records | "
                    f"Free: {free / GIB:.3f} GB"
                )

        f.flush()
        os.fsync(f.fileno())

    total = existing + added

    print("\nDATA GENERATION FINISHED")
    print("Total records:", f"{total:,}")

    print("\nDetecting hardware...")

    hardware = detect_hardware()

    print(
        json.dumps(
            hardware,
            ensure_ascii=False,
            indent=2
        )
    )

    print("\nGenerating all PPMD configurations...")

    tier_files = generate_ppmd(
        output_dir,
        dataset,
        total,
        hardware
    )

    final_free = shutil.disk_usage(
        output_dir
    ).free

    result = {

        "version": VERSION,

        "dataset_records": total,

        "records_added": added,

        "free_space_limit_gb": args.free_gb,

        "final_free_space_gb": round(
            final_free / GIB,
            3
        ),

        "dataset": str(dataset),

        "tiers": tier_files,

        "parameter_targets": {
            tier: config["parameters"]
            for tier, config in TIERS.items()
        },

        "hardware": hardware,

        "training_performed": False,

        "weights_created": False,

        "note": (
            "Synthetic dataset and PPMD configurations generated. "
            "Actual model training requires PP training runtime."
        )

    }

    report.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 55)
    print("PP BUILD FINISHED")
    print("=" * 55)

    print("Records:", f"{total:,}")

    print("PPMD files:")

    for filename in tier_files:

        print(" -", filename)

    print(
        "Remaining disk:",
        round(final_free / GIB, 3),
        "GB"
    )

    print("Report:", report)

    return 0


if __name__ == "__main__":

    sys.exit(main())
