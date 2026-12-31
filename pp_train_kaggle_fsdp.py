#!/usr/bin/env python3
"""PP SMALL 700M Kaggle training: two-GPU FSDP FULL_SHARD.

--batch-size is the GLOBAL batch across both GPUs. With batch size 2,
each GPU processes one example per optimizer step.
Checkpoints are saved periodically and when SIGINT/SIGTERM is received.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import signal
import time
from pathlib import Path
from functools import partial

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
    FullStateDictConfig,
    FullOptimStateDictConfig,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

import pp

ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / "artifacts/processed/cleaned_train_balanced.jsonl.gz"
VAL_FILE = ROOT / "artifacts/processed/cleaned_val_balanced.jsonl.gz"
MODEL_DIR = ROOT / "artifacts/models"
REPORT_DIR = ROOT / "artifacts/reports"
CHECKPOINT = MODEL_DIR / "PP_SMALL_fsdp_checkpoint.pt"
STOP_REQUESTED = False


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def log(rank, message):
    if rank == 0:
        print(f"[PP-FSDP] {message}", flush=True)


def distributed_init():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("This job requires two visible CUDA GPUs.")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != 2:
        raise RuntimeError(f"Expected exactly 2 ranks, got {world_size}.")
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size, torch.device("cuda", local_rank)


def sharded_batches(path, batch_size, context, device, rank, world_size, seed):
    """Stream deterministic, disjoint records to each rank without repeating a batch."""
    rng = random.Random(seed + rank * 100003)
    line_no = 0
    valid_seen_in_cycle = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as stream:
        while True:
            rows = []
            while len(rows) < batch_size:
                line = stream.readline()
                if not line:
                    if valid_seen_in_cycle == 0:
                        raise RuntimeError(f"Rank {rank} found no valid rows in {path}.")
                    stream.seek(0)
                    line_no = 0
                    valid_seen_in_cycle = 0
                    continue
                current_line = line_no
                line_no += 1
                if current_line % world_size != rank:
                    continue
                try:
                    ids = pp.record_to_bytes(json.loads(line))
                    if not ids or len(ids) < 3:
                        continue
                    if len(ids) > context + 1:
                        start = rng.randrange(0, len(ids) - context)
                        ids = ids[start:start + context + 1]
                    rows.append(ids)
                    valid_seen_in_cycle += 1
                except Exception:
                    continue
            x = torch.full((len(rows), context), pp.SPECIAL["PAD"],
                           dtype=torch.long, device=device)
            y = torch.full((len(rows), context), -100,
                           dtype=torch.long, device=device)
            for i, ids in enumerate(rows):
                n = min(len(ids) - 1, context)
                if n:
                    x[i, :n] = torch.tensor(ids[:n], dtype=torch.long, device=device)
                    y[i, :n] = torch.tensor(ids[1:n + 1], dtype=torch.long, device=device)
            yield x, y

def save_checkpoint(model, optimizer, scaler, step, cfg, rank):
    """Collect full model/optimizer state and atomically save it on rank 0."""
    dist.barrier()
    model_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    optim_cfg = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, model_cfg, optim_cfg):
        model_state = model.state_dict()
        optim_state = FSDP.optim_state_dict(model, optimizer)
    if rank == 0:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "PP-FSDP-CHECKPOINT-v1",
            "model": model_state,
            "optimizer": optim_state,
            "scaler": scaler.state_dict(),
            "step": int(step),
            "config": cfg,
            "world_size": 2,
            "global_batch_size": 2,
            "saved_unix": time.time(),
        }
        temp_path = CHECKPOINT.with_suffix(".pt.tmp")
        torch.save(payload, temp_path)
        os.replace(temp_path, CHECKPOINT)
        log(rank, f"Checkpoint saved at step {step}: {CHECKPOINT}")
    dist.barrier()


def load_checkpoint(model, optimizer, scaler, cfg, rank):
    if not CHECKPOINT.exists():
        log(rank, "No FSDP checkpoint found; starting at step 0.")
        return 0
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if checkpoint.get("config") != cfg or checkpoint.get("world_size") != 2:
        raise RuntimeError("Checkpoint configuration/world size mismatch; refusing resume.")
    model_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
    optim_cfg = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, model_cfg, optim_cfg):
        model.load_state_dict(checkpoint["model"])
        optim_state = FSDP.optim_state_dict_to_load(model, optimizer, checkpoint["optimizer"])
        optimizer.load_state_dict(optim_state)
    scaler.load_state_dict(checkpoint.get("scaler", {}))
    step = int(checkpoint.get("step", 0))
    del checkpoint
    dist.barrier()
    log(rank, f"Resumed from checkpoint step {step}.")
    return step


def validate(model, rank, world_size, device, cfg, local_batch, max_batches=50):
    model.eval()
    iterator = sharded_batches(
        VAL_FILE, local_batch, cfg["context"], device, rank, world_size, seed=9876
    )
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    count = torch.zeros((), dtype=torch.float64, device=device)
    with torch.no_grad():
        for _ in range(max_batches):
            x, y = next(iterator)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, pp.VOCAB_SIZE),
                    y.reshape(-1),
                    ignore_index=-100,
                )
            loss_sum += loss.detach().double()
            count += 1
    dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(count, op=dist.ReduceOp.SUM)
    model.train()
    return (loss_sum / count).item()


def export_ppmd(model, cfg, params, steps, start_step, validation_loss, rank):
    from safetensors.torch import save_file

    full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_cfg):
        state = model.state_dict()
    if rank != 0:
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    safe_path = MODEL_DIR / "PP_SMALL.safetensors"
    ppmd_path = MODEL_DIR / "PP_SMALL.ppmd"
    save_file({k: v.detach().contiguous().clone() for k, v in state.items()}, str(safe_path))
    digest = pp.write_ppmd(safe_path, ppmd_path, {
        "format": "PPMD2",
        "format_version": 2,
        "model_name": "PP_SMALL",
        "tier": "SMALL",
        "architecture": cfg,
        "parameter_count": params,
        "target_parameter_count": cfg["target_parameters"],
        "training_steps": steps,
        "starting_step": start_step,
        "validation_loss": validation_loss,
        "validation_status": "COMPLETED",
        "pretrained_weights": False,
        "distributed_strategy": "FSDP_FULL_SHARD",
        "world_size": 2,
        "global_batch_size": 2,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    safe_path.unlink()
    pp.save_json(REPORT_DIR / "TRAIN_SMALL_REPORT.json", {
        "tier": "SMALL",
        "parameter_count": params,
        "target_parameter_count": cfg["target_parameters"],
        "steps_requested": steps,
        "starting_step": start_step,
        "validation_loss": validation_loss,
        "training_performed": True,
        "weights_created": True,
        "pretrained_weights": False,
        "distributed_strategy": "FSDP_FULL_SHARD",
        "world_size": 2,
        "global_batch_size": 2,
        "ppmd_file": str(ppmd_path.relative_to(ROOT)),
        "ppmd_sha256": digest,
        "quality_note": "Validation loss alone does not establish factual correctness.",
    })
    log(rank, f"PPMD exported: {ppmd_path}")
    log(rank, f"PPMD SHA256: {digest}")


def main():
    parser = argparse.ArgumentParser(description="PP SMALL 700M two-GPU FSDP trainer")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Global batch across both GPUs; 1 sample/GPU.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-every", type=int, default=100,
                        help="Checkpoint interval; default 100 optimizer steps.")
    parser.add_argument("--log-every", type=int, default=25,
                        help="Print progress every N optimizer steps; default 25.")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.save_every < 1 or args.log_every < 1:
        raise ValueError("--steps, --save-every and --log-every must be positive")

    rank, local_rank, world_size, device = distributed_init()
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    try:
        if args.batch_size != 2:
            raise ValueError("This two-GPU profile requires global batch size 2.")
        local_batch = 1
        if not TRAIN_FILE.exists() or not VAL_FILE.exists():
            raise RuntimeError("Balanced datasets missing. Run pp.py --mode audit first.")
        audit_path = ROOT / "artifacts/reports/DATA_AUDIT_REPORT.json"
        if not audit_path.exists():
            raise RuntimeError("DATA_AUDIT_REPORT.json missing; run audit first.")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if not audit.get("quality_gate", {}).get("passed", False):
            raise RuntimeError("Dataset quality gate failed; training blocked.")

        # Identical initialization on both ranks before FSDP shards the model.
        torch.manual_seed(20261230)
        torch.cuda.manual_seed_all(20261230)
        cfg = pp.resolve_tier_config("SMALL")
        cfg.update({
            "tier": "SMALL",
            "vocab_size": pp.VOCAB_SIZE,
            "special_tokens": pp.SPECIAL,
            "architecture": "PP-Decoder-Transformer",
            "pretrained_weights": False,
        })
        expected = pp.count_expected_parameters(cfg)
        target = int(cfg["target_parameters"])
        if abs(expected - target) / target > 0.001:
            raise RuntimeError(f"SMALL parameter target mismatch: {expected} vs {target}")

        Model = pp.build_model_class(torch, torch.nn)
        base_model = Model(cfg)
        actual = sum(p.numel() for p in base_model.parameters())
        if actual != expected:
            raise RuntimeError(f"Instantiated parameter mismatch: {actual} != {expected}")
        log(rank, f"SMALL parameter count verified: {actual:,}")
        log(rank, f"GPU {local_rank}: {torch.cuda.get_device_name(local_rank)}")

        block_cls = type(base_model.blocks[0])
        fsdp_model = FSDP(
            base_model,
            auto_wrap_policy=partial(
                transformer_auto_wrap_policy,
                transformer_layer_cls={block_cls},
            ),
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=MixedPrecision(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
                buffer_dtype=torch.float16,
            ),
            device_id=device,
            limit_all_gathers=True,
            sync_module_states=False,
            use_orig_params=True,
        )
        optimizer = torch.optim.AdamW(
            fsdp_model.parameters(), lr=args.lr,
            betas=(0.9, 0.95), weight_decay=0.1
        )
        scaler = torch.amp.GradScaler("cuda", enabled=True)

        start_step = 0
        if not args.no_resume:
            start_step = load_checkpoint(fsdp_model, optimizer, scaler, cfg, rank)

        last_step = start_step
        if start_step < args.steps:
            train_iter = sharded_batches(
                TRAIN_FILE, local_batch, cfg["context"], device,
                rank, world_size, seed=1234
            )
            started = time.time()
            fsdp_model.train()
            for step in range(start_step, args.steps):
                x, y = next(train_iter)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = fsdp_model(x)
                    loss = F.cross_entropy(
                        logits.reshape(-1, pp.VOCAB_SIZE),
                        y.reshape(-1),
                        ignore_index=-100,
                    )
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss detected.")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                fsdp_model.clip_grad_norm_(1.0)
                scaler.step(optimizer)
                scaler.update()

                last_step = step + 1
                if last_step % args.log_every == 0 or last_step == start_step + 1 or last_step == args.steps:
                    mean_loss = loss.detach().clone()
                    dist.all_reduce(mean_loss, op=dist.ReduceOp.SUM)
                    mean_loss /= world_size
                    elapsed = max(time.time() - started, 1e-9)
                    completed_this_run = last_step - start_step
                    steps_per_sec = completed_this_run / elapsed
                    remaining = max(args.steps - last_step, 0)
                    eta_seconds = remaining / max(steps_per_sec, 1e-9)
                    percent = 100.0 * last_step / args.steps
                    eta_text = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
                    log(rank, f"Step {last_step:,}/{args.steps:,} | {percent:6.2f}% | "
                              f"Loss: {mean_loss.item():.5f} | "
                              f"{steps_per_sec:.2f} step/s | "
                              f"Elapsed: {time.strftime('%H:%M:%S', time.gmtime(elapsed))} | "
                              f"ETA: {eta_text} | "
                              f"GPU peak: {torch.cuda.max_memory_allocated(device)/1024**3:.2f} GiB")

                if last_step % args.save_every == 0:
                    save_checkpoint(fsdp_model, optimizer, scaler, last_step, cfg, rank)

                if STOP_REQUESTED:
                    log(rank, f"Stop requested at step {last_step}; saving now.")
                    save_checkpoint(fsdp_model, optimizer, scaler, last_step, cfg, rank)
                    break

            dist.barrier()

        # Always persist the exact completed step; never label an interrupted run as 10,000.
        if last_step > start_step and last_step % args.save_every != 0 and not STOP_REQUESTED:
            save_checkpoint(fsdp_model, optimizer, scaler, last_step, cfg, rank)

        if STOP_REQUESTED:
            log(rank, f"Paused at step {last_step}. Re-run the same command to resume.")
        elif last_step >= args.steps:
            log(rank, "Training steps completed; running held-out validation.")
            validation_loss = validate(
                fsdp_model, rank, world_size, device, cfg, local_batch, max_batches=50
            )
            log(rank, f"Validation loss: {validation_loss:.5f}")
            export_ppmd(fsdp_model, cfg, actual, args.steps, start_step, validation_loss, rank)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
