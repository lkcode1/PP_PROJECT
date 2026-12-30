# PP SMALL 700M — Kaggle 2×T4 FSDP training

This is a separate trainer. It does not replace or rewrite the existing `pp.py`
pipeline. It uses the existing audited dataset and SMALL architecture, and
shards model parameters, gradients, and AdamW optimizer state across the two
Kaggle T4 GPUs with PyTorch FSDP FULL_SHARD.

## Important batch-size meaning

`--batch-size 2` is the GLOBAL batch across both GPUs:
- GPU 0 processes 1 sample per optimizer step.
- GPU 1 processes 1 sample per optimizer step.
- Effective global batch = 2.

The two 14.56-GiB GPUs do not become one 29-GiB memory pool. FSDP shards
model/gradient/optimizer state and all-gathers transformer blocks as needed.

## Kaggle setup

Use a Kaggle Notebook with **GPU T4 x2** enabled. Clone the project branch:

```bash
git clone --branch kaggle-small-fsdp-training https://github.com/lkcode1/PP_PROJECT.git
cd PP_PROJECT
pip install -r requirements.txt
```

If the audited balanced files are not present in the Kaggle working copy, first
restore the project's existing dataset/audit artifacts using the normal PP
dataset workflow. Do not delete or overwrite the original dataset sources.

Check that two GPUs are visible:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count()); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```

Run the 10,000-step SMALL training:

```bash
torchrun --standalone --nproc_per_node=2 pp_train_kaggle_fsdp.py --steps 10000 --batch-size 2 --lr 3e-4 --save-every 100
```

The first run starts from step 0. Later runs automatically resume from
`artifacts/models/PP_SMALL_fsdp_checkpoint.pt`. To intentionally start fresh,
pass `--no-resume`; do not do that if you want to continue a run.

## Checkpoint and interruption behavior

- A full model + AdamW + GradScaler checkpoint is saved every 100 completed steps.
- SIGINT/SIGTERM requests a checkpoint at the next safe training-step boundary.
- Checkpoint writes use a temporary file followed by atomic replacement.
- To resume, rerun the exact same torchrun command.
- A hard runtime kill or power loss can still interrupt a checkpoint write; the
  periodic checkpoint limits the amount of lost work to at most one save interval.
- Kaggle's ephemeral storage can disappear when a session is reset. Copy the
  checkpoint to persistent storage (for example, Kaggle Dataset or Google Drive)
  between sessions. The script itself does not upload files to external storage.

## Outputs

After all 10,000 steps and held-out validation complete:
- `artifacts/models/PP_SMALL.ppmd`
- `artifacts/models/PP_SMALL_fsdp_checkpoint.pt`
- `artifacts/reports/TRAIN_SMALL_REPORT.json`

The checkpoint is retained after export so training can be resumed. Validation
loss is not proof of factual accuracy or generalization.

## Current verification status

The separate two-process NCCL/DDP smoke test passed on Kaggle's two Tesla T4
GPUs. That verifies basic distributed collectives only. It does **not** verify
that this FSDP trainer completes a 700M optimizer step or the full 10,000-step
run. The first execution must be treated as an integration/memory test; inspect
the first-step logs and GPU memory before allowing a long run.
