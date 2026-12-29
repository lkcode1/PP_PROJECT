# PP_PROJECT

PP is an independently initialized and trained model project. The training pipeline does not load Qwen, Llama, llama.cpp, GGUF-derived weights, or any external pretrained model.

## Fixed model tiers

The architecture definitions are fixed and checked against the parameter-count formula with a maximum 0.1% tolerance. Training also checks the instantiated PyTorch parameter count before the first optimizer step.

| Tier | Target parameters |
|---|---:|
| SMALL | 700M |
| MEDIUM | 1.5B |
| BIG | 3B |
| ULTRA | 7B |
| MAX | 10B |
| TITAN | 15B |
| APEX | 20B |
| FRONTIER | 23B |
| OMNI | 27B |
| SUPREME | 30B |

The pipeline never shrinks a tier to fit available hardware. A model is stopped with an explicit error if its required memory is unavailable.

## GitHub Actions

Open **Actions → PP Data Audit and Native Training → Run workflow**.

- `audit`: imports the configured Release dataset, checks and filters records, then writes training/validation files and a data audit report.
- `train`: performs the same data audit, then trains the selected tier.
- `all`: audits the data and trains all ten tiers sequentially.

For `train` and `all`, the runner must have a working NVIDIA CUDA GPU. Standard GitHub-hosted `ubuntu-latest` runners do not provide a CUDA GPU; the workflow now checks this before downloading the large dataset and stops clearly. Actual training is routed to a self-hosted runner carrying all labels `self-hosted`, `linux`, `x64`, and `gpu`; it must have a working NVIDIA CUDA driver. Without such a runner, the job remains queued. The preflight then verifies CUDA before downloading the dataset.

The default data source is the `pp-output.zip` asset in Release tag `1.0-output`. The workflow verifies its SHA-256 before extraction. The original Release asset is not modified.

## Output

- Cleaned train/validation data: `artifacts/processed/`
- Model checkpoints and PPMD files: `artifacts/models/`
- Audit and training reports: `artifacts/reports/`
- Model export: `.ppmd` (PPMD2 container with JSON metadata and safetensors payload)

## Current limitations

- The current trainer uses one CUDA device; multi-GPU sharding (FSDP/ZeRO) is not implemented.
- Byte-level UTF-8 tokenization is an initial functional tokenizer, not a mature multilingual subword tokenizer.
- A passing architecture audit proves configured parameter counts, not model quality or successful training.
- Training success must be established from an actual GPU run, checkpoint, validation report, and PPMD hash.
- Validation loss alone does not establish factual accuracy or generalization.
