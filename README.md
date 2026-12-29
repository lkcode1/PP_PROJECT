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

- `audit`: imports the configured Release dataset, performs exact disk-backed SHA-256 deduplication, normalizes/infer domains, checks answer repetition and domain balance, then writes training/validation files and a data audit report. The run fails if the structural data-quality gate does not pass.
- `train`: performs the same data audit, then trains the selected tier.
- `all`: audits the data and trains all ten tiers sequentially. Training is blocked unless the audit quality gate passes.

For `train` and `all`, the runner must have a working NVIDIA CUDA GPU. Standard GitHub-hosted `ubuntu-latest` runners do not provide a CUDA GPU; the workflow now checks this before downloading the large dataset and stops clearly. Actual training is routed to a self-hosted runner carrying all labels `self-hosted`, `linux`, `x64`, and `gpu`; it must have a working NVIDIA CUDA driver. Without such a runner, the job remains queued. The preflight then verifies CUDA before downloading the dataset.

The default data source is the `pp-output.zip` asset in Release tag `1.0-output`. The workflow verifies its SHA-256 before extraction. The original Release asset is not modified.

## Data quality safeguards (PP-TRAIN-2.4)

- Deduplication uses an exact SQLite SHA-256 unique index, not a Bloom filter; this removes Bloom false positives. The database is temporary and removed after the audit.
- Domain labels are normalized and can be inferred from prompt text when labels are missing or incorrect.
- The audit checks minimum dataset size, domain coverage, maximum domain concentration, and repeated-answer rate in a bounded sample.
- The current gate requires at least 1,000 accepted records, at least six domains with 100 records each, no single domain above 70%, and no more than 10% repeated answers in the sample.
- These are structural checks, not proof of factual correctness. Passing them does not certify that answers are true or that the model will generalize.
- If the gate fails, the audit exits unsuccessfully and training is blocked. The report is still uploaded by the workflow for inspection.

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
