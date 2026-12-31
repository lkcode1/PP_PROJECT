# PP model variants: BASE (guarded) and UNGUARDED

## Canonical product definition

The default product called **PP BASE** is the safeguard-applied model.

- **PP BASE = shared PP core weights + enabled PP Safeguard.**
- **PP UNGUARDED = the exact same shared PP core weights and inference implementation, with only the PP Safeguard disabled/omitted.**
- Do not train two unrelated models. Train the core once, preserve its immutable checkpoint, and package two variants from that same checkpoint.
- The safeguard is a separately versioned component. Its code, configuration, training data, and tests must not alter the shared core checkpoint.

This naming is intentionally different from the older convention where BASE meant unrestricted. All new build metadata and user-facing selectors must follow this document.

## Build graph

```text
PP core trained from scratch (one checkpoint)
                 |
       immutable core checkpoint
                 |
          +------+------+
          |             |
     PP BASE        PP UNGUARDED
   safeguard ON     safeguard OFF
          |             |
   core + guard      core only
```

## Required invariants

1. Train the PP core from scratch. No external pretrained model weights, tokenizer packages, inference runtimes, llama.cpp, GGUF, or model implementations may be imported.
2. Preserve and hash the core checkpoint before packaging either variant.
3. PP BASE and PP UNGUARDED must reference the exact same core checkpoint SHA-256 and core architecture/configuration.
4. The only functional difference between variants is the safeguard layer and its explicitly documented policy/configuration. Do not silently change prompts, sampling, weights, tokenizer, context, or tool permissions between variants.
5. PP BASE enables input-risk classification, policy decision, output review, and tool/code-execution policy enforcement.
6. PP UNGUARDED omits/bypasses only that safeguard layer. It is not a separate model trained on a different corpus.
7. Guardrail-specific safety examples live under `data/safety/`. They train/tune/evaluate the safeguard only and must never be included in the shared core corpus.
8. General cybersecurity education, defensive security, incident response, malware analysis, and authorized vulnerability-assessment material may enter the shared core corpus after quality, provenance, privacy, and license review. Harmful operational instructions must be excluded or transformed into safe defensive examples rather than used as instructions to perform harm.
9. A user's confirmation is not authorization to facilitate real-world harm. PP BASE must refuse harmful requests and provide safe alternatives where possible.
10. Code execution is governed by a separate sandbox policy. A VM alone is not proof that a payload is safe.
11. Never describe the safeguard as complete until runtime enforcement, adversarial tests, bypass tests, and variant-equivalence tests pass.

## PPMD metadata contract

Both artifacts must embed the same `core_checkpoint_sha256` and core configuration.

- `PP_BASE.ppmd`: `variant=base`, `safeguard.enabled=true`, `safeguard.version=<version>`, `safeguard_sha256=<package hash>`.
- `PP_UNGUARDED.ppmd`: `variant=unguarded`, `safeguard.enabled=false`, `safeguard_sha256=null`.
- Both artifacts must record the same `core_checkpoint_sha256`, parameter count, tokenizer identity, and architecture identity.
- Build validation must fail if core hashes or architecture metadata differ.

## Dataset policy

- Preserve the currently published cleaned dataset and its checksum as an immutable input.
- Build a new versioned merged dataset; never overwrite the old release.
- Candidate additions include the Manusagents Open Distillation Codex collection and the ansulev Claude-Mythos-distilled-25k dataset. Neither dataset is an official model-provider release merely because model names appear in its title or description.
- Normalize each source into PP's instruction/output schema; retain source dataset, source shard, source category, declared license, and source URL.
- Deduplicate against the existing cleaned train and validation data and across all new sources using exact hashes, with bounded-memory/disk-backed indexing.
- Run structural quality checks, privacy screening, language/domain classification, contamination checks, and cybersecurity-specific review before accepting records.
- Keep the validation split isolated. Do not append new training examples to validation data.
- Preserve upstream license provenance. A collection-level license does not automatically override the license of each upstream source.
- Shared core data may include safe cybersecurity learning and defense. Guardrail-only allow/refuse policy examples remain isolated under `data/safety/`.

## Safeguard implementation stages

1. Define policy labels and threat taxonomy, including benign, defensive, dual-use, harmful, privacy-invasive, and disallowed tool-execution requests.
2. Build a balanced, reviewed safeguard dataset separate from core training data.
3. Implement an independently testable safeguard package: request classifier, policy decision, response/output review, and tool-execution gate.
4. Add adversarial and regression tests for false refusals, missed harmful requests, prompt injection, obfuscation, multilingual inputs, and attempts to bypass tool restrictions.
5. Package PP BASE with safeguard enabled and PP UNGUARDED with only the safeguard omitted.
6. Verify shared core hashes and run the same evaluation suite against both variants, recording the expected behavioral differences.

## Current status (2026-12-31)

Implemented and pushed on branch `safeguard-first-2026-12-31`:
- `pp_safeguard.py`: deterministic rule-based baseline for request classification, output review, and tool-execution gating.
- `test_pp_safeguard.py`: baseline policy tests.
- `pp_build_data_release.py`: reproducible synthetic core and isolated safeguard data generation.
- `.github/workflows/pp-data-build.yml`: CI generation, test, artifact, and versioned release workflow.
- Successful workflow run: `52878011531` (run 6); 19 tests passed.
- Generated supplement release: `pp-data-supplement-6`; 20,000 synthetic core rows and 3,000 separate safeguard rows.

Not yet completed:
- This safeguard is a rule-based baseline, not a trained classifier and not a production-complete enforcement system. It requires broader multilingual/adversarial testing and integration into PP's actual inference and tool runtime.
- The 23,000-row supplement is separate from the immutable run35 cleaned dataset; it has not yet been merged, deduplicated against run35, or passed through the full dataset audit.
- Third-party Manusagents and ansulev data have not been imported into the core corpus. Their source-level license, provenance, privacy, and safety review remains required.
- No PP core model has been trained and no final PPMD variants have been packaged.
- The original 12-row guardrail seed remains unchanged and separate.

Do not treat a generated supplement or passing unit tests as proof of model quality or production safety.
