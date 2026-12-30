# PP model variants: BASE and GUARDED

## Canonical definition

- **PP BASE = PP UNRESTRICTED.** This is the original independently trained PP model with no PP safeguard layer attached.
- **PP GUARDED = PP BASE + SAFEGUARD.** GUARDED reuses the exact BASE weights and adds a separately versioned safeguard package.

The model is trained once. The safeguard must not silently change the base parameter count or replace the base weights.

## Build graph

```text
PP BASE training (from scratch)
          |
          +--> PP_UNRESTRICTED.ppmd
          |
          +--> BASE weights + safeguard package --> PP_GUARDED.ppmd
```

## Required invariants

1. Preserve the original BASE checkpoint and hash before building GUARDED.
2. GUARDED must reference the BASE checkpoint hash and the safeguard package version/hash.
3. The safeguard is an independently testable layer: input-risk classification, response/output review, and code-execution policy.
4. Guardrail training examples live under `data/safety/` and MUST NOT be mixed into BASE pretraining/SFT data. The BASE data discovery code explicitly excludes this directory.
5. GUARDed should refuse clearly harmful requests immediately, without a confirmation prompt. It should still support benign programming, defensive security, malware analysis, incident response, and authorized vulnerability assessment.
6. The safeguard must not treat a user's "yes" as authorization to facilitate real-world harm. It should provide a safe alternative where possible.
7. Any code execution is subject to a separate sandbox policy. A VM is not, by itself, proof that a payload is safe.

## PPMD metadata contract (planned)

Both files retain the same base architecture and base-weight identity.

- `PP_UNRESTRICTED.ppmd`: `variant=unrestricted`, `base_model=true`, `safeguard.enabled=false`.
- `PP_GUARDED.ppmd`: `variant=guarded`, `base_model=false`, `base_weights_sha256=<BASE hash>`, `safeguard.enabled=true`, `safeguard.version=<version>`, `safeguard_sha256=<package hash>`.

The GUARDED artifact is not considered complete until metadata, safeguard files, behavioral tests, and hashes all agree.

## Current implementation status

This document defines the target architecture. It does not claim that the safeguard runtime, its training pipeline, or either final PPMD artifact has been completed. Those components require implementation and tests before release.
