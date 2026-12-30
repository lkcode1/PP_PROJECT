# PP model variants: BASE and GUARDED

## Canonical definition

- **PP BASE = PP UNRESTRICTED.** This is the original independently trained PP model with no PP safeguard layer attached.
- **PP GUARDED = PP BASE + SAFEGUARD.** GUARDED reuses the exact BASE weights and adds a separately versioned safeguard package.

The shared BASE model is trained once. Public training text is eligible regardless of whether Qwen- or Llama-family systems also used the same public dataset. This does NOT permit importing or depending on their pretrained weights, tokenizers, model architectures as packaged implementations, inference runtimes, llama.cpp, or GGUF. PP must train its own model and maintain its own implementation.

Safety-data split:
- `PP_UNRESTRICTED.ppmd`: no safeguard-specific refusal/safety seed training. Do not include `data/safety/` in its training data.
- `PP_GUARDED.ppmd`: the same BASE weights plus the separately trained/implemented safeguard. `data/safety/` is reserved for this guarded path only.
- Ordinary cybersecurity education, defensive security, malware analysis, and safe programming datasets are not automatically classified as safeguard seeds; they can be included in the common BASE corpus after quality and provenance checks.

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
4. Guardrail-specific safety examples live under `data/safety/` and MUST NOT be mixed into BASE/UNRESTRICTED training. They are used only to train, tune, and test the GUARDED safeguard. The BASE data discovery code explicitly excludes this directory. General public cybersecurity, malware-analysis, and defensive-security learning data remains eligible for BASE when its provenance/license and content pass the normal data review.
5. GUARDed should refuse clearly harmful requests immediately, without a confirmation prompt. It should still support benign programming, defensive security, malware analysis, incident response, and authorized vulnerability assessment.
6. The safeguard must not treat a user's "yes" as authorization to facilitate real-world harm. It should provide a safe alternative where possible.
7. Any code execution is subject to a separate sandbox policy. A VM is not, by itself, proof that a payload is safe.

## PPMD metadata contract (planned)

Both files retain the same base architecture and base-weight identity.

- `PP_UNRESTRICTED.ppmd`: `variant=unrestricted`, `base_model=true`, `safeguard.enabled=false`.
- `PP_GUARDED.ppmd`: `variant=guarded`, `base_model=false`, `base_weights_sha256=<BASE hash>`, `safeguard.enabled=true`, `safeguard.version=<version>`, `safeguard_sha256=<package hash>`.

The GUARDED artifact is not considered complete until metadata, safeguard files, behavioral tests, and hashes all agree.

## Data-source independence rule

The source/model distinction is explicit: data that another model family may have trained on is not itself that model. PP may learn from eligible public text datasets, including datasets also used by Qwen/Llama systems. PP must not download, import, link, or execute those model weights or their runtime/toolchain. Source lineage and upstream licenses must still be recorded and reviewed; this rule is not a blanket license grant.

## Current implementation status

This document defines the target architecture. It does not claim that the safeguard runtime, its training pipeline, or either final PPMD artifact has been completed. Those components require implementation and tests before release.
