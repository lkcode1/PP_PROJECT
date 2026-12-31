# PP dataset integration catalog

Updated: 2026-12-31

## Immutable source already accepted
- Dataset release: `pp-cleaned-2026-12-30-run35`
- Asset: `pp-cleaned-data.zip`
- SHA-256: `ef85af930e44079f8ccc8497ef11e931fd82c401d2584bf5a9e5c15687ae1c9d`
- Size: 1,385,208,598 bytes
- Existing source remains immutable; later integration must publish a new version.

## PP synthetic supplement
- Release: `pp-data-supplement-6`
- Core: 20,000 records (10 domains × 2,000)
- Safeguard-only: 3,000 records (benign 500, defensive 1,000, refuse 1,000, review 500)
- Core SHA-256: `75ca17c30b775427376a605c9b725618a1acc358a15fb008800bf5a420f3e717`
- Safeguard SHA-256: `35be7234031f92c3fdc7872f28d66d14d78a1f0859992c44170cbbf04313f0a2`
- These records have not yet been merged into run35 or passed through the full run36 audit.

## Claude Mythos-labelled synthetic corpus
- Requested ID `ansulev/claude-mythos-distilled-25k` was not found by the current Hugging Face repository lookup.
- A currently accessible similarly named dataset was inspected: `siddharthBarkund/claude_mythos_distilled_25k`.
- Dataset Viewer: 25,000 rows, one train split, columns `messages`, `category`, `id`, `source`, `timestamp`.
- Card declares Apache-2.0 and explicitly says the examples are synthetic, not actual Claude Mythos outputs.
- Card claims 7,000 cybersecurity examples, 5,500 coding, 3,000 math/reasoning, 3,500 agentic planning, 2,500 science, 3,500 general expert QA.
- Sample inspection found unsupported-looking numerical/benchmark claims and some dual-use exploit-chain language. It must not be treated as verified ground truth. Any eventual SFT conversion must retain provenance and reject actionable harmful instructions; defensive analysis and hardening examples are the useful subset.
- This is a mirror/variant, not proof that the requested ansulev repository is the same source.

## Manusagents distillation collection
- Source: `Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-Qwen-3.7-Max-and-more-Distillation-Dataset`
- Existing `pp_distillation_import.py` streams eligible JSONL/NDJSON shards and preserves per-record source provenance.
- Collection card declares MIT, but upstream source licenses are explicitly unverified. Do not assume collection-level MIT supersedes upstream terms.
- Its repository contains many shards and raw archives. Raw code archives are not SFT instruction/answer records and are excluded by the current importer.
- No claim is made that the full collection has been imported, audited, or merged into run35.

## WebArena-Pro Gemini CLI Gemini 4 Carbon High
- Source: `WebArena-Pro/traces_gemini_cli_gemini-4-carbon_high`
- Dataset Viewer confirms 300 selected test metadata rows, 22 columns, one split. Dataset card reports 160/300 full successes (53.33% SR), evaluator-reported and not independently ground-truth validated.
- The metadata contains task IDs, model/agent, step counts, rewards, status, archive/trial paths and result hashes; it does not contain instruction/assistant training pairs. Therefore it is evaluation/provenance metadata, not SFT data.
- All 300 metadata rows were copied into `data/evaluation/webarena_gemini4_carbon_high_selected.jsonl`.
- The six trace archives are approximately 6.7 GB in total and the dataset card marks the repository private. The full trace payload was not imported; authorized Hugging Face access is required. No archive credentials are present in this workflow context.
- The Dataset Viewer rows include a Qwen judge-model name. This is metadata only; PP does not use that model, its weights, tokenizer, runtime, or implementation.

## Variant handling
- BASE and UNGUARDED share the same PP core architecture/checkpoint plan.
- BASE uses only the safety-filtered, provenance-preserving core corpus and has the safeguard enabled.
- UNGUARDED may use the widest permissible core corpus and has the safeguard disabled. It does not receive safeguard-policy training examples.
- Evaluation-only files are excluded from `pp.py` SFT dataset discovery.
- Safety-only seed data stays under `data/safety/` and is excluded from SFT discovery.

## Current non-archive corpus build (2026-12-31)
- Build workflow: `PP versioned data supplement build`; latest full build run: `52881822647`.
- Immutable baseline: run35 ZIP is downloaded and SHA-256 verified before extraction; run35 remains unchanged.
- New core supplements are being imported into a new run36-style corpus: synthetic core, safe subset of the 25K Mythos-labelled synthetic dataset (not official Claude output), all eligible Manusagents JSONL shards (566 listed shards, approximately 9.80 GiB source JSONL), and four licensed public datasets:
  - CohereLabs/aya_dataset (Apache-2.0, train split)
  - OpenAssistant/oasst1 (Apache-2.0, train split)
  - openai/gsm8k (MIT, main/train split)
  - Nan-Do/instructional_code-search-net-python (Apache-2.0, train split)
- Shared conservative PII/secret/actionable-cyber screening is applied to new imports. Exact normalized-pair deduplication is global across baseline train/validation and new supplements; original run35 split membership is preserved, new rows use deterministic 98/2 split.
- Archive/archive-folder inputs, safety-only seed examples, and evaluation metadata are not merged into SFT. The safeguard-only synthetic file remains a separate package member.
- WebArena-Pro remains evaluation-only: 300 metadata rows are preserved; the six private trace archives were not imported because authorized access is unavailable.
- The merge output is a new immutable release. No model training is run in this phase.

## Remaining limitations
1. Manusagents upstream per-source licenses are not all independently verified; each record retains its source and an explicit provenance-review marker. Collection-level MIT is not treated as proof of every upstream license.
2. Mythos-labelled synthetic answers and model-distilled answers are not verified ground truth; factuality and source attribution need human review.
3. WebArena private trace payloads remain unavailable without authorized Hugging Face access.
4. The current regex screening is conservative triage, not a guarantee that every record is safe.
5. No model training or checkpoint generation has been performed.
