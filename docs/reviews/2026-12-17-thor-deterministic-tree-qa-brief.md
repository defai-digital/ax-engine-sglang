# SGLang deterministic tree startup and repeatability on SM110

Read only the working tree. Do not edit files, call the network,
contact a device, run inference or invoke other reviewers. Ignore
unrelated changes. Reply in Traditional Chinese.

## Reading order

1. Read the repeatability decisions in
   `docs/decisions/2026-12-17-thor-nvfp4.md` and inspect
   `docs/reports/data/2026-12-17-thor-nvfp4/split-positions.json`.
2. In `ax-engine-sglang/ax_engine_sglang/defaults.py`, read
   `tree_attention_candidate`, `_plan_btree_nodes`, `resolve_attention`,
   `resolve` and `install`. Check the early validation constraints
   in `config.py` and the preflight in `doctor.py`.
3. Inspect `benchmarks/sglang/run_tendem_thor.sh`, `bench_tendem.py`,
   `bench_tree_core.py`, `ax-engine-sglang/tests/test_tendem.py` and
   `test_bench_tendem.py`.

## Device evidence and design choices

We confirmed in the installed SGLang 1.0.0 source that graph
configuration runs before deterministic inference. Attention
compatibility follows it. With no explicit attention backend, the
deterministic step chooses FlashInfer on SM100 or SM120 for this
model and falls through to FA3 on SM110. The current tree attention
hook runs later. An explicit Triton backend works. We have queued
cold starts without the explicit backend and without the DeepGEMM
override to test these separately.

On the 24-prompt screen, a fixed 16- or 32-node tree with deterministic
inference changed exactly the same three fixed-group responses at
C8, all at boundaries predicted by 512-token prefill chunking.
Increasing the limit to 1024 restored all 24 stream and all 24
fixed-group matches. Disabling chunking also gave 24/24 in each mode. Larger tests on 72 prompts, long
prefills, target-only runs and state checks are in progress.

Consider resolving the existing automatic SM110 Triton choice early
for deterministic trees and suppressing the automatic varying node
table only there. The regular path and all explicit overrides should
keep working. Consider an explicit launcher option with deterministic
inference, fixed nodes and unchunked prefill. The new benchmark checks
a supplied token-ID receipt or uses the first timed pass as a reference.

## Answer format

In 350 words or fewer, prioritize a minimal safe fix, concrete failure
modes, validation and fallback. Distinguish the plugin default from
the launcher experiment. Review the benchmark for false passes,
mismatched prompt groups and any regression to current callers.
Give file and line references and separate observations from hypotheses.
