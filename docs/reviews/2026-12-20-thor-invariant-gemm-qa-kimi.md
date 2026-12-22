## Verdict

**Promising enough for an isolated device sweep, especially Qwen4; not yet justified as a serving option.** Qwen4’s BF16 GEMMs occupy 28.54 ms of the roughly 45 ms target interval, and 121 two-CTA launches leave most of the 20 SMs idle. Smaller tiles could improve occupancy. Tendem’s 7.72 ms offers less headroom. Smaller tiles can also duplicate weight/activation traffic and increase launch work, so device and end-to-end measurements must decide.

## Proposed experiment

Sweep only `BLOCK_M,BLOCK_N ∈ {16,32,64,128}` and `num_warps ∈ {2,4,8}`, retaining K=64, group=8, stages=3 and no split-K. Include upstream 128×128/8-warp controls, interleaved and reversed in execution order. Tune each captured shape independently using actual model tensors; record kernel time, CTA count, occupancy, DRAM/L2 bytes and total time across the 375 Qwen4 and relevant Tendem calls.

Reject any candidate unless its output bytes exactly match upstream for every exercised row count, including padded rows, varying/input-offset strides, actual bias/`out_dtype` combinations and real model inputs. Then verify repeated capture and replay, prefill/decode transitions, slot reuse and normal-EOS token IDs against the unchanged deterministic server. Measure Qwen4 C1 width-four target intervals plus C4/C8 traffic, and Tendem C8 with 17 prefill graphs; use paired cold starts, HTTP throughput, TTFT and traffic composition.

## Integration and blockers

1. **Numerical equality is empirical.** Keeping the serial K loop in `_matmul_persistent_triton` preserves the intended accumulation structure, but changing tiles/warps can change `tl.dot` lowering in `matmul_kernel_persistent`. Reject a candidate on its first differing byte; tolerance-based comparisons are insufficient.

2. **The configuration must be frozen before graph capture.** `_matmul_persistent_configs()` returns a fresh dictionary immediately before grid calculation, so mutating a shared defaults dictionary will not work. Use a version-checked replacement built with `compat.rebuild_function`, inserting a pure per-shape lookup after configuration creation and before grid computation; install it with `patch_attribute` during `plugin.register()`. Unknown shapes must retain native values. Runtime autotuning or switching after capture is a blocker.

3. **Existing generic guards are too broad.** Scope eligibility through `defaults._single_thor`, `_deterministic_requested`, and the exact Qwen4 or `_thor_tree_pair` model/drafter checks. Require the two exact installed SGLang revisions independently of `AX_ALLOW_UNTESTED_SGLANG=1`, currently set by `run_qwen4_5090.sh:235`. The opt-in must be explicitly accepted and inherited by workers in `run_qwen4_5090.sh:49-76` and `run_tendem_thor.sh:26-30,68-88`, defaulting off elsewhere.

**Stopping condition:** stop if no exact, replay-stable candidate produces a reproducible target-interval improvement above 2% and positive normal-EOS HTTP gains across three paired cold starts, without materially increased memory traffic or regressions at the other tested concurrency.
