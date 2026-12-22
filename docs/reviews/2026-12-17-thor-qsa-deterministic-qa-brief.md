# Thor deterministic QSA fast path design review

Read only. Do not edit files, contact a server, run workloads, or start other tools or agents. Limit your report to 450 words. Give specific gates that can overturn your recommendation.

Read in order

1. `ax-engine-sglang/ax_engine_sglang/qsa_short_context.py` and `qsa_prefill.py`.
2. `ax-engine-sglang/tests/test_qsa_short_context.py` and `ax-engine-sglang/ax_engine_sglang/ax_qsa.py` (installation).
3. Qwen4 deterministic modes in `benchmarks/sglang/run_qwen4_5090.sh` and `benchmarks/sglang/check_qwen4_mixed.py`.
4. Qwen4 results in `results/thor_nvfp4_hotpath/REPORT.md` and this brief.

Two SM110 Qwen4 day-0 (0.5.24.dev1+gcd1dc28) NVFP4 DFlash2 launches with AX_QSA_SHORT_CONTEXT=1 and deterministic inference both logged fallback to native QSA. This is expected because is_batch_invariant_mode_enabled() is true. On the pinned stack QSA computes score logits then uses FlashInfer 0.7.4 top_k_ragged_transform with deterministic=True, tie_break=SMALL, dsa_graph_safe=True, zero offsets and optional row starts. CUB is disallowed in deterministic mode. The native ragged and filtered kernels emit relative ascending indices and -1 padding for valid lengths <= k=512. The physical table has width 1863 (<2048). K/V content elsewhere, positions and expansion paths still need verification.

Consider an isolated pilot bypassing index scoring in batch-invariant mode only on the exact pinned SM110 stack and only when the existing eligibility checks pass. Does the algebra suffice for all prefill/decode/capture paths? Identify the most serious latent correctness risks and a small on-device test matrix. Recommend when to ship, how to scope any opt-in and what evidence is insufficient. Include how the mixed-greedy selector, independent explicit flags, and deterministic launcher should interact. Keep current defaults safe.

Answer format

- Verdict, with a falsifiable reason.
- Up to four findings ordered by severity, each with a file reference, trigger and minimal test.
- Deployment decision and explicit rejection criteria.
