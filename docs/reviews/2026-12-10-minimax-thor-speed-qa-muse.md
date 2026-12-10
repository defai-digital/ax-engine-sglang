## 1. Speed hypotheses

**H1 — NVFP4 MoE backend: Marlin vs CUTLASS (upstream flag).**
Stock and AX use FlashInfer CUTLASS FP4 MoE, while vLLM uses the Marlin NVFP4 path, and both run eager ([REPORT.md](/Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_nvfp4/REPORT.md:61)). Yet vLLM leads C1 by 2.6x (16.74 vs 6.44) ([REPORT.md](/Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_nvfp4/REPORT.md:109)). Every M2 layer is sparse MoE, so decode at B=1–4 is dominated by small-batch weight-only GEMM. Test: relaunch SGLang with its existing Marlin NVFP4 MoE selection on the same checkpoint, PP2 lane, and [frozen workload](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/bench_minimax_thor.py:104) (C1,C4,C4,C1, 64 tokens). Expect C1 to rise substantially toward 16.7 with Marlin confirmed active in logs. Falsified if Marlin is unavailable on Thor and falls back to CUTLASS, or if confirmed Marlin gains <10% at C1. No AX code change unless SGLang lacks Thor Marlin support, which would make an AX backport a product change.

**H2 — Decode CUDA graph replay (upstream flag).**
SGLang ran with graphs off as a controlled baseline ([REPORT.md](/Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_nvfp4/REPORT.md:12)). C1 wall is ~9.9s per request with only ~0.5s TTFT, so decode kernel-launch and Python overhead dominate. Test: enable SGLang decode graphs with suitable batch sizes, verify replay (not eager fallback), and rerun the same A/B. Expect C1 gains >30% with C1 digests still 16/16. Falsified if M2 fails to capture and stays eager, or if confirmed replay gains <10%. Upstream flag only.

**H3 — PP overlap (upstream flag, C4 only).**
PP2 runs over one 10GbE NCCL-socket lane ([REPORT.md](/Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_nvfp4/REPORT.md:53)), and the [PP loop](/tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py:145) sync-recvs proxies and barriers each microbatch. C1 cannot overlap (one request, pipeline bubble), but C4 trails by only 12% (38.04 vs 33.92), so overlap can target C4. Test: enable native async-batch-depth and skip-pure-chunked-output options, then measure C4 pooled tok/s and TTFT. Expect C4 to reach ~38 without losing SGLang's TTFT edge on long prompts (1051 vs 2066ms). Falsified if confirmed overlap leaves C4 flat. Upstream flag only.

The QK-norm fusion below is a 1–3% decode micro-opt, not a 2.6x closer.

## 2. Fusion risks and test gaps

The [fusion](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_qknorm.py:1) wraps [MiniMaxM2QKRMSNorm._forward_naive](/tmp/ax-minimax-win-20261210/source/models/minimax_m2.py:461), which copies two strided views contiguous, then runs [sumsq](/tmp/ax-minimax-win-20261210/source/models/minimax_m2.py:203) and [apply](/tmp/ax-minimax-win-20261210/source/models/minimax_m2.py:242) kernels. TP1 skips the all-reduce, so a single kernel reading strides directly is sound. Wiring via [plugin.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/plugin.py:124) and [compat.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/compat.py:17) is narrow, gated by `AX_MINIMAX_QKNORM` (default off), and reversible.

Risks:

- `enable_fp_fusion=False` differs from native Triton defaults and may change `sum(x*x)` accumulation via FMA contraction, causing 1-ulp diffs and rare bf16 flips. Match the native setting or prove exactness.
- Implicit f32-to-bf16 cast on `tl.store` vs native explicit `.to(dtype)`, plus `other=0` vs `0.0`, need exact-match proof. Prefer explicit cast.
- Dtype gate requires all-bf16, but [RMSNormTP creates fp32 weights](/tmp/ax-minimax-win-20261210/source/models/minimax_m2.py:313). If production weights are fp32, the fusion never fires. Log eligibility on Thor and support fp32 weights like native.
- Hard-coded Q=6144, K=1024, rows≤8 covers only M2.7 decode. Prefill (B up to ~426) safely falls back, so no TTFT gain. Confirm fallback is exact for B=0, 9, 512, contiguous inputs, fp32 weights, TP>1, and CPU.

The [tests](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_minimax_qknorm.py:68) cover exact eager and graph match for rows 1,2,4,8 with strided splits, plus input preservation and dispatch. Missing: contiguous-input exactness, GPU fallback via `_wrap` for B=9/512, fp32-weight fallback, real-config eps, and install-wiring coverage. PP invariants hold because outputs are fresh contiguous like naive (not in-place), with no collectives or cross-stage state.

## 3. Ship criteria

Ship as opt-in only when: (a) Thor exact-match tests pass including added contiguous and fallback cases; (b) CPU dispatch and wiring tests pass; (c) matched PP2 A/Bs show consistent pooled tok/s gains beyond boot-order variance (REPORT.md shows up to 7% across orders) with no TTFT regression; (d) C1 digests match 16/16 and C4 stays within stock self-repeatability (2–3/8); (e) fusion firing is confirmed by counters or profiling.

Still unproven: full answers (64-token prefixes are not quality), sampled decoding, other prompts or concurrencies, other checkpoints or GPUs, and full-model PP2 graph replay. Default-on needs that broader evidence.
