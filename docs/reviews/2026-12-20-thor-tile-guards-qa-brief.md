# Thor BF16 tile implementation and prefill preflight

Read-only review. Please use only the checkout. No edits, network, device access, benchmark execution or other agents. Check the untracked files as well as the tracked diff. Focus on release blockers.

## Read in order

1. `docs/reviews/2026-12-20-thor-invariant-gemm-qa-brief.md` and the decision under `docs/decisions/2026-12-17-thor-nvfp4.md`.
2. `ax-engine-sglang/ax_engine_sglang/ax_thor_bf16.py`, `plugin.py`, `compat.py`, `config.py` and the Thor BF16, prefill alignment and deterministic sections of `defaults.py`, `doctor.py`.
3. `benchmarks/sglang/run_qwen4_5090.sh`, `ax-engine-sglang/tests/test_thor_bf16.py` and the new Thor tests in `test_defaults.py`.

## Evidence and questions

The prototype changed only M/N tiles and warps on the installed persistent BF16 kernel. All 640 swept Qwen4 row counts and products matched the existing kernel by bits across eager and CUDA graph runs. Two live parallel checks covered 106,158 calls with no mismatched BF16 words. A reversed-order microbenchmark was faster for each selected shape tested. The production flag still needs cold starts, confirmation against whole answers, and latency/throughput testing. The pinned SGLang worker checks explicit positive chunks below the deterministic FlashInfer split (default 4096) only after loading, witnessed on four starts.

Which configuration, import timing, transaction, graph, output parity or performance risks would block an opt-in release? What change or device experiment would resolve each? Should an independent Tendem 1.0.0 policy, if proven, share the mechanism? Do not infer end-to-end gains from the prototype.

## Answer format

At most 350 words. Give a verdict, up to three ranked findings with file/function and a specific test or fix, then one residual uncertainty. Separate observed issues from hypotheses.
