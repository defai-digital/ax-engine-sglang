**Verdict: run one bounded experiment, but don't offer a flag yet.** Smaller N tiles can turn the 121 two-CTA calls (48 on Tendem) into 8–16 CTAs. These small-M calls are limited by weight bandwidth, so more CTAs reading weights should help. Changing tiles keeps K=64 and the serial K loop, but bit equality is still not guaranteed. On SM110, Triton may lower `tl.dot` to a different MMA instruction depending on BLOCK_M and num_warps (tcgen05 at M≥64/128, mma.sync below that), and each instruction rounds inside a K=64 step in its own way. Expect BLOCK_M=128 or 64 with BLOCK_N of 32 or 64 to have the best chance of staying exact. Treat BLOCK_M below 64 as likely to break it.

**Experiment**
1. Record every two-CTA call with its (M,N,K), strides and kernel time from the profiles you already have. That sum caps any saving.
2. On one SM110 device, sweep BLOCK_M∈{128,64}, BLOCK_N∈{128,64,32}, warps∈{4,8}, with K=64 and group 8 unchanged. Check the PTX for the MMA instruction before comparing bytes.
3. Numerical check: compare `out.view(torch.int16)` against upstream for every exercised M. That means every decode, verify and tree row count, all 17 prefill graph sizes, and samples up to the chunk limit. Use real dumped activations and weights, plus inputs with a wide range, subnormals, −0, Inf and NaN. Cover transposed weights, row slices and storage offsets. Run it on both Thor Triton builds.
4. Graph check: compare eager, captured and replayed output, including padded rows with garbage in the padding. Compile all variants before capture.
5. Traffic check: smaller BLOCK_M re-reads weights for each M tile, so restrict new configs to small M. Measure DRAM bytes and L2 hits with Nsight Compute, rotating weights past L2.
6. End to end: run paired cold starts with the 88-question normal-EOS refill protocol at C1, C4 and C8, plus the 192 multilingual questions. Require every token to match the target-only server.

**Integration**
Add a new opt-in module behind something like `AX_BI_MM_TILES=1`. Wrap `batch_invariant_ops._matmul_persistent_triton` so that only exact table entries set a ContextVar: SM110, BF16, no bias, and a pinned (N,K) plus stride pattern. A wrapped `_matmul_persistent_configs` returns the override only while that ContextVar is set. This leaves upstream code in charge of grid and launch. Install it inside `compat.installation()`.

**Blockers**
1. **Version pinning is bypassed.** The Qwen4 launcher sets `AX_ALLOW_UNTESTED_SGLANG=1` (`run_qwen4_5090.sh:235`), which skips the generic check in `compat.check_sglang`. Qwen4 runs `QWEN4_DAY0_SGLANG` while Tendem runs 1.0.0. The feature needs its own pin: the exact SGLang version, the Triton version, and a source hash of `_matmul_persistent_triton` and `matmul_kernel_persistent` (as `rebuild_function` does).
2. **Scope and conflicting settings.** Validate the flag in `config.py` the same way `AX_DFLASH_MIXED_GREEDY` is checked (line 262) and in `doctor.py`. Require `--enable-deterministic-inference`, `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0` (`run_tendem_thor.sh:68`), TP1 and SM110. Decide whether the draft worker gets the tiles. The patch is global, unlike the target-only check in `ax_qwen4_stable_hc.load`.
3. **The parity claims rest on byte equality.** The target-only reference runs with `benchmark-no-plugins` (`run_qwen4_5090.sh:207/220`). Without exact equality, REPORT's "all 3,520 responses matched" and Tendem's 704 matches no longer hold. The patch also has to be installed before `ModelRunner.maybe_enable_batch_invariant_mode` and before graph capture.

**Stopping condition**
Stop at the first of these:
- No config is bit-exact on every M, stride and real input on both builds.
- The micro-benchmark saves less than about 1.5 ms per 45 ms C1 interval (3%), or less than 0.5 ms on Tendem C8.
- The end-to-end refill gain stays within cold-start spread (about 1%) after two paired starts.
- Any token mismatch appears.
