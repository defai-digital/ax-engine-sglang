## Verdict

No demonstrated implementation bug in the mixed-greedy path. The wrapper preserves sampled rows and RNG state because it calls the original selector first, then recomputes only greedy rows from the same processed logits with `torch.argmax`. Startup gates, homogeneous fast paths, cutoff pass-through and tie rule look right. What's blocking isn't the code but the proof: the connection test doesn't require concurrency, and the device test doesn't require the native path to fail.

## Findings

1. **Connection overlap isn't required** — [check_stream_reuse.py](../../benchmarks/sglang/check_stream_reuse.py#L177). Trigger: peers serialize or never fill slots, yet `before_survivor_ended` still passes. Consequence: `drop`/`short` waves can go green without testing turnover under load. Fix: fail unless `at_barrier` shows `num_running_reqs == slots` and `idle` returns empty.

2. **Negative control can silently vanish** — [gpu_dflash_mixed.py](../../ax-engine-sglang/tests/gpu_dflash_mixed.py#L133). Trigger: SGLang changes top-k tie order or the fixture stops tying; the first fixture already matched natively. Consequence: `native_greedy_differences` is only recorded, so a future green run proves nothing. Fix: assert it's > 0 on mixed high-tie shapes (bs 4/8, width 4/8, k=20, no cutoff).

3. **Selector timing reuses mutable buffers** — [gpu_dflash_mixed.py](../../ax-engine-sglang/tests/gpu_dflash_mixed.py#L65). Trigger: `graph_times` replays native and wrapped graphs on the same `kwargs`, while `check` clones because native acceptance reuses working buffers. Consequence: the 38–332 µs delta may be biased by leftover state. Fix: capture/replay with separate cloned inputs per method, then re-quote the median.

4. **Validation happens after RNG is consumed** — [ax_dflash_mixed.py](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_mixed.py#L28). Trigger: mixed batch with width outside 4/8 or unexpected selector tensors. Consequence: request fails after draws are consumed where native would've succeeded. Fix: move `bs`/`width`/logit-shape checks before `original()`; keep dtype checks after.

5. **Mixed HTTP gate doesn't pin width/backend** — [check_qwen4_mixed.py](../../benchmarks/sglang/check_qwen4_mixed.py#L112). Trigger: run on width 6 or a different draft backend. Consequence: pass/fail isn't comparable to the report's width-4 Triton result. Fix: require `speculative_num_draft_tokens` in 4/8 and record draft attention in `server`.

## Checked OK

Cutoff is passed by identity to `AcceptGreedy`; homogeneous batches return untouched; `resolve_greedy_mask` matches upstream's greedy test; Philox state plus subsequent draws are verified; wrapper does shape/dtype checks only, so there's no device sync.

## Uncertainty

Cold HTTP and installed-wheel validation are still ongoing. Later batch membership can still shift greedy outputs, and sampled-sequence determinism was never promised. No NaN-logit row locks the `torch.argmax` vs JIT choice, and I didn't read upstream `AcceptGreedy`/`SelectMixedAccept` internals.

Blocking: 1–2. Optional: 3–5.
