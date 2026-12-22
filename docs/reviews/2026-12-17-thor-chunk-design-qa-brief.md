# Thor deterministic tree prefill design

Read-only review. Do not edit files, execute code, contact devices or
services or delegate. Reply in Traditional Chinese. The proposed
diagnostic is external to the working tree.

## Reading order

1. In `results/thor_nvfp4_hotpath/REPORT.md` read the chunk boundary,
   node count and long prompt tests. Inspect `tcap1s`, `tcap1g`,
   `tcap4096g` and `tcapOff` in
   `docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json` and
   `repeatability.json` in the same folder.
2. Check the single-GPU tree selection and explicit overrides in
   `ax-engine-sglang/ax_engine_sglang/defaults.py` and
   `benchmarks/sglang/run_tendem_thor.sh`.
3. Review plugin initialization and scoped patching in
   `ax-engine-sglang/ax_engine_sglang/plugin.py`, `compat.py` and
   `config.py`. Consider whether native flags suffice.

## New observations and proposal

On Thor-02 with SGLang 1.0.0 we tried deterministic inference,
Triton, 32 nodes, 512-token chunks and `--prefill-max-requests 1`.
It matched all 160 long and 120 short outputs across C1 and C8.
Its C1 digests agree with unchunked prefill. Long C8 streaming
throughput reached 69.89 tok/s and p95 TTFT was 9.53 s. Unchunked
with explicit graphs through 4,096 and a 4,096 compute budget
gave 59.89 tok/s and 14.52 s. Serializing short prefills can cost
about 10% at C8 fixed. We have a trial at chunk size 1,024 too.

In the pinned server, `PrefillAdder.add_one_req` has an existing
`prefill_max_requests` check returning `AddReqResult.OTHER` before
it routes to its ignore-EOS or ordinary admissions. `capacity_decision`
wraps it to prevent pool availability estimates in admission. The
scheduler drops unmatched cache state on rejection and stops adding
requests for this pass, including on OTHER. On an empty batch the
first request may use the full chunk and its next chunk is handled by
`add_chunked_req`. The diagnostic wraps `add_one_req` only for these
tests. Its only intervention, before the original function, is

```python
if adder.can_run_list and adder.rem_chunk_tokens is not None and adder.rem_chunk_tokens > 0:
    left = len(req.full_untruncated_fill_ids) - req.prefix_len
    if left > adder.rem_chunk_tokens:
        return AddReqResult.OTHER
return original(adder, req, *args, **kwargs)
```

A short prompt that fits can share the pass. A prompt that would
straddle the tail of an earlier prefill waits for a fresh budget.
This adds no change to the decode path. Tests use SGLang 1.0.0,
single SM110 device, TP1/PP1/DP1, dense Qwen3.8-27B NVFP4 and
Tendem tree, 4 or 8 slots, radix disabled, no mixed chunk, context
4,096 and deterministic inference. No proposal to enable this on
general launches. Current trials include ignore-EOS and natural
termination, retire/reuse, mixed lengths, near-limit rejections
and explicit cancellations. If a native flag performs as well, the
diagnostic should stay out of the release.

## Answer format

Give a recommendation, then risks in severity order. Distinguish
the evidence from hypotheses. Discuss exact launch eligibility,
per-process activation and version compatibility, starvation,
retained state and which HTTP comparisons justify any additional
patch. Give concrete checks or a simpler alternative. Limit to
500 words.
