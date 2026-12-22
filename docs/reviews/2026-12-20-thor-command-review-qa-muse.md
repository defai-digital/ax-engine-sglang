**HOLD** Tendem `deterministic` (17-graph); others shippable. Qwen4 throughput/deterministic and Tendem throughput match measured profiles with precedence tests. The 17-graph default lacks restart and holdout evidence.

**Required**
- Major: unvalidated default. `benchmarks/sglang/run_tendem_thor.sh:49-52` ships 2,4,8,16+13 sizes. Trigger: serving deterministic chunked now. Consequence: `results/thor_nvfp4_hotpath/REPORT.md:2600-2637` has one 24/24 fragment launch; `REPORT.md:2639-2667` holdout used 13 sizes, so repeatability, occupancy and short throughput of the shipped list are unproven. Fix/test: finish mirrored 17-graph restarts, 72-prompt holdout and context tests; require same IDs, 32/32 full bursts, zero retractions, p95 under 450 ms.

**Follow-ups**
- Minor: missing Tendem guard. `benchmarks/sglang/bench_thor_answers.py:95-103` validates DFLASH width/backend only. Trigger: 88-question run on misconfigured `FC1_DFLASH_TREE`. Consequence: wrong draft tokens or nodes pass silently. Fix: check `speculative_num_draft_tokens==16` and deterministic bool; extend `ax-engine-sglang/tests/test_thor_answers.py:113-122`.
- Minor: width inherits sweep. `benchmarks/sglang/run_qwen4_5090.sh:68` keeps `QWEN4_TUNE_WIDTH`. Trigger: sweep leaves 2, then `thor-deterministic`. Consequence: runs 2 not default 8. Fix: echo resolved width like `:74`; test inherited 2.

**Measured**: fragments 24/24 same IDs as 13-graph; 16-graph 44/48 missing length-1; Qwen4 18/48 and Tendem 6/144 cross-lane matches; deterministic Qwen4 45.16 s vs target 93.06 s (2.06×) with all IDs matching; occupancy 8/8 normal pool vs 0/8 undersized. **Inferred**: 17-graph preserves holdout and occupancy. No precedence, EOS, timing or unsafe-default defect found; 17-graph capture +1.5 s is within the 2 s allowance.
