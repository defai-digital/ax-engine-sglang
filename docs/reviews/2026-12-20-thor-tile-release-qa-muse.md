**Qwen4 `qwen4_tiles`: automatically enable** in the gated deterministic Thor route. **Tendem `tendem_tiles`: remove** as serving option; keep diagnostic only.

No cross-model rate comparison: Thor-01/day-0 vs Thor-02/1.0.0. Use only paired launches.

Decisive evidence, `results/thor_nvfp4_hotpath/REPORT.md`:
- Qwen4 primary series, 4 pairs per slot/width with order reversal, excludes 1-pair pilot without verify counts: 16/16 wins fixed and refill. Fixed +6.72%/+5.14%/+5.41%/+3.90%; refill +4.62% to +1.49%; streaming 8/4 C8 199.57→206.05 +3.25%, 8/8 C8 +1.74%, CoV≤0.31%. Preserved 2,816 numerical + 1,152 streamed IDs and verify counts, matching target-only. `thor-tile-profiles.json`: exposed target matmul 23.24→20.26ms C1, 24.10→21.95ms C8. Bit equality: 850,427,520 words plus 7.78B-word diagnostic, all 22 rules hit.
- Tendem same protocol: 8-slot refill 0/4 wins −0.39%, C8 0/4 −0.36%; best +0.22% with a losing pair. IDs/verify counts match but no gain. Overlap explains it: at C8 7.65/7.73ms BF16 already overlapped CUTLASS; −5.53ms BF16 grew joint span +0.88ms.

Issues/tests:
1. `ax_thor_bf16._check_backend/install` pins torch/triton versions and four SGLang source hashes; every SGLang bump breaks launch.
2. Qwen4 C8 p95 TTFT overlaps, 453–454→449–465ms, and 8/8 ready 108.1→111.2s; confirm tail.
3. Tendem CUTLASS lengthening unexplained; do not ship without causal model.

If removed: delete `AX_TENDEM_BF16_TILES` from `defaults._plan_thor_bf16_tiles`, `plugin.py`, `run_tendem_thor.sh`; retain `tendem_tiles` with `tests/gpu_thor_bf16.py --tendem` and `thor-matmul.json` for reproduction.

Flip gate: Qwen4 refill wins <4/4 or any ID/count mismatch; Tendem needs exposed BF16 >~2ms/replay with joint-span shrink.

Retest on switch change: fresh 4-pair/slot/width HTTP series, 88-question normal EOS plus 128-token streaming with counts, target-only match, TTFT/retraction/power, seed-43 `gpu_thor_bf16`, doctor log selection.

Residual risk: auto-enable turns SGLang drift into launch refusal; gate versions in CI.
