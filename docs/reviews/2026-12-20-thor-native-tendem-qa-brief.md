# Read-only review of the native DFlash2 option for Tendem

No editing, network access, server launches or delegated agents. Use local reads only. Keep the response under 350 words. Use repository-relative paths. Do not include prompt or token traces.

Read in this order
1. docs/reviews/2026-12-20-thor-tendem-mixed-qa-brief.md and both answers. Then results/thor_nvfp4_hotpath/REPORT.md section “Tendem with sampled peers”.
2. ax-engine-sglang/ax_engine_sglang/{plugin,tendem,defaults,compat,config,doctor,ax_dflash_mixed}.py, focusing on replay, startup and mixed selector guards. Inspect working tree changes. AX_TREE=0 with replay is explicitly rejected on FC1. The server can instead use standalone DFLASH with AX_GDN_CHAIN_REPLAY=1. Native DFLASH uses the same selector signature on SGLang 1.0.0. On this version, SamplingBatchInfo.refresh_top_k_flags runs after the batch is filtered.
3. benchmarks/sglang/{run_tendem_thor.sh,check_qwen4_mixed.py} and ax-engine-sglang/tests/gpu_dflash_mixed.py.

New hardware diagnostics at eight slots on df-thor-02
* All greedy requests matched the C1 for their own configuration. With sampled peers, target alone 192/192. A temporary forced chain (at tree_round) in the tree worker matched 167/192. Same forced chain plus wrap_selector applied to the generated worker matched 192/192, including full-distribution peers, all turnover survivors and replacements. Selector correction alone allowing route switches still matched only 18/192. Only 2/24 serial greedy replies on the forced chain equalled the target alone.
* Native DFLASH originally failed to load the BF16 attention weights (QKV expected 1024 × 2560 instead of 1024 × 5120). Invoking the existing per-instance Tendem quantization helper for standalone AX GDN replay allowed startup. We are testing native width-eight DFLASH with the mixed NVFP4 Tendem drafter on 1.0.0, deterministic Triton target, no block verification, same 17 prefill sizes, 4,608 KV positions per slot. Do not assume it passes until results arrive.

Answer in this order
- Review the loader change and identify any concrete startup or compatibility issue.
- If native chain controls pass, compare extending the experimental AX_DFLASH_MIXED_GREEDY flag with a guard specific to AX_GDN_CHAIN_REPLAY versus a new profile flag. Give precise guard conditions. Avoid breaking the day-0 Qwen4 route or allowing other families. Is there a simpler option?
- Give actual go/no-go tests for a separately selected mixed command. Include client validation, sampling invariants, workload tradeoffs. No speed estimates.
