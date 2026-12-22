# Read-only design review for Jetson Thor NVFP4 serving

Review the checkout at ccc5db3. Do not edit files, change Git state, install
software, access the network or SSH, or launch servers. Use file reads and
search only. We will run the hardware experiments separately.

Two single-GPU SM110 hosts are reserved. The first runs the released
Qwen4-35B-A3B NVFP4 target with the RadixArk DFlash2 drafter on the pinned
Qwen4 SGLang build. The second runs the Qwen3.8-27B NVFP4 target with the
published mixed NVFP4 Tendem drafter on SGLang 1.0.0. We want faster,
more reliable serving without changing the verification contract.

## Read in order

1. results/qwen4_thor_stable_hc/REPORT.md and results/thor_v1_refresh/REPORT.md
2. ax-engine-sglang/ax_engine_sglang/{defaults,compat,plugin,ax_qwen4_stable_hc}.py
3. ax-engine-sglang/ax_engine_sglang/{ax_chain,ax_btree,fc1_branch64,ax_dflash_kv_direct,tendem}.py
4. benchmarks/sglang/{retest_qwen4_stable_hc,bench_thor_v1_refresh}.py and
   results/sglang_v1_tree_thor_2026-12-14/REPORT.md

## Answer format

Give a ranked, concrete intervention for each route, including the code
location, mechanism, alternative explanations, dispatch guards and minimal
tests. Identify at least one reachable stability risk and one hot-path cost.
Check which features actually run on the two different runtimes. Distinguish
evidence from hypotheses. Suggest a paired serving experiment with rejection
criteria. Keep the answer under 750 words. Do not claim to have run on GPU.
