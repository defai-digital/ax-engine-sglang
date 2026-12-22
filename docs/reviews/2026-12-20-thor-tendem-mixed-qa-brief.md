# Read-only design review of mixed Tendem traffic

Do not edit files, launch servers, access the network or run other agents. Read with local commands. Keep your reply under 400 words. Do not include local paths, tokens, prompts or generated text. Use repository-relative file names.

On df-thor-02, Jetson Thor SM110, SGLang 1.0.0, Qwen3.8-27B NVFP4 plus AutomatosX mixed NVFP4 Tendem, the new deterministic command repeats pure greedy requests under load. In the first fresh eight-slot test, 48/48 greedy replies matched C1 with greedy peers, but only 4/48 with sampled top-k 20 top-p 0.9 peers, 3/48 with full distribution, 6/48 with four-token sampled peers and 4/48 with top-k two. Replacing sampled streams after completion/drop changed the long greedy survivor in 8/8 waves. Direct greedy replacements and probes after the run matched C1. Observations concern greedy rows only.

Read in this order
1. benchmarks/sglang/run_tendem_thor.sh and results/thor_nvfp4_hotpath/REPORT.md sections “Matching the target-only server”, “Separating the verifier and the recurrent state update” and “Sustained Tendem runs with the final commands”.
2. ax-engine-sglang/ax_engine_sglang/{policy,ax_chain,worker_gen,fc1_branch64,ax_lattice,ax_dflash_sampling,ax_dflash_mixed,config}.py, especially use_btree, tree_round and the verification path. Compare the existing day-0 fix with the SGLang 1.0.0 route. The mixed server can switch between greedy trees and DFlash sampling chains.
3. benchmarks/sglang/{check_qwen4_mixed,check_stream_reuse}.py. On Tendem the test uses audit with 24 Tendem prompts and generate on /generate. It bypasses the Qwen4-specific server settings guard.

Answer in this order
- Most plausible mechanism and a decisive cheap control on hardware.
- Recommend a bounded remedy that preserves sampled outputs and avoids collateral policy changes. Consider an opt-in chain profile, independent serving queues, keeping this an explicit limitation, or another low-risk solution. Discuss adverse effects and proof obligations before changing a hot path.
- Identify specific red lines and the smallest realistic test matrix. No speculative speed claims.
