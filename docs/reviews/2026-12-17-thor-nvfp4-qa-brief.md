# Read-only QA for Thor Qwen4 and Tendem hot paths

Review the working copy based on ccc5db3. Read repository files and search
only. Do not edit, change Git state, install anything, use network or SSH,
start a server or run tests. The hardware runs are independent of this review.
Please use Traditional Chinese. The changes under review are the SM110 MoE
launch default, bounded QSA port and graph buffer reuse for DFlash2 trees.

## Ordered reading list

1. results/qwen4_thor_stable_hc/REPORT.md and the index oracle in
   results/qwen4_short_context/REPORT.md. Qwen4 runs on SGLang cd1dc284 with
   opt-in version override and opt-in stable HC. SGLang 1.0.0 is for Tendem.
2. ax-engine-sglang/ax_engine_sglang/{defaults,ax_qsa,qsa_short_context,qsa_prefill}.py
   and benchmarks/sglang/bench_qsa_prefill.py.
3. ax-engine-sglang/ax_engine_sglang/{ax_lattice,ax_btree,fc1_branch64,ax_chain}.py.
   Check graph lifetimes and ordering for B1 and B2 through B4. The single
   builder now reads the draft graph's buffers and caches retrieve_index.
4. ax-engine-sglang/tests/{test_defaults,test_qsa_short_context,test_btree,test_maintenance}.py
   and benchmarks/sglang/bench_thor_v1_refresh.py.

## Evidence and questions

The two 120 W SM110 hosts run separate workloads. The Qwen4-35B-A3B NVFP4
target and RadixArk DFlash2 run with a 1,792-token limit (physical width
1,863), BF16 KV and four slots. The candidate resolves CUTLASS and BF16
draft KV without explicit flags, and the first short-context server is live.
A same-forward GPU index oracle and near-boundary tests are planned.

The Qwen3.8-27B NVFP4 target and mixed NVFP4 Tendem drafter run with four
slots, a 16-token draft and 32-node single-request tree. In a small initial
screen, fixed 32 nodes at C4 gave 175.6 versus 154.6 output tokens/s for the
refresh benchmark's forced 16 batched nodes in streaming. Grouped requests
gave 134.2 versus 134.5. Only 1 of 24 streamed token sequences matched
between the two node counts. The SM110 defaults already use 32 nodes at four
slots. We will separate policy comparisons from output-preserving changes.

## Answer format

List up to four actionable findings by severity, with file, function,
reachable trigger, expected failure and minimal test or mitigation. Include
the highest-risk fallback and one way to falsify a throughput claim. Flag
hypotheses explicitly. End with a ship/hold recommendation for each change.
Stay under 600 words. Do not report unexecuted tests as passing.
