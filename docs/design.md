# How AX Engine speeds up SGLang

In autoregressive decoding (AR), each request needs a target-model forward
pass for every new token. Speculative decoding proposes several tokens ahead
and lets the target check them in one pass. When the proposals agree with
the target, the server can emit several tokens before it needs another
target pass. AX keeps the target checkpoint and extends the verification
paths inside SGLang, which continues to handle scheduling, model loading and
CUDA execution. [Runtime boundaries](README.md#runtime-boundaries)

## Spend verification work where it pays off

For an eligible single request on dense Qwen, AX verifies a tree of candidate
continuations in one pass. A tree can cover several plausible next tokens, so
the target can keep accepting tokens along another branch when the drafter's
first choice diverges. On Qwen3.8-27B, DFlash2 supplies scores for transitions
between candidates, which AX uses to decide which branches fit the node budget.
Each candidate attends to the committed prefix and its own branch history.
Only the accepted path advances the request's cache and recurrent state.

For grouped batches outside the batched-tree conditions, AX verifies a
linear chain per request.
Batching already lets one target pass serve several requests, and a chain
avoids spending verification rows on extra branches for each request. On
SM100, SM110 and SM120 the tree server's chain rounds use accepted-prefix
GDN replay by default, so the pool keeps no per-position state snapshots.
Tree rounds are unchanged. On SM90 the chain keeps the snapshots unless
`AX_GDN_CHAIN_REPLAY=1` is set.

Eligible tree launches with GDN replay on SM110 and SM120 enable
`AX_BTREE` by default. A qualifying batch of two to the configured limit
(at most eight by default) gets one tree per request, verified in one
target pass. This configuration measured faster than chain rounds on those
GPUs. On H200 and B200 batched trees were slower at eight clients (−5.9 /
−8.5 / −14.9% and −6.9 / −8.1 / −18.1% mean request time on code / math /
chat), so SM90 and SM100 keep chain rounds for grouped requests.
[H200](../results/h200_tree_replay/REPORT.md) · [B200](../results/b200_tree_replay/REPORT.md)

Fixed rules select a verification shape from the batch and launch
settings. `FC1_TREE_N` sets the fixed tree size. Static tables can switch
batched tree size or chain width by batch size. Eligible Qwen3.8-27B NVFP4
launches use `2:32,5:16` on SM110 or `2:32,4:16` on SM120 by default.
The adaptive policies are opt-in. `AX_POLICY_MODE=adaptive` measures
chain widths and `AX_BTREE_NODES_BY_BATCH=adaptive` measures batched tree
sizes. [Launch defaults and eligibility](../ax-engine-sglang/README.md#launch-defaults)

The measured tree size rests on one property: the 16-node tree is the best
15 nodes of the 32-node tree, so a 32-node round also tells how many tokens
a 16-node round would have committed. The policy compares that share with
the round-time ratio of the two sizes, which it gets from short probes
under the same load, per batch-size group. On Jetson Thor it kept two
requests on 32 nodes and moved the groups of three to four and of five to
eight requests to 16. At eight clients it was about one point behind the
best static table measured there (+6.5% against +7.3% to +8.3%), and at
two clients it cost 0.5–1.7%: the price of probing where the larger tree
is right. It finds a table at run time and does not beat one that is
known.
[Jetson Thor](../results/thor_batched_trees/REPORT.md#tree-size-from-measurements-ax_btree_nodes_by_batchadaptive)
[How a round is chosen](../README.md#how-a-round-is-chosen)

On an RTX PRO 6000 Workstation Edition with those SM120 defaults, the
32-node tree server led stock vLLM DFlash2 on every workload: 436.1 /
366.6 / 211.5 output tok/s at one client and 1,403.7 / 1,340.6 / 826.2 at
eight, against 293.9 / 281.8 / 170.8 and 1,002.6 / 907.4 / 702.7. Mean
request time at eight clients was 33.2% / 35.3% / 15.3% below vLLM on
code / math / chat. An earlier prefill-graph pod, before replay chain
rounds were the default, measured the snapshot tree at 464.8 / 389.5 /
222.0 at one client and standalone GDN replay at 1,464.4 / 1,389.7 /
835.2 at eight.
[Tree server with replay](../results/rtx_pro_6000_tree_replay/REPORT.md) ·
[Earlier prefill-graph rerun](../results/rtx_pro_6000_prefill_graph/REPORT.md)

## Fit the verifier to the model

Flash Next already has multi-token prediction (MTP). Its sparse attention
indexer compresses keys in groups of four. In stock SGLang 0.5.23, later
positions in a speculative window could overwrite keys before compression
read them. AX enlarges the per-request ring buffer that holds those keys,
which preserves them for longer verification windows.

MTP7 with that wider window led code, and usually math, on B200, RTX PRO
6000, two B300 GPUs, and Jetson Thor. Stock MTP3 led chat on most of those
runs. On one Thor, an adaptive policy that picks the draft length from
observed acceptance raised code, math, and chat throughput together.
A longer window helps when the extra accepted tokens earn back the cost of
checking them.
[Ring fix](decisions/2026-11-17-qwen38-flash-next-feasibility.md#8-the-qsa-ring-fix-ax_qsa_ring-ax-engine-sglang-ax_qsapy-2026-11-17) ·
[Flash Next benchmarks](performance.md#qwen38-flash-next-nvfp4--mtp)

## Check throughput and output behavior

The offline fixed-input audit separates the worker's anchor and draft-row
commits from the scheduler's EOS and output-budget cuts. It checks
continuity across rounds without comparing two nondeterministic model
generations. [Audit and next GPU validation gate](decisions/2026-12-05-linear-verifier-audit.md)

The target decides which tokens to emit on the configured numerical path.
Batched verification and single-token AR can use different kernels and
produce slightly different logits. The default speed profile reports
end-to-end throughput against AR and stock speculation. The opt-in verified
profile forces the parity numerics and starts only on a route with a
recorded token-for-token match.

On RTX PRO 6000, that match covers AR and the width-eight DFlash2 chain:
every sequence equalled the serialized AR reference at 128 tokens (1,000 of
1,000) and at 1,024 tokens (120 of 120). The 16-node tree matched at 128
tokens and diverged on two of ten prompts at 1,024 tokens, so the profile
refuses the tree. `ax-engine-sglang doctor` applies these rules before any
weights load.
[Verified profile](reports/2026-11-21-verified-profile-gate.md) · [Serving performance](performance.md)
