# SM120 · Qwen3.8-27B NVFP4: batched trees with replay chain rounds, and the radix cache (2026-11-29)

Qwen3.8-27B NVFP4 (ModelOpt mixed precision) with the DFlash2 drafter on one RTX PRO 6000 (97,887 MiB)
and one RTX 5090 (32,607 MiB), both SM120. SGLang 0.5.23, torch 2.14.1, FlashInfer 0.7.2, Triton 3.8.0,
ax-engine-sglang 0.6.2 at d7bc0b3 plus this change, FlashInfer cute-dsl FP4 GEMMs, prefill CUDA graphs
on. Stock vLLM 0.34.0rc1.dev1105+g2f170a0fe (torch 2.14.0) on the RTX 5090 pod.

Workload: the 128-token retest (chat-templated token IDs with thinking off, greedy, exactly 128 output
tokens; the first 8 prompts per workload at one client and 24 at two, four and eight; two sweeps per
server, the first dropped). Servers of the lanes alternated in one queue; `n` is the number of servers
pooled. Cells are code / math / chat. Lanes are compared on the mean request time, because the tok/s
of one sweep depends on when its last request ends.

## What changed

A tree server (`FC1_DFLASH_TREE`) ran a tree round for one eligible greedy request and a width-8 chain
round for any larger batch. With `AX_BTREE=K` a greedy decode batch of 2..K requests gets one lattice
tree per request, verified in one target forward. Until 0.6.2 that was refused together with
`AX_GDN_CHAIN_REPLAY`, the SM120 default for the chain rounds, so a launch had to choose between
batched trees and replay.

- Batched tree rounds run with replay: like a tree round, a batched tree round writes the accepted
  state itself and bypasses the ReplaySSM ring (commit d7bc0b3).
- The fused kernels serve 16-, 32- and 64-node batched trees, so the 32-node tree of the one-request
  round also serves the batch.
- **New default on SM120:** a tree server whose chain rounds use replay gets
  `AX_BTREE = min(8, --max-running-requests)`. `AX_BTREE=0` keeps chain rounds.
- The fused tree, the batched trees and the replay fold write the radix cache's state checkpoints, so
  `--disable-radix-cache` is no longer required with `AX_SSM_POSITIONS` on one GPU.

## RTX PRO 6000, eight slots

`--max-running-requests 8 --max-total-tokens 16384 --mem-fraction-static 0.9 --chunked-prefill-size 512
--disable-radix-cache`, tree 32 with `AX_CHAIN_WIDTH=8 AX_SSM_POSITIONS=8`. Every AX lane has replay
chain rounds (the 0.6.2 default) unless it says otherwise. No vLLM server ran on this pod, and the pod
was about 9% slower than the one of `results/rtx_pro_6000_tree_replay` (395.8 against 436.1 tok/s for
the same launch at one client), so the comparison here is against the previous default only.

Output tok/s:

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock SGLang DFlash2 | 1 | 286.8 / 231.9 / 151.2 | 414.1 / 400.7 / 243.3 | 619.1 / 644.9 / 389.3 | 1,103.1 / 973.2 / 585.2 |
| AX GDN replay 8 | 1 | 310.8 / 252.0 / 165.1 | 457.2 / 441.7 / 267.8 | 692.1 / 747.1 / 441.7 | 1,255.8 / 1,218.4 / 730.4 |
| AX tree 32, chain rounds (0.6.2 default) | 3 | 395.8 / 331.9 / 191.5 | 444.2 / 452.6 / 261.3 | 746.8 / 754.8 / 447.3 | 1,302.9 / 1,245.8 / 734.9 |
| **AX tree 32, batched trees for 2..8 (default now)** | 4 | **397.6 / 332.5 / 191.5** | **589.4 / 531.9 / 294.1** | **900.6 / 841.8 / 458.7** | **1,311.0 / 1,335.6 / 713.4** |
| batched trees for 2..4 (`AX_BTREE=4`) | 3 | 398.0 / 334.2 / 192.0 | 589.9 / 527.2 / 294.9 | 903.8 / 827.8 / 456.6 | 1,210.2 / 1,236.5 / 751.9 |
| batched trees for 2 (`AX_BTREE=2`) | 2 | 396.3 / 332.3 / 192.2 | 591.0 / 533.2 / 295.2 | 747.5 / 758.2 / 451.1 | 1,279.9 / 1,207.0 / 749.5 |
| 16-node trees, batched for 2..4 | 2 | 391.8 / 309.8 / 187.3 | 569.2 / 490.9 / 279.6 | 978.8 / 873.7 / 482.9 | 1,357.7 / 1,278.7 / 747.2 |
| 16-node trees, batched for 2..8 | 2 | 392.2 / 310.5 / 188.0 | 566.1 / 494.5 / 279.6 | 986.5 / 873.0 / 483.7 | 1,473.7 / 1,323.3 / 732.7 |
| batched trees for 2..4, state snapshots (`AX_GDN_CHAIN_REPLAY=0`) | 1 | 393.4 / 329.4 / 190.0 | 579.7 / 517.0 / 290.0 | 894.3 / 838.9 / 450.3 | 1,091.6 / 1,057.2 / 623.9 |

Mean request time, ms:

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock SGLang DFlash2 | 1 | 446.1 / 551.6 / 846.2 | 589.1 / 617.6 / 1,049.0 | 684.3 / 758.3 / 1,253.1 | 807.7 / 925.7 / 1,508.0 |
| AX GDN replay 8 | 1 | 411.5 / 507.6 / 775.2 | 533.4 / 560.9 / 947.0 | 610.0 / 663.2 / 1,102.8 | 663.0 / 738.9 / 1,272.4 |
| AX tree 32, chain rounds (0.6.2 default) | 3 | 323.1 / 385.5 / 668.0 | 543.5 / 555.0 / 971.0 | 632.7 / 655.8 / 1,094.4 | 648.9 / 745.3 / 1,262.3 |
| **AX tree 32, batched trees for 2..8 (default now)** | 4 | **321.6 / 384.7 / 668.0** | **424.5 / 465.2 / 859.1** | **528.2 / 570.8 / 1,060.1** | **627.5 / 711.4 / 1,273.2** |
| batched trees for 2..4 | 3 | 321.3 / 382.8 / 666.5 | 424.1 / 469.5 / 856.6 | 527.5 / 578.8 / 1,063.5 | 663.1 / 755.2 / 1,245.9 |
| batched trees for 2 | 2 | 322.7 / 384.9 / 665.8 | 423.3 / 464.1 / 855.7 | 595.6 / 655.2 / 1,080.5 | 659.6 / 761.1 / 1,245.8 |
| 16-node trees, batched for 2..4 | 2 | 326.4 / 412.9 / 683.2 | 431.5 / 515.0 / 900.8 | 465.2 / 563.2 / 1,002.0 | 641.1 / 738.0 / 1,260.3 |
| 16-node trees, batched for 2..8 | 2 | 326.0 / 412.0 / 680.5 | 434.0 / 511.2 / 900.9 | 461.6 / 563.6 / 997.0 | 595.5 / 714.3 / 1,258.8 |
| batched trees for 2..4, state snapshots | 1 | 325.0 / 388.3 / 673.3 | 431.6 / 478.7 / 871.0 | 529.2 / 569.9 / 1,078.6 | 777.6 / 890.7 / 1,516.6 |

Mean request time against the 0.6.2 default (positive is faster):

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| **batched trees for 2..8 (default now)** | 4 | +0.5 / +0.2 / −0.0% | **+28.0 / +19.3 / +13.0%** | **+19.8 / +14.9 / +3.2%** | +3.4 / +4.8 / −0.9% |
| batched trees for 2..4 | 3 | +0.5 / +0.7 / +0.2% | +28.1 / +18.2 / +13.3% | +19.9 / +13.3 / +2.9% | −2.1 / −1.3 / +1.3% |
| batched trees for 2 | 2 | +0.1 / +0.2 / +0.3% | +28.4 / +19.6 / +13.5% | +6.2 / +0.1 / +1.3% | −1.6 / −2.1 / +1.3% |
| 16-node trees, batched for 2..4 | 2 | −1.0 / −6.6 / −2.2% | +25.9 / +7.8 / +7.8% | +36.0 / +16.4 / +9.2% | +1.2 / +1.0 / +0.2% |
| 16-node trees, batched for 2..8 | 2 | −0.9 / −6.4 / −1.8% | +25.2 / +8.6 / +7.8% | +37.1 / +16.4 / +9.8% | +9.0 / +4.3 / +0.3% |
| batched trees for 2..4, state snapshots | 1 | −0.6 / −0.7 / −0.8% | +25.9 / +15.9 / +11.5% | +19.5 / +15.1 / +1.5% | −16.6 / −16.3 / −16.8% |
| AX GDN replay 8 | 1 | −21.5 / −24.1 / −13.8% | +1.9 / −1.1 / +2.5% | +3.7 / −1.1 / −0.8% | −2.1 / +0.9 / −0.8% |
| Stock SGLang DFlash2 | 1 | −27.6 / −30.1 / −21.1% | −7.7 / −10.1 / −7.4% | −7.5 / −13.5 / −12.7% | −19.7 / −19.5 / −16.3% |

- The default-now row pools two servers started with `AX_BTREE=8` and two started with no `AX_BTREE`
  from the final source, whose launch log reads `AX_BTREE=8 [auto: tree server on SM120 with replay
  ...]`. The two pairs agree: +28.1 / +19.4 / +13.1% and +27.9 / +19.2 / +13.0% at two clients, +5.2 /
  +3.5 / −0.0% and +1.7 / +6.0 / −1.7% at eight.
- One-client greedy outputs are identical to the 0.6.2 default on 24 / 24 prompts on every server of
  the 32-node lanes (one request still runs the same tree round). The 16-node lanes are another tree:
  5 / 24.
- A batched tree round verifies more tokens per round than a chain round: 314 / 340 / 705 verify
  rounds for the 24 requests of a two-client sweep against 497 / 511 / 988, at a higher cost per round.
- Peak memory: 31,953 MiB for the 0.6.2 default, 32,303 MiB with `AX_BTREE=4`, 32,701 MiB with
  `AX_BTREE=8`. With state snapshots the batched launch used 42,455 MiB and was 16% slower at eight
  clients, so the default follows replay.
- The limit of eight instead of four costs nothing up to four clients and takes eight clients from
  −2.1 / −1.3 / +1.3% to +3.4 / +4.8 / −0.9%.
- **Not done:** 16-node trees were the better batch tree at four and eight clients (+36.0 / +16.4 / +9.2%
  and +9.0 / +4.3 / +0.3%) and the worse one at one and two. A node count per batch size (32 nodes up to
  two requests, 16 from three) would take both; the node count is one compile-time constant of the fused
  kernels and graphs today.

## RTX 5090

`--mem-fraction-static 0.94 --chunked-prefill-size 512 --disable-radix-cache`, tree 32 with
`AX_CHAIN_WIDTH=8 AX_SSM_POSITIONS=8`; two slots with 4,096 KV tokens, or four slots with 8,192. vLLM
0.34 ran on the same pod with two slots (three servers).

Two slots, output tok/s and mean request time:

| Lane | n | tok/s, 1 client | tok/s, 2 clients | ms, 1 client | ms, 2 clients |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 3 | 328.2 / 281.2 / 183.5 | 511.3 / 483.8 / 301.5 | 389.9 / 455.1 / 697.5 | 489.8 / 523.9 / 844.5 |
| Stock SGLang DFlash2 | 2 | 352.4 / 287.2 / 172.8 | 473.9 / 475.8 / 284.0 | 363.1 / 445.5 / 740.7 | 505.2 / 520.9 / 900.6 |
| AX GDN replay 8 | 2 | 373.2 / 305.3 / 184.0 | 498.0 / 499.7 / 298.3 | 342.8 / 419.1 / 695.4 | 481.2 / 496.1 / 857.3 |
| AX tree 32, state snapshots (`AX_GDN_CHAIN_REPLAY=0`) | 3 | 455.1 / 369.2 / 219.4 | 495.6 / 497.2 / 288.2 | 281.2 / 346.5 / 583.3 | 488.6 / 509.6 / 888.2 |
| AX tree 32, chain rounds (0.6.2 default) | 5 | 459.0 / 372.5 / 221.5 | 514.4 / 518.0 / 301.9 | 278.7 / 343.5 / 577.8 | 470.0 / 489.0 / 847.8 |
| **AX tree 32, batched trees (default now)** | 5 | **458.8 / 372.1 / 221.2** | **646.0 / 655.0 / 356.4** | **278.9 / 343.9 / 578.4** | **365.9 / 384.8 / 709.8** |
| 16-node trees, batched | 2 | 449.3 / 349.4 / 201.7 | 612.8 / 595.2 / 331.2 | 284.8 / 366.2 / 634.5 | 391.6 / 419.5 / 759.0 |

Mean request time against same-pod vLLM (positive is faster):

| Lane | n | 1 client | 2 clients |
|---|---:|---:|---:|
| Stock SGLang DFlash2 | 2 | +7.4 / +2.2 / −5.8% | −3.1 / +0.6 / −6.2% |
| AX GDN replay 8 | 2 | +13.7 / +8.6 / +0.3% | +1.8 / +5.6 / −1.5% |
| AX tree 32, state snapshots | 3 | +38.7 / +31.3 / +19.6% | +0.2 / +2.8 / −4.9% |
| AX tree 32, chain rounds (0.6.2 default) | 5 | +39.9 / +32.5 / +20.7% | +4.2 / +7.1 / −0.4% |
| **AX tree 32, batched trees (default now)** | 5 | **+39.8 / +32.3 / +20.6%** | **+33.8 / +36.1 / +19.0%** |
| 16-node trees, batched | 2 | +36.9 / +24.3 / +9.9% | +25.1 / +24.9 / +11.3% |

- The 0.6.2 default (tree with replay chain rounds, first measured on this card here) leads vLLM at one
  client and ties it at two. Batched trees take two clients to +33.8 / +36.1 / +19.0%.
- The default-now row pools three servers started with `AX_BTREE=2` and two started with no `AX_BTREE`
  (`AX_BTREE=2 [auto: ...]` in the launch log; +33.8 / +36.4 / +18.9% at two clients on their own).
- Replay against snapshots on this card: the same speed at one client, 3.8 / 4.0 / 4.5% lower mean
  request time at two, and 28,690 against 32,072 MiB. The batched launch peaks at 28,854 MiB.
- One-client greedy outputs are identical on 24 / 24 prompts across the chain-round, batched and
  no-flag servers.
- First-token time, mean: 41 / 40 / 31 ms at one client and 62 / 60 / 57 ms at two, against 69 / 68 /
  44 and 94 / 98 / 84 ms for vLLM.

Four slots (8,192 KV tokens; vLLM was not run with four):

| Lane | n | tok/s, 2 clients | tok/s, 4 clients | Request time against chain rounds, 2 clients | 4 clients |
|---|---:|---:|---:|---:|---:|
| AX tree 32, chain rounds | 4 | 513.4 / 517.9 / 301.5 | 899.6 / 894.6 / 512.5 | | |
| **AX tree 32, batched trees (default now)** | 3 | 646.2 / 654.3 / 356.4 | 955.3 / 1,055.8 / 577.0 | +28.7 / +26.9 / +19.6% | +8.4 / +18.3 / +11.8% |
| 16-node trees, batched | 2 | 612.7 / 595.1 / 331.1 | 1,099.2 / 1,082.3 / 603.4 | +20.2 / +16.6 / +11.8% | +24.6 / +22.5 / +17.6% |

The four-slot batched launch peaks at 30,106 MiB (29,620 MiB with chain rounds). A four-slot tree
server with state snapshots did not start in 32 GB.

## Validation

- `tests/gpu_btree_kernels.py` on the RTX PRO 6000 (and on a B200 and an H200), 16 and 32 nodes: the
  batched snapshot kernel against the sequential reference, including the checkpoint case (a round
  that crosses the 256-token track grid writes the state of the boundary node to the track slot).
- `stress_multiuser.py`, 2,000 requests with cancellations on the batched launch (RTX PRO 6000, radix
  cache off): 2,000 completed, 0 errors, 146 aborts seen, the 24 reference outputs identical before
  and after. RTX 5090 with the no-flag launch, 1,000 requests: 0 errors, references identical.
- `mixed_requests_check.py` (greedy, sampled, grammar and logprob requests in one batch): passed on
  both cards.

## Radix cache

With the radix cache on, a hybrid target reuses a cached prefix only up to a state checkpoint. SGLang
writes one every 256 tokens into a per-request track slot; during decode the speculative commit has to
write it. Under `AX_SSM_POSITIONS` the pool has no per-node state to copy from, so the fused tree
commit, the batched tree commit and the replay fold now write the checkpoint themselves
(`fused_commit_track_indices`, the rule of SGLang's own commit).

`benchmarks/sglang/radix_multiturn.py` runs 16 conversations per client count: a 320-token first turn,
then the second turn warm (cache hit) and flushed (full prefill), comparing the first token's
log-probabilities. Results on the RTX PRO 6000:

| Server | Client counts | Checkpoints served | Warm first token = flushed | Top token, warm against flushed: median / max (nats) |
|---|---|---:|---:|---:|
| Stock SGLang DFlash2 | 1, 2, 4, 8 | 64 / 64 | 64 / 64 | 0.018 / 0.41 |
| AX GDN replay 8 | 1, 8 | 32 / 32 | 31 / 32 | 0.012 / 0.41 |
| AX tree 32, chain rounds from two requests | 1, 2, 8 | 48 / 48 | 46 / 48 | 0.019 / 0.47 |
| AX tree 32, batched trees for 2..4 | 1, 2, 4, 8 | 64 / 64 | 63 / 64 | 0.019 / 0.32 |

- **Every expected decode checkpoint was served** (`cached_tokens` reached the last 256-token boundary
  of the first turn) on stock and on every AX lane; a flushed request never reported cached tokens.
- **Chain rounds match stock exactly.** On the conversations whose first turn produced the same tokens
  on the AX server and on stock SGLang, the warm requests have the same input and differ only in the
  checkpoint each server restored. Their first-token log-probabilities were equal to 0.0000 nats and
  their 48-token continuations identical: replay 8 on 16 / 16 conversations at one client and 7 / 7 at
  eight, the tree server's chain rounds on 4 / 4 at two clients and 7 / 7 at eight.
- **Tree and batched tree rounds** have no stock counterpart with the same tokens (stock runs chain
  rounds, and a fused tree server without the state cap serves no decode checkpoint at all: 0 / 16).
  Their checkpoint is covered by the kernel test above, by the served checkpoints, and by warm
  requests that agree with flushed ones as closely as stock's do: the top token's log-probability
  moved by a median of 0.013 nats (maximum 0.10) after tree rounds and 0.031 (maximum 0.32) after
  batched tree rounds, against 0.012-0.038 (maximum 0.41) after stock's chain rounds, with the first
  token equal on 16 / 16 conversations at one and at two clients. Two servers of the same launch gave
  identical warm requests (0.0000 nats on 16 / 16).
- **A warm request is not bit-equal to a flushed one, on stock either.** A checkpoint written by
  decode and a state computed by prefill come from different kernels, and the NVFP4 GEMMs pick tactics
  by row count. On stock SGLang the top token's log-probability moved by a median of 0.018 nats
  (maximum 0.41; a probability difference of up to 0.25), the most-moved candidate with a
  log-probability of at least −6 by a median of 1.05 nats (maximum 2.94), and the 48-token
  continuations were identical on 6 of 64 conversations. The AX lanes show the same sizes.
- **The tool was recalibrated.** Its first pass criterion (0.25 nats on every such candidate) failed
  stock as well. Fault injection on a B200 (`results/b200_tree_replay/REPORT.md`) showed that the
  warm-against-flushed comparison cannot see a checkpoint written one position early, and that the
  warm-against-warm comparison above can (0.13-0.49 nats against 0.0000). `radix_multiturn.py` now
  passes warm against flushed on the top-five probabilities (tolerance 0.5: a missing checkpoint or
  another request's state) and takes `--reference REPORT` for the warm-against-warm comparison
  (tolerance 0).
- **Turning the radix cache on changes greedy outputs, on stock too.** First turns at one client with
  the cache on and off were identical on 9 / 16 conversations on stock SGLang and on 9 / 16 on the
  batched tree server, diverging as early as the second token. In the 2,000-request stress with the
  cache on, 7 of 24 reference outputs differed before and after on stock and 10 of 24 on the batched
  tree server (0 errors on both). Keep `--disable-radix-cache` where repeatable outputs matter.
- **Memory.** SGLang sizes the state cache larger with the radix cache on: 73 slots and 10.4 GB of
  state on stock, 198 slots and 28.0 GB on the AX tree server at eight slots on the RTX PRO 6000
  (1.3 GB with the cache off). On the RTX 5090 the AX two-slot launch ran with 14 slots (2.1 GB) and
  served its checkpoints, with four conversations per client count; stock SGLang with the radix cache
  on did not start in 32 GB.
- **Speed.** For these 400-500-token conversations a warm first token was not faster than a flushed
  one (0.045-0.057 s against 0.045-0.047 s): the restored checkpoint saves about 256 tokens of prefill.

The measured speed lanes above all ran with `--disable-radix-cache`.

## Reproduce

```bash
# RTX PRO 6000: the launch defaults now give AX_GDN_CHAIN_REPLAY=1 and AX_BTREE=8
AX_TREE=1 AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 AX_CHAIN_DRAFT_WIDTHS=8 AX_SSM_POSITIONS=8 \
ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 \
  --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 \
  --speculative-num-draft-tokens 16 --fp4-gemm-backend flashinfer_cutedsl \
  --max-running-requests 8 --cuda-graph-max-bs-decode 8 --max-total-tokens 16384 \
  --mem-fraction-static 0.9 --chunked-prefill-size 512 --disable-radix-cache --disable-flashinfer-autotune

# sweep one lane at 1, 2, 4 and 8 clients
AX_SWEEP_CONCURRENCY=1,2,4,8 python benchmarks/sglang/hopper_tree_sweep.py 27b-nvfp4:tree32

# radix check (server started without --disable-radix-cache)
python benchmarks/sglang/radix_multiturn.py --url http://127.0.0.1:30517 --model MODEL_DIR \
  --prompts prompts.json --out radix.json --concurrency 1 2 8
```

Raw sweeps, server logs, launch records, stress and radix reports are under `raw/` (not in Git).
