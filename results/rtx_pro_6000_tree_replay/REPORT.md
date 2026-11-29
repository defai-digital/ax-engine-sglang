# RTX PRO 6000 · Qwen3.8-27B NVFP4: tree server with replay chain rounds (2026-11-29)

Qwen3.8-27B NVFP4 (ModelOpt mixed precision) with the DFlash2 drafter on one RTX PRO 6000 Blackwell
**Workstation** Edition (SM120, 97,887 MiB, 600 W, driver 595.112.07). SGLang 0.5.23, torch 2.14.1,
FlashInfer 0.7.2, Triton 3.8.0, ax-engine-sglang 0.6.1 at f9bdd81 plus this change, FlashInfer cute-dsl
FP4 GEMMs, prefill CUDA graphs on. Stock vLLM 0.34.0rc1.dev1105+g2f170a0fe (torch 2.14.0) on the same
pod.

Workload: the 128-token retest of `results/rtx_pro_6000_retest` (chat-templated token IDs with
thinking off, greedy, exactly 128 output tokens, the first 8 prompts per workload at one client and 24
at eight, two sweeps per server). The first sweep of every server is dropped, on both engines. Servers
of the lanes alternated in one queue; `n` is the number of servers pooled.

## Result

Output tok/s, code / math / chat. The two **defaults** rows are what a launch gets now on SM120 with
no extra setting.

| Lane | n | 1 client | 8 clients | Against vLLM, 1 client | Against vLLM, 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 6 | 293.9 / 281.8 / 170.8 | 1,002.6 / 907.4 / 702.7 | | |
| Stock SGLang DFlash2 | 3 | 317.8 / 257.6 / 168.4 | 1,160.4 / 1,105.6 / 666.3 | +8.1 / −8.6 / −1.4% | +15.7 / +21.8 / −5.2% |
| AX tree 32, state snapshots (before) | 6 | 432.1 / 363.5 / 209.6 | 1,189.5 / 1,201.2 / 706.7 | +47.0 / +29.0 / +22.7% | +18.6 / +32.4 / +0.6% |
| **AX tree 32, replay chain rounds (defaults)** | 8 | **436.1 / 366.6 / 211.5** | **1,403.7 / 1,340.6 / 826.2** | **+48.4 / +30.1 / +23.8%** | **+40.0 / +47.7 / +17.6%** |
| AX GDN replay 8, SGLang verify kernels (before) | 4 | 328.7 / 267.0 / 174.5 | 1,382.9 / 1,285.1 / 783.2 | +11.8 / −5.2 / +2.2% | +37.9 / +41.6 / +11.5% |
| AX GDN replay 8 (defaults) | 8 | 335.8 / 272.8 / 178.9 | 1,350.0 / 1,291.3 / 802.3 | +14.3 / −3.2 / +4.7% | +34.6 / +42.3 / +14.2% |

Mean request time in ms (code / math / chat). Eight-client tok/s of one sweep depends on when its last
request ends (code ranged 1,184–1,446 tok/s between the eight servers of the replay defaults lane), so
the lanes are compared on this table.

| Lane | 1 client | 8 clients | 8 clients against vLLM |
|---|---:|---:|---:|
| Stock vLLM DFlash2 | 435.2 / 454.1 / 749.2 | 908.7 / 1,071.3 / 1,333.0 | |
| Stock SGLang DFlash2 | 402.5 / 496.5 / 759.7 | 718.4 / 807.4 / 1,362.8 | −20.9 / −24.6 / +2.2% |
| AX tree 32, state snapshots (before) | 296.0 / 351.9 / 610.4 | 699.4 / 782.5 / 1,325.8 | −23.0 / −27.0 / −0.5% |
| **AX tree 32, replay chain rounds (defaults)** | **293.2 / 348.9 / 605.0** | **607.0 / 692.9 / 1,129.6** | **−33.2 / −35.3 / −15.3%** |
| AX GDN replay 8, SGLang verify kernels (before) | 389.1 / 479.2 / 733.1 | 612.3 / 707.5 / 1,152.2 | −32.6 / −34.0 / −13.6% |
| AX GDN replay 8 (defaults) | 380.9 / 469.0 / 715.1 | 608.5 / 697.1 / 1,124.6 | −33.0 / −34.9 / −15.6% |

- The tree server now leads stock vLLM on all six cells, and its slowest server was faster than vLLM's
  fastest in each (eight clients: 1,365 / 1,284 / 812 tok/s against 1,014 / 933 / 705). Before, it led
  at one client and tied vLLM on chat at eight (+0.6%); a launch had to choose between the tree (one
  client) and replay (eight).
- First-token time, median: 0.055 s at one client and 0.084 s at eight for the tree server, against
  0.051 s and 0.181 s for vLLM.
- Tokens per verify did not change: 11.01 / 8.98 / 4.79 at one client for the tree with and without
  replay, 6.87 / 5.36 / 3.38 for the replay route with and without the verify kernels.
- The standalone replay route still trails vLLM on math at one client (−3.2%). Its rounds are faster
  than vLLM's; it accepts 5.36 tokens per verify on these 8 prompts against vLLM's 5.72.

## What changed

A tree server (`FC1_DFLASH_TREE`) runs a tree round when one eligible greedy request is running and a
chain round when requests are grouped. For its chain rounds it kept one Gated-DeltaNet state snapshot
per chain position and slot, 10.12 GB at eight slots, written on every verify. The standalone replay
route (`AX_GDN_CHAIN_REPLAY=1` on the stock `DFLASH` worker) has no snapshots: its verify writes
SGLang's ReplaySSM ring, and the commit folds the accepted prefix into the state. Replay was refused
with the tree.

Now both run in one server:

- **Tree rounds are unchanged.** The fused tree verify keeps its per-node updates and, with
  `AX_SSM_POSITIONS`, writes the accepted path's state itself. On a replay pool it is given no
  snapshot buffer.
- **Chain rounds use the ring verify and the replay fold**, as the standalone replay route does.
- The state-cap rebuild of the snapshot pool is skipped: a replay pool has no snapshots to cap.

Steps, mean request time at eight clients (code / math / chat):

| Step | n | Request time, ms | Change |
|---|---:|---:|---:|
| Tree 32, state snapshots | 6 | 699.4 / 782.5 / 1,325.8 | |
| + replay chain rounds | 2 | 602.0 / 714.3 / 1,163.2 | −13.9 / −8.7 / −12.3% |
| + `AX_GDN_VERIFY_TILES`, `_VIEWS`, `_CONV` (defaults) | 8 | 607.0 / 692.9 / 1,129.6 | +0.8 / −3.0 / −2.9% |

The three verify kernels are the SM100 defaults of `results/b200_gdn_verify` and
`results/b200_gdn_prefill_break`. They act on the ring verify, so on SM120 they apply only with replay.
On the standalone replay route (eight servers against four) they lowered the mean request time 2.1 /
2.1 / 2.5% at one client and 0.6 / 1.5 / 2.4% at eight.

## Why the gain is at eight clients

This card is bound by memory bandwidth: every verify round reads the 20.1 GB target and the 3.7 GB
drafter, and a one-client round takes about 20 ms on both engines. A torch profile of eight-client
chat (GPU time per output token) put the AX replay route at 1,174 µs against vLLM's 1,209 µs, with the
FP4 MLP GEMMs equal (406 against 409 µs). The remaining differences were small kernels: the verify
conv (29.5 against 8.6 µs, closed by `AX_GDN_VERIFY_CONV`) and the snapshot writes of the tree
server's chain rounds. One-client rounds were already at the bandwidth floor, so they gained 1%.

## Memory

Peak GPU memory while serving (eight slots, 16,384 KV tokens, prefill graphs for 512-token chunks):

| Lane | Peak | Snapshot cache |
|---|---:|---:|
| Stock SGLang DFlash2 | 39,556 MiB | |
| AX tree 32, state snapshots | 42,110 MiB | 10.12 GB |
| AX tree 32, replay chain rounds | 31,954 MiB | 0.00 GB (ring buffers 0.21 GB) |
| AX GDN replay 8 | 29,244 MiB | 0.00 GB |

The tree server uses 10,156 MiB less.

## Outputs and serving checks

- **One client.** Greedy outputs of all eight tree servers with replay equal the snapshot tree's on
  24 / 24 prompts (SHA-256 of the output IDs), and all eight replay servers with the verify kernels
  equal the replay route without them on 24 / 24.
- **Eight clients.** Batch composition changes greedy near-ties in every lane. The share of
  eight-client outputs equal to the one-client tree output was the same with replay (55 of 192) as
  without (42 of 144).
- **Mixed request kinds** (`mixed_requests_check.py`: greedy, sampled, model-default parameters, JSON
  schema, logprobs; alone and together): passed on the tree server and the replay route.
- **Stress** (`stress_multiuser.py`, 24 client threads, output budgets of 1–512 tokens, 10% of the
  requests cancelled): see the table. Reference outputs were identical before and after every run and
  token and state usage returned to idle.

| Server | Requests | Cancellations seen | Aborted responses over budget | Other errors |
|---|---:|---:|---:|---:|
| AX tree 32, replay chain rounds (defaults) | 600 | 53 | 0 | 0 |
| | 2,000 | 137 | 1 | 0 |
| | 2,000 | 137 | not counted (corrected tool) | 0 |
| AX tree 32, state snapshots | 2,000 | 150 | 0 | 0 |
| | 4,000 | 309 | 3 | 0 |
| AX GDN replay 8 (defaults) | 600 | 51 | 1 | 0 |
| | 2,000 | 139 | 1 | 0 |
| | 2,000 | 141 | not counted (corrected tool) | 0 |
| AX GDN replay 8, SGLang verify kernels | 2,000 | 142 | 1 | 0 |
| Stock SGLang DFlash2 | 4,000 | 294 | 1 | 0 |

An aborted request can return more tokens than its budget. SGLang 0.5.23's `Req.check_finished`
finishes an aborted request before it applies the length cap, so the tokens its last speculative round
accepted stay in the response (70 of 64, 20 of 16, 9 of 7 in these runs; one to three requests in
4,000). It happened on stock SGLang DFlash2 and with and without the changes of this report.
`stress_multiuser.py` counted such a response as an error; it now skips the length check for a request
it aborted itself and still fails any other response over its budget. The 600-request run of the
replay route reported its error before the tool printed the token counts; it had one cancellation
fewer seen than sent, as the over-budget cases do.

## Not adopted

FlashInfer GDN prefill with `AX_GDN_PREFILL_POOL` and `AX_GDN_PREFILL_GRAPH` (the SM100 defaults of
`results/b200_gdn_prefill_graph`), two servers each:

| Lane | 1 client | 8 clients | One-client outputs |
|---|---:|---:|---|
| Tree 32 + replay + verify kernels | 436.1 / 366.6 / 211.5 | 1,403.7 / 1,340.6 / 826.2 | 24 / 24 equal to the tree |
| + FlashInfer prefill, pool, graph | 439.7 / 351.9 / 201.1 | 1,416.2 / 1,429.7 / 790.4 | 6 / 24 |
| Replay 8 + FlashInfer prefill, pool, graph | 321.6 / 280.0 / 176.2 | 1,411.5 / 1,383.5 / 786.7 | changed |

FlashInfer's prefill kernel changes the fp32 state the first verify starts from. Math at eight clients
gained 6–8%, but the tree lost 4.0% on math and 4.9% on chat at one client through shorter accepted
runs (8.53 and 4.55 tokens per verify against 8.98 and 4.79). The prefill settings stay SM100-only.

## A slow pod

The first pod of this session ran both engines 25–30% slower. Its GPU clock sat at a median of
1,087 MHz under load; the pod used for this report ran at 2,715 MHz at the same 600 W limit. Log
`nvidia-smi --query-gpu=clocks.current.graphics,power.draw` during a sweep before comparing numbers
across pods.

## Changes

- `AX_GDN_CHAIN_REPLAY=1` is accepted with `FC1_DFLASH_TREE`. It needs the fused tree
  (`FC1_FUSED=1`, `AX_TREE=1`) with `AX_SSM_POSITIONS` and chain width 8, and is refused with
  `AX_BTREE`, `AX_CHAIN_ATTN`, `AX_CHAIN_SCHEDULE`, `AX_POLICY_MODE=adaptive` and the parity options.
- Launch defaults on SM120: a tree launch with two or more request slots, `AX_CHAIN_WIDTH=8`,
  `AX_SSM_POSITIONS` and `--disable-radix-cache` that meets the replay launch rules gets
  `AX_GDN_CHAIN_REPLAY=1`. Any replay launch (`DFLASH` or the tree) with 128-dimension Gated-DeltaNet
  heads gets `AX_GDN_VERIFY_TILES=1`, `AX_GDN_VERIFY_VIEWS=1` and `AX_GDN_VERIFY_CONV=1`.
  `AX_GDN_CHAIN_REPLAY=0` keeps the snapshots; `0` turns each kernel off. Other capabilities keep
  their settings. The RTX 5090 is SM120 too and gets the same defaults; it was not measured here.
- `AX_GDN_VERIFY_TILES` and `AX_GDN_VERIFY_CONV` accept SM120.
- `hopper_tree_sweep.py` accepts a tree lane with replay on; `server-info.json` records which it ran.

## Files

Runner: `benchmarks/sglang/hopper_tree_sweep.py` with `AX_SWEEP_FP4_BACKEND=flashinfer_cutedsl`, lanes
`27b-nvfp4:tree32`, `:replay8` and `:stock8`. The "before" lanes ran without the new settings; two of
the six tree servers ran this change with `AX_GDN_CHAIN_REPLAY=0`. Four of the eight servers of each
defaults row set the new variables explicitly, four got them from the launch defaults. The tree lane's
launch, main flags (the harness starts `sglang.launch_server` with the plugin loaded):

```bash
AX_TREE=1 AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 AX_CHAIN_DRAFT_WIDTHS=8 AX_SSM_POSITIONS=8 \
ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 \
  --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 \
  --speculative-num-draft-tokens 16 --attention-backend flashinfer \
  --max-running-requests 8 --cuda-graph-max-bs-decode 8 --disable-radix-cache \
  --chunked-prefill-size 512 --context-length 4096 --max-total-tokens 16384
```

vLLM: the cross-engine client (`--max-num-seqs 8`, 4,096-token context, `--gpu-memory-utilization
0.90`, prefix caching off, FP32 Mamba state, `{"method": "dflash", "num_speculative_tokens": 7}`).
Stress and mixed checks: `benchmarks/sglang/stress_multiuser.py --input-ids` over the 72 benchmark
prompts with 128-token references, and `benchmarks/sglang/mixed_requests_check.py`.
