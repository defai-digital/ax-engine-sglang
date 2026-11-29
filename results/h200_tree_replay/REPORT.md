# H200 · Qwen3.8-27B NVFP4 at one to eight clients: replay chain rounds and batched trees (2026-11-29)

Qwen3.8-27B NVFP4 (ModelOpt mixed precision) with the DFlash2 drafter on one H200 SXM (SM90, driver
595.112.07). SGLang 0.5.23, torch 2.14.1, FlashInfer 0.7.2, Triton 3.8.0, humming-kernels 0.1.20,
ax-engine-sglang 0.6.2 at d7bc0b3 plus this change; Marlin FP4 backend with the Humming route
(the SM90 launch default), prefill CUDA graphs on. Stock vLLM 0.34.0rc1.dev1105+g2f170a0fe (torch
2.14.0) on the same pod.

Workload: the 128-token retest (chat-templated token IDs with thinking off, greedy, exactly 128 output
tokens; the first 8 prompts per workload at one client and 24 at two, four and eight; two sweeps per
server, the first dropped). `n` is the number of servers pooled; cells are code / math / chat.

AX launches: `--max-running-requests 8 --max-total-tokens 16384 --mem-fraction-static 0.9
--chunked-prefill-size 8192 --disable-radix-cache --disable-flashinfer-autotune`; tree lanes with
`--attention-backend triton`, `AX_CHAIN_ATTN=fa3`, `AX_CHAIN_WIDTH=8 AX_SSM_POSITIONS=8`; replay 8 with
`--attention-backend fa3`. vLLM: `--max-num-seqs 8 --max-num-batched-tokens 8192
--no-enable-prefix-caching --mamba-ssm-cache-dtype float32`, DFlash with 7 speculative tokens.

## Result

Output tok/s:

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 3 | 465.1 / 424.4 / 284.1 | 629.4 / 699.7 / 439.6 | 860.9 / 1,007.9 / 660.0 | 1,248.6 / 1,361.4 / 999.1 |
| Stock SGLang DFlash2 | 1 | 475.7 / 400.4 / 256.7 | 718.5 / 670.9 / 412.4 | 1,105.5 / 1,081.3 / 653.2 | 1,515.6 / 1,397.8 / 864.0 |
| AX GDN replay 8 | 2 | 458.5 / 387.3 / 250.3 | 681.6 / 675.6 / 415.2 | 1,158.4 / 1,112.2 / 664.4 | 1,806.6 / 1,709.7 / 1,094.2 |
| **AX tree 32, state snapshots (default)** | 3 | 569.9 / 469.7 / 296.5 | 739.8 / 718.3 / 429.1 | 1,098.5 / 1,064.1 / 651.2 | 1,695.5 / 1,683.5 / 1,020.3 |
| AX tree 32, replay chain rounds | 2 | 574.8 / 475.8 / 296.3 | 690.8 / 687.2 / 413.4 | 1,060.4 / 1,076.0 / 660.3 | 1,837.2 / 1,689.8 / 1,074.2 |
| AX tree 32, replay, batched trees for 2..8 | 2 | 582.1 / 468.1 / 297.3 | 840.1 / 761.5 / 424.7 | 1,212.7 / 1,167.9 / 644.7 | 1,638.6 / 1,559.0 / 870.1 |
| AX tree 16, replay, batched trees for 2..8 | 2 | 642.5 / 483.5 / 299.8 | 773.4 / 744.4 / 421.3 | 1,221.8 / 1,208.6 / 678.1 | 1,850.0 / 1,803.2 / 1,018.6 |
| AX tree 32, snapshots, batched trees for 2..4 | 1 | 554.5 / 446.3 / 284.8 | 832.2 / 756.6 / 412.9 | 1,242.5 / 1,122.4 / 640.7 | 1,760.8 / 1,757.0 / 1,023.8 |
| AX tree 32, snapshots, batched trees for 2..8 | 1 | 579.8 / 459.9 / 291.5 | 799.8 / 765.1 / 425.2 | 1,199.5 / 1,148.1 / 648.1 | 1,471.1 / 1,645.7 / 867.3 |

Mean request time, ms:

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 3 | 275.1 / 301.5 / 450.5 | 400.0 / 358.0 / 580.0 | 553.1 / 493.1 / 741.6 | 687.8 / 712.8 / 924.0 |
| Stock SGLang DFlash2 | 1 | 268.9 / 319.6 / 498.4 | 344.9 / 371.6 / 613.8 | 431.0 / 458.8 / 738.9 | 603.2 / 648.2 / 1,061.1 |
| AX GDN replay 8 | 2 | 279.1 / 330.4 / 511.2 | 358.8 / 370.1 / 614.7 | 413.4 / 444.5 / 733.1 | 486.6 / 544.9 / 832.2 |
| **AX tree 32, state snapshots (default)** | 3 | 224.6 / 272.4 / 431.6 | 334.6 / 349.0 / 594.6 | 428.9 / 467.1 / 742.9 | 513.0 / 567.4 / 905.4 |
| AX tree 32, replay chain rounds | 2 | 222.6 / 268.9 / 432.0 | 356.8 / 368.2 / 614.8 | 429.0 / 464.1 / 738.2 | 481.3 / 558.3 / 843.7 |
| AX tree 32, replay, batched trees for 2..8 | 2 | 219.8 / 273.3 / 430.7 | 301.0 / 330.1 / 600.1 | 380.4 / 422.3 / 759.4 | 545.0 / 620.2 / 1,063.6 |
| AX tree 16, replay, batched trees for 2..8 | 2 | 199.3 / 264.7 / 427.1 | 318.6 / 340.2 / 605.0 | 377.4 / 411.8 / 711.7 | 459.2 / 540.7 / 895.9 |
| AX tree 32, snapshots, batched trees for 2..4 | 1 | 230.7 / 286.7 / 449.3 | 303.8 / 335.9 / 613.8 | 382.2 / 439.7 / 763.3 | 490.6 / 541.2 / 893.0 |
| AX tree 32, snapshots, batched trees for 2..8 | 1 | 220.6 / 278.2 / 439.0 | 307.1 / 330.9 / 600.0 | 390.0 / 432.9 / 757.8 | 567.7 / 590.4 / 1,064.6 |

Mean request time against same-pod vLLM (positive is faster):

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock SGLang DFlash2 | 1 | +2.3 / −5.7 / −9.6% | +16.0 / −3.7 / −5.5% | +28.3 / +7.5 / +0.4% | +14.0 / +10.0 / −12.9% |
| AX GDN replay 8 | 2 | −1.4 / −8.7 / −11.9% | +11.5 / −3.3 / −5.6% | +33.8 / +10.9 / +1.2% | +41.3 / +30.8 / +11.0% |
| **AX tree 32, state snapshots (default)** | 3 | **+22.5 / +10.7 / +4.4%** | **+19.5 / +2.6 / −2.5%** | **+29.0 / +5.6 / −0.2%** | **+34.1 / +25.6 / +2.1%** |
| AX tree 32, replay chain rounds | 2 | +23.6 / +12.1 / +4.3% | +12.1 / −2.8 / −5.7% | +28.9 / +6.3 / +0.5% | +42.9 / +27.7 / +9.5% |
| AX tree 32, replay, batched trees for 2..8 | 2 | +25.2 / +10.3 / +4.6% | +32.9 / +8.5 / −3.3% | +45.4 / +16.8 / −2.3% | +26.2 / +14.9 / −13.1% |
| AX tree 16, replay, batched trees for 2..8 | 2 | +38.1 / +13.9 / +5.5% | +25.6 / +5.2 / −4.1% | +46.6 / +19.7 / +4.2% | +49.8 / +31.8 / +3.1% |
| AX tree 32, snapshots, batched trees for 2..4 | 1 | +19.3 / +5.2 / +0.3% | +31.7 / +6.6 / −5.5% | +44.7 / +12.1 / −2.8% | +40.2 / +31.7 / +3.5% |
| AX tree 32, snapshots, batched trees for 2..8 | 1 | +24.7 / +8.4 / +2.6% | +30.3 / +8.2 / −3.3% | +41.8 / +13.9 / −2.1% | +21.2 / +20.7 / −13.2% |

## Reading

- **The default tree server leads vLLM on ten of twelve cells** and trails on chat at two clients
  (−2.5%) and at four (−0.2%). Two and four clients had not been measured on this card before. No
  measured launch leads on chat at two clients: the best is −2.5%.
- **Replay chain rounds are not a default on SM90.** With `AX_CHAIN_ATTN=fa3` (accepted with replay
  from this change), mean request time against the default is +6.6 / +1.6 / +7.3% at eight clients
  and −6.2 / −5.2 / −3.3% at two; one and four clients are unchanged, and the server's peak memory
  falls from 45.1 to 35.0 GB. Set `AX_GDN_CHAIN_REPLAY=1` for an eight-client or memory-bound server.
- **Batched trees are not a default on SM90.** With replay and 32 nodes, mean request time against
  the default is +11.2 / +5.7 / −0.9% at two clients, +12.7 / +10.6 / −2.2% at four and −5.9 / −8.5 /
  −14.9% at eight, where a batch of eight trees replaces a chain round. `AX_BTREE=4` with snapshots
  kept eight clients (+4.6 / +4.8 / +1.4%) on the one server that measured it.
- 16-node trees with replay and batched trees were the fastest launch on code and math at one, four
  and eight clients. One-client outputs on this card are not repeatable between servers (two servers
  of the replay tree launch matched the first default server on 12 and 15 of 24 prompts, and the
  default's own servers disagree), so the one-client gain of the 16-node tree over the 32-node tree
  (+12.7% on code) is a different tree, not the same output faster.
- A third vLLM server started by the queue ran without a drafter (the runner did not recognise the
  `-r3` replica name; 111 tok/s on every workload) and is excluded; a fourth replaced it.

## Radix cache

`benchmarks/sglang/radix_multiturn.py`, 16 conversations per client count, server started without
`--disable-radix-cache` (see `results/sm120_batched_trees/REPORT.md` for the method):

| Server | Client counts | Checkpoints served | Warm first token = flushed | Top token, warm against flushed: median / max (nats) |
|---|---|---:|---:|---:|
| Stock SGLang DFlash2 | 1, 2, 8 | 48 / 48 | 48 / 48 | 0.006 / 0.07 |
| AX GDN replay 8 | 1, 2, 8 | 48 / 48 | 48 / 48 | 0.006 / 0.25 |
| AX tree 32, snapshots for chain rounds | 1, 2, 8 | 48 / 48 | 48 / 48 | 0.007 / 0.13 |
| AX tree 32, replay, batched trees for 2..8 | 1, 2, 4, 8 | 64 / 64 | 64 / 64 | 0.008 / 0.22 |

Every decode checkpoint was served and every warm first token equalled the flushed one. The GPU
checkpoint test (`tests/gpu_btree_kernels.py`, 16 and 32 nodes) passed on this card.

Raw sweeps, server logs, launch records and radix reports are under `raw/` (not in Git).
