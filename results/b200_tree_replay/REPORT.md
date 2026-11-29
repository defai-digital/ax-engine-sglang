# B200 · Qwen3.8-27B NVFP4 at one to eight clients: the tree server with replay chain rounds (2026-11-29)

Qwen3.8-27B NVFP4 (ModelOpt mixed precision) with the DFlash2 drafter on one B200 (SM100, 183,359 MiB,
driver 595.112.07). SGLang 0.5.23, torch 2.14.1, FlashInfer 0.7.2, Triton 3.8.0, ax-engine-sglang 0.6.2
at d7bc0b3 plus this change, FlashInfer cute-dsl FP4 GEMMs, prefill CUDA graphs on. Stock vLLM
0.34.0rc1.dev1105+g2f170a0fe (torch 2.14.0, FlashInfer 0.7.4) on the same pod.

Workload: the 128-token retest (chat-templated token IDs with thinking off, greedy, exactly 128 output
tokens; the first 8 prompts per workload at one client and 24 at two, four and eight; two sweeps per
server, the first dropped). `n` is the number of servers pooled; cells are code / math / chat. Lanes are
compared on the mean request time, because the tok/s of one sweep depends on when its last request ends.

AX launches: `--max-running-requests 8 --max-total-tokens 16384 --mem-fraction-static 0.9
--chunked-prefill-size 8192 --disable-radix-cache --disable-flashinfer-autotune`. Tree lanes:
`--attention-backend triton --speculative-draft-attention-backend trtllm_mha`, tree 32 with
`AX_CHAIN_WIDTH=8 AX_SSM_POSITIONS=8 AX_CHAIN_ATTN=trtllm_mha`. Replay 8 and stock SGLang:
`--attention-backend trtllm_mha`. vLLM: `--max-num-seqs 8 --max-num-batched-tokens 8192
--no-enable-prefix-caching --mamba-ssm-cache-dtype float32`, DFlash with 7 speculative tokens.

## What changed

On a B200 the tree server led at one client and trailed AX GDN replay 8 by 15-26% from two clients, so
a server had to choose. Three launch defaults that the standalone replay route already had now apply to
the tree server on SM100:

1. **GDN prefill in place and in the prefill graph** (`AX_GDN_PREFILL_POOL`, `AX_GDN_PREFILL_GRAPH`).
   The tree server ran every Gated-DeltaNet layer of a prefill eagerly.
2. **Replay chain rounds** (`AX_GDN_CHAIN_REPLAY=1`, the SM120 default since 0.6.2): chain rounds write
   SGLang's ReplaySSM ring and fold the accepted prefix instead of one state snapshot per position.
   The startup rule that refused replay together with `AX_CHAIN_ATTN` is gone: ring verify and fold
   belong to the GDN backend whichever attention backend the private chain runners use.
3. **The ring verify kernels** (`AX_GDN_VERIFY_VIEWS`, `AX_GDN_VERIFY_CONV`) for those chain rounds.

A launch that gives only `AX_CHAIN_ATTN=trtllm_mha` logs all of them as `[auto: ...]`.

## Result

Output tok/s:

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 4 | 748.2 / 624.6 / 412.3 | 994.8 / 926.1 / 596.9 | 1,331.2 / 1,396.5 / 926.0 | 2,080.3 / 2,190.7 / 1,449.6 |
| Stock SGLang DFlash2 | 1 | 707.6 / 594.6 / 377.9 | 958.8 / 922.4 / 580.7 | 1,548.2 / 1,478.3 / 927.5 | 2,564.3 / 2,168.9 / 1,357.6 |
| AX GDN replay 8 | 5 | 858.7 / 761.3 / 470.7 | 1,254.0 / 1,273.3 / 757.8 | 2,075.7 / 2,224.2 / 1,348.2 | 3,087.0 / 3,434.8 / 2,128.8 |
| AX tree 32, 0.6.2 launch (snapshots, eager GDN prefill) | 1 | 842.9 / 699.4 / 435.8 | 1,089.5 / 1,053.8 / 586.4 | 1,567.6 / 1,702.4 / 1,033.0 | 2,769.2 / 2,718.1 / 1,569.1 |
| + GDN prefill pool and graph | 2 | 1,050.9 / 836.3 / 485.9 | 1,173.8 / 1,187.6 / 661.5 | 1,869.1 / 1,984.2 / 1,162.2 | 2,522.6 / 3,051.9 / 1,758.6 |
| + replay chain rounds | 2 | 1,052.8 / 837.3 / 485.6 | 1,256.6 / 1,278.3 / 722.4 | 2,166.4 / 2,205.2 / 1,297.4 | 3,262.9 / 3,408.7 / 2,104.9 |
| **+ ring verify views and conv: AX tree 32, SM100 defaults** | 4 | **1,087.7 / 870.3 / 501.6** | **1,312.2 / 1,327.2 / 754.1** | **2,162.6 / 2,259.4 / 1,310.0** | **3,295.9 / 3,494.4 / 2,088.3** |
| SM100 defaults + `--prefill-attention-backend trtllm_mha` | 6 | 1,094.8 / 894.1 / 519.1 | 1,331.3 / 1,309.4 / 772.6 | 2,267.3 / 2,253.4 / 1,347.7 | 3,253.8 / 3,500.4 / 2,074.1 |
| Replay chain rounds on triton (no `AX_CHAIN_ATTN`), prefill graph | 2 | 1,052.9 / 838.5 / 486.4 | 1,211.3 / 1,213.4 / 701.1 | 1,879.8 / 2,101.5 / 1,231.5 | 3,143.0 / 3,263.2 / 1,997.5 |

Mean request time, ms:

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 4 | 170.7 / 204.6 / 310.1 | 256.2 / 270.1 / 422.7 | 342.1 / 353.8 / 535.6 | 403.8 / 439.0 / 643.4 |
| Stock SGLang DFlash2 | 1 | 180.5 / 214.9 / 338.3 | 260.2 / 274.6 / 439.9 | 304.1 / 333.2 / 523.9 | 344.8 / 425.2 / 675.3 |
| AX GDN replay 8 | 5 | 148.7 / 167.7 / 271.6 | 192.1 / 195.9 / 332.2 | 212.4 / 221.6 / 359.2 | 260.9 / 269.5 / 425.3 |
| AX tree 32, 0.6.2 launch | 1 | 151.4 / 182.6 / 293.3 | 228.0 / 239.3 / 431.8 | 276.5 / 295.4 / 465.7 | 305.1 / 362.8 / 577.1 |
| + GDN prefill pool and graph | 2 | 121.4 / 152.7 / 263.1 | 208.0 / 209.4 / 382.1 | 238.0 / 250.7 / 416.5 | 309.1 / 315.6 / 518.8 |
| + replay chain rounds | 2 | 121.2 / 152.5 / 263.2 | 196.3 / 197.9 / 347.1 | 216.6 / 226.3 / 370.5 | 269.6 / 281.0 / 445.4 |
| **AX tree 32, SM100 defaults** | 4 | **117.3 / 146.7 / 254.8** | **187.8 / 190.7 / 333.2** | **212.2 / 220.5 / 367.1** | **261.5 / 275.0 / 438.2** |
| SM100 defaults + trtllm_mha prefill | 6 | 116.5 / 142.8 / 246.2 | 184.2 / 191.0 / 329.5 | 203.6 / 219.8 / 359.4 | 253.9 / 267.6 / 442.1 |
| Replay chain rounds on triton, prefill graph | 2 | 121.1 / 152.3 / 262.8 | 204.3 / 206.4 / 357.6 | 231.1 / 233.4 / 388.4 | 279.8 / 292.1 / 462.4 |

Mean request time against same-pod vLLM (positive is faster):

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock SGLang DFlash2 | 1 | −5.4 / −4.8 / −8.3% | −1.5 / −1.6 / −3.9% | +12.5 / +6.2 / +2.2% | +17.1 / +3.2 / −4.7% |
| AX GDN replay 8 | 5 | +14.8 / +22.0 / +14.2% | +33.4 / +37.9 / +27.2% | +61.1 / +59.6 / +49.1% | +54.8 / +62.9 / +51.3% |
| AX tree 32, 0.6.2 launch | 1 | +12.8 / +12.0 / +5.7% | +12.4 / +12.9 / −2.1% | +23.7 / +19.8 / +15.0% | +32.4 / +21.0 / +11.5% |
| + GDN prefill pool and graph | 2 | +40.6 / +34.0 / +17.9% | +23.2 / +29.0 / +10.6% | +43.7 / +41.1 / +28.6% | +30.6 / +39.1 / +24.0% |
| + replay chain rounds | 2 | +40.9 / +34.2 / +17.8% | +30.5 / +36.5 / +21.8% | +57.9 / +56.3 / +44.6% | +49.8 / +56.2 / +44.5% |
| **AX tree 32, SM100 defaults** | 4 | **+45.6 / +39.5 / +21.7%** | **+36.4 / +41.7 / +26.9%** | **+61.2 / +60.4 / +45.9%** | **+54.4 / +59.7 / +46.8%** |
| SM100 defaults + trtllm_mha prefill | 6 | +46.5 / +43.3 / +26.0% | +39.1 / +41.4 / +28.3% | +68.0 / +60.9 / +49.0% | +59.0 / +64.0 / +45.5% |
| Replay chain rounds on triton, prefill graph | 2 | +41.0 / +34.4 / +18.0% | +25.4 / +30.9 / +18.2% | +48.0 / +51.6 / +37.9% | +44.3 / +50.3 / +39.2% |

The tree server against AX GDN replay 8 (positive is faster):

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| AX tree 32, 0.6.2 launch | 1 | −1.8 / −8.1 / −7.4% | −15.7 / −18.1 / −23.1% | −23.2 / −25.0 / −22.9% | −14.5 / −25.7 / −26.3% |
| + GDN prefill pool and graph | 2 | +22.5 / +9.9 / +3.2% | −7.6 / −6.5 / −13.1% | −10.8 / −11.6 / −13.8% | −15.6 / −14.6 / −18.0% |
| + replay chain rounds | 2 | +22.7 / +10.0 / +3.2% | −2.1 / −1.0 / −4.3% | −2.0 / −2.1 / −3.1% | −3.2 / −4.1 / −4.5% |
| **AX tree 32, SM100 defaults** | 4 | **+26.7 / +14.4 / +6.6%** | **+2.3 / +2.7 / −0.3%** | **+0.1 / +0.5 / −2.1%** | **−0.2 / −2.0 / −2.9%** |
| SM100 defaults + trtllm_mha prefill | 6 | +27.6 / +17.5 / +10.3% | +4.3 / +2.6 / +0.8% | +4.3 / +0.8 / −0.1% | +2.7 / +0.7 / −3.8% |
| Replay chain rounds on triton, prefill graph | 2 | +22.8 / +10.2 / +3.3% | −6.0 / −5.1 / −7.1% | −8.1 / −5.1 / −7.5% | −6.8 / −7.8 / −8.0% |

Mean first-token time, ms:

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 4 | 51 / 51 / 57 | 90 / 88 / 85 | 113 / 104 / 106 | 142 / 144 / 124 |
| Stock SGLang DFlash2 | 1 | 42 / 42 / 42 | 54 / 54 / 58 | 65 / 68 / 59 | 78 / 90 / 119 |
| AX GDN replay 8 | 5 | 21 / 20 / 20 | 28 / 28 / 28 | 31 / 29 / 29 | 41 / 35 / 32 |
| AX tree 32, 0.6.2 launch | 1 | 57 / 57 / 56 | 46 / 44 / 65 | 55 / 51 / 49 | 60 / 63 / 52 |
| **AX tree 32, SM100 defaults** | 4 | 25 / 24 / 25 | 32 / 31 / 30 | 36 / 33 / 32 | 48 / 35 / 36 |
| SM100 defaults + trtllm_mha prefill | 6 | 24 / 23 / 23 | 30 / 30 / 29 | 33 / 32 / 30 | 42 / 38 / 59 |

## Reading

- **The tree server with the SM100 defaults leads same-pod vLLM on every cell**, by 21.7-45.6% at one
  client and 45.9-61.2% at four. It now serves two to eight clients within 3% of AX GDN replay 8
  (it was 15-26% behind) and stays 26.7 / 14.4 / 6.6% ahead of it at one client, so one launch covers
  one to eight clients. Replay 8 keeps 2-3% at eight clients on math and chat.
- **This pod's vLLM was slower than the earlier B200 pod's.** The same vLLM build and launch served
  832.5 / 691.2 / 448.1 tok/s at one client and 2,644.6 / 2,764.4 / 1,783.5 at eight in
  `results/b200_gdn_prefill_break` (five servers); here its first token took 51 ms at one client
  against 30 ms there, while AX replay 8 measured the same on both pods (858.7 / 761.3 / 470.7 here,
  835.3 / 740.7 / 457.6 there). An earlier pod (`results/b200_prefill_graph`) measured vLLM as this one
  does: 750.8 / 627.5 / 417.3 and 2,034.3 / 2,179.9 / 1,531.6. The four vLLM servers here agree within 1% at one client, and a fifth
  replay 8 server after them matched the first three, so the pod did not drift. Against the earlier
  pod's vLLM request times the tree server with the SM100 defaults is +30.8 / +26.0 / +12.0% at one
  client and +14.3 / +23.5 / +18.4% at eight, and replay 8 is +3.2 / +10.2 / +5.0% and +14.5 / +26.0 /
  +22.0%.
- **Each step, by mean request time.** The prefill graph took the tree server's first token at one
  client from 57 to 27 ms and its requests 24.7 / 19.6 / 11.5% faster. Replay chain rounds added 6.0 /
  5.8 / 10.1% at two clients and 14.7 / 12.3 / 16.5% at eight, and 10 GB less memory (35.4 against
  45.5 GB peak). The ring verify kernels added another 4.5 / 3.8 / 4.2% at two clients and 3.1 / 2.2 /
  1.6% at eight. One-client greedy
  outputs are identical on 24 / 24 prompts through all three steps, and between the hand-set launch
  and the two no-flag servers.
- **`AX_CHAIN_ATTN=trtllm_mha` still matters with replay.** Without it the replay chain rounds run on
  the triton backend and the launch is 5-8% behind replay 8 from two clients.
- **`--prefill-attention-backend trtllm_mha` is an option, not a default.** Over six servers it is
  0.7 / 2.7 / 3.5% faster than the SM100 defaults at one client and 4.2 / 0.3 / 2.1% at four, and level at
  eight. Its outputs differ from triton prefill (identical among its own six servers), and one of the
  six servers held the first eight chat requests of its eight-client sweep for 0.45 s (without that
  server: +2.3 / +0.7 / −1.2% against replay 8 at eight clients instead of +2.7 / +0.7 / −3.8%).
- A third vLLM server started by the queue ran without a drafter (the runner did not recognise the
  `-r3` replica name) and is excluded; two more replaced it.

## Batched trees

`AX_BTREE` is not a launch default on SM100. Two servers each ran the SM100 defaults with `AX_BTREE=8`
and with `AX_BTREE=4` (32-node trees), with one more server of the defaults between them as a control.
Mean request time against the four servers of the SM100 defaults, positive is faster, code / math /
chat:

| Lane | Servers | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Control (SM100 defaults) | 1 | −1.0 / −1.2 / −0.2% | +0.4 / −0.2 / −0.0% | +2.1 / −1.3 / −1.1% | −2.3 / −0.9 / −0.7% |
| + `AX_BTREE=8` | 2 | +0.3 / +0.3 / −0.2% | +6.7 / −0.7 / −9.6% | +1.0 / −5.1 / −13.1% | −6.9 / −8.1 / −18.1% |
| + `AX_BTREE=4` | 2 | −0.7 / −0.8 / −0.1% | +6.6 / +1.4 / −10.8% | +3.4 / −2.9 / −11.7% | −3.3 / +0.6 / −3.2% |

Output tok/s with `AX_BTREE=8`: 1,399.7 / 1,304.4 / 685.9 at two clients, 2,196.9 / 2,099.3 / 1,144.7 at
four, 3,140.4 / 3,156.7 / 1,716.1 at eight; with `AX_BTREE=4`: 1,397.7 / 1,315.0 / 676.9, 2,253.7 /
2,168.0 / 1,158.5, 3,291.7 / 3,523.8 / 1,942.3. One tree per request is 6.7% faster on code at two
clients and 10-18% slower on chat from two clients (3% slower at eight with `AX_BTREE=4`, where a
full batch runs chain rounds). Peak memory is unchanged (35.4 GB) and one-client outputs are identical
on 24 / 24 prompts. On SM120 the same setting is a gain on every workload up to four clients
(`results/sm120_batched_trees/REPORT.md`). The cause of the difference was not measured.

## Validation

- `stress_multiuser.py` on a no-flag launch (SM100 defaults, radix cache off): 2,000 requests with
  cancellations, 0 errors, 67 aborts seen, the 24 reference outputs identical before and after.
  `mixed_requests_check.py` (greedy, sampled, grammar and logprob requests in one batch) passed.
- The same two checks on the launch with `--prefill-attention-backend trtllm_mha`: 1,000 requests,
  0 errors, 35 aborts seen, references identical; mixed check passed.
- `tests/gpu_btree_kernels.py`, 16 and 32 nodes, passed on this card.

## Radix cache

`benchmarks/sglang/radix_multiturn.py`, 16 conversations per client count, servers started without
`--disable-radix-cache` (method in `results/sm120_batched_trees/REPORT.md`):

| Server | Client counts | Checkpoints served | Warm first token = flushed | Top-token probability, warm against flushed: median / max |
|---|---|---:|---:|---:|
| Stock SGLang DFlash2 | 1, 2, 8 | 48 / 48 | 47 / 48 | 0.015 / 0.33 |
| AX GDN replay 8 | 1, 2, 8 | 48 / 48 | 48 / 48 | 0.020 / 0.18 |
| AX tree 32, snapshots for chain rounds | 1, 2, 8 | 48 / 48 | 48 / 48 | 0.024 / 0.23 |
| AX tree 32, replay, batched trees for 2..8 | 1, 2, 4, 8 | 64 / 64 | 64 / 64 | 0.023 / 0.16 |
| AX tree 32, SM100 defaults | 1, 2, 8 | 48 / 48 | 47 / 48 | 0.024 / 0.23 |
| AX tree 32, SM100 defaults, second server | 1, 2, 8 | 48 / 48 | 48 / 48 | 0.026 / 0.23 |
| AX tree 32, SM100 defaults + trtllm_mha prefill | 1, 2, 8 | 48 / 48 | 48 / 48 | 0.024 / 0.20 |

Every decode checkpoint was served on stock and on every AX launch. The one unequal first token on
stock and on the defaults is a near-tie (0.62 against 0.45 and 0.43).

**Calibration by fault injection.** Two builds with a deliberate error were measured the same way:
the batched tree commit writing the checkpoint of the node before the boundary, and the replay fold
stopping one token early.

| Comparison | Faulty tree checkpoint | Faulty replay fold | Correct build |
|---|---:|---:|---:|
| Warm against flushed, top-token probability: median / max | 0.032 / 0.26 | 0.015 / 0.22 | 0.020-0.026 / 0.16-0.23 (stock 0.015 / 0.33) |
| Warm against the correct build's warm request, same first turn: max, nats | 0.13 / 0.32 / 0.49 (1 / 2 / 4 clients, 16 of 16 each) | 0.38 / 0.13 (1 / 8 clients, 16 and 4 of 16) | 0.0000 |
| 48-token continuations equal to the correct build's | 5 of 48 | 3 of 20 | all |

- **Warm against flushed does not see a checkpoint that is one position off**: the faulty builds stay
  inside stock SGLang's own spread. It shows that a checkpoint was written and belongs to the request.
- **Warm against warm does.** On conversations whose first turn gave the same tokens, two servers'
  warm requests have the same input and differ only in the restored checkpoint. Two servers of the
  SM100 defaults agreed to 0.0000 nats with identical continuations on all comparable conversations
  (16 / 16 at one client, 7 / 16 at two, 6 / 16 at eight); the tree server with state snapshots and the
  one with replay chain rounds agreed to 0.0000 as well (16 / 16, 4 / 16, 1 / 16), so the replay fold
  writes the checkpoint the snapshots wrote; the faulty builds differed by 0.13-0.49 nats.
- `radix_multiturn.py` now passes on the probability difference (stock passes), and takes
  `--reference REPORT` for the warm-against-warm comparison.
- Stock SGLang is not a reference for the AX launches on this card: the SM100 defaults change the
  prefill kernels, so first turns and flushed requests already differ (one comparable conversation of
  48, 0.08 nats between the two flushed requests). On the RTX PRO 6000, where they do not, AX chain
  rounds matched stock's checkpoints to 0.0000 nats.

Raw sweeps, server logs, launch records and radix reports are under `raw/` (not in Git).
