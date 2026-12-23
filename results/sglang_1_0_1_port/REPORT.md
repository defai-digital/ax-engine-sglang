# AX Engine 1.1.0 on SGLang 1.0.1

Run on 2026-12-23. AX Engine 1.1.0 was compared with stock SGLang 1.0.1 and with
the published AX Engine 1.0.1. The target was `RadixArk/Qwen3.8-27B-NVFP4`. The drafters were
`incoai/Qwen3.8-27B-DFlash2` and
`AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4`.

| | AX 1.1.0 | AX 1.0.1 |
|---|---|---|
| SGLang | 1.0.1 | 1.0.0 |
| PyTorch | 2.15.0, CUDA 13.4 | 2.14.1, CUDA 13.0 |
| FlashInfer | 0.7.7 | 0.7.4 |
| Triton | 3.9.0 | 3.8.0 |

| GPU | Compute capability | Driver | Power limit |
|---|---|---|---:|
| B200 | SM100 | 595.112.13 | 1,000 W |
| H200 | SM90 | 595.112.07 | 700 W |
| RTX PRO 6000 Blackwell Server Edition | SM120 | 595.112.07 | 600 W |
| GeForce RTX 5090 | SM120 | 595.112.13 | 575 W |
| Jetson Thor | SM110 | 595.78 | 120 W mode |

## Summary

- AX 1.1.0 was faster than stock SGLang 1.0.1 on every GPU, with both drafters,
  at one client and with grouped clients.
- With DFlash2 the lead at eight clients was 6.0% on a B200, 14.2% on an H200,
  25.8% on an RTX PRO 6000 and 35.5% on a Jetson Thor. On an RTX 5090 it was
  22.2% at two clients.
- Part of that lead is one scheduler flag that stock users can set themselves.
  With `--min-free-slots-delay 1` on the stock server too, the lead fell to 5.4%
  on the H200 and 19.5% on the RTX PRO 6000. This was not measured on the B200,
  where the flag could explain most of the 6.0%.
- Stock SGLang 1.0.1 cannot load the NVFP4 Tendem drafter. The stock Tendem
  rows use the BF16 drafter.
- Against AX 1.0.1, 1.1.0 was about 4% faster with eight clients on the B200. The
  H200 and the Jetson Thor showed no measurable change.
- DFlash2 at one client was about 4% slower than on 1.0.1 on the RTX PRO 6000 and
  the RTX 5090. Fewer draft tokens were accepted per round. On the RTX PRO 6000
  the cause was that 1.1.0 wrote texts that are harder to draft.
- The kernel checks passed on all five GPUs, with one exception on the B200
  that the published 1.0.1 shares.
- On the RTX PRO 6000, greedy texts of batched requests now depend on the order
  in which the requests arrive. The likely cause is rounding in PyTorch's BF16
  matrix product.

## Stock SGLang 1.0.1 against AX 1.1.0

Both ran from the same Python environment on the same GPU, one server at a
time. Stock servers started with `SGLANG_PLUGINS=none python -m
sglang.launch_server`, so no AX code was loaded, and kept SGLang's own defaults.
AX servers started with `ax-engine-sglang serve --ax-auto`. Both had the same
request slots, seed 42, no prefix cache and an empty FlashInfer autotune cache.

| | B200, H200, RTX PRO 6000 | RTX 5090 | Jetson Thor |
|---|---|---|---|
| Request slots | 8 | 2 with DFlash2, 4 with Tendem | 8 |
| Grouped clients | 8 | 2 and 4 | 8 |
| Grouped load | 200 prompts, 256 tokens, four orders | the same | 100 prompts, 128 tokens, three orders |
| One client | 200 prompts, 128 tokens | the same | 50 prompts, 128 tokens |
| Memory flags on both sides | none | [the documented 32 GB settings](../../README.md#gpu-memory) | 32,768 KV tokens, 4,096-token context |

The lanes without speculation used one order and fewer one-client prompts (60,
or 25 on the Thor). Output is greedy with a fixed length. Throughput is output
tokens over wall time, with prefill and local HTTP, without startup and warm-up.

| GPU | Drafter | 1 client | Grouped clients | Grouped, stock with delay 1 |
|---|---|---:|---:|---:|
| B200 | DFlash2 | +16.7% [+13.1, +20.5] | +6.0% [+2.8, +9.3] (8) | not run |
| B200 | Tendem | +20.2% [+17.3, +23.1] | +8.6% [+5.9, +11.3] (8) | not run |
| H200 | DFlash2 | +6.6% [+3.9, +9.4] | +14.2% [+11.7, +16.8] (8) | +5.4% [+3.4, +7.4] |
| H200 | Tendem | +10.8% [+8.4, +13.0] | +17.0% [+14.9, +19.1] (8) | not run |
| RTX PRO 6000 | DFlash2 | +26.4% [+22.1, +30.3] | +25.8% [+22.1, +29.8] (8) | +19.5% [+16.0, +23.2] |
| RTX PRO 6000 | Tendem | +41.6% [+38.0, +45.0] | +33.3% [+29.7, +36.8] (8) | not run |
| RTX 5090 | DFlash2 | +26.2% [+22.5, +30.0] | +22.2% [+18.8, +25.7] (2) | not run |
| RTX 5090 | Tendem | +37.1% [+33.4, +40.9] | +24.4% [+21.5, +27.2] (4) | not run |
| Jetson Thor | DFlash2 | +42.2% [+37.2, +47.1] | +35.5% [+31.0, +40.3] (8) | not run |
| Jetson Thor | Tendem | +64.0% [+57.4, +71.3] | +46.0% [+42.0, +50.1] (8) | not run |

The gain compares mean request times with the faster stock block size at that
client count. The 95% intervals come from resampling the prompts. They do not
cover differences between servers, because each row is one server.

What the comparison includes:

- **Scheduling.** With eight slots SGLang holds a new prefill until two slots
  are free. `--ax-auto` sets `--min-free-slots-delay 1`. The rows with
  "delay 1" give the stock server the same flag. It made stock 8.6% faster on
  the H200 and 5.3% on the RTX PRO 6000.
- **Draft shape.** At one client AX verifies a 32-node tree and accepts 5.6 to
  6.6 tokens per round, against 3.9 to 4.5 for the stock chain. With eight
  clients the B200 and the H200 run chains of eight, as stock does, and accept
  the same number of tokens. Their gain there comes from kernels and scheduling.
- **Drafter precision.** Stock stops on the NVFP4 Tendem drafter with
  `param_data.shape=torch.Size([1024, 2560]), loaded_weight.shape=torch.Size([1024, 5120])`,
  on all five GPUs. Its Tendem rows use the BF16 drafter
  `AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2`.
- **Kernel choice.** On the H200 AX runs the NVFP4 layers with Humming and stock
  with its own choice. On the B200 stock picked `trtllm_mha` attention.

This compares two complete launches. It does not isolate single AX features.

### B200

| Route | Drafter | 1 client (tok/s) | Grouped (tok/s) | Clients | Range over the orders | Tokens per round, 1 client / grouped |
|---|---|---:|---:|---:|---:|---:|
| Stock, no speculation | none | 192.8 | 1,342.1 | 8 | one order | — / — |
| Stock, block 8 | DFlash2 | 454.3 | 1,971.2 | 8 | 1,966.2 to 1,976.5 | 3.97 / 3.81 |
| Stock, block 16 | DFlash2 | 423.2 | 1,773.5 | 8 | 1,757.9 to 1,781.4 | 4.29 / 4.31 |
| **AX 1.1.0** | DFlash2 | 530.3 | 2,091.2 | 8 | 2,048.1 to 2,133.8 | 5.70 / 3.77 |
| Stock, block 8 | Tendem BF16 | 475.9 | 2,076.8 | 8 | 2,039.7 to 2,104.3 | 4.12 / 3.96 |
| **AX 1.1.0** | Tendem NVFP4 | 571.8 | 2,260.8 | 8 | 2,247.4 to 2,291.1 | 6.02 / 3.97 |

![B200 throughput of stock SGLang v1.0.1 and AX Engine v1.1.0 with the DFlash2 and Tendem drafters.](../../docs/figures/b200-sglang-1-0-1-throughput.svg)

### H200

| Route | Drafter | 1 client (tok/s) | Grouped (tok/s) | Clients | Range over the orders | Tokens per round, 1 client / grouped |
|---|---|---:|---:|---:|---:|---:|
| Stock, no speculation | none | 109.7 | 782.1 | 8 | one order | — / — |
| Stock, block 8 | DFlash2 | 308.2 | 1,252.0 | 8 | 1,244.3 to 1,258.6 | 4.05 / 3.96 |
| Stock, block 16 | DFlash2 | 300.6 | 925.6 | 8 | 914.3 to 943.7 | 4.45 / 4.34 |
| Stock, block 8, delay 1 | DFlash2 | not run | 1,359.5 | 8 | 1,350.5 to 1,369.3 | — / 3.94 |
| **AX 1.1.0** | DFlash2 | 328.7 | 1,435.8 | 8 | 1,406.1 to 1,460.2 | 5.89 / 3.87 |
| Stock, block 8 | Tendem BF16 | 313.5 | 1,292.3 | 8 | 1,276.1 to 1,304.3 | 4.13 / 4.07 |
| **AX 1.1.0** | Tendem NVFP4 | 347.3 | 1,508.5 | 8 | 1,501.2 to 1,517.9 | 6.16 / 4.04 |

![H200 throughput of stock SGLang v1.0.1 and AX Engine v1.1.0 with the DFlash2 and Tendem drafters.](../../docs/figures/h200-sglang-1-0-1-throughput.svg)

### RTX PRO 6000

| Route | Drafter | 1 client (tok/s) | Grouped (tok/s) | Clients | Range over the orders | Tokens per round, 1 client / grouped |
|---|---|---:|---:|---:|---:|---:|
| Stock, no speculation | none | 69.4 | 488.1 | 8 | one order | — / — |
| Stock, block 8 | DFlash2 | 186.0 | 999.8 | 8 | 994.4 to 1,006.9 | 3.93 / 3.87 |
| Stock, block 16 | DFlash2 | 191.8 | 999.5 | 8 | 990.8 to 1,007.2 | 4.43 / 4.27 |
| Stock, block 8, delay 1 | DFlash2 | not run | 1,053.1 | 8 | 1,047.0 to 1,060.5 | — / 3.85 |
| **AX 1.1.0** | DFlash2 | 242.4 | 1,257.0 | 8 | 1,248.2 to 1,271.7 | 5.69 / 5.03 |
| Stock, block 8 | Tendem BF16 | 192.0 | 1,031.3 | 8 | 1,021.5 to 1,043.8 | 4.07 / 4.02 |
| **AX 1.1.0** | Tendem NVFP4 | 271.8 | 1,371.2 | 8 | 1,357.3 to 1,379.7 | 6.08 / 5.26 |

![RTX PRO 6000 throughput of stock SGLang v1.0.1 and AX Engine v1.1.0 with the DFlash2 and Tendem drafters.](../../docs/figures/rtx-pro-6000-sglang-1-0-1-throughput.svg)

### RTX 5090

| Route | Drafter | 1 client (tok/s) | Grouped (tok/s) | Clients | Range over the orders | Tokens per round, 1 client / grouped |
|---|---|---:|---:|---:|---:|---:|
| Stock, no speculation | none | 76.3 | 146.3 | 2 | one order | — / — |
| Stock, block 8 | DFlash2 | 195.1 | 357.7 | 2 | 354.6 to 359.8 | 3.95 / 3.80 |
| Stock, block 16 | DFlash2 | 194.3 | 374.6 | 2 | 373.4 to 376.5 | 4.28 / 4.32 |
| **AX 1.1.0** | DFlash2 | 246.2 | 457.8 | 2 | 454.0 to 460.4 | 5.61 / 5.61 |
| Stock, block 8 | Tendem BF16 | 203.6 | 686.9 | 4 | 684.7 to 690.5 | 4.10 / 4.07 |
| **AX 1.1.0** | Tendem NVFP4 | 279.1 | 852.4 | 4 | 839.0 to 866.6 | 6.09 / 5.36 |

![RTX 5090 throughput of stock SGLang v1.0.1 and AX Engine v1.1.0 with the DFlash2 and Tendem drafters.](../../docs/figures/rtx-5090-sglang-1-0-1-throughput.svg)

### Jetson Thor

| Route | Drafter | 1 client (tok/s) | Grouped (tok/s) | Clients | Range over the orders | Tokens per round, 1 client / grouped |
|---|---|---:|---:|---:|---:|---:|
| Stock, no speculation | none | 13.8 | 87.4 | 8 | one order | — / — |
| Stock, block 8 | DFlash2 | 39.5 | 180.2 | 8 | 179.2 to 181.5 | 4.09 / 3.93 |
| Stock, block 16 | DFlash2 | 40.6 | 162.0 | 8 | 160.5 to 165.0 | 4.48 / 4.30 |
| **AX 1.1.0** | DFlash2 | 57.8 | 243.5 | 8 | 239.9 to 245.7 | 6.26 / 5.21 |
| Stock, block 8 | Tendem BF16 | 40.2 | 184.9 | 8 | 183.8 to 186.1 | 4.18 / 4.11 |
| **AX 1.1.0** | Tendem NVFP4 | 65.9 | 269.3 | 8 | 263.2 to 273.1 | 6.56 / 5.47 |

![Jetson Thor throughput of stock SGLang v1.0.1 and AX Engine v1.1.0 with the DFlash2 and Tendem drafters.](../../docs/figures/jetson-thor-sglang-1-0-1-throughput.svg)

[Summary data and script](../../docs/reports/data/2026-12-23-sglang-1-0-1/)

## Checks

| Check | B200 | H200 | RTX PRO 6000 | RTX 5090 | Jetson Thor |
|---|---|---|---|---|---|
| Batched tree kernels against the one-request kernels, 16 and 32 nodes | passed | passed | passed | passed | passed |
| GDN verification and replay against one-token decode | differs, as on 1.0.1 | passed | passed | passed | passed |
| The same with the exact-output profile's kernels | passed | passed | passed | passed | not run |
| GDN prefill graph | passed | passed | passed | passed | passed |
| Sampling | passed | passed | passed | passed | passed |
| DFlash KV writes, replay plan, QSA, PLE, EAGLE3, NVFP4 MoE | passed | passed | passed | passed | not run |
| NVFP4 parity rows 1, 2, 4 and 8 | not applicable | not applicable | passed | passed | not applicable |
| `--ax-auto` server with DFlash2 | passed | passed | passed | passed | passed, 4 and 8 slots |
| `--ax-auto` server with Tendem | passed | passed | passed | passed | passed |

On the B200, SGLang's GDN verify kernel gives other last bits than one-token
decode. AX 1.0.1 failed the same check. The exact-output profile removes the
difference.

On the H200, the first sampling and EAGLE3 checks ended early because their
kernel compiles were stopped by hand. Both passed when repeated with prebuilt
kernels.

Five checks failed in their first run on the RTX PRO 6000. Two of them found real problems, which 1.1.0 fixes:

- The fused Q/K/V preparation used a Triton API that Triton 3.9 removed. The
  kernel was rewritten.
- With `AX_NVFP4_PARITY_ROWS` at 16, a row no longer had the same bits at every
  position. 1.1.0 accepts only 0, 1, 2, 4 and 8.

NVFP4 MoE, EAGLE3 and sampling failed on the test set-up (`ninja` missing from
`PATH`, or a configuration that was not published). So did part of the parity
check.

The fused Q/K/V preparation matches SGLang bit for bit from 15 to 4,096 tokens.
A single token keeps SGLang's own function.

The Thor servers ran with the memory fraction `--ax-auto` picks (0.70) and 16,384
or 32,768 KV tokens, under a memory guard. The lowest free memory was 57,026 MiB
with four slots and 54,823 MiB with eight.

## AX 1.1.0 against AX 1.0.1 on the RTX PRO 6000

200 held-out prompts, 256 output tokens each, greedy, prefix cache off. Output
tokens per second from two servers per cell, in one session.

| Drafter | Version | 1 client | 4 clients | 8 clients |
|---|---|---:|---:|---:|
| DFlash2 | 1.1.0 | 240.9 / 241.2 | 730.4 / 745.8 | 1,230.9 / 1,247.0 |
| DFlash2 | 1.0.1 | 249.6 / 251.9 | 745.0 / 747.1 | 1,273.1 / 1,281.4 |
| Tendem | 1.1.0 | 275.9 / 275.6 | 826.1 / 822.0 | 1,366.3 / 1,360.0 |
| Tendem | 1.0.1 | 275.0 / 274.6 | 837.4 / 835.2 | 1,387.3 / 1,388.7 |

Speed of 1.1.0 over 1.0.1 by mean request time, with 95% intervals from
resampling the prompts:

| Drafter | 1 client | 4 clients | 8 clients |
|---|---:|---:|---:|
| DFlash2 | -3.9% [-7.5, -0.2] | -1.1% [-4.0, +2.0] | -1.8% [-4.9, +1.4] |
| Tendem | +0.3% [-3.1, +3.7] | -1.0% [-4.1, +2.0] | -2.1% [-5.4, +1.1] |

Tendem was faster than DFlash2 on 1.1.0 by 14.4% [10.4, 18.4], 11.5%
[8.7, 14.6] and 8.6% [6.0, 11.2] at one, four and eight clients.

The time per round was equal or lower on 1.1.0. The gaps came from fewer
accepted tokens per round. These runs used one request order, so the checks
below look at the cause.

### One client

The two versions write different texts from the same prompt, and some texts are
easier to draft. To remove that effect, 400 contexts were cut from the
recorded outputs and both versions continued each one for 48 tokens. For the
99 contexts where both wrote the same text, 1.1.0 needed 588 rounds and 1.0.1
needed 598. For the others the totals were 2,857 and 2,851. So the slower
DFlash2 result at one client came from the texts, not from a weaker drafter.

### Eight clients, six request orders

A second session, on another card of the same model and driver version, sent the 200 prompts in six
orders to one server per row. Tokens per second and tokens per round cover all
six orders.

| Drafter | Version | Tokens per second | Range over the orders | Tokens per round |
|---|---|---:|---:|---:|
| DFlash2 | 1.1.0 | 1,271.1 | 1,249.2 to 1,282.5 | 5.04 |
| DFlash2 | 1.0.1 | 1,278.0 | 1,270.6 to 1,285.1 | 5.17 |
| Tendem | 1.1.0 | 1,383.3 | 1,354.5 to 1,413.5 | 5.23 |
| Tendem | 1.0.1 | 1,394.4 | 1,375.7 to 1,409.0 | 5.38 |

1.1.0 against 1.0.1, with 95% intervals from resampling the prompts:

| Drafter | Request time (positive is slower) | Verification rounds |
|---|---:|---:|
| DFlash2 | +0.5% [-1.7, +2.9] | +2.6% [+0.2, +5.0] |
| Tendem | +1.1% [-1.2, +3.6] | +2.8% [+0.4, +5.5] |

The DFlash2 row for 1.1.0 is a repeat. In its first run a compile job
overlapped the first order, which fell to 1,124.0 tokens per second. The other
five orders ran at 1,264.2 to 1,306.0.

### Eight clients, same contexts

The extra rounds come from the texts, not from the drafter. Both versions
continued the same 1,600 contexts for 48 tokens at eight clients. Half of the
contexts were cut from texts of each version.

| Drafter | Contexts with the same new text | Rounds, 1.1.0 / 1.0.1 | Difference | All contexts |
|---|---:|---:|---:|---:|
| DFlash2 | 507 | 3,778 / 3,791 | -0.3% [-1.0, +0.2] | -1.2% [-2.3, -0.1] |
| Tendem | 505 | 3,519 / 3,516 | +0.1% [-0.3, +0.5] | +0.1% [-0.8, +0.9] |

1.1.0 finished these contexts in 95.6 seconds against 99.1 with DFlash2 and
90.4 against 92.5 with Tendem, one run each.

## B200

### The slowdown and its cause

With eight clients the first build of 1.1.0 was about 7% slower than 1.0.1 with
DFlash2. The loop was the same as above: 200 prompts, 256 tokens, four request
orders, FlashInfer autotuned on an idle GPU for every server. All rows ran on
one B200.

| Drafter | Version | Tokens per second in the four orders | 1 client |
|---|---|---:|---:|
| DFlash2 | 1.0.1 | 1,982.8 / 2,017.5 / 2,001.1 / 2,043.7 | 543.7 |
| DFlash2 | 1.1.0 before the fix | 1,858.4 / 1,859.1 / 1,868.4 / 1,872.0 | 541.8 |
| DFlash2 | 1.1.0 | 2,085.7 / 2,091.4 / 2,108.3 / 2,123.1 | 543.9 |
| DFlash2 | 1.1.0, second server | 2,092.2 / 2,109.5 / 2,127.1 / 2,154.6 | not run |
| Tendem | 1.0.1 | 2,114.8 / 2,149.8 / 2,155.0 / 2,159.7 | 577.4 |
| Tendem | 1.1.0 | 2,228.5 / 2,233.4 / 2,211.9 / 2,258.2 | 575.7 |

GPU traces of 150 steps pointed at one kernel. SGLang verifies a chain with a
pass over the shared prefix and a second kernel, `_verify_combine_stage2`, that
adds the draft tokens' own attention. That kernel is compiled for one warp and
unrolls every draft token.

| In the eight-client server | 1.0.1 | 1.1.0 before the fix | 1.1.0 |
|---|---:|---:|---:|
| Time per launch | 58 µs | 111 µs | 13.3 µs |
| Total in the trace | 126 ms | 238 ms | 28.9 ms |
| GPU busy time in the trace | 1,601.7 ms | 1,707.0 ms | 1,486.0 ms |

The source of the kernel is the same in SGLang 1.0.0 and 1.0.1. Run alone in a
loop it was only 9% slower on the new stack. In a server other kernels run
between its launches, so its code has to be loaded again each time: 113 KiB for
eight draft tokens and 497 KiB for sixteen. The two compiled versions also use a
different number of registers. Why that differs was not found.

1.1.0 runs the kernel on four warps on B200 (`AX_VERIFY_COMBINE=1`, a launch
default there). The code shrinks to 54 KiB. The sums run in another order, so
the last bits can differ. `AX_VERIFY_COMBINE=0` restores SGLang's kernel.

On a Jetson Thor and an RTX PRO 6000 the four-warp kernel was also faster when
timed alone. It is not a default there, because no server was measured with it.

### Exact-output profile

`AX_NVFP4_VERIFY_PARITY=1` now runs on B200. Its GDN kernels run without
multiply-add fusion, which had rounded decode and verification differently. The
check compared 256 greedy tokens per prompt with a server without speculation
that used the same profile:

| Against the server without speculation | 1 client | 3 clients | 8 clients |
|---|---:|---:|---:|
| Chain, 8 tokens | 30 of 30 | 50 of 50 | 94 of 100 |
| 16-node tree | 20 of 20 | 50 of 50 | 94 of 100 |
| The server without speculation against itself | 28 of 30 (1 against 8 clients) | 48 of 50 (3 against 8 clients) | 98 of 100 (repeat) |

At eight clients the difference is in the reference. The tree and the chain
wrote the same 100 texts there. The server without speculation did not
repeat its own: when it prefilled eight prompts as one group, one of 12 groups
gave other first-token probabilities than prompts sent alone. Groups of two and
four matched on all 96 prompts. The cause was not found, so on B200 the profile
is exact for up to four prompts in one prefill.

The same check on an RTX PRO 6000 with 1.1.0:

| Against the server without speculation | 1 client | 3 clients | 8 clients |
|---|---:|---:|---:|
| Chain, 8 tokens | 30 of 30 | 50 of 50 | 100 of 100 |
| 16-node tree | 29 of 30 | 50 of 50 | 100 of 100 |
| The server without speculation against itself | 30 of 30 (1 against 8 clients) | 50 of 50 (3 against 8 clients) | 100 of 100 (repeat) |

One tree text differed from token 248 on. Only the one-client runs use tree
rounds. The cause was not found, so the 16-node tree is not proven exact on
this version.

Turning off fusion cost between -2.2% and +1.9% of the GDN kernels' own time.

## AX 1.1.0 against AX 1.0.1 on the B200, H200 and RTX 5090

The load is the one used against stock. The two versions had separate
environments on the same GPU. The B200 rows come from the first B200, the stock
comparison from a second one.

| GPU | Drafter | Clients | 1.1.0 (tok/s) | 1.0.1 (tok/s) | 1.1.0 over 1.0.1 | Tokens per round, 1.1.0 / 1.0.1 |
|---|---|---:|---:|---:|---:|---:|
| B200 | DFlash2 | 1 | 543.9 | 543.7 | +0.0% [-2.5, +2.5] | 5.86 / 5.73 |
| B200 | DFlash2 | 8 | 2,102.0 | 2,011.0 | +4.4% [+1.7, +7.4] | 3.78 / 3.78 |
| B200 | Tendem | 1 | 575.7 | 577.4 | -0.3% [-2.6, +2.0] | 6.15 / 6.05 |
| B200 | Tendem | 8 | 2,232.9 | 2,144.7 | +3.9% [+1.9, +5.9] | 3.99 / 4.00 |
| H200 | DFlash2 | 1 | 328.7 | 327.1 | +0.5% [-1.3, +2.5] | 5.89 / 5.87 |
| H200 | DFlash2 | 8 | 1,435.8 | 1,442.2 | -0.7% [-1.9, +0.7] | 3.87 / 3.87 |
| H200 | Tendem | 1 | 347.3 | 351.7 | -1.3% [-3.4, +0.9] | 6.16 / 6.25 |
| H200 | Tendem | 8 | 1,508.5 | 1,504.3 | +0.4% [-0.7, +1.6] | 4.04 / 4.02 |
| RTX 5090 | DFlash2 | 1 | 246.2 | 256.3 | -4.0% [-7.1, -0.8] | 5.61 / 5.85 |
| RTX 5090 | DFlash2 | 2 | 457.8 | 440.5 | +4.0% [+0.9, +7.0] | 5.61 / 5.39 |
| RTX 5090 | Tendem | 1 | 279.1 | 279.5 | -0.1% [-2.6, +2.3] | 6.09 / 6.07 |
| RTX 5090 | Tendem | 4 | 852.4 | 858.2 | -0.5% [-2.6, +1.5] | 5.36 / 5.43 |

On the RTX 5090, DFlash2 at one client accepted 4% fewer tokens per round and was
4% slower. The RTX PRO 6000 showed the same, and there the cause was the text
(see [One client](#one-client)). That check was not repeated on the RTX 5090.
At two clients 1.1.0 accepted 4% more tokens per round and was 4% faster, so that
gain is probably a text effect too. Tendem did not change.

The Thor comparison is [below](#why-batched-outputs-now-depend-on-request-order).

## Problems found and fixed

- On B200, chain rounds slowed down at eight clients, as described above.
- A tree server with `AX_NVFP4_VERIFY_PARITY=1` stopped with
  `'EagleVerifyInput' object has no attribute 'ragged_verify_layout'`. This also
  affects the published 1.0.0 and 1.0.1.
- With that profile, plain chains differed from decoding without speculation,
  because SGLang 1.0.1 replays GDN states from stored tuples. The profile now
  keeps state snapshots.
- SGLang 1.0.1 turns on a KV ring for some drafters on the `trtllm_mha`, `fa3`
  and `fa4` backends. The tree does not support it, so such a launch refused to
  start. AX now keeps the ring off for the tree.

## Why batched outputs now depend on request order

On the RTX PRO 6000, 1.0.1 gave the same 200 texts from two server starts at
every client count. 1.1.0 did so at one client only.

A fixed batch shows why. Each batch went in as one call, then again in the same
order, then in three other orders (128 greedy tokens, three batches each of
eight and of four requests):

| Version | Same order again | Another order |
|---|---|---|
| 1.1.0, both drafters | no text changed | 0 to 7 texts per batch changed |
| 1.0.1, both drafters | no text changed | no text changed |

The likely source is PyTorch's BF16 matrix product in the CUDA 13.4 build. For
some shapes with 32 or 64 rows, a row's result depends on its place in the
batch:

| Product | Rows | Values that change with the row's place | PyTorch 2.14.1 |
|---|---:|---:|---:|
| 5,120 to 5,120 | 64 | 22 per million | 0 |
| 1,024 to 5,120 | 32 | 15 per million | 0 |
| 1,024 to 5,120 | 64 | 14 per million | 0 |
| 5,120 to 256 | 64 | 61 per million | 0 |

This is rounding. Repeating the same input gave the same bits. The mean error
against the exact product was the same in both orders. Requests that arrive
within a few milliseconds can take other places after a restart, and a greedy
text can then change at a near tie. The affected products inside the server
were not traced one by one.

The FP8 and NVFP4 products showed no such difference in either version, called
the way the server calls them (FlashInfer's FP8 product with 16 to 256 rows and
its CuTe DSL NVFP4 product with 1 to 128).

On the Thor, 1.1.0 gave the same text in every order tested with a fixed batch.
Both versions also ran four request orders of 96 prompts (192 tokens, eight
clients, DFlash2). They wrote the same 384 texts in the same 14,562 rounds, at
252.8 to 256.9 and 252.8 to 257.1 tokens per second.

## Startup

With empty caches, the first `--ax-auto` start on the RTX PRO 6000 took about
15 minutes. The next start, with the other drafter, took about 1.5 minutes.

FlashInfer publishes its compiled kernels as packages. With the package for the
GPU installed, `topk` and `sampling` loaded in 4 to 6 seconds on a B200 and an
H200. Compiling them had taken about 17 minutes on the B200. The first
`--ax-auto` start on a pod with empty kernel caches then took 6 minutes 35
seconds on the B200. On the H200 it took 3 minutes 40 seconds, after kernel
checks had compiled some of the kernels. The model files were already on disk.
[Install command](../../docs/README.md#prebuilt-flashinfer-kernels)

## Not covered

- Two Thors with pipeline parallelism.
- Output quality scores.
- Stock with `--min-free-slots-delay 1` on the B200, the RTX 5090 and the Thor,
  and with Tendem.
- A second server start for the stock comparison.
- The four-warp verify kernel in a server outside the B200.
