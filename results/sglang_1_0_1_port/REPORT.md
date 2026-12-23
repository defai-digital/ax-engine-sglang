# AX Engine 1.1.0 on SGLang 1.0.1

Run on 2026-12-23. AX Engine 1.1.0 was compared with the published 1.0.1. The
target was `RadixArk/Qwen3.8-27B-NVFP4`. The drafters were
`incoai/Qwen3.8-27B-DFlash2` and
`AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4`.

| | AX 1.1.0 | AX 1.0.1 |
|---|---|---|
| SGLang | 1.0.1 | 1.0.0 |
| PyTorch | 2.15.0, CUDA 13.4 | 2.14.1, CUDA 13.0 |
| FlashInfer | 0.7.7 | 0.7.4 |
| Triton | 3.9.0 | 3.8.0 |

The GPUs were an RTX PRO 6000 Blackwell Server Edition (SM120, driver
595.112.07) and a Jetson Thor (SM110, driver 595.78). **B200, H200 and RTX 5090
have not run this version.**

## Summary

- 1.1.0 passed the kernel checks and started with both `--ax-auto` drafters on
  both GPUs.
- At eight clients on the RTX PRO 6000 its speed did not measurably differ from
  1.0.1: request time +0.5% [-1.7, +2.9] with DFlash2 and +1.1% [-1.2, +3.6]
  with Tendem (positive is slower).
- For the same text, both versions needed the same number of verification
  rounds to within 0.4%.
- On the RTX PRO 6000, greedy texts of batched requests now depend on the order
  in which the requests arrive. The likely cause is rounding in PyTorch's BF16
  matrix product.
- On the Thor, both versions wrote the same texts at the same speed.

## Checks

| Check | RTX PRO 6000 | Jetson Thor |
|---|---|---|
| Batched tree kernels against the one-request kernels, 16 and 32 nodes | passed | passed |
| GDN verification and replay against one-token decode | passed | passed |
| GDN prefill graph and the fused Q/K/V preparation | passed | passed |
| Sampling | passed | passed |
| DFlash KV writes, replay plan, QSA, PLE, EAGLE3, NVFP4 MoE | passed | not run |
| NVFP4 parity rows 1, 2, 4 and 8 | passed | not applicable |
| `--ax-auto` server with DFlash2 | passed, 8 slots | passed with reduced memory, 4 and 8 slots |
| `--ax-auto` server with Tendem | passed, 8 slots | passed with reduced memory, 8 slots |

The table shows the final results. Five checks failed in their first run on the
RTX PRO 6000. Two of them found real problems, which 1.1.0 fixes:

- The fused Q/K/V preparation used a Triton API that Triton 3.9 removed. The
  kernel was rewritten.
- With `AX_NVFP4_PARITY_ROWS` at 16, a row no longer had the same bits at every
  position. 1.1.0 accepts only 0, 1, 2, 4 and 8.

NVFP4 MoE, EAGLE3 and sampling failed on the test set-up (`ninja` missing from
`PATH`, or a configuration that was not published). So did part of the parity
check.

The fused Q/K/V preparation matches SGLang bit for bit from 15 to 4,096 tokens.
A single token keeps SGLang's own function.

The Thor servers ran with `--mem-fraction-static 0.70` and 16,384 or 32,768 KV
tokens under a memory guard. At least 45 GB stayed free. The default
`--ax-auto` memory settings were not tested on a Thor with this version.

## Throughput on the RTX PRO 6000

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

## Not covered

- B200, H200 and RTX 5090.
- The default `--ax-auto` memory settings on a Jetson Thor.
- Two Thors with pipeline parallelism.
- Output quality scores.
- Six request orders at one and four clients.
