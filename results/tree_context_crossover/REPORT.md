# Jetson Thor: tree rounds against chain rounds by context length

Run on December 25, 2026 on two Jetson Thor hosts (Thor-01 and Thor-02), one
server and one client per host. A tree round costs more than a chain round and
commits more tokens. The extra cost grows with the context, so past some length
the chain is faster. This report measures where.

**Result.** The tree is faster on both hosts up to 32,768 tokens of context for
sampled requests and up to 65,536 for greedy ones. The chain is faster on both
hosts at 98,304 tokens for sampled requests and at 122,880 for greedy ones.
The lengths between are not decided, so there is no single measured crossover.
At the long end the difference is small: 2% to 13%.

| Item | Value |
|---|---|
| Hosts | Jetson Thor, SM110, 122 GB unified memory |
| Software | ax-engine-sglang 1.1.1, SGLang 1.0.1, PyTorch 2.15.0+cu134, FlashInfer attention |
| Target | `RadixArk/Qwen3.8-27B-NVFP4`, drafter `incoai/Qwen3.8-27B-DFlash2` |
| Server | `--ax-auto`, 8 slots, context 131,072, `AX_TREE_SAMPLING=1`, radix cache on, `--hybrid-cache-checkpoints-level 3` |
| Rounds | one 32-node tree, or one replay chain round of width 8 |
| Sampled | temperature 0.55, top-p 1, top-k 20 |
| Workload | 256 output tokens; code, math and chat prompts in equal parts behind one cached text of Python source |
| Script | `benchmarks/sglang/bench_tree_crossover.py` |

## Decode speed

Tree against chain, positive when the tree is faster, with a 95% bootstrap
interval over the prompts. Times are decode times after the first streamed
tokens. Every prompt ran as tree and as chain on the same server, one after
the other.

| Cached context | Prompts per host | Sampled, Thor-01 | Sampled, Thor-02 | Greedy, Thor-01 | Greedy, Thor-02 |
|---:|---:|---:|---:|---:|---:|
| 0 | 36 | +46.0% [+34.3, +60.2] | +37.9% [+23.9, +55.1] | +36.6% [+31.8, +42.0] | +34.6% [+21.8, +47.4] |
| 4,096 | 36 | +31.3% [+22.5, +41.7] | +34.8% [+25.9, +45.0] | +39.9% [+33.3, +47.1] | +35.9% [+27.8, +43.8] |
| 16,384 | 36 | +25.2% [+18.0, +32.7] | +32.9% [+25.4, +42.0] | +29.4% [+17.3, +42.5] | +29.8% [+21.5, +40.0] |
| 32,768 | 36 | +11.8% [+4.4, +18.9] | +15.7% [+5.2, +26.3] | +20.4% [+15.6, +25.3] | +19.6% [+13.4, +26.3] |
| 65,536 | 36 | +4.3% [-1.5, +10.5] | +11.2% [+2.7, +21.2] | +8.3% [+2.6, +14.8] | +8.3% [+3.0, +14.3] |
| 98,304 | 72 | -6.5% [-12.1, -0.1] | -3.7% [-7.2, -0.1] | -2.5% [-7.4, +2.8] | -2.1% [-7.8, +4.0] |
| 122,880 | 72 | -12.8% [-17.6, -7.5] | -5.8% [-11.4, +0.6] | -8.7% [-11.6, -5.6] | -8.2% [-13.5, -2.6] |

A length has a winner for a kind of sampling only if both hosts agree in
direction and both intervals exclude 0. This rule was fixed before the runs.

| Cached context | Sampled | Greedy |
|---:|---|---|
| 0 to 32,768 | tree | tree |
| 65,536 | not decided | tree |
| 98,304 | chain | not decided |
| 122,880 | not decided | chain |

The sampled result at 98,304 tokens passes by 0.1 points on each host. At
122,880 tokens one host has a larger loss and the other misses by 0.6 points.

### Two runs

The first run covered the lengths up to 98,304 with 36 prompts per host. At
98,304 the hosts disagreed for sampled requests: +2.2% [-6.2, +13.8] and
-9.4% [-15.4, -3.0]. Greedy requests gave -1.7% [-8.2, +5.3] and
-6.2% [-13.4, +1.7]. A second run took 72 other prompts per host at 98,304 and
122,880 tokens. It was decided beforehand that the verdict at 98,304 comes from
the second run alone and that no prompts are added after it. Both runs together
give -4.7% [-7.5, -1.4] sampled and -2.8% [-5.8, +0.3] greedy at 98,304.

## Why the tree loses its lead

Both hosts together, sampled requests:

| Cached context | Cost of a tree round / chain round | Tokens per tree round / chain round |
|---:|---:|---:|
| 0 | 1.05 | 1.49 |
| 4,096 | 1.08 | 1.43 |
| 16,384 | 1.14 | 1.47 |
| 32,768 | 1.22 | 1.39 |
| 65,536 | 1.38 | 1.49 |
| 98,304 | 1.52 | 1.44 |
| 122,880 | 1.62 | 1.46 |

The token ratio stays between 1.39 and 1.49 while the cost ratio rises. A
straight line between 65,536 and 98,304 meets a token ratio of 1.46 near 85,000
tokens. This is an estimate, not a measurement. With a ratio of 1.39 or 1.53 it
would be near 68,000 or 100,000.

By family, the chat prompts lose the tree's lead first: at 98,304 tokens, both
hosts and second run, chat -10.2%, code -2.8% and math +2.2% (sampled).

## Checks

- A sampled request got its chain round through `min_p` of 1e-6, which turns off
  SGLang's fast path for sampled verification. A second server without
  `AX_TREE_SAMPLING` ran the usual sampled chain at all six lengths of the first
  run. Relative to the greedy chain on the same server, its cost per
  verification was 0.0% to 0.3% lower, so no number above is corrected.
- Every request read its whole context from the cache.
- No server reported an error. The lowest free host memory was 44.7 GB.

## The 1.2.0 defaults

Release 1.2.0 uses these results on Jetson Thor: sampled single requests get
trees (`AX_TREE_SAMPLING=1`), and a single request with more than 65,536 tokens
gets chain rounds (`AX_TREE_MAX_CONTEXT=65536`). The limit is the longest
measured length at which the tree led on both hosts. It is a precaution, not a
measured crossover. The criteria below were fixed before the checks ran, with
the 1.2.0 wheel on both hosts.

**Speed with no setting changed**, against chain rounds on the same server, both
hosts together, 24 prompts per host unless noted:

| Cached context | Sampled | Greedy |
|---:|---:|---:|
| 0 | +29.6% [+19.7, +40.8] | +40.8% |
| 16,384 | +21.7% [+15.2, +29.0] | +20.6% |
| 49,152 | +13.6% [+5.9, +23.7] | +16.7% |
| 98,304, chain rounds on both sides | -4.8% [-13.5, +3.0] | +0.1% |
| 98,304, 120 other prompts per host | +0.9% [-2.4, +4.4] | not run |

At 98,304 tokens both sides run chain rounds, so they should be equal within 3%.
The sampled cell missed that at first, with equal cost per round (114.4 and
114.6 ms). One follow-up with other prompts, to be judged alone, was fixed
before it ran and passed. It also shows that the `min_p` chain used in this
report is a fair reference.

**Several clients.** Greedy requests at 2, 4, 6 and 8 clients, and at 8 clients
with 24,576 cached tokens each: +0.05% [-0.54, +0.61] against
`AX_TREE_SAMPLING=0`, 1,840 requests per setting.

**Routes.** In 178 requests, alone and mixed, every round was of the expected
kind. Requests that grew past the limit changed to chain rounds once, between
65,543 and 65,564 tokens.

**Distribution of sampled tokens.** 500 samples of each of four prompts, first six
tokens, two servers per setting, at temperature 1, top-p 0.95 and top-k 20,
compared with stock SGLang without speculation:

| Target | Rounds | Tests below p = 0.001, of 28, four comparisons |
|---|---|---|
| NVFP4 | none (the two reference servers) | 0 |
| NVFP4 | chain | 0, 0, 5, 1 |
| NVFP4 | tree | 5, 8, 5, 7 |
| BF16 | none (the two reference servers) | 0 |
| BF16 | tree | 0, 0, 0, 0 |

With NVFP4 the mean total variation distance is 0.074 for the tree and 0.071 for
the chain, a difference of +0.003 [-0.007, +0.015], which met the criterion.
Still, the tree's differences are clearer and repeat at the same prompt on both
hosts. For example, one token has 5% to 6% without speculation and never appeared
in the tree's 940 samples; its neighbor lies next to the top-p cut of 0.95. So a
BF16 run was added, with its rule fixed beforehand: the same wheel and drafter
with `Qwen/Qwen3.8-27B`, 9,120 rounds, all of them trees. It shows no difference,
so the sampler is not the cause. The NVFP4 kernels compute slightly different
probabilities for different numbers of rows, as
[reported before](../../docs/decisions/2026-11-16-dual-attention-backend.md).
Sampled NVFP4 output therefore follows the probabilities of a tree-shaped
forward pass, which differ from those of plain decoding, as a chain's also do.

No server reported an error. The memory guard never tripped.

## Limits

- One client, one model pair, FlashInfer attention and one GPU family. Batched
  trees and other GPUs can cross elsewhere.
- The context is one kind of text (Python source), and the outputs are 256
  tokens long.
- The mixed load of the 1.2.0 checks tested the routes, not the speed.
