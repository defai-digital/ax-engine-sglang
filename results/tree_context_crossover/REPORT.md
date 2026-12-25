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

## Limits

- One client, one model pair, FlashInfer attention and one GPU family. Batched
  trees and other GPUs can cross elsewhere.
- The context is one kind of text (Python source), and the outputs are 256
  tokens long.
- This report changes no default.
