# MiniMax PP2 one-step tail relay safety and performance review

Read-only review. Do not edit files, contact lab hosts, run inference, or make
network requests. The optimization is experimental and disabled by default.

## Read in order

1. `results/minimax_thor_speed/REPORT.md` for measured C1, C2, C4 and the paired
   trace. Rank 0's output-receive span grew from 9.1 ms to 99.5 ms. The latter
   is a blocked host span, not the time on the wire.
2. `ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py` for
   `_tail_proposal` and its version-anchored EAGLEWorkerV2 injection.
3. `ax-engine-sglang/tests/test_minimax_pp_eagle3.py` for the shape, vocabulary,
   and topology tests.

## Context

The native single-step tail proposal follows target verify and draft extend.
It copies the new sequence lengths to CPU, plans a new cache window, builds
a complete EagleVerifyInput, and sends only draft_token, parents and score
indices. On the next round the PP relay rebuilds the actual verifier's
input from the relayed state. The candidate assembles only those three
outgoing tensors from the already-computed bonus token and draft top-1,
with the native draft-to-target token map and topology buffers. It leaves
target verify, output acceptance, draft extend and the PP receiver untouched.
It falls back for wider proposals, rejection sampling, non-MiniMax models,
canary mode, and mismatched shapes.

A separate shadow run will compare all three outgoing tensors with native
on real two-rank generation before we consider timing the fast path.
The pending native depth-1 experiment is independent of this candidate.

## Answer format

1. Any missing native side effect or safety gate, with exact code evidence.
2. Any possible shape, lifetime or sampling bug even if shadow equality passes.
3. Smallest test that would distinguish a useful latency fix from no gain.
