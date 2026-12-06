# RTX PRO 6000 · Qwen4 hyperconnection drift and static memory budget

The isolated native HC mix changed with fixed inputs on a 96 GB RTX
PRO 6000. A 32 GB card is not necessary to reproduce this source of
drift. The diagnostic does not establish whether allocator pressure
changes the full serving path.

## Fixed-input CUDA graph replay

This repeats the same [Thor mixer-only probe](../qwen4_thor_stable_hc/REPORT.md#fixed-input-diagnostic)
on SM120. The AUTO and CUTLASS labels name the source traces, not a
backend used by the isolated mixer. All weights and frozen token IDs
are the same as in the two-host experiment.

| Frozen input | Native fused mix | Separate PyTorch mix |
|---|---:|---:|
| Seeded, 4 rows | 128/128 | 128/128 |
| Seeded, 16 rows | 128/128 | 128/128 |
| AUTO trace, 4 rows | 128/128 | 128/128 |
| AUTO trace, 16 rows | 125/128 | 128/128 |
| CUTLASS trace, 4 rows | 126/128 | 128/128 |
| CUTLASS trace, 16 rows | 127/128 | 128/128 |

Native RMSNorm alone also matched its reference in all cases. These
counts compare 128 replays with one reference output from the same
implementation.

## Serving controls

The memory budget comparison pins the same SM120 GPU, SGLang
`0.5.24.dev1+gcd1dc28`, PyTorch `2.14.1+cu130`, FlashInfer 0.7.4,
verified RadixArk weights, FlashInfer CUTLASS MoE, width four, BF16
target/draft KV, 8,192 KV tokens, 1,792 context, four slots, and the
same prefill/decode graphs as the Thor HC study. The target and drafter
SHA-256 manifest matches the earlier RTX 5090 verifier run.

The tight and roomy profiles supply SGLang static allocator fractions
of 0.31 and 0.75, respectively. This changes the static planning budget,
not the amount of physical VRAM or the maximum KV capacity. We check
the reported budget and KV cap before taking timings. The passes use
the same 24 measured prompts and exact token IDs as the Thor test.

| Static allocator fraction | Clients | Native / non-atomic tok/s | Exact repeats, native → non-atomic |
|---:|---:|---:|---:|
| 0.31 | 1 | 246.8 / 234.4 | 1/24 → 24/24 |
| 0.31 | 2 | 402.8 / 387.5 | 0/24 → 24/24 |
| 0.31 | 4 | 641.7 / 665.6 | 0/24 → 24/24 |
| 0.75 | 1 | 247.0 / 234.9 | 0/24 → 24/24 |
| 0.75 | 2 | 413.0 / 387.9 | 0/24 → 24/24 |
| 0.75 | 4 | 626.3 / 665.3 | 0/24 → 24/24 |

At each client count the non-atomic streams matched 48/48 between the
two budget settings. At either budget, changing from one to two clients
preserved 24/24 outputs, whereas changing to four preserved just 3/24,
with three first-token differences. Both budgets left 66.83 GiB of
reported free GPU memory after draft graph capture, consistent with
the fixed KV cap. The allocator-budget comparison alone does not test
physical pressure. It does show that the batch-sensitive result does not
depend on choosing a small static budget in this setup.

The higher four-client rate with non-atomic HC did not recur at one or
two clients. The two greedy trajectories can contain different tokens
and accept different draft lengths. These are serving rates, not
isolated HC timings or a stock-engine comparison.

[Tight budget](../../docs/reports/data/2026-12-06-qwen4-pro6000-hc/tight.json) ·
[Roomy budget](../../docs/reports/data/2026-12-06-qwen4-pro6000-hc/roomy.json) ·
[Fixed-input graph replay](../../docs/reports/data/2026-12-06-qwen4-pro6000-hc/fixed-graph.json)

### Physical free-memory control

We ran two additional non-atomic HC launches on the same PRO 6000.
They held the SGLang fraction at 0.94 and the KV cap at 8,192. In one
launch, a separate idle CUDA process reserved 63.7 GiB before startup
and executed no GPU kernels during the serving test. NVML showed
31,438 MiB free just before that launch, versus 97,252 MiB for the
unreserved launch. The reservation stayed in place until the server
stopped. Both launches captured the same prefill and verify graph
sizes and resolved the same settings.

| Clients | Unreserved tok/s | 30.7 GiB free tok/s | Exact matches between conditions |
|---:|---:|---:|---:|
| 1 | 234.2 | 235.4 | 48/48 |
| 2 | 387.6 | 389.7 | 48/48 |
| 4 | 662.9 | 667.4 | 48/48 |

The two-condition throughput difference was less than 0.7% at every
client count. Both conditions still matched just 3/24 prompts between
one and four clients. The control does not change memory bandwidth,
kernel tactics or scheduling on a physical RTX 5090. It shows that
reducing available capacity to roughly the RTX 5090 range did not
reproduce that card's residual same-load drift on this PRO 6000, and
that raising available capacity did not cure the cross-load mismatch.
[Unreserved receipt](../../docs/reports/data/2026-12-06-qwen4-pro6000-hc/headroom-control.json) ·
[Reserved receipt](../../docs/reports/data/2026-12-06-qwen4-pro6000-hc/headroom-physical.json)

### The first-token difference also occurs without DFlash2

We disabled speculation and kept non-atomic HC and FlashInfer CUTLASS.
For Thor canary prompts 9 and 11 (zero-based), the same PRO 6000
returned different first tokens depending on the prefill batch. The
client submitted one prompt or a fixed group of four and asked for just
one greedy token and the top five log probabilities. Scheduler logs
confirmed the actual batch shapes.

| Prompt | Solo prefill · first token ID | Four prompts, 312 total input tokens · first token ID | Four prompts with longer companions · first token ID |
|---|---:|---:|---:|
| 9 (56 tokens) | 198 | 9920 | 198 (680 tokens total) |
| 11 (128 tokens) | 3054 | 271 | 5272 (752 tokens total) |

Each batch composition repeated identically three times. Replacing
the three companions while keeping their lengths and the canary's
slot fixed left the returned top five log probabilities unchanged in
the tested 312-token batches. With breakable prefill on, the singleton
requests ran in a graph and the four-request groups ran eager. With
prefill graphs explicitly off, the full 96-request canary receipt
was byte-identical to the graph-on receipt.

This demonstrates prefill batch-shape sensitivity in the tested AR
path without requiring draft acceptance, DFlash2 commit or prefill
graph replay. It does not identify a layer, prove request-state
corruption, or establish that every rollout mismatch has the same
cause. The next check should compare per-layer activations and
positions for one of these prompts under the fixed 56-token singleton
and 312-token group, before changing any kernel or scheduling default.
[Canary client](../../benchmarks/sglang/probe_qwen4_prefill_canary.py) ·
[Top-five receipt](../../docs/reports/data/2026-12-06-qwen4-pro6000-hc/ar-first-token.json) ·
[Observed prefill shapes](../../docs/reports/data/2026-12-06-qwen4-pro6000-hc/ar-first-token-shapes.json)

#### Layer-zero trace and RTX 5090 replication

On PRO 6000, two independent eager singleton/group pairs gave
identical input token IDs, positions, embeddings, and the captured
layer-zero HC normalization output for the 56-token prompt. At the
input to the layer-zero Gated DeltaNet, before the packed projection
or recurrence ran, 5,361 of 114,688 BF16 elements differed, with a
maximum absolute difference of 0.0625. The projection and routed MoE
also differed later. This narrows the first observed difference to
the path from normalization into GDN, with the non-atomic HC mix
among the operations in that interval. The counts do not imply
the GDN recurrence caused the upstream difference.
[Two paired activation summaries](../../docs/reports/data/2026-12-06-qwen4-pro6000-hc/layer0-gdn-input.json)

The RTX 5090 reran the same 96-request canary with no drafter, non-atomic
HC and prefill graphs off. Prompt 11 changed from token ID 3054 alone
to 198 in the 312-token group on all three replays. The PRO 6000
changed from 3054 to 271 for that same group. Prompt 9 retained token
198 in both configurations on the 5090, although its returned
top-five log probabilities changed. This reproduces the effect of
prefill shape across SM120 cards without requiring the exact same
decoded token on the two cards. It does not qualify cross-GPU
output parity.
[RTX 5090 top-five receipt](../../docs/reports/data/2026-12-06-qwen4-pro6000-hc/rtx5090-ar-first-token.json)

#### Fixed-shape HC experiment, not a serving fix

A diagnostic-only source overlay invoked the same non-atomic mixer
in 64-row tiles on every marked target HC instance, zero-padding the
last tile and slicing the padding away. With both graphs off, the
layer-zero GDN input and packed projections for prompt 9 were
bit-identical between solo and grouped runs, in two independent pairs.
Both canaries then chose the same first token alone and in the
312-token group. Prompt 11 still changed in the 752-token group and
its solo token changed compared with the unmodified mixer. This
confirms HC fallback shape sensitivity in the measured layer-zero
case, but does not make the full target batch invariant or preserve
the unmodified route's numerics. The overlay was not benchmarked for
speed and was not added to the engine.

The same overlay did not improve the RTX 5090 canaries: both singleton
prompts gave token 271, but the 312-token group chose 198 and 5272.
That is stronger evidence against shipping this padding workaround.
A focused next experiment is to substitute just the isolated
layer-zero mixer output for the frozen prompt rows, then trace the
next unequal stage. A full batch-invariant path would need separate
accuracy, autoregressive parity and fixed-work performance tests.
[Fixed-tile layer-zero receipt](../../docs/reports/data/2026-12-06-qwen4-pro6000-hc/fixed-tile-layer0.json) ·
[PRO 6000 and RTX 5090 canary results](../../docs/reports/data/2026-12-06-qwen4-pro6000-hc/fixed-tile-canaries.json)

agy, Kimi Code, Claude Code, and Muse reviewed the hypothesis before
the runs and checked the conclusions after the traces. The common
recommendation is to trace or substitute the narrow numerical
boundary before proposing a default change. The memory result applies
to the tested headroom control, not to fragmentation, memory traffic,
bandwidth, or every allocator choice.

### Reproduce the static budget runs

```bash
python benchmarks/sglang/retest_qwen4_stable_hc.py --profile rtx-pro-6000 \
  --memory-budget tight --moe-backend flashinfer_cutlass --first native \
  --target "$TARGET" --draft "$DRAFT" --prompts workloads/screen.json --out pro-tight
python benchmarks/sglang/retest_qwen4_stable_hc.py --profile rtx-pro-6000 \
  --memory-budget roomy --moe-backend flashinfer_cutlass --first stable \
  --target "$TARGET" --draft "$DRAFT" --prompts workloads/screen.json --out pro-roomy
```
