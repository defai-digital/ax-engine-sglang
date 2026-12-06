# RTX 5090 · Qwen4 DFlash2 independent prefix-state reference

This diagnostic asks whether the native width-four commit agrees with
an independent accepted-prefix calculation, and whether substituting
that GDN result alone alters a fixed next target forward. It is not a
throughput run or an autoregressive rollout.

## Traced native result

The first measured difference between unchanged-state eager replays was
at the feed-forward (FFN) output, not at its input. In batch one it was
decoder layer 0, and in batch four it was layer 1 (zero-based). At both
batch sizes this was before the model's PLE layer 2 and its first QSA
layer 3. The traced FFN boundary includes MoE and the output combine. It
does not identify an individual kernel.

| Actual batch | First native A1/A2 difference | Max absolute stage delta | Max logit delta, A1/A2 | Max logit delta, A1/serving | Max logit delta, A1/GDN swap |
|---:|---|---:|---:|---:|---:|
| 1 | Layer 0 FFN output | 0.000977 | 1.133 | 1.164 | 0.875 |
| 4 | Layer 1 FFN output | 0.001953 | 2.250 | 2.699 | 3.086 |

Both pairs are **inconclusive for GDN sensitivity** because their native
controls were already non-exact. The top token did not change in any of
the paired comparisons in this launch (4 and 16 fixed logit rows at
batches one and four, respectively). That is neither a token-parity result
nor evidence that GDN caused the observed logit changes.

All five traced requests returned the specified 152 output tokens in
total. The commit probe checked 21 verification rounds, including 11
actual four-request batches and all commit lengths from one through four.
All 390 rejected draft layer-rows remained unchanged. The separate
reference comparisons show where values are and are not bit-identical:

| Committed payload | Dtype | Exact tensor comparisons | Mean absolute delta | Max absolute delta |
|---|---|---:|---:|---:|
| GDN temporal | FP32 | 0 / 630 | 0.000003876 | 0.008053 |
| GDN convolution window | BF16 | 630 / 630 | 0 | 0 |
| Draft K | BF16 | 0 / 105 | 0.002584 | 0.093750 |
| Draft V | BF16 | 0 / 105 | 0.003696 | 0.125000 |

The GDN temporal comparison includes independent convolution arithmetic,
normalization, and the recurrent update, so the aggregate delta is not
attributable to any one operation. The draft K/V result compares two
different projection paths and is not proof of an erroneous write.
The traced receipt SHA-256 is
`39e58fccedb56a11182262c5121f66c59872acfca7b81b1b8730d798be02a1a1`.

## FlashInfer CUTLASS cross-check

Changing only the MoE runner flag to `flashinfer_cutlass` did not restore
repeatability. In a fresh launch the earliest observed difference was at
layer 0's **attention input** at both batch sizes, before the first routed
FFN. It affected one BF16 element per captured pair, each by 0.000244. The
unchanged-state logit delta then reached 1.781 at batch one and 5.203 at
batch four. The batch-four repeat changed the winning token on 3 of 16
fixed verify rows, with no GDN substitution.

This is a counterexample to using the MoE backend switch as a repeatability
fix. The within-launch pairs use the same tokens and cache state, but the
blocks are not held fixed **across** the two launches. Do not infer that
CUTLASS has a larger effect or that MoE is the only source of drift. The
next isolated test should feed identical frozen residuals to layer 0's
attention preparation, splitting normalization and hyper-connection mixing
before repeating the routed FFN independently.

The CUTLASS launch completed 21 rounds, including 12 at batch four, and
all 410 rejected draft layer-rows stayed unchanged. Its traced receipt
SHA-256 is
`c5d4f0ee493be0b08e42069cf5613330508884dff60bd043d76bb280a5c90d2c`.
No production default or throughput claim changes.

The [HC follow-up](../qwen4_rtx5090_hc_repeat/REPORT.md) isolated
layer-zero attention preparation using inputs from this study.

## Method

- The target, DFlash2 checkpoint, single RTX 5090, pinned SGLang source
  and software versions are those in the [native commit audit](../qwen4_rtx5090_commit/REPORT.md).
  Both target graph types are disabled for this diagnostic so the hooks
  can capture actual layer inputs. Width four, TP/PP/DP one, the four
  request slots, non-overlap scheduling, and BF16 target/draft KV remain.
  Qwen4 stores its 30 GDN layers' recurrent state in FP32.
- Capture each layer's persistent GDN state, convolution history,
  projected QKV and gates immediately before native target verification.
  Starting from those inputs, replay the accepted prefix in PyTorch,
  using a private causal-convolution window and the Gated DeltaNet
  recurrence. Compare the resulting temporal and convolution tensors to
  native persistent state. This does not recompute the target input
  projections or the preceding layers.
- For draft K/V, rerun the per-layer projection, K normalization and RoPE
  on the same target hidden input outside the fused materializer. Read
  back the accepted locations from the draft pool. This is independent
  of the fused K/V path but shares the drafter's front-end hidden projection.
- For next logits, keep the next verification block, positions, sequence
  lengths, reserved addresses, target K/V and QSA state fixed. Run two
  native controls, substitute the independently replayed previous GDN
  state once, restore native state, then run the real serving arm.
  All four arms use the same eager target model. The draft K/V comparison
  is separate. Draft K/V cannot affect this target forward once its
  proposed token IDs have been frozen.

Exact native repeats and exact native serving control are required before
attributing a next-logit difference to the GDN substitution. When those
controls differ, their metrics are reported alongside the substitution
and that pair is classified as inconclusive. The diagnostic reports
numeric deltas directly and does not invent a parity tolerance.

QA identified two important ways this probe could mislead. A copied batch
could reuse mutable metadata between arms, and the intervention could
attach a previous request's state to a recycled slot. The final diagnostic
clones input tensors and rebuilds the address plan per replay. It checks
request order, the preceding commit's slots and sequence lengths, and the
live native GDN readback before intervention. It restores full target K/V,
QSA and persistent PLE/GDN tensors before every replay. The fixed linear
verify writes intermediate scratch before use.

The initial repeated launch with those input and previous-state identity
checks, before the layer trace was added, processed 27 verify rounds.
Unchanged-state eager replays differed even there. Their maximum logit
deltas were 1.500 at actual batch one and 3.531 at actual batch four.
This launch is a repeatability check and is not pooled with the final
traced run.

## Reproduce

Follow the [native commit reproduction](../qwen4_rtx5090_commit/REPORT.md#reproduce)
with the same five requests (one 24-token request and a four-request batch
with 32 tokens each). Set `AX_QWEN4_STATE_REFERENCE=1,4` to compare the
first eligible successor at each of the two actual batch sizes, and
replace the two graph configuration flags with
`--disable-decode-cuda-graph --disable-prefill-cuda-graph`.

```bash
python benchmarks/sglang/qwen4_state_reference.py "$RUN_DIR/rounds.jsonl" \
  --requests "$RUN_DIR/requests.json"
```

The reader requires all 30 GDN and all five draft KV layers per round, checks
the complete client workload, and checks the paired input IDs against the
actual worker's acceptance record.
