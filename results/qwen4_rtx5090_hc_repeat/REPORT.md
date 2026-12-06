# RTX 5090 · Qwen4 fixed-input hyper-connection repeatability

The native fused hyper-connection (HC) mix reproduced a one-element
BF16 difference with identical normalized inputs. Native RMSNorm alone
and the separate eager PyTorch mix repeated exactly in all six input
cases. This identifies the fused mix as one source of repeatability loss
on the pinned stack. It does not establish that it is the only source.

## Isolated layer-zero replay

The [fixed-state target trace](../qwen4_rtx5090_state_reference/REPORT.md)
with FlashInfer CUTLASS first differed at layer 0's attention input,
before its routed FFN. To isolate that boundary, the new probe loads the
checkpoint's layer-zero attention HC weights and reconstructs its initial
residual streams by repeating token embeddings. It reuses the exact token
IDs from that trace and the AUTO trace, plus two seeded controls. These
are reconstructed residuals, not saved serving activations.

Each result compares 128 fresh outputs to one reference from the same
route after warmup. These are exact counts, not cross-route agreement or
independent statistical samples.

| Frozen tokens | Native RMSNorm | Native fused mix only | Native RMSNorm + fused mix | Eager RMSNorm + mix |
|---|---:|---:|---:|---:|
| Seeded, 4 rows | 128/128 | 128/128 | 128/128 | 128/128 |
| Seeded, 16 rows | 128/128 | 128/128 | 128/128 | 128/128 |
| AUTO trace, batch 1 | 128/128 | 128/128 | 128/128 | 128/128 |
| AUTO trace, batch 4 | 128/128 | 128/128 | 120/128 | 128/128 |
| CUTLASS trace, batch 1 | 128/128 | 122/128 | 124/128 | 128/128 |
| CUTLASS trace, batch 4 | 128/128 | 122/128 | 123/128 | 128/128 |

The maximum observed difference was 0.000244140625 in a single BF16
element of each differing output. The standalone eager route explicitly
uses PyTorch linear, SiLU, sigmoid and mean, not the server's compiled
fallback. The vendored kernel in SGLang `cd1dc284`,
`python/sglang/kernels/ops/gemm/hc_mix.py`, accumulates the down projection
with split-K floating-point atomics and excludes this fused route in
deterministic mode. The experiment isolates the fused call, not a causal
atomics-only patch to its internal reduction.

Raw summary SHA-256 is
`bcc37f85b414a7ffed6d15bf094605918979e6a7a68332a11ce6847e632e62d4`.

## Same-state target forward

An eager width-four server using the FlashInfer CUTLASS MoE backend
compared two native forwards and two fallback forwards from the same
frozen target inputs, positions, and restored pre-verify state. It did
not substitute GDN for this comparison. Only the fused HC selector
changed between the native and fallback pairs. The fallback was the
server's existing route, not the standalone eager implementation above.
The serving request itself continued with the original HC route.

| Actual batch | Native repeated logits, max absolute delta | Native top-token changes | Fallback repeated logits, max absolute delta | Fallback top-token changes |
|---:|---:|---:|---:|---:|
| 1 | 4.625 | 0/4 | 0 | 0/4 |
| 4 | 5.289 | 4/16 | 0 | 0/16 |

Each native forward executed 81 fused HC calls. Each fallback forward
bypassed 81 eligible calls and executed none of the fused HC kernel
entry point. Native A/A first differed at attention input in layer 5
for one request and in layer 0 for four requests (zero-based). All
inspected layer checkpoints agreed for each fallback pair. These are
two within-route repeatability checks on identical prestates, not an
assertion that native and fallback compute the same logits. Results do
not establish repeatability across other prompts, graphs, restarts,
or autoregressive rollouts.

The run exercised 25 verification rounds (14 actual four-request
batches) and delivered all 152 requested output tokens. The six-forward
diagnostic was not timed. There is no serving-default change.
The traced receipt SHA-256 is
`c40fbc9e9ebd86e284aa119aa1a291edb2f1f340855fe5fa5dfd5c8d07cffbec`.

The CLI review panel flagged two confounders in the initial design:
different rollout trajectories across runs, and bypass flags without
dispatch receipts. The final paired test restores one prestate for both
routes and checks actual fused calls separately from bypass decisions.

## Reproduce the isolated replay

Use the same isolated Python environment and checkpoints as the
[fixed-state trace](../qwen4_rtx5090_state_reference/REPORT.md#reproduce).
Pass the receipts for the AUTO and CUTLASS traces. With no receipt, the
probe runs only the seeded cases.

```bash
python benchmarks/sglang/probe_qwen4_hc_repeat.py --target "$TARGET" \
  --reps 128 --receipt auto/rounds.jsonl --receipt cutlass/rounds.jsonl
```

To reproduce the same-state comparison, use the
[eager state diagnostic launch](../qwen4_rtx5090_state_reference/REPORT.md#reproduce)
with `AX_QWEN4_ATOMIC_HC_DIAGNOSTIC=paired`, add
`--moe-runner-backend flashinfer_cutlass` to the server, and add
`--require-hc-pair` to the receipt reader.
