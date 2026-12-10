Read-only review done. No files edited, no code run, no hosts or network touched.

## Scope and bottleneck

The [speed report](../../results/minimax_thor_speed/REPORT.md:30) keeps PP2/TP1, BF16 KV, decode buckets 1/2/4 and the frozen C1/C4 workload. The C4 problem is pipeline output wait, not draft-extend GPU time, and TP2 is ruled out on this socket link because collectives alone cost tens of ms per step.

Target verify is grouped-GEMM heavy, plus about 0.35 ms per layer in small-row BF16 projections. The [attention probe](../../benchmarks/sglang/probe_minimax_attention_w8a16.py:1) attacks only that second term, so it cannot by itself close a scheduling or relay gap.

## Arithmetic scope

The trial quantizes only `qkv_proj` (8192, 3072) and `o_proj` (3072, 6144) in `MiniMaxM2Attention`. Scales are per-group `amax/127` floored at `1e-12`, cast to BF16, with weights rounded and clamped to `[-127,127]` plus 128 offset for `uint8b128`, then Marlin-repacked. See [probe packing](../../benchmarks/sglang/probe_minimax_attention_w8a16.py:18) and [trial packing hook](../../benchmarks/sglang/sglang-1.0.0-minimax-attention-w8a16-lab.patch:14).

Forward is Marlin W8A16 with BF16 activations and FP32 reduction, only when bias is `None`, `x.ndim==2`, `0<rows<=8` and BF16. See [Marlin call](../../benchmarks/sglang/probe_minimax_attention_w8a16.py:39) and [trial branch](../../benchmarks/sglang/sglang-1.0.0-minimax-attention-w8a16-lab.patch:30). Larger forwards stay BF16.

That makes prefill BF16 and decode W8A16 by construction. Prefill chunks of 512 or 2048 always take the BF16 path, while decode batches of 1–4 rows take Marlin. KV written in prefill and KV appended in decode therefore have different precision histories, so this is a mixed-precision runtime option, not parity.

Probe coverage is narrow. It tests 6 of 62 layers with synthetic `randn` inputs, no outlier or correlated-row cases, and no prefill shapes. The reported 0.7% is single-projection, single-step relative L2, not accumulated error. Group 64 is slower than group 128 and per-channel in several cases but has the lowest error, which is the right accuracy-first choice. The [rank-0 JSON](../../results/minimax_thor_speed/raw/attention-w8a16-probe/rank0-bf16-runtime.json:2) shows qkv-1 BF16 210.93 µs versus group-64 104.46 µs at 0.70% error, matching the report. The [probe log](../../results/minimax_thor_speed/raw/attention-w8a16-probe/probe.log:1) only shows an early checkpoint-architecture failure and is not the numbers source.

Open scope gaps: fused-QKV layout is assumed, `x.is_cuda` and `x.shape[1]==k` are unchecked, and bias-free projections are assumed without asserting it. If the stock projections ever carry bias, the W8 branch silently never runs.

## Runtime weight ownership

The trial keeps full BF16 `layer.weight` and adds `layer._ax_group_weights` plus `layer._ax_workspace`. BF16 cannot be freed because rows above 8 still need it.

Cost is roughly 88 MB BF16 per layer plus about 45 MB INT8 plus scales per layer. At PP2 with 31–34 layers per rank, that is about 1.4–1.55 GB extra per GPU before workspaces. This must be measured against the 8K KV budget and 4 slots.

Ownership is fragile. The INT8 weights and workspace are plain Python attributes, not registered buffers, so `state_dict`, `.to()`, reload, sleep or reshard will not track them. `_ax_type` lives on the quant-method instance while weights live on the layer. If loading order changes or packing fails partway, `apply` can see missing attributes.

Pack equivalence is unproven. Serving imports `q8_pack` and Marlin helpers from a container-mounted `ax_probe` module, while the probe defines its own pack function. Shipping needs one Marlin path or a byte-equality proof, or serving error will differ from the probed 0.7%.

## Workspace reuse under CUDA graph capture

Preallocating before capture is correct, but the prototype allocates one workspace per projection, about 62–68 per GPU. The probe uses one shared workspace for all layers and graphs. See [probe workspace](../../benchmarks/sglang/probe_minimax_attention_w8a16.py:103) versus [per-layer workspace](../../benchmarks/sglang/sglang-1.0.0-minimax-attention-w8a16-lab.patch:26).

Prefer one zeroed workspace per device and stream, allocated before capture and reused sequentially. That is safe under SGLang single-stream sequential replay, but the same workspace must never serve concurrent Marlin calls on multiple streams because it holds cross-CTA sync state.

Graph evidence is incomplete. [Graph check](../../benchmarks/sglang/probe_minimax_attention_w8a16.py:78) compares eager versus replay with identical inputs. It has no changed-input replay check, unlike the earlier MoE probe, so a frozen-input capture bug would pass. Full-model graphs with 62 quantized projections are also untested.

`x.contiguous()` inside the captured path is risky. It is a no-op for contiguous inputs, but for a strided live input it allocates during capture. Guard for contiguity and fall back to BF16 instead. Buckets 1, 2 and 4 all take the Marlin branch, so padding and dummy rows must be shown to be ignored, as in the earlier EAGLE3 dummy-row discipline.

## How to preserve native fallback

Keep the existing shape and dtype fallback, but fix the hard failures. The diff unconditionally imports the probe module, unconditionally replaces `quant_method`, and raises on non-SM110, non-BF16, non-TP1 shapes or non-base quant methods. See [replacement block](../../benchmarks/sglang/sglang-1.0.0-minimax-attention-w8a16-lab.patch:47). On any other machine or TP setting the server crashes instead of running stock.

For a shippable option: add a default-off flag mirroring the `AX_MINIMAX_QKNORM` pattern, skip the import and replacement when off, and on unsupported configs log and retain the original BF16 method. In `apply`, also require weights present, CUDA input, matching inner dim and contiguity, else call `super().apply`. Verify flag-off digests match stock and prefill outputs are bitwise unchanged.

## Most informative extra guard if serving is faster

Add a BF16-prefill, multi-step paired KL and flip-rate check over long decodes, not just one short logprob snapshot.

Start both arms from the same BF16 prefill KV, then compare W8A16 versus BF16 at decode steps such as 1, 64, 256 and 1024 plus. Measure KL, top-1 flip rate, and `</think>` or EOS timing and truncation-rate deltas. Add a larger deterministic reasoning or code subset because 8 plus 6 samples have almost no power to detect a small regression.

This targets the real risk: a prefill-BF16 and decode-W8A16 boundary, 62-layer accumulation, and a model that already truncates 4 of 6 greedy answers at 2048 tokens in the report. A small logit shift can move EOS without failing 8 short questions.

## Evidence needed before shipping

- Paired A/B on frozen dual-Thor PP2/TP1, same RX setting, same buckets and workload at C1/C2/C4, with throughput, TTFT, replay logs and live socket proof. Repeat or interleave boots because the report shows 6–12% C4 boot variation.
- Peak memory with dual residency plus one shared workspace, with no KV shrink or OOM, and correct prefill versus decode switching at all captured sizes.
- Quality: 8 objective at C1/C4 complete and correct, 6 complete answers with truncation counts preserved, paired decode logprobs plus the multi-step KL guard above. Use the timed greedy workload frozen, and run sampled publisher settings separately.
- Code: native Marlin ops only, default-off flag, graceful fallback, single shared workspace, and docs labeling it a mixed-precision option with its measured per-projection error.
