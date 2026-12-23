# MiniMax M2.7 on two Thor systems

## W8A16 attention for autoregressive serving

`AX_MINIMAX_ATTN_W8A16=1` is an opt-in projection route for a static
MiniMax M2.7 NVFP4 checkpoint on two NVIDIA Jetson Thor systems with
SGLang 1.0.0. It uses group-64 INT8 weights and BF16 activations for
the Q/K/V and output projections when there are one to eight input
rows. It retains the native BF16 weights and uses them for larger
forwards. The NVFP4 experts and the BF16 KV cache are unchanged.
This is a precision change, not a bitwise-equivalent optimization.

Set the flag on both ranks and use the ordinary PP2 rendezvous and
node-rank arguments with the AX Engine launcher. The supported profile
uses autoregressive decoding without speculative flags.

```text
--tp-size 1 --pp-size 2 --nnodes 2
--quantization modelopt_fp4 --dtype bfloat16 --kv-cache-dtype bfloat16
--attention-backend triton --moe-runner-backend flashinfer_cutlass
--fp4-gemm-backend flashinfer_cutlass --disable-overlap-schedule
```

The option is off by default and is incompatible with
`AX_QUALITY_PROFILE=verified`. SGLang refuses online weight updates in
this profile to avoid reusing old packed projections. Restart to change
the weights. The packed weights add about 1.31 GiB per rank for a 31/31
layer split, before workspace and allocator overhead. This option reduces
bytes read per small forward, not resident model memory. It does not run
with EAGLE3.

On one two-host replica over the same 10 GbE QSFP link, the AX Engine
1.0.0 source package improved generation throughput by 25.7%, 17.0%
and 23.2% at one, two and four clients versus stock SGLang 1.0.0. The
comparison kept the NVFP4 experts, BF16 KV cache and ordinary
autoregressive decode in both arms.
[Serving table, chart and answer checks](../results/minimax_thor_speed/REPORT.md#pp2-autoregressive-serving-with-w8a16-attention)

Size the KV pool for the input and output tokens across active requests.
In the long-answer C4 follow-up, four 74-token prompts with a
3,072-token output limit could need about 12,600 KV slots. The
8,192-token pool from the short throughput test caused retractions on
both engines and a server error in the AX arm. Use a larger pool, such
as `--max-total-tokens 16384` with sufficient memory, for that workload.
At 16,384 both engines served all eight requests without an error or
retraction. AX finished 7/8 answers within the output cap and stock
finished 5/8.

## Optional EAGLE3 speculative decoding

> This option needs AX Engine 1.0.x with SGLang 1.0.0. AX Engine 1.1.0
> refuses `AX_MINIMAX_PP_EAGLE3=1`, because SGLang 1.0.1 changed the
> pipeline-parallel verify step that it extends.

AX Engine 1.0.x supports an optional EAGLE3 path for the MiniMax M2.7
architecture on SGLang 1.0.0. The extension passes the target's
early-layer features across pipeline stages. SGLang still verifies
the draft tokens against the target model. This feature is off by
default and does not change other MiniMax serving profiles.

### When to use it

The [dual-Thor report](../results/minimax_thor_speed/REPORT.md)
compares the same NVIDIA NVFP4 target and BF16 KV cache on one
two-host PP2/TP1 replica. With the one-step, 32K-vocabulary draft,
the two AX boots reached 18.82–18.92 output tok/s for one active
request, versus 17.32–17.46 for tuned stock SGLang. First-token
latency was slightly higher. At four concurrent requests the
same draft was slower than tuned stock. For concurrent throughput on
this hardware, use autoregressive serving, with the optional W8A16
profile above if you accept the attention precision change.

On this two-host lab link, the NCCL Socket preflight favored PP2 over
TP2. Lowering RX interrupt moderation on the dedicated interface reduced
small-message collective latency, but did not remove the cost of three
reductions per layer. The temporary settings were restored. This is a
deployment observation, not a required AX launch setting. [QSFP preflight and controls](../results/minimax_thor_speed/REPORT.md#does-tensor-parallelism-fit-this-qsfp-lane)

### Enable the optional profile

Set `AX_MINIMAX_PP_EAGLE3=1` and `SGLANG_ENABLE_PP_SPEC=1` on
both hosts, and launch through AX Engine with the same model and
draft directories on each. Keep the ordinary PP2 rendezvous and
node-rank arguments for your two hosts. The timed comparison also
set `SGLANG_PP_COMM_OVERLAP=1` and
`SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD=1` on both arms,
captured decode graphs for batch sizes 1, 2 and 4, and disabled
prefill graphs. Pass the following model arguments on each rank.

```text
--tp-size 1 --pp-size 2 --nnodes 2
--quantization modelopt_fp4 --dtype bfloat16 --kv-cache-dtype bfloat16
--speculative-algorithm EAGLE3
--speculative-draft-model-path /path/to/minimax-m27-eagle3-32k
--speculative-draft-model-quantization unquant
--speculative-draft-attention-backend triton
--speculative-eagle-topk 1 --speculative-num-steps 1
--speculative-num-draft-tokens 2
--disable-overlap-schedule
```

Use the [pinned NVIDIA NVFP4 target](https://huggingface.co/nvidia/MiniMax-M2.7-NVFP4/tree/e79701cb1f9dce8fe5395b9ed2b20170beebecde)
and [pinned 32K draft](https://huggingface.co/asherszhang/MiniMax-M2.7-EAGLE3-draft-vocab32k/tree/180d09b2607081bb15acbeef20f72aa3fd72c133)
to reproduce the test. The base engine's validation still applies.
The extension is limited to MiniMax M2.7, CUDA, PP2/TP1, no DP or
CP, and a single-branch EAGLE3 proposal.
