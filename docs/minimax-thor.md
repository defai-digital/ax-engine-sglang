# MiniMax M2.7 speculative decoding on two Thor systems

AX Engine supports an optional EAGLE3 path for the MiniMax M2.7
architecture on SGLang 1.0.0. The extension passes the target's
early-layer features across pipeline stages. SGLang still verifies
the draft tokens against the target model. This feature is off by
default and does not change other MiniMax serving profiles.

## When to use it

The [dual-Thor report](../results/minimax_thor_speed/REPORT.md)
compares the same NVIDIA NVFP4 target and BF16 KV cache on one
two-host PP2/TP1 replica. With the one-step, 32K-vocabulary draft,
the two AX boots reached 18.82–18.92 output tok/s for one active
request, versus 17.32–17.46 for tuned stock SGLang. First-token
latency was slightly higher. At four concurrent requests the
same draft was slower than tuned stock. Use the native,
non-speculative configuration for concurrent throughput on this
hardware.

On this two-host lab link, the NCCL Socket preflight favored PP2 over
TP2. Lowering RX interrupt moderation on the dedicated interface reduced
small-message collective latency, but did not remove the cost of three
reductions per layer. The temporary settings were restored. This is a
deployment observation, not a required AX launch setting. [QSFP preflight and controls](../results/minimax_thor_speed/REPORT.md#does-tensor-parallelism-fit-this-qsfp-lane)

## Enable the optional profile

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
