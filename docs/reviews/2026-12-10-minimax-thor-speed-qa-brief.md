# MiniMax M2.7 NVFP4 on distributed Thor

Read-only review. Do not edit files, launch inference, or change the test hosts.

## Reading order

1. `results/minimax_thor_nvfp4/REPORT.md` for the measured workload and baselines.
2. `benchmarks/sglang/bench_minimax_thor.py` for the frozen prompts and timing.
3. `ax-engine-sglang/ax_engine_sglang/plugin.py` and `compat.py` for the interception pattern.
4. When available, `/tmp/ax-minimax-win-20261210/source/models/minimax_m2.py` and `managers/scheduler_pp_mixin.py` under that same `source` directory. These are from the pinned SGLang 1.0.0 image, not editable project code.

## Decision under review

Beat the measured vLLM 0.34.0 rates of 16.74 and 38.04 output tok/s at one and four concurrent clients on the same two Thor devices and pinned M2.7 NVFP4 checkpoint, without losing answer quality. AX and stock SGLang currently get about 6.5 and 34 tok/s with eager decode. Do not infer a durable AX regression from the first comparison, since reversing launch order reduced the four-client gap from 7.9% to 0.7%.

We are screening existing SGLang decode graph replay, Marlin, and the native PP communication overlap options. Separately review a narrowly gated AX fusion of MiniMax's TP1 query/key RMSNorm. Its native CUDA fallback materializes two packed contiguous inputs, runs a sum-of-squares kernel, then runs the normalization kernel. For TP1 the reduction does not leave the device. A single Triton kernel can read both strided projections, use the same two independent FP32 reductions and RMS/multiply order, and write fresh contiguous outputs. No model weight or sample-policy changes. Do not enable it by default before exact reference-tensor comparisons, a CPU fallback/wiring test, and a matched GPU A/B.

## Answer format

1. Prioritize up to three speed hypotheses with concrete evidence and a falsifiable test for each. Distinguish an upstream flag from a product change in AX.
2. Identify any fusion correctness risks, supported shape boundaries, or PP invariants the tests should cover.
3. State what measured performance and quality evidence would justify shipping, and what would still be unproven.
