# Smaller deterministic BF16 GEMMs on Jetson Thor

Please work read-only in this repository. Do not edit files, run code, access
networks or machines, or start other reviewers. Answer in English in at most
480 words. Give a verdict, a proposed experiment and up to three concrete
correctness or deployment blockers with file or symbol references.

Read in this order.

1. `docs/decisions/2026-12-17-thor-nvfp4.md` under Qwen4 and mixed verification.
2. `results/thor_nvfp4_hotpath/REPORT.md` under Main results, Deterministic draft width with normal EOS, and Tendem with 17 prefill sizes and normal EOS.
3. `ax-engine-sglang/ax_engine_sglang/{compat,defaults,plugin,ax_qwen4_stable_hc}.py`, focusing on scoped guards and function patching.
4. `benchmarks/sglang/run_qwen4_5090.sh` and `benchmarks/sglang/run_tendem_thor.sh`.

On df-thor-01 the deterministic Qwen4 DFlash2 width-four C1 target
profile sums to 28.54 ms in 375 SGLang Triton persistent BF16 matrix
multiplications per replay. There are 121 calls with just two CTAs
on 20 SMs. The whole interval between target starts is about 45 ms.
On df-thor-02 the deterministic Tendem tree target at C8 has 48 such
two-CTA calls totaling 7.72 ms. CUDA graphs record these dimensions.

Both installed SGLang modules expose the same
`sglang.srt.batch_invariant_ops.batch_invariant_ops._matmul_persistent_triton(a,b,out_dtype,bias=None)`.
Their BF16 defaults are M,N,K tiles 128,128,64, group 8, stages 3, warps 8.
The function gets a fresh dictionary from `_matmul_persistent_configs()`
just before launch, computes grid from it and passes the values to
`matmul_kernel_persistent`. FP32 accumulates a serial loop of tl.dot
operations over K. The runtimes disable DeepGEMM on SM110. No request
to change accumulation, HC, MoE or the rest of the model.

We are considering an isolated device sweep varying only tile M,N and
warps. Keep K=64, no split K, exact byte equality to the upstream kernel
at every exercised row count, varying strides and actual model inputs.
Only if justified, consider a pinned opt-in AX flag on the deterministic
commands for one SM110, only measured BF16 shapes. No change elsewhere.
Evaluate whether this can help and the safest integration. Identify
minimum numerical, graph replay, traffic and performance checks before
offering the option. Include a stopping condition.
