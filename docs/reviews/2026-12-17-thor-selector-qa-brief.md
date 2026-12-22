# Mixed greedy verification and connection turnover on Thor

Read-only implementation QA. Inspect the local files in order. Do not
edit files, run workloads, access credentials, use the network or log
in to devices. Report specific bugs and tests instead of rewriting code.

## Scope

On df-thor-01, Qwen4-35B-A3B NVFP4 with the full BF16 DFlash2 head
and the pinned day-0 SGLang build had different greedy responses
when another request used sampling. A separate diagnostic recorded
post-processing logit bytes at the first difference. We want to
preserve sampled-row decisions for a fixed call, without promising
sampled sequence determinism or equivalence to the target alone.

A prototype replay of the original selector plus torch.argmax on all
processed logits added about 38–332 microseconds to acceptance for
the tested four- and eight-slot cases. SGLang's JIT argmax was
faster, but has different NaN handling. The first synthetic fixture
matched even with the native implementation. The real mixed holdout
is a negative control. The current device test has extra high-tie
rows and checks Philox state and subsequent draws. Cold HTTP and
installed-package validation are ongoing. Distinguish a missing
test from a demonstrated implementation bug.

## Ordered reading

1. results/thor_nvfp4_hotpath/REPORT.md, Greedy replies in a mixed batch
   and Tie order during verification.
2. ax-engine-sglang/ax_engine_sglang/ax_dflash_mixed.py.
3. The AX_DFLASH_MIXED_GREEDY paths in config.py, plugin.py, compat.py,
   defaults.py and doctor.py in the same package.
4. ax-engine-sglang/tests/test_dflash_mixed.py and gpu_dflash_mixed.py.
5. benchmarks/sglang/check_qwen4_mixed.py, check_stream_reuse.py and
   the corresponding test_qwen4_mixed.py and test_stream_reuse.py.
6. ax-engine-sglang/README.md and benchmarks/sglang/README.md for those
   options and commands.

## Response

Give a verdict, then at most five findings by severity with file
and line, trigger, consequence and smallest fix or test. Check cutoff
handling, startup gates, homogeneous fast paths, stable tie order, RNG
preservation, device synchronizations, the connection control and
measurement validity. Mention any remaining uncertainty and distinguish
blocking defects from optional work. Under 600 words.
