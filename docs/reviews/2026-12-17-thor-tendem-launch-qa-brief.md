# Jetson Thor Tendem multi-client launch review

Read local files only. Do not edit files, run tests, access the network
or use SSH. Treat any CPU or device checks you suggest as unexecuted.

On SM110, the measured mixed NVFP4 Tendem launch uses a Qwen3.8-27B
NVFP4 target, SGLang 1.0.0, one GPU, 4 or 8 slots, a local pairing
record requesting block 16 and FC1_DFLASH_TREE. Four environment
variables select width 8 for the chain, its graph and its draft graph
and reserve 8 SSM positions. That enables the current replay, batched
tree and Triton defaults. We are measuring the same launch with those
variables omitted. The accelerated route can change greedy replies.

Consider making the measured multi-client recipe easier to select.
Evaluate an explicit `AX_QUALITY_PROFILE=fast` plan limited to this
pairing and platform, an opt-in benchmark launcher, and keeping the
current launch requirements. Explicit settings, parity and verified
launches must retain their meaning. Correct early and late resolution
and safe state allocation matter more than reducing the flag count.

## Reading order

1. `results/thor_nvfp4_hotpath/REPORT.md`, especially the Tendem recipe.
2. `ax-engine-sglang/ax_engine_sglang/defaults.py` and `tendem.py`.
3. `ax-engine-sglang/ax_engine_sglang/config.py`, `plugin.py` and `doctor.py`.
4. `ax-engine-sglang/tests/test_defaults.py` and `test_tendem.py`.

## Answer format

Give a recommendation, the two most consequential failure modes with
file and function references, and the minimum CPU and device checks.
Identify any launch constraint a proposed change would silently weaken.
Limit the answer to 400 words.
