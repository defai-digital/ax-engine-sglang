Verdict: not yet for opt-in. One config bypass is observed, and whole-answer parity plus end-to-end perf are still missing.

1. Observed, config: [defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py) `resolve()` early-returns on `AX_AUTO_DEFAULTS=0` without listing `AX_THOR_BF16_TILES`, so `plan()` and `_plan_thor_bf16_tiles` model/width/backend guards are skipped, while `doctor.diagnose` calls `plan()` directly and reports unsupported. `ax_thor_bf16.enable_tiles` would still install on any deterministic Thor launch. Fix: add the flag to the `resolve()` guard like `AX_DFLASH_MIXED_GREEDY`; test that `resolve()` with `AX_AUTO_DEFAULTS=0` raises `LaunchConfigError`.
2. Observed gap, parity: kernel evidence only (640 shapes eager+graph, 106k live calls); the brief states cold starts and whole answers are still needed. Block until ≥3 cold `thor-deterministic` starts at widths 4/8 show zero full-token diff flag on/off, with logs showing tile selection and Triton matmul.
3. Observed gap, perf: only a reversed-order microbenchmark per shape; no paired HTTP latency/throughput. Block until paired Thor runs in both orders report TTFT/throughput vs noise with a repeatable gain; do not infer it from the microbench.

Tendem: no shared flag/table. It needs its own SGLang pin (1.0.0 vs day-0), shapes and source hashes; reuse the wrapper pattern only.

Residual, hypothesis: `ax_thor_bf16._choose_config` keys on `data_ptr % 16`, but graphs freeze the captured kernel. If capture/replay buffers differ in alignment, replay could keep the wrong tile. Probe: log alignments at capture/replay and test a misaligned view.
