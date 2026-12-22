# Jetson Thor NVFP4 FlashInfer tuning controls

Read only. Do not edit files, run a benchmark, log in to a server, use the network or launch agents. Limit answers to 400 words.

Read in order

1. `ax-engine-sglang/ax_engine_sglang/defaults.py`, including parity and deterministic settings.
2. `benchmarks/sglang/run_tendem_thor.sh`, `run_qwen4_5090.sh` and `bench_thor_v1_refresh.py`.
3. `results/thor_nvfp4_hotpath/REPORT.md` sections on launch settings, repeated starts, timing, numerical checks, and this brief.

On SM110 the Tendem DFlash2 NVFP4 tree uses a Qwen3.8-27B dense NVFP4 target. CUTLASS FP4 is a major GPU cost. Qwen4-35B-A3B DFlash2 uses CUTLASS MoE at the other host. The pinned SGLang runtimes and FlashInfer 0.7.4 expose a built-in autotuner. Both protocols deliberately disable it today. The SGLang 1.0.0 code skips tuning when deterministic inference is on and has a cache-reuse switch SGLANG_FLASHINFER_AUTOTUNE_CACHE. Earlier results on different GPUs describe a draft hang and row-dependent numerical differences. We can safely test ordinary launcher flags in isolated containers with a bounded startup timeout. No invasive kernel patches.

Answer format

- Advise for or against a throughput-only measurement on each host.
- What needs to be held fixed to compare a cold cache, a reused cache, and the existing disabled baseline? Identify up to three risks and their minimal checks, anchored in source.
- What would justify an explicit extra throughput option? Keep the parity and deterministic profiles separate. Rule out invalid measurements and suggest stop conditions.
