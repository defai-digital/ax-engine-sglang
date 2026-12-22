# Thor dense GDN verification experiment

Read only. Do not edit, run workloads, access servers, start agents or call external tools. Keep the answer under 420 words.

Read in order

1. `ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py` and `ax_gdn_verify_views.py`.
2. `ax-engine-sglang/tests/test_gdn_verify_tiles.py` and `gpu_gdn_recurrent_check.py`.
3. Qwen4 and the recurrent state sections of `results/thor_nvfp4_hotpath/REPORT.md` and this brief.

Thor SM110, Qwen4-35B-A3B NVFP4 plus BF16 DFlash2, SGLang 0.5.24.dev1+gcd1dc28. Dense target verify, FP32 state and intermediate snapshots, no ring and no tree, no parent token tensor. At eight requests with width four, 30 GDN recurrent updates account for 10.06 ms of the 67.48 ms target kernel sum. The upstream launch selector uses BV=32 with one warp and warns about arithmetic differences for SM100 at BV=4. We want to measure narrower value tiles with the unmodified Triton kernel before touching the plugin. K=V=128, H=16, HV=32, BF16 q/k/v, packed decode beta rounding may be enabled. Consider explicit opt-in only after device and HTTP checks. No tolerance for drift in the deterministic launcher.

Answer format

- Whether to run the experiment and what a minimal representative probe must cover, with a file anchor for the highest risk.
- Up to three concrete sources of false positives in speed or numerical parity, plus how to rule each out.
- Go/no-go thresholds and the smallest safe dispatch scope if the evidence warrants a change.
