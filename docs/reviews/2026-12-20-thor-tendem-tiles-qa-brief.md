# Tendem BF16 tiles on the 27B Thor tree

Read-only QA and design review. Use only the checkout, including new untracked source files. Do not edit, execute benchmarks, use devices, access the network, or use other agents.

## Read in order

1. The final decision before "Review records" in `docs/decisions/2026-12-17-thor-nvfp4.md` and the Thor passages in `ax-engine-sglang/README.md`.
2. `benchmarks/sglang/run_tendem_thor.sh`, then the configuration and startup path for `AX_TENDEM_BF16_TILES` in `ax-engine-sglang/ax_engine_sglang/{config,doctor,compat,defaults,plugin}.py`.
3. The implementation in `ax-engine-sglang/ax_engine_sglang/ax_thor_bf16.py`, the test oracle in `ax-engine-sglang/tests/gpu_thor_bf16.py`, and `test_thor_bf16.py` alongside it.

## Questions

Check the separation between the day-0 Qwen4 route and the 1.0.0 Tendem tree. The mixed Tendem checkpoint declares block size eight in config.json, its pairing record specifies sixteen, the launch sets sixteen draft tokens and the tree later reserves thirty-two verification nodes. A standalone diagnostic with actual checkpoints compared 5,964 dynamic calls over CUDA graph replays, all BF16 outputs identical to stock. Two isolated sweeps reduced kernel time for 16 selected shapes. HTTP, installed-wheel comparison and cache studies are still running.

Which uncovered inputs or lifecycle transitions would risk a wrong launch or wrong output? What evidence would justify shipping this opt-in even when its gain varies with load? Identify the smallest fixes and distinguish findings from hypotheses. Do not infer end-to-end performance from isolated kernels.

## Answer format

Give a verdict, up to three findings with file and function, a reproduction or test for each, and a residual risk. Keep the answer below 350 words.
