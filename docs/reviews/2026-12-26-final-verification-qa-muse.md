PASS

Both follow-ups are sound in the current worktree, and the original four groups still hold. No new concrete correctness bug confirmed.

**Follow-ups**

- [defaults.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py):158-169: `gdn_shape` returns `None` when `layer_types` is not `list`/`tuple`. `5`, `True`, strings, dicts, sets, and other truthy non-sequences hit the `None` path; falsy values become `()`. Lists with non-string members use `==` counting, so no crash. Valid list/tuple shapes still return `(layers, heads)`.
- [doctor.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py):184-199: attached `=0`, `=-1`, `=`, `=abc` fail via `int()` `ValueError`; space-form `int()` failures including `9`*5000 fail the same way. Empty, `0`, and `-1` (unconsumed, so empty) fail the positivity check. All exit via `arg_parser.error`, status 2. `1 8` and `=8` still parse, and `model_path` is restored.
- [doctor.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py):281-283,334,390-396,445-446: `diagnose` records `target_config_error`, skips `plan` when errors exist, and the replay probe catches `LaunchConfigError`. Later `target_key`/`gdn_shape` calls are now safe, so malformed `layer_types` yield `unsupported`.
- [defaults.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py):998-1000 and [auto.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/auto.py):132-135: `plan`/`resolve` raise `LaunchConfigError`, `expand` raises `AutoLaunchError` before `gdn_shape` use.

**Originals**

- [paired_ci.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_ci.py):90-98,138-139 rejects bool, non-numeric, non-finite, zero, negative, and overflowing `wall_s`; `--resamples <1` errors before loading.
- [accept_oracle.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/accept_oracle.py):73-76 prefers exact `tuple` match, falls back to clipping/missing-bonus only when no exact remains.
- Nested `text_config`/`layer_types`/head/quant checks still reject via public error types; valid Qwen3.8/Qwen4 controls retain behavior.

**Actually run**

None. Shell execution is disabled in this session, so I ran no Python reproductions and no test commands. Verification is by inspection of the files above plus `test_quality_profile.py:835-845,898-915`, `test_defaults.py:87-98`, `test_auto.py:117-121`, `test_benchmark_tools.py:576-584`, and `benchmarks/sglang/test_paired_ci.py:107-117`.
