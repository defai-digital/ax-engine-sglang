PASS

Grok's crash is fully resolved and the combined diff shows no concrete correctness regression. I verified read-only by inspection because shell execution is disabled here, so I did not re-run commands.

**Follow-up fix**

[helper](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:138) returns `()` unless `architectures` is a list or tuple of strings. All dict-config string operations now go through it: [is_qwen4_exp](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:145), [is_qwen4](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:151), [drafter_kind](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:290), Qwen planning, [auto](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/auto.py:91), and [qualification](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/qualification.py:70). No raw `.get("architectures")` remains except the helper and [doctor validation](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py:272).

[Doctor](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py:270) validates target and drafter before planning and skips `plan()` when errors exist. Report construction uses safe helpers, so `target_key` returns `None` and `drafter_kind` returns `None` for invalid members instead of crashing.

**Explicit cases**

- Target `"Qwen3_5ForConditionalGeneration"`, `[1]`, `[None]`, `["Qwen3_5ForConditionalGeneration", 1]`: helper returns `()`, doctor emits `invalid architectures`, status is `unsupported`, `qualified_as` is `None`, and `is_qwen4_exp` safely returns `False`. This matches [regression test](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_quality_profile.py:869).
- Drafter `[1]`: helper returns `()`, `drafter_kind` returns `None` without `startswith` crash, doctor emits `invalid architectures`, and `drafter.kind` is `None`.
- Valid lists: `["Qwen3_5ForConditionalGeneration"]` still qualifies as `qwen3.8-27b-nvfp4` and `["DFlash2DraftModel"]` still yields `dflash2`, covered by [qualification test](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_quality_profile.py:48) and [auto test](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_auto.py:38).

**Other fixes**

- [paired_speed](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_speed.py:62) rejects empty or unequal selected coverage and accepts equal nonempty filters.
- [branch_pages](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py:20) uses `visible.sum`, so `size=1,width=8` gives non-negative monotonic `indptr` while `size>=width` is unchanged.
- [Doctor](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py:276) rejects explicit Humming when `find_spec` is missing, and [release-pinned check](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py:352) rejects the four features on allowed untested runtimes.
- [read_json](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:1307) and [load boundary](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py:245) accept only dicts.
