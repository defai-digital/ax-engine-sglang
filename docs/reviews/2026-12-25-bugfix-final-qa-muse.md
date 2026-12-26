PASS

The fixes are sound. I found no unresolved or newly introduced correctness bug in the six areas.

**1. Oracle matching** — [accept_oracle.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/accept_oracle.py:64) requires `prefix == item` or `item[:-1] == prefix`, so a dump longer than the saved output no longer matches. The existing missing-bonus case (`[10,20]` vs `[10,20,30]`) still matches, and the new rejection test covers the longer case.

**2. Disjoint lanes** — [paired_ci.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_ci.py:166) fails when the intersection is empty, before repeat checks. Overlapping lanes are unaffected; disjoint without `--allow-subset` still fails earlier.

**3. Stable-HC with defaults off** — [defaults.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/defaults.py:1362) no longer early-returns when `AX_QWEN4_STABLE_HC=1`, so [defaults.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/defaults.py:987) validates via `launch_error`. With `AX_AUTO_DEFAULTS=0` it returns before other defaults, with only notes.

**4. `--ax-auto` model position** — [auto.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/auto.py:48) fronts a single following model when no prior model exists, drops a redundant identical copy, and treats `MODEL --ax-auto eagle` as an invalid family. The `eagle` rejections and fronting cases in `test_auto.py` hold.

**5. MTP3 + stable-HC** — [config.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/config.py:277) and [defaults.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/defaults.py:959) both reject the combination with the same message. MTP3 returns early in `register()` before AX patches install.

**6. Empty graph sizes** — Both [ax_chain.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_chain.py:384) and [ax_chain.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_chain.py:484) filter then guard `max()` with `if ... and self.capture_bs`. Required tree capture raises the batch-size-1 error via `_check_single_graph`; the unused main with trees off calls the original capture and skips `max`, as the maintenance test asserts.
