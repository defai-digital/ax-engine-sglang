PASS

No concrete unresolved or newly introduced correctness bugs confirmed in the current worktree.

Checked:

- `ax-engine-sglang/ax_engine_sglang/auto.py:48-86` — `--ax-auto tendem` and `--ax-auto=tendem` both move a following model to the front when no target was supplied and drop a redundant identical target; `MODEL --ax-auto eagle` and `--ax-auto=eagle` still raise `dflash2 or tendem`.
- `benchmarks/sglang/accept_oracle.py:64-83` — prefix match restores 144/144 behavior; clipped dump matches, divergent dump raises missing; both clipping directions covered by existing oracle tests.
- `benchmarks/sglang/paired_ci.py:166-168` — disjoint lanes raise `no prompts in common` even with `--allow-subset --allow-unequal-repeats`.
- `ax-engine-sglang/ax_engine_sglang/defaults.py:987-992` and `1362-1369` — stable HC validated when `AX_AUTO_DEFAULTS=0`.
- `ax-engine-sglang/ax_engine_sglang/config.py:277-279` and `defaults.py:959-962` — MTP3 plus stable HC rejected in both layers.
- `ax-engine-sglang/ax_engine_sglang/ax_chain.py:441-449` and `503-535` — missing batch-1 tree graph raises clearly; unused main capture with trees off skips `max([])` while still calling the original capture.
