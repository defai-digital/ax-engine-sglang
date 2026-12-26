PASS

Both fixes are sound and their regressions assert the right behavior. I inspected the current tree read-only because shell and writes are disabled here.

**Fix 1 — paired-speed coverage** in [paired_speed.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_speed.py:58):
- `selected()` filters by `--sets` and `--conc`, then `keys != selected(b)` rejects different coverage and `not keys` rejects empty selection.
- Rejected: no filter with left `{code,math}` vs right `{code}` mismatches, and `--sets chat` selects empty on both sides. Accepted: `--sets code` selects shared `{(code,1)}` and prints the no-per-request row. That matches `test_paired_speed_rejects_different_workload_coverage`.
- Surrounding `points()`, `decode_seconds()`, and `group()` still validate duplicates, diagnostics, timing counts, and `>1` token / `>0` decode guards. No new reachable bug.

**Fix 2 — short-prefix pages** in [ax_verify_attention.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_verify_attention.py:20):
- No-mask path now uses `visible.sum(dim=1)`, same as masked path, so lengths are `max(0, steps_init)`.
- Short `size=1,width=8`: `steps=[0,0,0,0,0,0,0,1]`, `indptr=[0,0,0,0,0,0,0,0,1]`, `pages=[10]`. Exact-width `size==width` and long `size>width` keep `steps_init` because it's already in `[1,size]`, so `test_two_chains_with_different_prefix_lengths` and the masked sibling test retain exact output.
- `histories` selects the first `steps[i]` pages per row, so total pages equals `indptr[-1]`. Masked path and wrapper boundary are unchanged.
