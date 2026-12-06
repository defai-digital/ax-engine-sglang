I'll review these changes read-only, starting with the three changed files and their contracts.
Now let me verify the translated-slot convention, the layer-ID source, and whether real receipts exist to test the new strictness.
APPROVE

Read-only review of the three changed files, `contracts.py`, `audit_linear_verify.py`, and `test_gdn_chain_replay.py`. No concrete correctness regression found. All six reported bugs are actually fixed; five are CPU-confirmed by code trace plus existing regression tests, one is CPU-confirmed but its real-world trigger is GPU-only.

## Fix-by-fix verification

1. **Slot translation — fixed.** `qwen4_commit_probe.py:17-18` `live_gdn_slots()` = `translate_mamba_indices(get_mamba_indices(...)).long()`, matching `ax_gdn_chain_replay.py:63` and `test_gdn_chain_replay.py:85-90`. Both call sites use it: `qwen4_commit_probe.py:171` (`forward`) and `qwen4_state_reference.py:314` (`compare_next_logits`), which imports it at `:284`. Test at `test_qwen4_commit_probe.py:35-45` asserts the call order and non-identity result.
2. **Commit recompute — fixed.** `qwen4_commit_probe.py:38-39` recomputes with `plan_greedy_commit(row["draft"], row["predicted"], len(row["predicted"]), ())`, matching `contracts.py:19-36` and `audit_linear_verify.py:62-63`. Every downstream field is validated against the recomputed value (`:77-82`): `expected_tokens`, `expected_commit_len`, `worker_tokens`, `commit_len`, `visible`, `finished`, `published_lengths`. The regression at `test_qwen4_commit_probe.py:47-51` fails on `expected_tokens`, not on `expected_commit_len` (still 1) — so the tokens comparison is the load-bearing check and is present.
3. **Layer IDs — fixed.** `qwen4_commit_probe.py:33-34` requires `sorted(...) == list(range(draft_layers))`; shifted `[1]` with `draft_layers=1` now raises. Covered at `test_qwen4_commit_probe.py:85-89`.
4. **`sum_abs` consistency — fixed.** `qwen4_state_reference.py:89` `(m["sum_abs"] == 0) != (m["unequal"] == 0)`. No false rejection: `metrics()` computes `sum_abs` as a float64 accumulation of the same float32 `delta` that produces `max_abs` (`:66-67`), so `max_abs <= sum_abs` at `:90` is exact for any tensor with ≥1 element.
5. **Boolean/int strictness — fixed.** `type(...) is bool` covers `replayed_graph` (`:30`), `slot_mapping_checked`/`source_mapping_checked` (`:46`), `rejected_unchanged`/`location_mapping_checked` (`:53`), `finite`/`equal` (`:60`), `ignore_eos`/`finished` (`:76,79`); `type(...) is int` plus `>= 1` covers `elements` (`:59`) and `unequal` (`qwen4_state_reference.py:85-86`), which also rejects `True`/`False` since `type(True) is not int`. `:107` `is not False` rejects `0`, `None`, `""`, `"false"`. Both test cases present.
6. **Width — fixed.** `qwen4_commit_probe.py:36-37` rejects `len(draft) != width-1` / `len(predicted) != width` before the recompute, so `plan_greedy_commit` cannot raise `prediction_count` first. Covered at `test_qwen4_commit_probe.py:53-57`.

## GPU-only hypotheses (not confirmed, none lets bad data pass)

- **H1** `qwen4_commit_probe.py:293` records `"layer": key[1]` = `route.view_layer_id` from SGLang's `LayerRouter`, while `summarize_reference` validates a separately produced 0-based list (`qwen4_state_reference.py:264,278`). If the real router assigns non-0-based view IDs, a valid receipt is now rejected — fails safe, but would break the documented 5-layer run. Unverifiable here: SGLang is not vendored (`view_layer_id` appears only in these two files).
- **H2** `summarize_reference` still reads `row["expected_commit_len"]` at `:109` for `observed_commit_lengths`. Safe only because `main()` runs `summarize()` first (`:423-424`); a direct library caller gets a stale output field. Output-only, not a validation hole.

No other files were modified; no servers or git state were touched.
