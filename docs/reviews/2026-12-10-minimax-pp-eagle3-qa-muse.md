Read-only review complete. No files changed, nothing launched. Findings below, ordered by likelihood to hard-block.

## Context from the report

The [speed report](/Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md:18) sets the baseline at 17.31 C1 / 40.26 C4 tok/s with native decode graphs (capture sizes 1, 2, 4, CUTLASS) and requires full-answer comparison with EOS before attributing any gain. The plugin's [compat layer](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/compat.py:109) already supports transactional, version-checked patches via `rebuild_function`, so every correction below can follow that pattern.

## Hard blockers

**B1. Native PP validation rejects EAGLE3 at startup.**
[validation_hook.py](/tmp/ax-minimax-win-20261210/source/arg_groups/validation_hook.py:242) asserts PP plus speculative is EAGLE non-multi-layer only, so the trial refuses to boot before any forward runs. The gated relay also documents that it carries an EAGLE-shaped tree (`L250-L255`) and keeps strict asserts on disaggregation, adaptive width, attention DP, and routed experts (`L256-L274`).
Correction: add one narrow exception that allows EAGLE3 only for exactly TP1/PP2, top-k 1, fixed tree, no adaptive, no attention DP/CP, no disaggregation, no routed experts, with `SGLANG_ENABLE_PP_SPEC` on. Keep every other assert untouched.
Test: boot matrix where each forbidden flag still raises and only the allowed combo passes.

**B2. Rank 0 never captures, and the proxy has no aux channel.**
[MiniMax setter](/tmp/ax-minimax-win-20261210/source/models/minimax_m2.py:1070) early-returns on non-last ranks (`L1071-L1072`), so rank 0 holds an empty capture list. The [model forward](/tmp/ax-minimax-win-20261210/source/models/minimax_m2.py:1010) returns only `residual_batch.to_pp(...)` on non-last ranks (`L1010-L1011`), discarding aux even if captured. The `dspark_hidden_states` wire slot exists in [buffers.py](/tmp/ax-minimax-win-20261210/source/model_executor/runner_utils/buffers.py:99) (`L99-L102`), but [misc_utils.py](/tmp/ax-minimax-win-20261210/source/model_executor/model_runner_components/misc_utils.py:109) sizes it to 0 unless the model defines `get_pp_proxy_dspark_hidden_size` (`L109-L116`), which MiniMax does not.
Correction: resolve per-rank capture sets from the same numbering (note the `+1` at `minimax_m2.py:1083`), pack rank 0's ordered prefix into the returned proxy dict, and add a gated `get_pp_proxy_dspark_hidden_size` returning prefix-layers times hidden width. Assert at startup that PP1's resolved list equals the PP2 union in order.
Test: eager PP2 versus PP1 row-for-row aux comparison on a fixed prompt before enabling any graph.

**B3. A missing prefix is silently dropped or stale at graph replay.**
[decode_cuda_graph_runner.py](/tmp/ax-minimax-win-20261210/source/model_executor/runner/decode_cuda_graph_runner.py:1644) copies only keys present in the static buffers and skips the rest (`L1644-L1647`), so a live proxy without the prefix leaves stale rows from a prior batch with no error. This directly violates the no-invented-values rule.
Correction: in the gated EAGLE3-PP path, raise when the prefix key is absent or its row count mismatches, in both the pre-planned refresh branch and the `fill_from` side-slot copy.
Test: replay with the prefix deliberately omitted must error; it must never emit tokens.

**B4. EAGLE3 may fall through the EAGLE graph branches.**
[get_spec_info](/tmp/ax-minimax-win-20261210/source/model_executor/runner/decode_cuda_graph_runner.py:2218) builds `EagleVerifyInput` with `FULL` capture only under `is_eagle()` or `is_standalone()` (`L2218-L2231`), and [base_runner.py](/tmp/ax-minimax-win-20261210/source/model_executor/runner/base_runner.py:689) keys its dummy `hidden_states` the same way (`L689-L698`). If `is_eagle()` excludes EAGLE3, capture stays at `NULL` and the first verify replay trips [_validate_capture_hidden_mode](/tmp/ax-minimax-win-20261210/source/model_executor/runner/decode_cuda_graph_runner.py:1583) (`L1583-L1588`). `spec_info.py` is absent from the pinned subset, so I could not confirm this.
Test (needs a shell, which this session lacks): inspect `is_eagle`, `is_eagle3`, and `create_dummy_verify_input` in the installed SGLang 1.0.0, then run a capture-only EAGLE3-PP2 boot. If `spec_info` comes back `None`, extend both branches to EAGLE3 under the same gate.

**B5. Draft `fc` width is the loud-or-silent boundary.**
[llama_eagle3.py](/tmp/ax-minimax-win-20261210/source/models/llama_eagle3.py:237) applies the `fc` projection only when packed width differs from embed width (`L237-L247`), and `fc` expects `num_aux * hidden_in` (`L156-L167`). With 3 times 3072 against a 3072 draft hidden size, a missing layer crashes loudly on shape, which is the safe failure. The silent hazard (packed width accidentally equal to draft hidden, skipping `fc`) is arithmetically impossible here, but only just.
Test: assert packed width equals `num_aux * hidden_in` on the tail before logits, and byte-compare PP2 versus PP1 packed aux on fixed input.

**B6. Prefill-to-verify transition has two unverified row selections.**
The safe pattern already exists: first decode carries a [degenerate relay](/tmp/ax-minimax-win-20261210/source/speculative/pp_spec_relay.py:56) of bonus plus zeros (`L56-L68`), and zero drafts are rejected, costing acceptance rather than correctness ([scheduler_pp_mixin.py](/tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py:1559), `L1566-L1568`). Prefill runs with `FULL` capture and only the tail continues into `draft_extend_for_prefill` ([eagle_worker_v2.py](/tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py:1700), `L1700-L1723`, `L1743-L1745`). Unverified: tail-token selection inside `_draft_extend_for_prefill` and chunked-prefill behavior, plus the `capture_hidden_mode=None` in the [verify rebuild](/tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py:1665) (`L1665`), which must resolve to `FULL` for EAGLE3 as it does for EAGLE.
Correction: gate the first trial to non-chunked prefill, then enable chunking separately.
Test: first decode after prefill must show zero accepts with bonus matching eager, and identical packed aux for the prefill tail rows in PP1 versus PP2.

**B7. Draft snapshot contract needs an offline check.**
Key sites: aux count resolution and `fc` ([llama_eagle3.py](/tmp/ax-minimax-win-20261210/source/models/llama_eagle3.py:156), `L156-L167`), norm flags (`L173-L196`), head loading (`L306-L314`), legacy key map (`L337-L343`), and the vocab-scatter bypass when hot ids are absent ([eagle_worker_v2.py](/tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py:290), `L290-L302`). Full 200,064 vocabulary means no `d2t` scatter, which removes one blocker. The tail holds the target `lm_head` while rank 0 has `PPMissingLayer` (`minimax_m2.py:1051-L1059`), so head sharing must resolve on the tail.
Test: check `config.json` maps to `LlamaForCausalLMEagle3`, aux id count equals captured total, `target_hidden_size` is 3072, norm flags match checkpoint keys, and head weights load or share on the tail.

**B8. Prefix lifetime across async proxy send is unconfirmed.**
Rank 0 sends the proxy asynchronously fenced by the launch event ([scheduler_pp_mixin.py](/tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py:1106), `L1106-L1112`), with a forward fence flag and a WAR barrier in the event loop. MiniMax captures through `AuxHiddenStateList`, which clones per capture ([aux_hidden_states.py](/tmp/ax-minimax-win-20261210/source/layers/aux_hidden_states.py:20), `L20-L26`) rather than writing a shared graph buffer. Confirm `_pp_apply_war_barrier` fences per message so the next forward cannot overwrite the prefix before the send completes.

## Relay extension versus verification change versus unchecked accept

These three differ in what gates the emitted token, and only the first is proposed.

- **Native PP relay extension (proposed, safe direction).** Rank 0 forwards early-layer features so the tail's draft step sees the same concatenated input as single-stage. Target verification, accept logic, and sampling stay stock: every stage verifies the same tree rebuilt from relayed tokens and topology ([scheduler_pp_mixin.py](/tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py:1559), `L1559-L1568`), the last stage tail-drafts the next chain ([eagle_worker_v2.py](/tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py:1655), `L1660-L1692`), and accepts plus bonus tokens ride the existing relay (`scheduler_pp_mixin.py:1009-L1026`). A transport bug here degrades to rejections or a loud shape crash, not wrong tokens. Confinement evidence: aux buffer width stays 0 for non-DFlash ([misc_utils.py](/tmp/ax-minimax-win-20261210/source/model_executor/model_runner_components/misc_utils.py:124), `L124-L133`), and the DFlash graph branch keys on `is_dflash_family()` (`decode_cuda_graph_runner.py:2253`), so no DSpark or DFlash verification can activate while the algorithm stays EAGLE3.
- **Changing target verification (not proposed, out of scope).** Any edit to the accept path, retrieve-index logic, or bonus sampling would break the stock-verification guarantee. Flag such edits as scope violations in review.
- **Accepting draft output unchecked (forbidden).** Emitting tail-drafted tokens without a verify round, or treating a missing prefix as accepted, is never allowed. The degenerate relay is the approved fallback shape: propose nothing and let verification reject. Note the native zero-stub precedent ([eagle_worker_v2.py](/tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py:1886), `L1886-L1910`) applies only to skipped drafts that are never consumed; the proposal's no-zeros rule for live requests is stricter and correct.

One open question for the "before target logits" wording: confirm in `LogitsProcessor` that aux features are passthrough to the draft input and cannot shift target logits. If aux ever mixes into sampled logits, a zero or stale prefix would corrupt verification itself rather than just the draft.

## Could not verify (absent from the pinned subset)

Each needs one read in the installed SGLang 1.0.0: `speculative/spec_info.py` (`is_eagle`, `is_eagle3`, `create_dummy_verify_input`); `speculative/eagle_worker_common.py` (`build_eagle_verify_input`, `run_eagle_verify`, `prepare_for_draft_extend`); `layers/logits_processor.py` (aux packing, target-logit independence); `layers/layer_boundary/residual.py` (`to_pp`/`from_pp` payload shape); `model_executor/forward_batch_info.py` and `forward_mode.py` (`PPProxyTensors`, `CaptureHiddenMode` ordering and derivation); `model_executor/runner/prefill_cuda_graph_runner.py` (prefill proxy path); `layers/attention/linear/utils.py` (`pp_spec_stable_rows_enabled`); `speculative/eagle_utils.py` (tree row order, prefill tail selection).

## Suggested order

Boot gate matrix (B1), offline snapshot check (B7), `is_eagle3` branch confirmation (B4), eager PP1-versus-PP2 aux equivalence (B2, B5), missing-prefix-must-raise test (B3), non-chunked prefill transition (B6), send-fence confirmation (B8), then the C1/C4 run with acceptance-rate logging and full-answer comparison per the report's quality bar.
