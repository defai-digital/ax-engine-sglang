APPROVE

No concrete correctness regression found in read-only review.

Confirmed (CPU logic):

1. Slot translation fixed. [qwen4_commit_probe.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py:17) `live_gdn_slots()` does `translate(get(...)).long()`, used at [:171](forward) and [qwen4_state_reference.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py:314) `compare_next_logits()`, matching [ax_gdn_chain_replay.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_gdn_chain_replay.py:63).
2. Commit recompute fixed. `summarize()` [:38](recompute) uses `plan_greedy_commit(draft,predicted,len(predicted),())` and checks `expected_tokens`, `expected_commit_len`, `worker_tokens`, `commit_len`, `visible`, `finished`, `published_lengths` at [:77-82](checks), consistent with [contracts.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/contracts.py:19) and [audit_linear_verify.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/audit_linear_verify.py:62).
3. Layer IDs fixed. [:33-35](layer check) requires `sorted(...)==list(range(draft_layers))`; shifted `1` rejected.
4. `sum_abs` fixed. [qwen4_state_reference.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py:89) `(sum_abs==0)!=(unequal==0)` plus `max_abs<=sum_abs`; exact tensors with nonzero sum rejected.
5. Booleans fixed. `type(...) is bool` for `replayed_graph`, GDN/KV flags, `finite`/`equal`, `ignore_eos`/`finished`, `type(elements) is int and >=1` at [:30](bool),[:46](gdn),[:59](tensor); standalone `is not False` at [qwen4_state_reference.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py:107) rejects `0,None,"","false"`.
6. Width fixed. [:36](width) requires `len(draft)==width-1` and `len(predicted)==width`.

GPU-only hypotheses (unverified here): real `translate_mamba_indices` non-identity mapping and eager-only `mamba_cache_indices` equality; logic matches established convention but not run on GPU.

All six reported bugs are actually fixed.
