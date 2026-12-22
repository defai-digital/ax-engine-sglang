# Review the Thor NVFP4 serving changes against ccc5db3

Use local, read-only inspection. Do not edit files, launch tests, use
network services or SSH. Include the new files named below even if
they are untracked. Ignore unrelated generated outputs. The report is
still being populated as hardware jobs finish.

## Reading order

1. `docs/decisions/2026-12-17-thor-nvfp4.md` and
   `results/thor_nvfp4_hotpath/REPORT.md`. The two hosts use different
   models and SGLang runtimes.
2. Under `ax-engine-sglang/ax_engine_sglang/`, review `defaults.py`,
   `config.py`, `plugin.py` and `ax_dflash_draft_vocab.py`. Check
   graph-key selection, storage lifetime, full-head fallback and
   unchanged behavior for existing profiles and explicit overrides.
3. Review `ax_btree.py`, `ax_btree_search.py`, `ax_lattice.py`,
   `fc1_branch64.py`, `qsa_short_context.py` and `qsa_prefill.py`.
   Look for reachable silent wrong results or synchronization in
   steady-state replay.
4. Inspect the affected CPU tests, `benchmarks/sglang/bench_tendem.py`,
   `ab_dflash_draft_vocab.py`, `run_tendem_thor.sh` and
   `run_qwen4_5090.sh` when following up on coverage or reproducibility.

Two additional hardware observations inform this review. On SM110,
automatic deterministic inference with Qwen4 first attempted FA3, then
failed in the HC matmul with DeepGEMM after selecting FlashInfer. With
FlashInfer and batch-invariant DeepGEMM disabled, all eight 32-token
prompts agreed across two passes each at C1 and C4. Automatic
resolution and larger tests are in progress. A 384-row BF16 draft tail
changed rounding on Thor. The new implementation uses a 1,024-row view
with only the last 384 columns of the result considered by top-k.

## Answer format

List at most four concrete findings ordered by severity. For each,
identify the function, a reachable trigger, the consequence and a
minimal test or fix. Distinguish confirmed defects from hypotheses
and give a ship recommendation for each route. If you find no blocker,
say so. No generic optimization lists. Limit the answer to 450 words.
