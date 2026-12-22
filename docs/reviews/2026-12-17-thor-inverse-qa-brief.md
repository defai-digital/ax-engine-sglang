# Thor GDN inverse and eight-slot admission review

Read-only local review against `ccc5db3`. Do not edit files, contact
the network or devices, or run tests. Ignore unrelated files. Hardware
validation continues separately on two isolated servers.

## Reading order

1. `docs/reviews/2026-12-17-thor-inverse-design-qa-brief.md` and the
   corresponding Kimi Code and Claude reviews for the prototype and risks.
2. Under `ax-engine-sglang/ax_engine_sglang/`, inspect
   `fc1_block_inverse.py`, both `tree_kernels.py` and `ax_btree_kernels.py`,
   `ax_gdn_verify_tiles.py`, `fc1_fused.py` and the control in `config.py`.
3. `benchmarks/sglang/bench_tree_finish.py` and
   `ax-engine-sglang/tests/test_gdn_verify_tiles.py`. Check that the
   proposed device comparison would detect a wrong result.
4. In `benchmarks/sglang/`, check the additional explicit eight-slot Thor
   option in `run_qwen4_5090.sh` and `ab_dflash_draft_vocab.py`. It sets
   one free slot as the admission threshold. Inference can vary with
   changing batches. This is a throughput option, outside deterministic mode.

## Answer format

In at most 400 words, prioritize confirmed correctness, stability and
hot-path issues, with file and line references and the smallest effective
fix for each. Check aliasing, bounds, rounding, gating, rollback and
validation gaps. Separate hypotheses from demonstrated problems and
state whether you would keep the new paths opt-in. If no blocking
issues exist, say so and list the most important remaining device checks.
