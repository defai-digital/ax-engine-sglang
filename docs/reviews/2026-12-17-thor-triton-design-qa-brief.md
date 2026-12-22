# Review the Qwen4 draft attention design for Thor

Read the local working tree only. Do not edit, use external services,
run commands on other machines or launch tests. Background hardware
experiments continue. Ignore unrelated changes. Recommend a small
design before we decide whether to ship it.

## Reading order

1. The Qwen4 portion of `docs/decisions/2026-12-17-thor-nvfp4.md`.
2. `ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py`
   with emphasis on `_graph_hooks`, `build` and `forward`, then the
   corresponding tests in `ax-engine-sglang/tests/test_dflash_draft_vocab.py`.
3. The AX_DFLASH_DRAFT_VOCAB guards in `config.py` and `defaults.py`
   in that package. The launcher now accepts a draft attention override
   for the four-slot Thor tuning profile in
   `benchmarks/sglang/run_qwen4_5090.sh`.

## Question

Changing only draft attention from FlashInfer to Triton improved
end-to-end single-client throughput by about 7–8% in initial width-four
and width-eight tests on SM110. Some four-client outputs differed.
We intend to leave the default alone. The existing opt-in BF16
vocabulary subset needs two full CUDA graphs for a single size.
Its FlashInfer guard currently excludes Triton. Should we support
the combination if an isolated prototype passes projection, graph
switch, fallback and performance tests? Name any additional gates.

The installed SGLang 0.5.24.dev1+gcd1dc28 Triton backend creates
new ForwardMetadata for each target verify capture. The references
are slices of backend kv_indptr, qo_indptr and mask_indptr through
bs + 1, cuda_graph_kv_indices, an optional custom_mask backed by
_verify_mask.buffer and the per-window rails. max_extend_len holds
the verify width. Replay fills these buffers in place in
_update_target_verify_buffers. The tested drafter has no windows.
We propose checking for this exact backend class only on Qwen4,
skipping unfamiliar layouts before capture, checking tensor layouts,
addresses and width again after capturing the subset, and refusing
to serve if they changed. Avoid GPU synchronization and repeated
Python introspection in the decode loop. Keep FlashInfer wrapper
identity checks and the older GDN replay path unchanged.

## Answer format

Use at most 350 words. Give a go/no-go recommendation, minimal safe
implementation and tests. Separate evidence from hypotheses. Give a
specific trigger, impact and remedy for each risk. The external runtime
is not part of this checkout. Do not claim to have inspected it.
