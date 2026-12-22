# Audit Triton draft attention and the optional Qwen4 vocabulary subset

Read-only local review against `ccc5db3`. Do not edit files, run tests,
call network services, access device files or connect to either host.
Limit the review to the items below. Device trials continue in parallel.

## Reading order

1. The hardware validation review in
   `docs/decisions/2026-12-17-thor-nvfp4.md` and the draft attention screen
   in `results/thor_nvfp4_hotpath/REPORT.md`. The earlier design brief
   assumed no window buffers. Hardware disproved that assumption.
2. In `ax-engine-sglang/ax_engine_sglang/`, read `_triton_buffers`,
   `_graph_hooks`, `install` in `ax_dflash_draft_vocab.py` and the
   Qwen4 opt-in checks in `defaults.py`, `config.py` and `plugin.py`.
   See also `ax-engine-sglang/tests/test_dflash_draft_vocab.py`.
3. In `benchmarks/sglang/`, read the Thor branches of
   `run_qwen4_5090.sh` and `ab_dflash_draft_vocab.py` and corresponding
   tests `test_qwen4_optuna.py` and `test_bench_27b_nvfp4.py` under
   `ax-engine-sglang/tests/`.

## Installed runtime evidence

On the Qwen4 SGLang 0.5.24.dev1+gcd1dc28 build, each Triton target-verify
capture creates a new ForwardMetadata, while replay fills the same
backend buffers. `triton_backend.py` allocates per-window buffers in
init_cuda_graph_state, constructs views in _graph_window_rails and
_build_cuda_graph_forward_metadata, and refreshes via
_update_target_verify_buffers, _window_rails and
_fill_cuda_graph_window_out_cache_locs. The draft worker has no
_verify_mask. All five draft layers are sliding attention. At width
four, both captures at all four sizes reported exactly one window,
`{"full": 2047}`, no window write pool, no aligned arrays and no custom
mask. The kv, qo, mask and window indptrs cover bs + 1 elements. The
main and window index arrays have 29,808 and 32,752 elements,
respectively. The window offsets buffer has four elements. This is a
diagnostic capture, not a complete test of the final guard or a claim
of parity. The external runtime is not in this checkout.

## Answer format

Give a concise verdict on the narrow guard, an unchanged FlashInfer and
legacy replay route, and the launcher controls. List up to three
actionable bugs with trigger, consequence, file and test. Distinguish
a demonstrated bug from an open hardware condition. Include a release
gate for speed and output differences if needed. Use at most 350 words.
