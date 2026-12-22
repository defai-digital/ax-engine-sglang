# Design check for Thor GDN tree verification

Read only the local repository. Do not edit files, use network services,
connect to devices or run experiments. Ignore unrelated working changes.
Hardware work continues separately. This is a design review.

## Reading order

1. `results/sglang_v1_tree_gpu_thor_2026-12-14/REPORT.md` on GDN
   verification and the failed alternatives, then the tree section in
   `results/thor_nvfp4_hotpath/REPORT.md`.
2. In `ax-engine-sglang/ax_engine_sglang/`, inspect
   `fc1_block_inverse.py`, both callers in `tree_kernels.py` and
   `ax_btree_kernels.py` and how `fc1_fused.py` calls
   `ax_gdn_verify_tiles.tree_finish_launch`.
3. `benchmarks/sglang/bench_tree_finish.py` and
   `ax-engine-sglang/tests/test_gdn_verify_tiles.py`.

## Evidence and design

On df-thor-02, 32-node C4 inverse steps sum to about 1.64 ms in
a 116 ms target verification cycle. The current diagonal recurrence
uses a masked reduction to extract one row from a 16×16 diagonal
block. An isolated prototype loads that row directly from the original
head matrix, with the same block index, row stride, width and subsequent
reduction. No other arithmetic is intended to change. Keep four warps,
unchanged final merge and one stage. In a synthetic CUDA graph screen
including an identical input copy, four-warp direct rows took 26.89 vs
37.57 microseconds at 4×48 heads for 32 nodes and 18.36 vs 31.24 at
8×48 heads for 16 nodes. All words matched across six shapes with 16
draws each. Changing warp count produced differences. This is not
yet a test of the full GDN pipeline, HTTP speed or intermediate state.

## Answer format

Use at most 350 words. Recommend a minimal design preserving all other
devices, 64-node behavior and the old reference path, or recommend
against further work. Address launch controls, in-place read/write
safety, signed zero and rounding, and the strongest useful device and
end-to-end release gates. Distinguish confirmed issues and hypotheses.
