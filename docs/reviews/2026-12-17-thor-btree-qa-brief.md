# Thor batched tree search review

Read repository files and search locally only. Review the working tree including new
files. Leave files and Git state alone. Do not use the network, SSH, package tools,
servers or tests. Please respond in Traditional Chinese. GPU tests run separately.

## Ordered reading list

1. `ax-engine-sglang/ax_engine_sglang/ax_btree.py` for the reference beam,
   tree and convolution metadata, buffer ownership and fast-path gates.
2. `ax-engine-sglang/ax_engine_sglang/ax_btree_search.py` for the new Triton
   implementation. Check indexing, mask semantics, tie order, ancestor bits,
   ID types, sorted beam indices and rank output.
3. `ax-engine-sglang/ax_engine_sglang/{ax_lattice,fc1_branch64,config}.py`
   and `ax-engine-sglang/tests/test_btree.py` for caller contracts.
4. `benchmarks/sglang/{bench_btree_search,bench_tendem}.py`, then
   `results/sglang_v1_tree_gpu_thor_2026-12-14/REPORT.md` for timing scope.

The flag is currently off by default. On SM110, Torch 2.14.1 and Triton 3.8,
the 16- and 32-node graph replays matched PyTorch on the 786 captured lattice
rows and changed synthetic cases for batches two through eight. At B4, 32 nodes,
the median dropped from 666 to 373 microseconds. A separate live server with
device assertions compared batched token IDs and metadata after every replay,
checked that the draft buffer was refreshed and checked retrieve_index after
verify. The full target graph span is about 96 milliseconds. A paired four-launch
server comparison is planned with 72 fresh prompts per pass, fixed and streamed.

## Answer format

Give up to three actionable issues in priority order, file and function,
concrete reproducer or falsification test, and the smallest safe fix. Separate
bugs from optional ideas. Give one high-value follow-up for speed or stability
and say whether this gate is safe to enable automatically on the measured pair.
Stay within 450 words. No GPU claims of your own.
