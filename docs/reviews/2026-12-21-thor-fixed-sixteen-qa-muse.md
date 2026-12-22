Verdict: keep the deterministic `FC1_TREE_N=32` default; test fixed-16 only as a private-copy experiment.

The design already separates the issues: `run_tendem_thor.sh` pins deterministic to 32 nodes with `AX_BTREE_NODES_BY_BATCH=0`, while `defaults.py` documents the throughput switch `2:32,5:16` as faster at high occupancy but changing greedy replies from five requests. [REPORT.md](../../results/thor_nvfp4_hotpath/REPORT.md) shows the switch holding only 6/72 C8 replies against C1 versus 568/576 for fixed-32, and tree-vs-target agreement near 3/72. Earlier fixed-16 evidence used other chunk/page/prompt settings, so it does not transfer.

The proposed gate is necessary but insufficient: it gates on C8 streaming only and omits low-occupancy cost, fixed-group behavior, verify-count changes and AR separation.

1. Width mislabel: `defaults.py`/`ax_btree.py` — condition: `FC1_DRAFT_BLOCK=16` positions is not verification width. Test: log active nodes and report `tokens_per_verify` from `bench_tendem.py` paired verifications per setting.
2. Parity misclaim: `bench_tendem.py` `identical/total` — condition: within-config repeatability is not AR parity. Test: compare each config to its own C1/restart, then separately to `--autoregressive` target C1; never pool.
3. Occupancy blind spot: `bench_thor_answers.py` strict counts plus `check_thor_capacity.py` `passed` — condition: require C1/C4 stream and fixed, TTFT p95, strict/permissive scores and zero-retraction full bursts before any 2% C8 claim.
