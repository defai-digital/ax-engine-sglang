## Finding 1

**Severity: Medium — empty decode-graph list crashes capture with `ValueError` instead of a clear error or allowed eager fallback.**

**References:**
- [ax_chain.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_chain.py:412) and [ax_chain.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_chain.py:424) (main-only capture)
- [ax_chain.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_chain.py:514) and [ax_chain.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_chain.py:532) (per-width capture)
- [test_btree.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_btree.py:1325) explicitly allows `_MAIN_BS=1` with `capture_bs=[2,4]` (`_check_single_graph` does nothing).

**Input/state and behavior:**
- Launch a single-request tree server (`FC1_BRANCH_PILOT=1`, `AX_BTREE=0`, so `_MAIN_BS=1`) with SGLang `--cuda-graph-bs-decode 2 4` (no `1`). Or launch chain-only with private runners (`AX_TREE=0`, `AX_CHAIN_GRAPH_WIDTHS` set) and the same graph sizes (main runner is unused).
- During `init_cuda_graphs`, `capture` filters with `[b for b in self.capture_bs if b <= _MAIN_BS]`, leaving `[]`.
- `original_capture` runs with `[]`, then the `finally` block executes `self.max_bs = max(self.capture_bs)`, raising `ValueError: max() arg is an empty sequence`. Because it is in `finally`, it also masks any exception from `original_capture`.
- Required: for a needed tree graph, raise a clear `RuntimeError` naming the missing batch size (like `_check_single_graph` does for `AX_BTREE`); for the unused main graph when `AX_TREE=0`, allow the empty list and skip the `max` update so private chain runners can still serve.

**Smallest regression test (CPU, mocked runner):**
```python
def test_empty_main_graph_sizes_do_not_crash_with_value_error(self):
    chain = self.chain  # ax_chain with patched _CONFIG/_MAIN_BS/_TREE as in test_btree.py
    runner = SimpleNamespace(
        model_runner=SimpleNamespace(is_draft_worker=False),
        capture_bs=[2, 4], compile_bs=[2, 4], max_bs=4,
    )
    with patch.object(chain, "_MAIN_BS", 1), patch.object(chain, "_TREE", True):
        with self.assertRaisesRegex(RuntimeError, "batch size 1"):
            chain._install_main_only_capture(runner)  # or call patched R.capture
```
Current code raises `ValueError` from `max([])`, not `RuntimeError`. A second case with `_TREE=False` in the graphs path should not raise at all.

**Fix direction:**
- After filtering `capture_bs`/`compile_bs`, check `if not self.capture_bs`: raise `RuntimeError("ax-engine: ... needs batch size 1 among ...")` when the graph is required (`main and _TREE`), else return early or skip the `max` update.
- Guard both `max` writes with `if self.capture_bs` and move them out of `finally` (or compute before `try`), so they cannot mask `original_capture` failures.
