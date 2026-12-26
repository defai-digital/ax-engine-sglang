PASS

兩個修正及其回歸測試皆已驗證正確，周邊邏輯亦未發現新的可觸發正確性錯誤。

### 1. `paired_speed.py` 工作負載覆蓋率驗證
- **實作檢查**（[paired_speed.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_speed.py#L57-L68)）：`selected(results)` 會套用 `--sets` 與 `--conc` 篩選條件；透過 `if not keys or keys != selected(b): raise SystemExit(...)` 同時拒絕空集合與兩側選中 `(prompt_set, concurrency)` 鍵不一致的情況，再對 `sorted(keys, key=lambda k: (k[0], k[1]))` 進行比較。
- **篩選情境檢查**：
  - **拒絕情境**：未帶篩選器時若兩側覆蓋的工作負載集合不同（例如左側含 `code`、`math` 而右側僅含 `code`），或 `--sets chat` 造成選中集合為空，皆會觸發 `SystemExit("runs have different prompt set and concurrency levels, or the selection is empty")`。
  - **接受情境**：帶入 `--sets code` 時，兩側選中集合皆為 `{("code", 1)}`（非空且相等），可正常輸出比較表。
- **回歸測試**：`BenchmarkToolTests::test_paired_speed_rejects_different_workload_coverage`（[test_benchmark_tools.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_benchmark_tools.py#L432-L450)）涵蓋上述三種情境。

### 2. `branch_pages` 短前綴無遮罩路徑修正
- **實作檢查**（[ax_verify_attention.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py#L20-L24)）：當 `mask is None` 時，先計算 `visible = torch.arange(size, device=pages.device)[None, :] < steps[:, None]`，再以 `steps = visible.sum(dim=1)` 取得實際可見長度，與 `mask is not None` 路徑一致，避免 `size < width` 時因 `steps` 含負值而產生遞減的 `indptr`。
- **前綴長度實測檢查**：
  - **短前綴（`size < width`）**：`size=1, width=8` 輸出 `indptr=[0, 0, 0, 0, 0, 0, 0, 0, 1]`、`pages_len=1`；`size=3, width=8` 輸出 `indptr=[0, 0, 0, 0, 0, 0, 1, 3, 6]`、`pages_len=6`。
  - **等寬前綴（`size == width`）**：`size=4, width=4` 輸出 `indptr=[0, 1, 3, 6, 10]`、`pages_len=10`。
  - **長前綴（`size > width`）**：`size=5, width=3` 輸出 `indptr=[0, 3, 7, 12]`、`pages_len=12`；`size=7, width=4` 輸出 `indptr=[0, 4, 9, 15, 22]`、`pages_len=22`；且 `VerifyPagesTests::test_two_chains_with_different_prefix_lengths`（`[0, 3, 7]`, `width=2`）保持原預期輸出。
- **回歸測試**：`VerifyPagesTests::test_short_prefix_with_dummy_causal_mask`（[test_verify_attention.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_verify_attention.py#L25-L29)）。

### 本次驗證執行結果
- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_verify_attention.py ax-engine-sglang/tests/test_benchmark_tools.py`：45 項測試全數通過（`OK`）。
- `.venv/bin/python benchmarks/sglang/test_paired_ci.py && git diff --check`：通過。
