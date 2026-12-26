PASS

已檢視目前工作區 diff（[paired_speed.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_speed.py) 與 [test_benchmark_tools.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_benchmark_tools.py)），確認修復正確且未在鄰近邏輯引入新的可達正確性問題。

### 驗證重點

1. **過濾與覆蓋範圍檢查（[paired_speed.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_speed.py#L58-L67)）**
   - `selected(results)` 先依 `--sets` 與 `--conc` 篩選 `(prompt_set, concurrency)` 鍵集合，再檢查 `if not keys or keys != selected(b): raise SystemExit(...)`。
   - **拒絕情境**：
     - 未帶過濾參數時，若兩份結果的 `(prompt_set, concurrency)` 覆蓋不同（含完全不重疊、單側缺少部分組合或皆為空），皆會觸發 `SystemExit`。
     - 指定 `--sets` 或 `--conc` 後若篩選結果為空（例如 `--sets chat` 不存在於任一檔案），`not keys` 為真並觸發 `SystemExit`；若僅單側包含該過濾條件下的部分組合，`keys != selected(b)` 為真並觸發 `SystemExit`。
   - **接受情境**：
     - 指定 `--sets`／`--conc` 後，只要兩側在所選條件下的 `(prompt_set, concurrency)` 鍵集合完全一致且非空（即使未選取的項目不同，如測試中左側多出 `math`），即會正常執行並僅輸出所選項目；後續迴圈直接遍歷 `sorted(keys, key=lambda k: (k[0], k[1]))`，已移除原本多餘的過濾 `continue` 與 `set(a) & set(b)`。
   - 鄰近邏輯（`points()` 重複鍵與 `diagnostic` 檢查、`prompt_sha256` 一致性檢查、`requests`／`decode_seconds` 長度檢查、`group()` 統計）皆維持正常運作，無新增問題。

2. **回歸測試（[test_benchmark_tools.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_benchmark_tools.py#L432-L450)）**
   - `BenchmarkToolTests::test_paired_speed_rejects_different_workload_coverage` 已涵蓋無過濾參數拒絕、空選擇（`--sets chat`）拒絕，以及僅選取共同工作負載（`--sets code`）時通過的三種情況。

3. **實測執行結果**
   - `.venv/bin/python -m unittest ax-engine-sglang/tests/test_benchmark_tools.py`：41 tests, OK。
   - `.venv/bin/python benchmarks/sglang/test_paired_ci.py`：passed。
   - `git diff --check`：passed。
