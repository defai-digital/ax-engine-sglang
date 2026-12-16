PASS

No actionable findings（無可採取行動的缺陷）。

### 審查重點確認

1. **滑動視窗邊界算術（Sliding-window boundary arithmetic）**
   - 在 [ax_dflash_draft_vocab.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py#L42-L68) 中，`History.__init__` 僅掃描 `prompt_ids[max(0, len(prompt_ids) - HISTORY) : len(prompt_ids)]`，並將最新的排除 token 索引存入 `self.prompt_excluded`（若無則為 `-HISTORY - 1`，即 `-65`）。
   - `History.eligible` 每次呼叫都會將 `self.last_excluded` 重設為 `self.prompt_excluded`，接著完整掃描目前輸出視窗 `range(max(count - HISTORY, 0), count)`，並以 `total > 0 and self.last_excluded < total - HISTORY` 判定資格。
   - 當 `total == 0` 時回傳 `False`；當最近 `HISTORY`（64）個 token 均在子集內時，`self.last_excluded` 必小於 `len(prompt_ids) + count - HISTORY`（包含無排除 token 時 `-65 < -64 <= total - HISTORY`）；當 `output_ids[-HISTORY:]` 含排除 token 時，`len(prompt_ids) + index >= total - HISTORY`，回傳 `False`。與 [history_in_subset](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py#L34-L39) 在所有邊界條件下完全等價。

2. **各種變更模式後的快取狀態一致性**
   - **Append / 同長度回填 / 淨增長回填 / Slice replacement**：因為每次都會將 `self.last_excluded` 重設為 `self.prompt_excluded` 並重掃目前 64-token 輸出視窗，不會殘留舊的輸出排除位置，也不會因舊 `RECHECK = 8` 游標而漏檢。
   - **Truncation（`count < self.scanned`）與 list rebinding（`prompt_ids is not self.prompt` 或 `output_ids is not self.outputs`）**：皆會重新執行 `self.__init__(prompt_ids, output_ids)` 並重掃輸出視窗。
   - （附註：`self.prompt` 假設為不可變的 `origin_input_ids`，與 SGLang 請求生命週期一致。）

3. **Prompt / Output 偏移量處理**
   - `self.prompt_excluded` 位於 `[0, len(prompt_ids) - 1]` 或 `-65`，而輸出端索引以 `len(prompt_ids) + index` 映射到全域序列座標，與 `total = len(prompt_ids) + count` 一致，不會發生跨界錯位。

4. **非預期行為變更**
   - 空歷史（`total == 0`）仍維持不合資格；`use_subset` 的 batch 與 greedy sampling 檢查條件完全未動。

5. **回歸測試有效性**
   - [test_large_truncation_refilled_between_checks_matches_full_rescan](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_dflash_draft_vocab.py#L51-L58) 先建立 64 個合資格輸出 token 通過檢查，接著刪除最後 20 個、補入 `LEADING_ROWS`（索引 44）與 19 個合資格 token（長度回到 64）。在修復前 `RECHECK = 8` 僅檢查索引 `56..63` 而誤判為 `True`；修復後正確回傳 `False` 並與 `history_in_subset` 一致，確實重現並驗證了原缺陷。

### Material Validation Gap

- 實際 GPU serving 與 draft CUDA-graph capture/replay 尚未執行，本次審查僅涵蓋純 CPU 資格判定邏輯與離線單元測試證據。
