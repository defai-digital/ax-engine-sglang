**結論：** 我沒有看到會阻擋出貨的實作錯誤。`ax_dflash_mixed.py` 只呼叫原 selector 一次，自己不產生亂數，把 cutoff 原樣交給 `AcceptGreedy`，在裝置上逐列選擇結果，也沒有 `.item()`。`torch.argmax` 在平手時取第一個索引，和同質 greedy 路徑一致。config、defaults、doctor、compat 四處的啟動檢查一致，而且 `AX_AUTO_DEFAULTS=0` 也擋得住。

以下問題多數是測試缺口或量測效度問題，沒有一項已證實是錯誤。上游 day-0 SGLang 原始碼在允許的目錄之外，我無法對照。

**發現（依嚴重度）**

1. **中：裝置測試沒有確認夾具真的會讓原生 selector 出錯。**
   - 位置：`tests/gpu_dflash_mixed.py:120-122, 133`
   - 觸發：`native_greedy_differences` 只寫進紀錄，沒有斷言。
   - 後果：報告承認第一版夾具在原生實作下也全部吻合。新增的高平手列如果仍無法讓原生 selector 出錯，測試照樣通過，而且無法證明修正有效。
   - 修正：要求 mixed k=20 各列的差異總數大於 0。另外加一組由已記錄的首差異 logit 位元組重建的列，直接用真實資料重放。

2. **中：同質 greedy 對照只比較原生和原生，也沒有測 cutoff。**
   - 位置：`gpu_dflash_mixed.py:117, 171-173`
   - 觸發：greedy 模式下 `target = ref`，greedy 對照又是 `cutoff=False`。
   - 後果：「混合批次的 greedy 列等於單獨 greedy」這個承諾，目前只由獨立 oracle 和 HTTP 測試支撐。正式的 all-greedy 路徑在 cutoff 下的長度、bonus、trim 是否等於 oracle，裝置測試沒有驗證。
   - 修正：新增 `("greedy", 2, False, True)`，並斷言正式 all-greedy 入口的輸出等於 oracle。

3. **低到中，未證實：快速路徑完全信任 batch 旗標。**
   - 位置：`ax_dflash_mixed.py:30`
   - 觸發：如果 day-0 的 `SamplingBatchInfo` 在 merge 或 filter 時沒有維護 `is_any_greedy`，可能出現 greedy 請求併入全 sampled 的執行中 batch、旗標卻仍是 False 的情況。
   - 後果：該 greedy 列會繞過修正，回到 radix top-k 的平手規則。
   - 測試：在 day-0 環境用真實 `SamplingBatchInfo` 做 merge 與 filter，斷言旗標等於 `resolve_greedy_mask` 的結果。
   - 順帶的免費強化：在呼叫 `original` 之前先算 argmax（第 43 行）。這樣就不必依賴原 selector 不會就地修改 `next_token_logits`；目前這一點只由夾具間接證明。

4. **低：連線控制沒有覆蓋混合路徑，量測紀錄也不完整。**
   - `check_stream_reuse.py:48` 的 peer 全部是 `temperature=0`，所以連線斷開的測試永遠不會進入混合 selector。sampled 請求斷線、greedy 請求留下的組合沒有測到。
   - 第 124 行記錄的 `snapshot` 沒有斷言 `num_running_reqs == slots`。
   - `check_qwen4_mixed.py:112-120` 沒有記錄 `AX_DFLASH_MIXED_GREEDY` 是否啟用，產出的 JSON 無法區分修正版和原生伺服器。
   - 修正：加入可選的 sampled peer 模式、斷言 snapshot，並由 launcher 或 doctor 的輸出寫入旗標狀態。

5. **低：38–332 µs 是 CUDA graph replay 的時間。**
   - 位置：`gpu_dflash_mixed.py:65-84`
   - 這個數字不含 wrapper 在 Python 端的檢查、`resolve_greedy_mask`，以及多出的三次以上 kernel 啟動。如果正式 selector 以 eager 模式執行，實際成本會更高。
   - 建議：補做 eager 計時，或在混合流量下比較開關旗標的 HTTP 吞吐量。報告目前只排除了 HTTP 計時，沒有任何端到端成本數字。

**其他確認**
- **亂數狀態：** 測試比對了 Philox 狀態、`get_seed_and_offset` 和之後的抽樣，做法正確。
- **緩衝區清理：** 有檢查 proposal buffer 是否殘留，這部分正確。
- **cutoff 長度：** oracle 的 `min(raw, lens-1)` 與 trim 的定義合理。
- **連線測試的有效性：** 在 drop 模式下，若伺服器沒有及時中止請求，`before_survivor_ended` 會判為失敗，所以不會產生假通過。
- **README：** 兩份 README 的指令與參數和程式碼一致，也就是 `--require-exact`、各模式四輪、每個 companion 搭三個 greedy。

**仍不確定的地方**
- 上游 `resolve_greedy_mask`、`AcceptGreedy` 和 `SelectMixedAccept` 是否會同步裝置，我無法確認；graph capture 能成功是間接證據。
- `validate()` 的錯誤訊息寫「standalone」，但 KV graph/direct、plan reuse、GDN tiles 等實驗沒有被拒絕。它們不碰 selector，不過也沒有在這個組合下量測過。

**阻擋與選做**
- 阻擋：無。
- 建議合併前補上：第 1、2 項。
- 選做：第 3 至 5 項。
