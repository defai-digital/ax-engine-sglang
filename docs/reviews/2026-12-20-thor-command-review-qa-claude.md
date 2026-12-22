**建議：Qwen4 兩個命令與 Tendem `throughput` 可出貨；Tendem `deterministic`（17 圖）暫緩，待下列兩項完成。** 我只讀了程式碼與紀錄，沒有執行測試。

### 必要修正

1. **中：繼承的環境變數可改變「固定」的樹**
   - **位置：**`benchmarks/sglang/run_tendem_thor.sh:27-31,45`
   - **觸發：**殘留 `AX_TREE_SAMPLING=1` 或 `AX_CHAIN_ATTN`。
   - **後果：**`defaults.py:567,615` 不再啟用批次樹，多請求改走 chain，啟動器卻不拒絕。`AX_TREE_TAIL`、`AX_TREE_LMAX`、`AX_TREE_BRANCH_PENALTY`、`FC1_CHAIN_FIRST` 也會改變樹形（`ax_lattice.py:182,200`）。這是程式碼推論，並非實測。
   - **修正：**所有 profile 拒絕前兩項；deterministic 另固定後四項為預設值，並加入現有的衝突測試。

2. **中：17 圖證據不足**
   - **位置：**`results/thor_nvfp4_hotpath/REPORT.md:60,2600-2666`
   - **實測：**只有一次八槽啟動。24/24 片段命中且輸出相同，但片段測試都是單一請求。
   - **缺口：**72 題 holdout、滿載與斷線測試用的是 13 圖；四槽 17 圖沒有紀錄。
   - **修正：**完成四、八槽重啟及混合流量，要求輸出與 C1 相同且零撤回。否則退回 13 圖，或在表中標為暫定。

### 後續

3. **低：收據無法區分圖清單**
   - **位置：**`benchmarks/sglang/bench_thor_sustained.py:23`
   - **後果：**`server_settings` 未存 `cuda_graph_bs_prefill`，13 與 17 圖的收據看起來相同。HC、QSA 與詞彙子集也未記錄。
   - **修正：**加入圖清單，並附啟動日誌雜湊。

4. **低：寬度處理不一致**
   - **位置：**`benchmarks/sglang/run_qwen4_5090.sh:68`
   - **後果：**`thor-deterministic` 會沿用 `QWEN4_TUNE_WIDTH`。文件有說明，但殘留的 4 會使八槽 refill 由 45.16 秒變為 52.91 秒。
   - **修正：**在 stderr 印出實際寬度。

### 已核對，未見缺陷

- **選項優先順序：**`--width` 只覆寫寬度，省略時仍為 6／4；無效參數會被拒絕。
- **相等性：**Qwen4 的相等宣稱限於所測提示；Tendem 明確區分自身重複與 target-only。
- **2.06×：**算術正確，兩側八槽都用 `min_free_slots_delay=1`。target-only 來自較早的啟動，建議在首頁註明。
- **EOS 與計時：**暖機不計時，評分時間計入且已揭露。寬度 8 的每分鐘題數增加 23.2%，部分來自輸出少 5.1%；token 速率增加 16.9%。兩次啟動輸出相同，因此品質證據只有一組 88 題。
- **圖擷取成本：**17 圖為 9.08 秒，13 圖為 7.55–7.61 秒。
