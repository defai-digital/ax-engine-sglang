**結論：先不要開發、也不要出貨，要拿到量測數據再說。** 理由：輸出可以和分數無關，前提是兩件事都成立。第一，原生判定性 FlashInfer 0.7.4 的 `top_k_ragged_transform` 在有效長度 ≤ 512 時，要對任何分數都輸出遞增相對索引，含 `-inf`、`NaN`、並列分數和非零 row start。第二，被跳過的 forward 除了選索引之外沒有其他效果。這兩點目前都只是讀程式碼推出來的，沒有在 Thor 上驗證過。另外，非判定性的 short-context 在 Thor 吞吐量幾乎沒變（59.26→59.53 tok/s）。如果判定性模式下評分加 Top-K 不到每輪時間的 2%，這個功能就不值得做。以下任一結果可以推翻這個結論：判定性模式的 profile 顯示索引評分 ≥2%，而且矩陣 A 到 C 全部 bitwise 相等。

**發現（依嚴重度排序）**

1. **原生索引的輸出約定還沒證實。** `qsa_short_context.py:90` 的註解引用的是 `fast_topk.cuh`，不是判定性 FlashInfer。filtered kernel 可能把 `-inf` 或 `NaN` 分數的區塊排除，也可能依分數排序。
   - 觸發：有效範圍內出現遮罩分數、並列分數，或 row start 非零。
   - 測試 A：直接呼叫釘選參數的原生 kernel。長度 {0,1,4,5,511,512} 區塊 × 列數 {1,32,33,256,257} × 分數 {隨機、全等、遞減、`-inf`、`NaN`} × row start {無、非零}，eager 和 graph replay 都要跑。比對值、dtype 和 `-1` 填充是否 bitwise 相等。

2. **eligibility 每個 forward 重新判斷。** `qsa_short_context.py:29-35` 每個 forward 都重新評估 `is_batch_invariant_mode_enabled()` 和 `cp_global_rope_positions`，而捷徑不寫入 index key（見第 27 行註解）。新路徑一旦依賴判定性模式，只要執行中切換一次模式（例如 RL on-policy hook），原生路徑就會讀到殘缺的 key。
   - 測試 B：結果要在安裝時鎖定，不能每個 forward 重判。在 server 內對同一個 forward 雙跑原生和捷徑，涵蓋 packed prefill（>256 列）、width 4/8 驗證、decode、graph replay，以及長請求結束後重用 slot。

3. **收據分不出走了哪條路徑。**
   - `check_qwen4_mixed.py:94-107` 只記錄 `server_info`，不記錄 AX 環境變數。
   - `run_qwen4_5090.sh:36` 會強制設 `AX_QSA_SHORT_CONTEXT=0`，所以那兩次 `=1` 的啟動不是走這個 launcher。
   - 測試：收據必須包含 `short-context QSA active` 日誌行、`row_width`，以及 FlashInfer 和 SGLang 版本。

4. **範圍和旗標的互動。**
   - `config.py:257` 拒絕 mixed-greedy 和 short-context 同時開啟，這點應該保持。
   - 捷徑本身也接受 `(12,0)`，但 SM120 判定性模式預設會開 `AX_QSA_STABLE_TOPK=1`，而 `ax_qsa.py:274` 會因此跳過安裝。
   - 試點應只限 `(11,0)` 加上精確版本，另外排除 `--rl-on-policy-target`。

**部署決策**

- 預設維持原生 QSA。`AX_QSA_SHORT_CONTEXT=1` 遇到判定性模式時，維持現在「回退並記錄日誌」的語意。
- 改用獨立旗標，例如 `AX_QSA_SHORT_CONTEXT_DETERMINISTIC=1`。`thor-deterministic` 只接受命令列明確開啟，不繼承速度掃描留下的環境變數。
- `AX_QSA_STABLE_TOPK` 和 `AX_QSA_CHECK` 繼續停用捷徑。
- mixed-greedy 要等測試 C 在每種 companion、兩種順序都通過 48/48 之後，才對新旗標解禁。
- 測試 C（端到端）：288 個 holdout 加 480 個長度掃描，要和原生判定性參考 bitwise 相同。未修正的 mixed 結果計數（如 26/48）也必須和原生一致。需要重啟並重測。
- 出貨條件：A 到 C 全部通過，而且同主機、ABBA 順序、約 200 個 prompt 下，平均請求時間的增益要超過約 1% 的 server 間差異。

**明確拒絕條件**

- 任何一次索引或 token 不一致。
- 結果依賴非零 row start。
- 版本沒有釘選。
- 增益 ≤1%。

**以下證據不夠用**

- 那兩次回退日誌。
- 非判定性捷徑的收據（它用的是不同的 Top-K kernel）。
- 用 mock 的 CPU 單元測試。
- 只看 greedy token 相符。
- 2.31 µs 這類 AX 微基準：它量的是建構時間，不是原生判定性路徑的成本。
