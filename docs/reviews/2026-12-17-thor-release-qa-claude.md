## 判定：有條件通過

在審查範圍內，我沒找到會推翻發布決定的程式碼缺陷。`AX_DFLASH_MIXED_GREEDY` 和草稿詞表都要明確開啟。新的自動預設只在單 GPU、SM110 和特定模型時生效。不合法的組合幾乎都會在載入權重前被 `config.validate`、`plan()` 或 `check_sglang` 擋下，失敗時也會整批回滾。發布的條件是最終 launcher 執行跑完，並且修正下面第 1 項。我沒有執行任何測試。

## 發現的問題

**1. 中：`thor-deterministic` 對繼承設定的隔離比 `thor-throughput` 弱**
- **位置：** `run_qwen4_5090.sh` 的 `thor-deterministic` 分支。
- **觸發條件：** 環境殘留 `AX_GDN_CHAIN_REPLAY=1`、`AX_NVFP4_VERIFY_PARITY=1` 或 `AX_QUALITY_PROFILE=verified`，且沒有開 mixed greedy。
- **後果：** `defaults.py` 的 `plan()` 在第 929 行會略過 `_plan_qwen4_thor`，所以 CUTLASS MoE、FlashInfer attention 和 Triton 不變矩陣乘法都不會套用。結果可能是暖機失敗，也可能是用另一條驗證路徑啟動，卻仍標成 deterministic。
- **修正：** 複製 `thor-throughput` 的拒絕條件。在 `test_qwen4_optuna.py` 加上這三個變數各自讓 `returncode == 2` 的測試。

**2. 中低：HTTP 檢查無法證明 selector 真的裝上了**
- **位置：** `check_qwen4_mixed.py` 的 `server_settings` 和 `check_stream_reuse.py`。兩者只記錄 `/server_info`，看不到外掛旗標。
- **影響：** 在固定的 holdout 上，原生路徑只有 26/48 相符，所以 `check_qwen4_mixed` 本身仍能分辨有沒有修正。但 `check_stream_reuse` 只用 8 個 prompt，原生路徑也可能通過，這個「通過」就無法證明修正有效。
- **修正：** 透過 internal state 公開旗標並寫進輸出 JSON，或要求同一批結果附上旗標關閉的負對照。

**3. 低：草稿詞表每輪都要重新掃描歷史（關係到效能，不影響正確性）**
- **位置：** `ax_dflash_draft_vocab.py` 的 `request_in_subset`。原本的 `History` 快取被移除了。
- **影響：** 每輪每個請求要用 Python 重掃最多 64 個 ID。`thor-throughput` 在 8 slots 時，每輪約 512 次 `in_subset` 呼叫。
- **待確認（屬於假設）：** 報告裡的吞吐量是不是用這個版本量的。
- **檢查方式：** 在最終執行中開 `AX_DFLASH_BENCH_GRAPH_TIMING=1`，看 `use_subset` 的 `host_us`。

**4. 低：持續測試與 turnover 測試的通過條件比較窄**
- `bench_thor_sustained.py` 的 `passed` 只檢查 12 個哨兵請求。吞吐量穩定只是描述性資料，不是關卡。
- `check_stream_reuse.py` 的 `idle()` 只比對 `num_used_tokens`，看不到 GDN／遞迴狀態槽。狀態槽洩漏只能等它造成准入失敗才間接發現。
- 報告裡的說法要限制在這些條件能支持的範圍內。

## 現有檢查可能漏掉的回歸

`ax_dflash_mixed.accept` 是在原始 selector 呼叫之後，對 `next_token_logits` 取 argmax 來重算 greedy。這只有在 grammar 詞表遮罩、penalty 和 logit_bias 在 selector 之前就已寫進這個張量時才正確，這點屬於對 runtime 的假設。目前的覆蓋都碰不到這種情況：
- GPU 測試用的是合成 logits。
- `check_qwen4_mixed` 只放純 greedy 列。

**建議加的檢查：** 加一輪測試，讓被量測的 greedy 列帶 `regex` 或 `frequency_penalty`，旁邊放一個取樣請求，再和它自己單獨跑（C1）的結果比對。

## 通用預設有沒有超出測試範圍

沒有超出。所有新的自動預設都限定在 `capability == (11, 0)` 加上單 GPU：
- **Qwen4 NVFP4 MoE + DFLASH：** 改用 CUTLASS MoE，非 deterministic 的啟動也一樣。deterministic 時再加上 FlashInfer attention 和 Triton 不變矩陣乘法。
- **27B（48/48）deterministic tree：** 改用 Triton 矩陣乘法，並略過依批次大小切換節點數的表。
- **deterministic tree 在 `graph_hook` 提早決定 attention：** 在非 SM110 上會回傳 None，沒有影響。

SM120 replay 路徑上的草稿詞表也有改動，包括 `use_subset` 收窄和 capture hook 改寫，但它仍然只在明確開啟時生效。
