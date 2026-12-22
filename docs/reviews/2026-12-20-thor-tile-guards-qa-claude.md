**判定：** 暫不建議作為 opt-in 釋出。防護都會在出錯時直接拒絕啟動，包括版本與原始碼雜湊鎖定、SM110／20 SM 檢查、deterministic 檢查和 rollback，結構本身可以接受。但裝置端證據不在 repo 裡，也無法重現。目前的 prototype 不能用來推論端到端加速。

**發現（依嚴重度）**

1. **確認的問題：bit 等價證據沒有進 repo。** `ax_thor_bf16.py:qwen4_tiles` 的 7 組設定只有 CPU 測試（`test_thor_bf16.py`）。640 個 row count 的掃描和 106,158 次呼叫的檢查，在 repo 裡都找不到腳本或紀錄，決策文件也沒有提到這個 flag。
   **假設：** (16|32, *, 2 warps) 這幾組可能被編譯成 `mma.sync`，預設的 128×128／8 warps 則可能是 `tcgen05`。兩者在 K 方向的累加順序可能不同；只用模型輸入取樣，無法排除少數 bit 不一致。
   **修正：** 新增 `tests/gpu_thor_bf16.py`。範圍是每組 (N,K)、M=1..65，加上 offset 和 stride 變化，以及隨機與對抗性輸入（大幅抵消、寬指數範圍）。在 eager 和 graph 兩種模式下逐字與未修改的 configs 比對，並記錄每組設定 `asm['ptx']` 裡的 MMA 指令。**停止條件：** 任何一個 word 不一致，就移除那一組設定。

2. **假設：冷啟動與編譯時機。** `_choose_config` 每次呼叫都根據 `data_ptr()%16` 和 stride 選 tile，新設定會在第一次遇到時才由 Triton 編譯。如果 eager prefill 遇到 warmup 沒涵蓋的特化，請求進行中可能出現編譯延遲。
   **實驗：** 用全新的 `TRITON_CACHE_DIR` 冷啟動 ≥3 次，記錄 ready 之後的編譯事件，並與 flag 關閉時比較前 20 個請求的 TTFT。

3. **確認的問題：組合矩陣沒有界定。** `config.validate` 和 `run_qwen4_5090.sh` 都允許 `AX_THOR_BF16_TILES=1` 搭配 `AX_DFLASH_MIXED_GREEDY=1`，但沒有證據顯示 parity 檢查涵蓋這個組合。
   **修正：** 二選一：先拒絕這個組合；或者補上整段答案的 parity 檢查（width 4／8、C1–C8，flag 開與關逐字相同），再量 latency 和 throughput。

**Tendem 1.0.0：** 可以共用機制，也就是 `_ax_thor_configs` hook、原始碼雜湊、fail-closed 檢查。不應共用 tile 表、flag 或 `_ax_thor_tiles_installed` 標記。現在的 `install()` 寫死了 torch、Triton 和 day-0 SGLang 版本，而且只有一個安裝標記，兩套策略在同一個 process 會互相蓋掉。若要共用，應把 `(版本, 雜湊, tiles)` 參數化，禁止兩個 flag 同時開啟，並為 27B 的 shape 另外取得 parity 證據。

**剩餘不確定性：** `_check_thor_prefill_alignment` 在 `chunk is None`（正是 `thor-deterministic` 的路徑）和 split ≤0（例如 `"0"`）時會略過檢查。SGLang 之後會自動決定 chunk 大小；如果決定的值低於 split，worker 要等載入完才會失敗。這點我沒有在裝置上驗證，只看過四次啟動成功。要釐清，可以在不加 `--chunked-prefill-size` 以及 split=0 的條件下各冷啟動一次，記下最後採用的 chunk 值。
