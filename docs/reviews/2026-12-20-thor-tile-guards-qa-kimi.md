**結論：暫緩 opt-in 釋出。** 位元一致結果足以支持正式旗標驗證，但尚未構成 release 證據。

1. **已觀察：缺少正式路徑的輸出與效能驗證。** `ax-engine-sglang/tests/test_thor_bf16.py:29` 僅涵蓋離線規則與 rollback，未執行 `ax_thor_bf16.py:90` 的 worker wrapper。對每個 width 4/8、slots 4/8，以 `0/1/1/0` 順序冷啟動正式命令；比較 C1/C4/C8、normal-EOS 的完整 token IDs，並涵蓋 graph capture/replay 與 eager fallback。量測 TTFT、解碼延遲、吞吐量、capture 時間及記憶體；任何輸出差異或可重現退步即停止釋出。

2. **已觀察：prefill preflight 會漏掉未解析的 backend。** `defaults.py:185` 的 `_check_thor_prefill_alignment` 在僅指定 `--decode-attention-backend triton`、chunk 為 1024，而 global/prefill backend 未指定時得到 `None` 並跳過檢查。應在 attention resolution 後、載入權重前，以 resolved prefill backend 檢查；無法確定時對明確過小 chunk fail closed。增加此參數組合的單元測試，並以冷啟動確認 `doctor` 和 `serve` 都在載重前拒絕相同案例。

3. **假設：提前 import 可能鎖定錯誤的 GEMM 環境。** `ax_thor_bf16.py:95` 在安裝 wrapper 時先匯入 `ModelRunner`；若其傳遞匯入 `batch_invariant_ops`，可能早於 worker 取得 resolved DeepGEMM 設定。用正式 launcher 記錄首次模組匯入、有效旗標與 tile-selection log；若證實提前，須在該匯入前完成環境解析，保留 `_check_backend` 的 fail-closed 檢查。

**Tendem 1.0.0：** 可共用交易式安裝與私有 config 選擇機制，但應參數化 policy；使用獨立旗標、1.0.0 source hashes、Tendem shape table 與完整裝置驗證，不能直接重用 `qwen4_tiles` 或 day-0 version pin。

**殘餘不確定性：** 增加的 CTA 在真實並發 prefill/decode/verify graph replay 中是否受記憶體與快取競爭影響，仍需正式端到端量測判定。
