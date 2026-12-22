**建議**

將 wrapper 維持為外部診斷；原生 `--chunked-prefill-size 512 --prefill-max-requests 1` 已滿足目前的一致性與長提示效能目標，暫無充分理由承擔私有排程器 patch 的維護成本。只有在同機 HTTP A/B 證明 wrapper 能補回短請求約 10% 的 fixed-group 損失，同時維持長提示效能、全部 digest 與公平性，才考慮加入專用 deterministic launcher，且不擴及一般啟動。

**風險（依嚴重度）**

1. **私有 API 與啟用範圍。** `compat.py:46-76` 的 scope 只在啟動失敗時 rollback；成功後 patch 是整個 process 生效，並非 request-scoped。`compat.py:96-107` 也只檢查基礎版本，且允許略過未測版本。若產品化，必須在 scheduler process 取得 resolved args 後安裝一次、預設關閉，並嚴格限於 SGLang 1.0.0、單 SM110、TP/PP/DP1、指定 dense NVFP4＋Tendem tree、deterministic、Triton、固定 32 nodes、4/8 slots、context 4096、512 chunks、radix off、mixed-chunk off；另檢查方法簽名及 `OTHER` 語意，不符即拒絕啟動。

2. **正確性與殘留狀態仍屬假設。** 提早回傳既有 `OTHER` 很可能复用正常清理路徑，但目前證據不能證明所有排程、KV、recurrent/tree state 都會復原。具體檢查 `left == remaining` 可共用、`left == remaining + 1` 必等待，以及 511/512/513、跨請求尾端、連續拒绝、ignore-EOS/自然終止與取消；壓測後 running/queued request、KV 與 recurrent pool 必須回到基線，前後 C1 digest 相同。

3. **公平性與饑餓。** `OTHER` 會停止本輪後續 admission。等待新 chunk budget 的長請求可能造成 head-of-line blocking；持續短流量下的最壞等待尚未由吞吐量結果涵蓋。混合長短持續到達測試應記錄每請求 queue delay、TTFT p99/max、完成數及取消等待，而非只看 p95。

4. **效能證據範圍。** 已測資料顯示 `tcap1s` 長輸出 160/160、69.895 tok/s、p95 9.526 秒；`tcap4096g` 同為 160/160，但為 59.892 tok/s、14.523 秒（`tendem-long.json:484,646`）。短輸出比較亦全對，但原生序列化令 C8 fixed 約慢 10%（`repeatability.json:776`）。1024 chunks 僅 127/160，不能替代。上述是此工作負載的跨並發一致性，不是 AR parity 或一般品質證明。

额外 patch 的決定性比較應採同 wheel、冷啟動 ABBA、正反向 `/generate` fixed/stream：unchunked 4096 graphs、原生 512＋`prefill-max-requests 1`、wrapper 512 **且 unset 該 flag**。若保留 flag=1，原生檢查仍會拒絕第二個短 prefill，wrapper 的共享機制實際上無法生效。
