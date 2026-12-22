診斷成立。兩條 Thor 客戶端都把 token 相等和驗證次數分開；相反的 per-prompt 差值不會被總和或中位數吞掉。沒有量到會算錯這項比對的錯誤。

`paired_verifications` 依 prompt index 逐列相減，次數不同就寫入 `verification_differences`。`compare_ids` 的 `identical` 與 `differences` 仍只看 output ID。`--require-exact` 只在有 token 差異時以 exit 1 結束。沒有 `tokens_per_verify`、列上也沒有 `spec_verify_ct` 的舊收據，以及 `autoregressive: true` 且次數為 0 或 null 的 target-only 收據，仍可做 ID 參考。殘缺或非正整數次數會被拒絕。

反向提交會在標 index 之前把整列翻回，再按 index 對齊。Tendem 的 warmup 每種 client 數只跑一次，固定 64 token，不計入次數；Qwen4 每輪先跑 prompt 0–7，`request_verifications` 只加 8–31。對消有測試鎖住：4-client 那輪 index 0 為 2→1、index 60 為 2→3，中位數是 0，清單仍有這兩筆，token 仍是 23/24。

可考慮的新防線，不是現有算式的錯誤：`bench_qwen4_dflash2.stream_request` 不讀 cache。Radix 命中可以改變 `spec_verify_ct` 和吞吐，而 token 仍全同。Tendem 的 `checked_row` 已要求 `cached_tokens` 為整數 0。若要補，只在 `--verify-counts` 時拒絕非零 cache，不要改 token 相等定義。
