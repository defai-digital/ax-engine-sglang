**結論：有條件通過；未發現選擇器的阻斷性實作錯誤，但安裝版冷啟動 HTTP 驗收仍是放行缺口。** `ax_dflash_mixed.py:28-51` 只呼叫原始 selector 一次，homogeneous batch 直接返回；cutoff 原樣傳遞，混合批次才以 `torch.argmax` 重算 greedy 三項輸出。 sampled-row 決策沿用原結果，未見額外 RNG 或主機同步。38–332 µs 是 selector-only 成本，不能推論 HTTP 端對端回歸。

1. **高－驗收缺口，非已證實 bug**
   **位置：** `ax-engine-sglang/tests/gpu_dflash_mixed.py:1-5`、`benchmarks/sglang/check_qwen4_mixed.py:94-126`。
   **觸發：** 從安裝 wheel 冷啟動，plugin 載入順序、解析後設定及實際 HTTP batch 與 isolated fixture 不同。
   **後果：** 單元及裝置測試通過仍不能證明交付形态有效。
   **最小測試：** 對安裝版冷啟動執行 native 負對照與修正版，覆蓋五種 companions、雙列序、width 4/8、slots 4/8；要求修正版全過且 native 在真實 holdout 重現差異，並另測端對端延遲。

2. **中－HTTP 檢查的伺服器前置條件不足**
   **位置：** `benchmarks/sglang/check_qwen4_mixed.py:112-120`。
   **觸發：** 在 `speculative_use_block_verification=False`、非 width 4/8 或其他未限定 backend 的伺服器上執行。
   **後果：** 綠燈可能來自未走目標 selector 的設定，結果不能歸因於此修正。
   **最小修正／測試：** 審核前要求 block verification 為 true、寬度為 4/8，並驗證預期 target/draft backend；在 `test_qwen4_mixed.py` 加錯誤 `server_info` 的拒絕案例。

3. **中－連線測試未把資源回收納入通過條件**
   **位置：** `benchmarks/sglang/check_stream_reuse.py:133-137,177-184`。
   **觸發：** disconnect 後雖恢復 idle、輸出也一致，但 `num_used_tokens` 未回到初始值。
   **後果：** slot/KV 狀態洩漏仍可顯示 `passed=true`。
   **最小修正／測試：** 要求 final 與 initial 的 pool 使用量一致，並檢查 barrier snapshot 的預期 running 數；在 `test_stream_reuse.py` 加殘留使用量及錯誤 snapshot 案例。

4. **低－可選的 NaN 語義回歸測試缺失**
   **位置：** `ax-engine-sglang/tests/gpu_dflash_mixed.py:16-62`。
   **觸發：** 未來為效能改用 SGLang JIT argmax，或 processed logits 出現 NaN。
   **後果：** 可能偏離 homogeneous `torch.argmax` 語義而現有 fixture 無法察覺。
   **最小測試：** 加 NaN、全 `-inf` 與多個同分最大值列，直接對照 `torch.argmax` oracle。現行 `torch.argmax` 選擇本身正確，這不是實作缺陷。
