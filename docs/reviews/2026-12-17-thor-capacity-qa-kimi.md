**建議：是。** unit-page 應配置 `(4096 + 64) × slots`：四槽 **16,640**、八槽 **33,280** KV tokens。依題述 SGLang 1.0.0 公式，保留量為 `2 × max(32, 15 × 2) = 64`；目前每槽 4,096 會被 4,032+64 完全占用，沒有 verification reserve。這是由配置公式導出的修正，尚非已重現的 unit-page 故障。

**已觀察**
- 啟動器目前確實只給 `4096 × slots`（`benchmarks/sglang/run_tendem_thor.sh:54`）；插件解析 top-k 2、32 nodes、15 steps（`plugin.py:38-40`）。
- 既有 16 次冷啟動各自接受過 4,032+64 探針，且有 8,192 次輸出比對一致（`REPORT.md:1718-1725`），但沒有滿槽同時執行此邊界。`bench_tendem.py:15-20` 最長只到 3,904。
- 你提供的 64/128/256-page retract 與 256-page 輸出變化，只證明大頁配置有問題，不能外推 unit page。

**假設**
實際解析為 `page_size=1`，`get_decode_reserve` 對每個 running request 收取這 64 tokens，且未在其他配置項中另計。

**怎麼判定**
- **反證需要：** 原配置在多次冷啟動、四槽及八槽滿槽同時 4,032+64 下，均無 retract、錯誤或異常排隊，短控制一致且 idle KV 完整恢復；更直接的是運行時證據顯示此路徑未收該 reserve。
- **支持需要：** 原配置重複出現 retract／容量性停滯，而 +64 在相同請求與 admission 下消除它，且無啟動 OOM、短流量回歸或 KV 洩漏。
- **最重要缺失對照：** 固定 admission、順序及 prefill policy 的 **+63 對 +64 tokens/slot** 邊界測試，並記錄 server-side retract 計數。這能區分精確 reserve 門檻與「多一點記憶體就較穩定」。

更多 KV 可能提前 admission、改變 batch 組成；八槽吞吐量模式還會在 B5 切到 16 nodes。因此吞吐、TTFT、greedy IDs 及 retract 次數都可能隨排程改變，不能直接視為容量修正的效果或輸出回歸。

**程式風險：** 實作時須同步修改舊池大小的精確斷言（`test_tendem.py:56`）。另外，`--max-prefill-tokens 1024` 不是硬性 allocation/context 上限（`REPORT.md:1659-1663`），不能拿它假設滿槽請求會分批進入。
