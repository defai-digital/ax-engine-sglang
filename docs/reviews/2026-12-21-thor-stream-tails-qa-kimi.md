**決定：** 執行四次 fresh-server ABBA（off/on/on/off）複驗。目前吞吐增加 **2.83%**，但 pass-p95 中位數僅改善 **1.93 ms**，且兩個 488–489 ms 高點超過對照最大值；維持 flag 選用，暫不宣稱 TTFT 改善。

**最小設計修改：** 沿用現有 warmup、sentinel 與48 passes，保留所有離群值；額外保存每筆請求的 launch、arm、pass、prompt index、TTFT 與 wall time。`measure_ids` 的 `ThreadPoolExecutor.map` 已依輸入順序回傳；沿用其 `index` 對齊，只排序數值副本，勿按完成順序配對。將相鄰 off/on launches 按相同 pass、prompt 配對，兩對分別報告，降低時間與溫度漂移造成的假象。

**尾端摘要：** 每 launch 報告48個 pass-p95 的中位數、完整範圍、最大值及超過457.43 ms 的次數；另報告 per-request TTFT/wall 的 p50、p95、p99與配對差異。不要把「pass-p95 的中位數」當成整體 request-p95，這會掩蓋少數嚴重尾端事件。

**caution 條件：** 若高值僅集中於少數 passes，且兩對的 request-level 分位數與配對差異沒有普遍惡化，歸為局部尾端事件。若兩個 enabled launches 都重現 TTFT p95/p99或 wall-time 尾端惡化，並橫跨多個 passes/prompts，即使吞吐、輸出雜湊與 verification counts 全部通過，也應在 flag 上加註尾延遲 caution；HTTP 資料不用於推斷 kernel 原因。
