**建議（僅各別 profile）**

- **Throughput**：維持單位頁與 512-token chunks，將 KV pool 改為 **4,160 × slots**。這是最小、低成本的 occupancy 修正。
- **Deterministic**：推薦候選配置 **64-token pages、1,024-token chunks、16,384 prefill budget、4,608 × slots KV**。未完成驗收前保留 **單位頁、unchunked、4,160 × slots** 作為退回配置。

**證據**

- `kv-capacity.json`：原配置在 ignore-EOS 近滿載時只有 `slots-1`；+64 後兩個 profile、4/8 slots 都能同時滿載並回收 idle KV。+63 也能滿載，因此 64 是安全上界，非已證明的最小值。Throughput 的既有輸出差異仍在。
- `tendem-long.json`：`tpfPageSafeLow` 為 160/160；但 `tpfPageWideSplit1` 即使 pool 達 65,536，仍只有 128/160。`tpfPageSafe64` 以 36,864 positions 達 160/160、零 retract、near-full 8/8/8，長 C8 為 73.70 tok/s。
- Admission trace 顯示 64-token page 的切割皆對齊 64；單位頁則否。

**假說**

單純放大 chunk 或 pool 不足以保證 repeatability；**page/chunk 聯合對齊**可能才是機制。512-position reserve 是 page rounding 後的推測解碼保留量，可解決 admission，但不能單獨解釋數值一致性。

**風險（依序）**

1. **樣本不足**：64-page 僅一次 cold start，效能也只有 C8 結果。任何跨啟動 token 差異、retract、無法滿載、EOS/page-reuse 錯誤，都應退回 SafeLow。
2. **成本**：相較 SafeLow，八槽多 3,584 KV positions；graph 為 1.47 GiB、17.84 秒，對比 0.83 GiB、7.55 秒。現有 host-available 數字不能代表 CUDA peak。
3. **覆寫造成不一致**：目前 launcher 仍硬編碼 `4096 * slots`，且沒有對應 page 配置（`benchmarks/sglang/run_tendem_thor.sh:32-55`）。page、chunk、budget、pool 必須整組驗證並記錄；客製覆寫走 general launcher。Client 已保存相關 `server_info`（`benchmarks/sglang/bench_tendem.py:241-250`）。

**建議驗收測試**

4/8 slots 各做三次 cold starts，依 baseline→candidate→candidate→baseline 順序。核對啟動日誌與 `server_info`；正反向 fixed/stream 執行 4,032+64、3,968+128，要求滿 `slots` 且有 coincident full samples。加入普通 EOS、stop IDs、短 sentinel、page reuse，要求零錯誤/retract、idle KV 完全回收。Deterministic 所有 IDs 須對 C1 及跨啟動完全一致；八槽短 fixed/stream ≥221.39/237.31、長 C8 ≥73.43 tok/s，並記錄啟動時間與記憶體。
