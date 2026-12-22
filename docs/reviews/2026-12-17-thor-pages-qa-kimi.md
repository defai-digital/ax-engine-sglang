### 1. 最安全的原生實驗

先只測 **`--page-size 64 --chunked-prefill-size 1024`**，維持固定 32 nodes、Triton、deterministic、八 slots，且不要設 `--prefill-max-requests 1`；64 對齊 GDN tile，尾頁浪費也最小。128/256 應視為後續實驗。舊版紀錄顯示 top-k>1 搭配 page>1 可能遭拒，因此先確認啟動與實際 resolved args；舊證據不能證明 1.0.0 可用（`docs/decisions/2026-11-16-dual-attention-backend.md:43-49`）。目前 receipt allowlist 也沒有記錄 page size（`benchmarks/sglang/bench_tendem.py:234-238`）。

**證據：** 單純加大 chunk 曾在長輸入只留下 127/160 相符；unchunked 與單請求 prefill 則是 160/160（`results/thor_nvfp4_hotpath/REPORT.md:1056-1124`）。
**推論：** page-rounded budget 可能自然阻止後續 prompt 跨越剩餘 chunk，但尚未證明等同診斷包裝器，也不保證 tile 對齊能維持輸出。

### 2. 最危險的靜默失敗與排除測試

最危險的是**仍回傳合法、固定長度的 token，但正常 EOS 路徑繼續跨界，或碎片化 tree KV page table/mask 讀錯位置**。現有 `/generate` 壓力路徑固定 `ignore_eos=True`（`benchmarks/sglang/bench_tree_core.py:84`），無法排除前者；tree mask/plan 位於 `fc1_branch64.py:128-149`，而 FlashInfer fast plan 在 page≠1 會回退原生（`fc1_plan.py:31-34`），Triton 非連續 KV 的正確性仍待驗證。

測試須涵蓋：

- 每個 page 的 `p−1/p/p+1`、1023/1024/1025、`left==remaining` 與 `remaining+1`，並記錄實際 prefill 成員及切點。
- 正常 EOS、提前停止、混合長短、反向到達與 staggered refill；完整 token IDs、finish reason、長度均對比 unchunked C1。
- 以 retire/abort/reuse 製造非連續 pages，再做 tree mask/KV oracle；八個近 4,096-context 請求不可意外 retract。
- 量測實際峰值 CUDA 記憶體與 pool 回收。若尾頁不可共享，八請求每 pool 最多浪費 **504/1,016/2,040 tokens**（64/128/256），而目前總池恰好是 `8×4096`（`run_tendem_thor.sh:49-52`）。

### 3. 量化採用門檻

每個設定至少 **3 次成對冷啟動、雙向順序**。所有 short/medium/long/staggered 與正常 EOS 輸出必須全數相符，無非預期 retract、錯誤或殘留 state；p95 TTFT 不得比診斷組差超過 5%。候選中位數至少達診斷組 99%：**fixed ≥221.39、stream ≥237.31、long ≥73.43 tok/s**。

若 page 組合無效、正常 EOS 不穩、記憶體/admission 退化或未達門檻，保留 unchunked。短串流為主時也應優先保留：其既有完整圖配置已達 239.71 stream、223.85 fixed，且長輸出 160/160 相符（`REPORT.md:1103-1124`）；只有需要改善長 prompt TTFT/吞吐量時，才值得承擔 page 實驗複雜度。
