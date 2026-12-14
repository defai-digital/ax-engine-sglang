### 合併前可達錯誤檢查
經逐行核對，**未發現阻礙合併的可達正確性或精度錯誤**：
1. **GDN 4-warp 條件、布局、圖捕捉與精度**：[ax_gdn_verify_tiles.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py#L37-L46) 的 `tree_finish_warps` 僅在 `AX_GDN_VERIFY_TILES=1`、SM `(11, 0)`、`nodes in (16, 32)`、`1 <= batch <= 8`、`q=(1,rows,16,128)`、`v=(1,rows,48,128)`、`bf16` 輸入與 `fp32` 狀態時回傳 `4`，由 [fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L158) 與 [fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L186) 傳入。`BV=64`、`BN`、`DK=128` 與 `tl.dot` 累加順序不變，僅將 CTA warps 由 8 改為 4，圖捕捉期固定為 constexpr，[gdn-tuning.json](../../docs/reports/data/2026-12-14-thor-tree-verify/gdn-tuning.json) 全 16 種形狀與 [gpu_btree_kernels.py](../../ax-engine-sglang/tests/gpu_btree_kernels.py#L83-L94) 皆驗證 `torch.equal` 位元一致（反之 `inverse warps=1` 全數失敗）。
2. **長度發布與草稿 KV 寫入順序**：[fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L87-L99) 與 [fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L149-L154) 依序執行 `run_eagle_verify` → `on_publish(new_seq_lens)`（於 `forward_stream` 記錄 `publish_ready`）→ `_append_draft_kv`，與上游 `dflash_worker_v2.py` 及 `overlap_utils.py` 一致。
3. **測試缺口**：[test_branch_state.py](../../ax-engine-sglang/tests/test_branch_state.py) 以 mock 取代 Triton 核心；[gpu_btree_kernels.py](../../ax-engine-sglang/tests/gpu_btree_kernels.py) 未納入 CPU 套件且未測 `nodes=32` 以外組合與端到端 `fc1_fused` 整合。

### 為何不建議另測 BV=128
依 [gdn-tuning.json](../../docs/reports/data/2026-12-14-thor-tree-verify/gdn-tuning.json)，`(128,8,4,4)` 在 `nodes=16`（batch 1–8）與 `nodes=32`（batch 1–3）全數慢於 `(64,8,4,4)`；僅 `nodes=32, batch=8` 快 ~25.3 µs/層（推算 48 層約 1.2 ms/輪），卻改變 `tl.dot` 分塊並增加暫存器壓力，性價比低。

### 兩個最有價值的後續加速實驗

#### 實驗一：端到端實測 `AX_GDN_VERIFY_TILES=1`（30 分鐘內可實證）
- **位置**：[ax_gdn_verify_tiles.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py#L37-L46)、[fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L158) 與 [fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L186)。
- **實作要點**：第一輪完整服務尚未啟用此旗標。直接以 `AX_GDN_VERIFY_TILES=1` 搭配 [bench_27b_nvfp4.py](../../benchmarks/sglang/bench_27b_nvfp4.py) 實測，並用 [axprof.py](../../benchmarks/sglang/axprof.py)（`AXPROF_SYNC=0`）分離各階段。
- **單一核心 vs 端到端**：單一核心在 `nodes=32` 降 16.6%–25.0%（batch 8 由 459.1→347.0 µs/層，推算 48 層省 **~5.38 ms/輪**，遠大於建樹省下的 0.45 ms）；**推測**端到端並行 2–8 吞吐可明顯高於目前的 2–3%。
- **對照測試與停止條件**：同負載對照 `AX_GDN_VERIFY_TILES=0` vs `1` 並比對 greedy `output_ids`；若並行 2–8 吞吐增幅 < 3% 或出現輸出分歧即停止。

#### 實驗二：融合 `_prepare` + `invert`（`N<=32`）並消除每層臨時張量配置
- **位置**：[ax_btree_kernels.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree_kernels.py#L56-L147)、[tree_kernels.py](../../ax-engine-sglang/ax_engine_sglang/tree_kernels.py#L136-L214)、[fc1_block_inverse.py](../../ax-engine-sglang/ax_engine_sglang/fc1_block_inverse.py#L10-L83) 與 [fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L25-L56)。
- **實作要點**：(1) 在 `Context` / `BatchedContext` 預先配置 `q, beta, X, o`，消除每輪 48 層×4 次 `torch.empty`；(2) 對 `N in (16, 32)` 將 `_prepare` 與 `invert16`/`invert32` 融合為單一 kernel，省去全域 `X` 讀寫與每輪 48 次啟動。另建議用 `AXPROF_NVTX=1` 排查 8 客戶端短請求首 token（370→395 ms、p95 1090 ms）是否源自 [ax_btree.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L245) 惰性 CUDA 圖捕捉同步。
- **單一核心 vs 端到端**：**推測**單一 GDN 路徑可再省 15–30 µs/層（48 層約 0.7–1.4 ms/輪）並降低 CPU 排程抖動；端到端可改善短請求 p95 延遲與高併發吞吐。
- **對照測試與停止條件**：以 [gpu_btree_kernels.py](../../ax-engine-sglang/tests/gpu_btree_kernels.py) 驗證融合版與原版位元一致（`torch.equal`）；若融合導致暫存器溢出（>255）或單層無加速即退回預配置緩衝區方案。
