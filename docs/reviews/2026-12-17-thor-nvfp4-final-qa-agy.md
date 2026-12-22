**總結：未發現阻斷發佈的缺陷（No blocker）。**

### 各路線發佈建議（Ship Recommendation）
1. **SM110 Qwen4 DFlash2（`AX_QWEN4_STABLE_HC=1` + 自動預設）**：**建議發佈（Ship）**。[`_plan_qwen4_thor`](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L163-L180) 僅針對單卡 SM110 NVFP4 MoE 預設 `flashinfer_cutlass`，不影響 SM120、明確後端覆寫或現有已驗證設定。
2. **Qwen4 選用 Draft Vocab（`AX_DFLASH_DRAFT_VOCAB=1`）**：**建議作為 opt-in 發佈（Ship opt-in）**。僅限無 `--enable-deterministic-inference` 的貪婪解碼 FlashInfer 圖。
3. **SM110 Tendem `FC1_DFLASH_TREE`（含即時緩衝區與選用 `AX_BTREE_FUSED_BUILD=1`）**：**建議發佈（Ship，維持 `AX_BTREE_FUSED_BUILD=0` 預設）**。穩態重播零 GPU 同步；Triton 樹搜尋未展現端到端加速，維持 opt-in 合理。
4. **SM110 QSA 短上下文（`AX_QSA_SHORT_CONTEXT=1`）**：**建議維持 opt-in（Ship opt-in）**。以實體 `row_width <= 2048` 防護，避免請求增長後遺漏索引鍵。

---

### 具體觀察與殘餘風險（依嚴重度排序，均非已確認缺陷）

1. **[假設 / 環境時序風險] 確定性推論環境變數生效時機**
   - **函式**：[`_plan_qwen4_thor`](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L173-L180) 與 [`defaults.install`](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L1369-L1395)
   - **觸發條件**：於 SM110 Qwen4 DFlash2 啟用 `--enable-deterministic-inference`，且呼叫端在 `handle_cuda_graph_config` 執行前已先匯入讀取 `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM` 的 SGLang 模組。
   - **後果**：`default_env(..., "0")` 若晚於模組匯入才寫入 `os.environ`，HC matmul 仍可能走進不支援 SM110 的 DeepGEMM。
   - **最小驗證／修正**：依現有 SM110 實機測試完成較長輸出與高並發驗證；若曾提前匯入，改於 `cli.py` 入口或 launcher 預先匯出該變數。

2. **[已確認行為差異 / 設計取捨] 1,024 列 BF16 尾端視圖僅供非確定性路徑**
   - **函式**：[`dense_views`](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py#L104-L108)、[`subset_topk`](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py#L68-L83) 與 [`_graph_hooks`](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py#L111-L169)
   - **觸發條件**：啟用 `AX_DFLASH_DRAFT_VOCAB=1` 且 `AX_QWEN4_STABLE_HC=1`，於最後 64 個可見 token 皆屬子集之全貪婪批次重播。
   - **後果**：1,024 列視圖並切片最後 384 欄已消除 384 列 GEMM 的 BF16 捨入差異，且以 `_layout` 檢查、獨立 `graph_pool_handle` 與 `state.projected` 確保圖鍵與生命週期安全；惟與全詞表混用或極端邊界仍可能改變提議分佈。
   - **最小驗證**：維持 [`plan`](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L813-L823) 禁止與 `--enable-deterministic-inference` 併用，並以 [`ab_dflash_draft_vocab.py`](../../benchmarks/sglang/ab_dflash_draft_vocab.py) 驗證混合採樣與歷史視窗切換。

3. **[已驗證防護 / 無穩態同步] 樹搜尋與即時 Lattice 緩衝區生命週期**
   - **函式**：[`LatticeBuffers.check`](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L287-L293)、[`warmup_search`](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L180-L194) 與 [`ax_btree_search._tree`](../../ax-engine-sglang/ax_engine_sglang/ax_btree_search.py#L29-L77)
   - **機制確認**：`LatticeBuffers` 僅在 CPU 比對擁有者與張量中繼資料，無穩態裝置同步；`_tree` 已改用 `tl.uint32` 位元位移並於擷取前透過 `warmup_search` 與 PyTorch 參考實作逐張量比對，異常即自動退回 PyTorch。

4. **[已驗證防護] QSA 短上下文壓縮計數路徑**
   - **函式**：[`qsa_short_context.install`](../../ax-engine-sglang/ax_engine_sglang/qsa_short_context.py#L24-L98) 與 [`paged_blocks`](../../ax-engine-sglang/ax_engine_sglang/qsa_prefill.py#L16-L25)
   - **機制確認**：以 `0 < row_width <= 2048` 鎖定實體請求表寬度，且於 `defer_block_expansion` 下直接使用包含 graph padding 的壓縮 `counts` 輸出 512 相對區塊索引，無越界或靜默錯算。
