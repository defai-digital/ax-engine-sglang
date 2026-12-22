以下為基於 `ccc5db3` 工作複本的唯讀 QA 審查（未執行任何測試或修改）。

---

### 可執行發現（依嚴重度排序）

1. **[中] B1 `LatticeBuilder` 暖機未與線上取樣器緩衝區隔離，且 B1 建構器未依節點數快取**
   - **位置**：[ax_lattice.py](../../ax-engine-sglang/ax_engine_sglang/ax_lattice.py#L194-L216)、`LatticeBuilder.__init__`；[fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L183-L200)、`verify_branch`
   - **可達觸發**：與 [ax_btree.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L263-L278) 的 `BatchedLatticeBuilder`（先以臨時張量暖機再 `_bind()`）不同，B1 `LatticeBuilder.__init__` 直接對 `sampler.fc1_*[0]` 執行暖機與 `torch.compile`。若在首輪有效 draft 前建構，或未來 B1 的 `tree_nodes` 動態切換（目前 `w.fc1_builder` 為單一快取，不像 `fc1_btree_builders` 以 `(bs, n)` 為鍵），將觸發異常。
   - **預期失敗**：暖機讀到未初始化/非有限 `fc1_lat` 導致編譯或圖形異常，或 B1 切換節點數時沿用舊圖形的 `retrieve_index` / 輸出形狀。
   - **最小測試/緩解**：比照 `BatchedLatticeBuilder`，暖機改用臨時緩衝區後再綁定 `LatticeBuffers(sampler, 1)`；或將 `w.fc1_builder` 改為依 `n` 快取。

2. **[中] `bench_thor_v1_refresh.py` 同時混入政策覆寫與基準量測**
   - **位置**：[bench_thor_v1_refresh.py](../../benchmarks/sglang/bench_thor_v1_refresh.py#L96-L114)、`launch_config`
   - **可達觸發**：Tendem 通道硬編碼 `AX_BTREE_NODES_BY_BATCH="2:16"`（覆寫 SM110 預設 `FC1_TREE_N=32`），且 Qwen4 通道設為 `AX_QSA_SHORT_CONTEXT="0"`。
   - **預期失敗**：將 `bs >= 2` 的 16 節點政策差異歸因於 SGLang 1.0.0 或輸出保留改動；且該腳本未覆蓋短上下文 QSA 路徑。
   - **最小測試/緩解**：先以預設 32 節點跑輸出保留基準，再單獨對照 `AX_BTREE_NODES_BY_BATCH="2:16"`。

3. **[低] SM110 MoE 預設僅涵蓋 `DFLASH` + `dflash2`，未涵蓋 AR 或多卡**
   - **位置**：[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L867-L872)、`plan`；[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L182)、`_plan_qwen4_width`
   - **可達觸發**：在 SM110 以 AR 模式（無 `DFLASH`）啟動 Qwen4 NVFP4 且未傳 `--moe-runner-backend`，或未傳 `--cuda-graph-bs-prefill`（`_plan_qwen4_width` 僅限 `(12, 0)`）。
   - **預期失敗**：AR 啟動仍選到 TRT-LLM FP4 並於 warmup 因缺少 `g1_scale_c` 失敗；未指定 prefill buckets 時可能擷取過大圖形。
   - **最小測試/緩解**：於 `test_defaults.py` 補測 SM110 AR 與 DFlash2 行為，確認是否需為 SM110 單卡 Qwen4 NVFP4 AR 同設 `CUTLASS`。

4. **[低] 短上下文 QSA 在 `row_count > 256` 退回 PyTorch 路徑（無功能錯誤）**
   - **位置**：[qsa_short_context.py](../../ax-engine-sglang/ax_engine_sglang/qsa_short_context.py#L77-L97)、`forward_cuda`；[qsa_prefill.py](../../ax-engine-sglang/ax_engine_sglang/qsa_prefill.py#L16-L58)
   - **可達觸發**：非圖形 prefill 分塊大於 256 列或 paged 列數大於 32 時，退回 `torch.where` + `expand_qsa_block_indices`。
   - **預期失敗**：無正確性失敗，僅在超大 prefill chunk 失去 Triton 融合加速。

---

### 最高風險回退與吞吐量證偽

- **最高風險回退**：[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L867-L872) 若在非 `dflash2` 或 TRT-LLM 已修復的模型/環境觸發，或 `AX_AUTO_DEFAULTS=0` 關閉時回退至 SM110 `auto`（TRT-LLM FP4），將直接於 warmup 崩潰；其次是 [qsa_short_context.py](../../ax-engine-sglang/ax_engine_sglang/qsa_short_context.py#L41-L47) 若 `row_width` 屬性缺失或超過 2048 退回原生 QSA，會喪失短上下文加速但不影響正確性。
- **吞吐量證偽方法**：針對「C4 固定 32 節點 175.6 vs 強制 16 節點 154.6 tok/s，僅 1/24 序列一致」：
  - *假設*：兩者差異來自（a）16 vs 32 verify 批大小改變融合 GDN/FP4 歸約順序導致貪婪輸出分歧、進而改變接受長度；（b）串流排程下單輪延遲差異改變同批請求組合（`bs=1` vs `bs=2..4`），而非純粹每輪 kernel 速度差。
  - *證偽方式*：在同一台主機以 A/B/B/A 順序重複多輪（`--passes >= 2`），比對兩者 `[ax_chain]` 的 `accept_lens` 分佈與 `btree` / `chain` 比例；若固定接受長度（或強制相同批次分組）後兩者每輪延遲無顯著差距，或 154.6 僅因分歧後較短接受長度所致，即證偽「16 節點本身較慢」的宣稱。

---

### Ship / Hold 建議

| 變更項目 | 建議 | 理由 |
|---|---|---|
| **SM110 MoE 啟動預設**（`defaults.py`） | **Ship** | 僅針對 SM110 單卡 Qwen4 NVFP4 + DFlash2 且未顯式指定後端時設為 `flashinfer_cutlass`，避開已知 `g1_scale_c` 崩潰，風險低。 |
| **Bounded QSA 移植**（`ax_qsa.py`、`qsa_short_context.py`、`qsa_prefill.py`） | **Ship（待 GPU oracle 通過後啟用）** | `row_width <= 2048` 邊界與 `defer_block_expansion` / `row_count` 守衛完整，上線開啟前須完成計畫中的同前向 GPU index oracle 與近邊界測試。 |
| **DFlash2 樹狀圖緩衝區重用**（`ax_lattice.py`、`ax_btree.py`、`fc1_branch64.py`） | **Ship（建議隨附小修）** | `LatticeBuffers` 簽章檢查已涵蓋位址/形狀/stride 變更；建議將 B1 `LatticeBuilder` 暖機改用臨時緩衝區以對齊 `BatchedLatticeBuilder`，並將政策比較自 `bench_thor_v1_refresh.py` 預設基準分離。 |
