### 合併建議
**有條件建議合併**（僅限已驗證範圍：SM110 批次樹與 GDN 圖控制流程、SGLang 1.0.0 CPU 單元測試）。單筆 `AX_FAST=1` 路徑與 GPU 測試腳本各有一處可重現缺陷需先修正；SM100（B200）FlashInfer GDN 預填圖與對照組 C8 偶發首 token 差異仍缺實測證據，暫不應據此宣稱 B200 一致性或加速比。

---

### 錯誤與風險（按嚴重程度）

#### 1. [高｜程式證實] 單筆路徑 `ax_fast.mode` 未檢查後端與遮罩容量即啟用 `fast`
- **檔案**：[ax_fast.py](../../ax-engine-sglang/ax_engine_sglang/ax_fast.py#L63-L68)、[fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L176-L200)
- **觸發條件**：`bs=1`、`AX_FAST=1`、`batch.seq_lens_cpu is None` 且 `batch.spec_info.nxt_kv_lens_cpu` 非 `None` 時（即使非 Triton 後端、`needs_cpu_seq_lens=True`、`verify_mask` 容量不足或 `bound < 0`）。
- **預期與實際**：預期應比照批次路徑 `_batched_bound`（[fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L13-L42)）驗證後端與上界，不符則退回 `'dedupe'`；實際上 `ax_fast.mode` 直接回傳 `'fast'`，使 `vi.seq_lens_cpu` 與 `host_kv_len` 皆為 `None`，且 `ax_fast.tree_mask`（[ax_fast.py](../../ax-engine-sglang/ax_engine_sglang/ax_fast.py#L85-L100)）未檢查容量或負長度，可能導致非 Triton 後端失敗或緩衝區大小錯誤。
- **最小修正**：讓 `verify_branch` 單筆快路徑先執行與 `_batched_bound` 同等的後端、遮罩與 `bound` 檢查，失敗時退回 `'dedupe'`。
- **對應測試**：於 [test_branch_state.py](../../ax-engine-sglang/tests/test_branch_state.py) 新增 `bs=1` 含 `nxt_kv_lens_cpu` 但後端不支援或容量不足的退回測試。

#### 2. [中｜程式證實] `gpu_gdn_prefill_graph.py` 測試的 `_state_ids` 索引越界
- **檔案**：[gpu_gdn_prefill_graph.py](../../ax-engine-sglang/tests/gpu_gdn_prefill_graph.py#L69-L70)、[gpu_gdn_prefill_graph.py](../../ax-engine-sglang/tests/gpu_gdn_prefill_graph.py#L93)、[gpu_gdn_prefill_graph.py](../../ax-engine-sglang/tests/gpu_gdn_prefill_graph.py#L122-L124)
- **觸發條件**：執行 `gpu_gdn_prefill_graph.py`（`slots=7`，測試請求含 `0`）。
- **預期與實際**：狀態池第 0 維為 `7`（索引 `0..6`），第 122 行預期 `slots - 1 - req_pool_indices`；但第 93 行 `_state_ids.ids` 為 `slots - ids`，使請求 `0` 得到 `7`（越界且與第 124 行斷言不符）。
- **最小修正**：將第 93 行改為 `slots - 1 - ids`。
- **對應測試**：執行 [gpu_gdn_prefill_graph.py](../../ax-engine-sglang/tests/gpu_gdn_prefill_graph.py)。

#### 3. [中｜證據缺口／假設] SM100 FlashInfer GDN 預填圖與 `nxt_kv_lens_cpu` 上界未在目標環境實測
- **檔案**：[ax_gdn_prefill_graph.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L234-L235)、[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L757-L778)
- **說明**：SM110 僅以 `check_slots` 驗證圖管線，且 `defaults.py#L761` 註記 SGLang 1.0.0 B200 曾需關閉 `AX_GDN_PREFILL_GRAPH=0`；另無 `AX_CHECK=1` 時不驗證 `nxt_kv_lens_cpu >= prefix`（[fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L78-L81)）。須另在 B200 以 SGLang 1.0.0 實測 `AX_GDN_PREFILL_GRAPH=1`（含 slot 0 保留假設）與一致性。

#### 4. [低｜方法限制／假設] 固定分組基準與對照組 C8 首 token 差異
- **檔案**：[bench_27b_nvfp4.py](../../benchmarks/sglang/bench_27b_nvfp4.py#L190-L203)、[bench_27b_nvfp4.py](../../benchmarks/sglang/bench_27b_nvfp4.py#L434-L453)
- **說明**：`run_fixed_pass` 逐批等待整組完成，無法反映連續補入的排程重疊，且預設 `lanes` 不比對輸出 token；對照組在 C8 重啟出現 1 筆首個 token 不同，需另行分離固定分組與連續補入測試以釐清原因。
