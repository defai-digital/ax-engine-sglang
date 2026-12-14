### 結論

1. **GDN 預填圖（SM100）**：現行 [ax_gdn_prefill_graph.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py) 仍呼叫 SGLang 0.5.x 的 `mamba2_layer_cache` 與 `req_to_token_pool.mamba_pool`，在 SGLang 1.0.0 會直接啟動失敗（已於 [b200_sglang_v1_speed/REPORT.md](../../results/b200_sglang_v1_speed/REPORT.md#L10-L14) 觀察到）。移植至 1.0.0 時，除了改用 `backend.state_pool`、`state_layer_cache(layer.layer_id)` 與上游 slot 轉換外，**必須改為委派式分層路由**，僅在「SM100 目標模型 + FlashInfer extend + 連續 fp32 池 + 無額外 checkpoint + 無 MIS」時走 AX，其餘情況完整保留 1.0.0 原生 Triton 預填圖的選路與 metadata 清除時序；同時須修正填充列 `clamp(-1 -> 0)` 寫入 slot 0 與輸出張量長度檢查。
2. **批次樹去同步（`AX_BTREE`）**：[ax_btree.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L168-L190) 的 `tree_mask` 已具備接受上界並以 GPU 偏移寫入的機制，但現行 [_verify_batched](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L12-L63) 仍在建樹後同步阻塞讀取 `prefix`。**Triton 路徑**可優先採用 `nxt_kv_lens_cpu` 安全上界 + GPU 實際偏移（零 D2H 同步），但須補上逐元素上界檢查與 `AX_CHECK=1` 驗證；**FlashInfer 路徑**若採草稿前非同步 D2H，必須使用**獨立 copy stream 搭配雙緩衝 pinned memory 與事件同步**，否則在同 stream 上仍無法與草稿計算重疊，且回退至 `chain` 時會產生緩衝區競爭。
3. **歷史數據限制**：[b200_sglang_v1_speed/REPORT.md](../../results/b200_sglang_v1_speed/REPORT.md)、[sglang_v1_stock_vs_ax_thor_2026-12-10/REPORT.md](../../results/sglang_v1_stock_vs_ax_thor_2026-12-10/REPORT.md) 與 [thor_batched_trees/REPORT.md](../../results/thor_batched_trees/REPORT.md) 的加速幅度皆屬舊版或特定關閉設定下的量測，**不得作為 SGLang 1.0.0 新版方案的預期加速幅度**，應先量測 host 同步氣泡、FlashInfer `plan` 與 1.0.0 原生 Triton 預填圖的實際差異。

---

### 依風險排序的發現（共四項）

#### 1. 【高風險】GDN 預填圖在 SGLang 1.0.0 的介面斷裂與無條件覆寫原生選路
- **程式位置**：
  - [ax_gdn_prefill_graph.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L109-L119)（`pool_state_dtype`、`supported`）
  - [ax_gdn_prefill_graph.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L142)（`extend_in_graph`）
  - [ax_gdn_prefill_graph.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L205-L264)（`install` 內的 `patch_attribute`）
  - 對照已移植 1.0.0 的 [ax_gdn_verify_views.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_views.py#L40-L47)
- **直接觀察**：
  - `b200_sglang_v1_speed/REPORT.md` 明確記錄 AX 預填圖因呼叫 `HybridReqToTokenPool.mamba2_layer_cache` 而在 1.0.0 失敗。
  - `ax_gdn_prefill_graph.py` 透過 `req_to_token_pool.mamba_pool.mamba_cache`、`mamba2_layer_cache(layer.layer_id)` 與 `_translate_mamba_indices(self.req_to_token_pool.get_mamba_indices(...))` 存取狀態與 slot；`supported()` 僅檢查 `temporal.dtype == fp32`，未檢查張量連續性（`is_contiguous()`）。
  - `install()` 直接以 `patch_attribute` 取代 `GDNAttnBackend` 的 `supports_prefill_graph_extend`、`prefill_graph_extend_active`、`init_prefill_graph_metadata`、`refresh_prefill_graph_metadata`、`init_forward_metadata`、`forward_extend`。
- **推測與風險**：
  - SGLang 1.0.0 原生已具 Triton 預填圖擷取與 metadata 生命週期。若 `install()` 不委派回原生方法，當執行 bf16 池、Triton 預填、非目標模型、啟用 extra buffer 或 MIS 時，將阻斷原生預填圖或導致 eager 清除時序錯亂；若 `temporal` 非連續，直接交給 FlashInfer 亦可能產生錯誤 stride 讀取或錯誤。
- **修正**：
  - 改用 `backend.state_pool`、`backend.state_pool.state_layer_cache(layer.layer_id)`（或 `backend.state_layer_cache` 依 1.0.0 實作）及上游 slot 轉換介面。
  - 在 `supported()` 補上「SM100 目標模型（非草稿/非其他模型）」與 `temporal.is_contiguous()` 檢查。
  - 保存原生 `GDNAttnBackend` 的六個方法引用；當 `self` 不滿足 AX 條件時，所有 hook 一律呼叫原生實作（`prefill_graph_extend_active` 亦須回傳 `self._ax_prefill_graph is not None or orig_active(self)`，且 `init_forward_metadata` 兩側皆清除）。
- **驗證方式**：
  - 在 SGLang 1.0.0（SM100）分別測試：FlashInfer + fp32 連續池（走 AX）、Triton 預填（走原生圖）、bf16 池 / MIS / extra buffer（回退原生），確認無 `AttributeError` 且各路徑預填圖皆可正常重播。

---

#### 2. 【高風險】GDN 預填圖的填充列 slot 0 寫入、截短輸出與 bucket 重播邊界
- **程式位置**：
  - [ax_gdn_prefill_graph.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L90-L107)（`GDNPrefillGraphMetadata.fill`）
  - [ax_gdn_prefill_graph.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L122-L169)（`launch_padded`、`launch_exact`、`extend_in_graph`）
  - [ax_gdn_prefill_graph.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L214-L242)（`cache_indices_for`、`init_prefill_graph_metadata`）
- **直接觀察**：
  - `cache_indices_for` 在 `real_bs < indices.shape[0]` 時將 `indices[real_bs:]` 設為 `-1`，但 `fill()` 以 `bs = len(extend_seq_lens)` 設定 `self.num_seqs = bs`，並執行 `torch.clamp(self.cache_indices, min=0, out=self.state_indices)`。
  - `extend_in_graph` 將 `conv` 輸出截短為 `[:mixed_qkv.shape[0]]`（`seq_len = qkv.shape[0]`），若傳入 `output` 則取 `out = output[0]`，最後以 `core.masked_fill_(meta.pad_mask[:seq_len].view(1, -1, 1, 1), 0)` 清零超過 `num_logical_tokens` 的輸出。
  - `init_prefill_graph_metadata` 以 `cap = max(max_seqs, len(forward_batch.extend_seq_lens_cpu))` 建表，而 `fill()` 在 `!self.can_fit(extend_seq_lens)` 時直接拋出 `RuntimeError`。
- **推測與風險**：
  - 若 `forward_batch` 含 `real_bs < bs` 的填充列且其 `extend_seq_lens` 非零，`launch_exact`（`break` 模式）仍會對 `state_indices[real_bs:bs]`（被 clamp 為 `0`）執行非零長度的 FlashInfer 寫入；`launch_padded`（`graph` 模式）更會在每個重播對所有 `bs..max_seqs-1` 空槽讀寫 slot 0。若 1.0.0 `state_pool` 將 slot 0 分配給真實請求，將發生靜默狀態毀損。
  - `causal_conv1d_fn` 若對無效/填充 token 產生非有限值，雖 `masked_fill_` 會清零 `core[:, total:seq_len]`，但須確保傳入的 `linear_attn_output`（`output[0]`）第一維度確實 `>= seq_len`，且 `pad_mask` 與 `launch_exact` 寫入範圍嚴格對齊；另若重播序列數超過該 bucket 的 `max_seqs`（例如合成擷取批次與實際 runner 篩選條件不一致），`can_fit` 會直接中斷推論。
- **修正**：
  - 確認 1.0.0 `state_pool` 的保留槽規則；若 slot 0 非永久保留，填充列不得 clamp 至 0，且在 `break` 模式下 `num_seqs` 應取有效序列數 `real_bs`（並將 `real_bs` 之後的填充 token 計入 `pad_mask` 清零）。
  - 在 `extend_in_graph` 確認 `output` 形狀與 `seq_len` 相容後再切片/寫入，避免長度不匹配時靜默截斷或越界。
- **驗證方式**：
  - 建構含 `real_bs < len(extend_seq_lens_cpu)`、`extend_prefix_lens > 0` 與多組 bucket 大小的重播測試（參考並擴充 [test_gdn_prefill_graph.py](../../ax-engine-sglang/tests/test_gdn_prefill_graph.py)），驗證 slot 0 內容不變、填充列輸出全為 0 且與 eager 數值一致。

---

#### 3. 【高風險】批次樹去同步方案的資料競爭、序列重排與逐元素上界風險
- **程式位置**：
  - [fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L41-L60)（`_verify_batched`）
  - [ax_btree.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L144-L190)（`_mask_kernel`、`tree_mask`）
  - [ax_fast.py](../../ax-engine-sglang/ax_engine_sglang/ax_fast.py#L46-L116)（單請求無讀取範本與 `AX_CHECK=1`）
  - [worker_gen.py](../../ax-engine-sglang/ax_engine_sglang/worker_gen.py#L40-L52)（草稿後進入 `verify_branch` 或回退 `narrow`）
- **直接觀察**：
  - `_verify_batched` 目前在建樹後以 `host = prefix.detach().to('cpu', torch.int64)` 同步讀取精確前綴，再送入 `runner_ids.plan` 與 `ax_btree.tree_mask`。
  - `ax_btree.tree_mask` 以 `bound_cpu.max()` 計算 grid 寬度 `longest = N * (int(bound_cpu.max()) + N)`、以 `bound_cpu.sum()` 計算 `total`，再由 GPU 計算每列實際偏移 `start = torch.cumsum(lengths, 0) - lengths`。
  - 單請求 `ax_fast.py` 在 `batch.seq_lens_cpu is None` 且 `nxt_kv_lens_cpu is not None` 時走 `'fast'`，並以 `AX_CHECK=1` 驗證 `bound >= plen` 與 mask 一致性。
- **推測與風險**：
  - **方案 A（草稿前非同步 D2H + 規劃前等待）**：
    1. *資料競爭與無重疊*：若將 `non_blocking=True` 複製排在預設 compute stream，依 CUDA stream FIFO 仍會排在後續草稿與前序 work 之間，無法隱藏延遲；必須在 compute stream 記錄 event 後，於**獨立 copy stream** 執行非同步 D2H，並在 target 規劃前等待 copy event。
    2. *回退未等待導致覆寫*：若該輪於草稿後在 `worker_gen.py` 回退至 `chain` 而未進入 `verify_branch`，該次複製的 event 未被等待；下一輪若覆寫同一 pinned buffer 會造成資料競爭。
    3. *序列重排/長度變動*：若草稿計算前後批次發生請求重排、移除或 `prefix` 更新，預先複製的 `host` 與 `prefix` 將不再對應，導致 FlashInfer mask 偏移錯位。
  - **方案 B（Triton 無讀取上界 + GPU 實際偏移）**：
    1. *逐元素上界不足的越界風險*：在 `ax_btree.tree_mask` 中，即使 `bound_cpu.sum() >= prefix.sum()`，只要**任一請求 `b`** 發生 `bound_cpu[b] < prefix[b]`，就可能導致 `N * (prefix[b] + N) > longest`（該請求後段 mask 漏寫）或 `start[B-1] + N * (prefix[B-1] + N) > total`（越界寫入）。
    2. *`EagleVerifyInput` 與回退*：若 `nxt_kv_lens_cpu` 缺失、長度不等於 `bs`、或 `batch.seq_lens_cpu is not None`（非 Triton 後端），須正確回退；同時須確認 Triton 注意力與 `run_eagle_verify` 不會因 `seq_lens_sum` 傳入上界和或 `None` 而發生偏移誤算。
- **修正**：
  - 方案 A：配置雙緩衝 pinned buffer 與專用 copy stream；進入 `begin_round` 或覆寫緩衝前確保前一未結 event 已完成；比對草稿前與 verify 時的 `req_pool_indices`（或確保不可變）才採用該 D2H 結果，否則回退同步讀取。
  - 方案 B：比照 `ax_fast.mode(batch)` 僅在 `batch.seq_lens_cpu is None` 且 `nxt_kv_lens_cpu` 可用時啟用；在 `AX_CHECK=1` 下於測試回讀 `prefix`，逐元素檢查 `(bound_cpu >= prefix_cpu).all()` 並以 [ax_btree.tree_mask_reference](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L135-L141) 驗證每個 slice。
- **驗證方式**：
  - 在含 `chain`/`btree` 切換、請求中止（abort）與混合長度批次的壓測下，分別以 `AX_CHECK=1` 驗證方案 A 與方案 B 零 mismatch、零越界。

---

#### 4. 【中風險】效能量測優先順序應對準 Host 氣泡與原生對照，而非樹內核微調
- **程式位置**：
  - [thor_batched_trees/REPORT.md](../../results/thor_batched_trees/REPORT.md#L306-L322)（單輪時間拆解）
  - [defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L548-L583)（`_plan_btree` 僅預設於 SM110/SM120）
- **直接觀察**：
  - Thor-01 的 torch-profiler 追蹤顯示，單輪樹驗證中 Target FP4/FP8 GEMMs 佔約 76 ms、Drafter BF16 GEMMs 約 15 ms，全部樹相關 kernel 與 state snapshot 合計僅約 6 ms；FlashInfer 注意力的 GPU 忙碌率為 93.7%（相對 Triton 為 99.6%），閒置落在 host 規劃（`init_forward_metadata_out_graph`、`flashinfer plan`）。
  - `b200_sglang_v1_speed/REPORT.md` 顯示 B200（SM100）在 C8 時 32-node 樹與 replay 8 吞吐接近（1,376.28 vs 1,367.87 tok/s），且 `defaults.py` 未在 SM100 預設啟用 `AX_BTREE`。
- **推測與風險**：
  - 在找到真正瓶頸前若優先微調樹內核或 snapshot kernel，對端到端吞吐影響有限；且舊版 SGLang 0.5.23 的加速比例不可直接套用到已改動預填圖與池結構的 1.0.0。
- **修正（優先量測順序）**：
  1. **最優先 — GDN 預填（SM100 / B200）**：在 SGLang 1.0.0 同機實測「原生 Triton 預填圖」vs「eager FlashInfer（`AX_GDN_PREFILL_GRAPH=0`）」vs「修復後的 AX FlashInfer 預填圖（`break` 與 `graph`）」，量測 host launch 時間、GPU 空泡與 C1–C8 吞吐/TTFT。
  2. **次優先 — 批次樹同步氣泡與 `flashinfer plan`**：以 profiler trace 與 `AX_FORCE_SYNC=1` 消融，量化 `_verify_batched` 中 `prefix.to('cpu')` 造成的 CPU-GPU 空泡，並確認在 FlashInfer 下去除 D2H 阻塞後是否仍受限於 `flashinfer plan` 本身的 host 時間。
  3. **第三 — 多請求放大的樹與 KV 寫入開銷**：僅在 `B=4..8` 且確認 host 氣泡已消除後，再量測 `TKB.tree_gdn`、`TKB.snapshots`、`fused_conv_window_scatter_with_mask` 與 `assign_extend_cache_locs_func` 隨 batch 放大的占比。
- **驗證方式**：
  - 以相同 prompt 與固定隨機種子收集 profiler trace（含 host/GPU 時間軸）與 `AX_FORCE_SYNC=1` 對照數據，明確區分 host 等待與 GPU 計算時間。

---

### 可推翻上述建議的測試（Falsification Tests）

1. **可推翻「移植 AX FlashInfer 預填圖」的測試**：在 SGLang 1.0.0 的 B200 上，若原生 Triton 預填圖於 C1–C8 混合與長預填壓測中，端到端吞吐與 TTFT 已等於或優於修復後的 AX FlashInfer 預填圖（`break` 與 `graph` 兩種模式），則應放棄維護 AX 預填圖補丁，直接採用原生路徑。
2. **可推翻「批次樹去同步為優先優化」的測試**：在 `AX_BTREE` 啟用時，於同版 1.0.0 比較去同步方案（A 或 B）與 `AX_FORCE_SYNC=1` 的對照組；若 `B=2..8` 的輪時間與平均請求時間差異落在伺服器重啟變異範圍（約 1–2%）內，代表同步 D2H 並非實際瓶頸，不應引入複雜度。
3. **可推翻「Triton 安全上界假設」的測試**：在 `AX_CHECK=1` 下執行高並發、含請求中止/搶佔/序列重排的壓測，只要出現任一筆 `nxt_kv_lens_cpu[b] < prefix[b]` 或樹 mask 不符，即推翻方案 B 的無讀取假設，須強制改採方案 A 或同步讀取。
4. **可推翻「slot 0 保留假設」的測試**：在 SGLang 1.0.0 追蹤 `state_pool` 槽位分配，或以 `AX_GDN_PREFILL_GRAPH_KERNEL=graph` 執行多並發一致性檢查；若 slot 0 會被分配給真實請求，或填充列導致請求 0 狀態/輸出改變，則 `clamp(min=0)` 設計無效，必須禁止在預填圖對填充槽做狀態寫入。
