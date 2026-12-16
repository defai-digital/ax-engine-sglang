**下一步最優先行動：**在 B200（SM100）上實測 `AX_GDN_PREFILL_GRAPH=1`（搭配真實 FlashInfer 核心）並同步在 GPU 上驗證今日兩個尚未上機的修正（`d5106f0` 深樹閉包與 `f736ac2` 草稿詞表雙圖池切換）。B200 是旗艦資料中心平台且 C8 已領先 +21%/+35%（`results/b200_sglang_v1_speed/REPORT.md#throughput-and-latency`），但現行 1.0.0 必須設 `AX_GDN_PREFILL_GRAPH=0` 才能啟動（`docs/performance.md:29-30`），而 `524e235` 移植的 1.0 狀態路由尚未在 SM100 量測（`docs/decisions/2026-12-13-native-performance.md:72-74`）。先補齊這組實測可解鎖 SM100 預設預填圖並消除 `HEAD` 最大的未驗證風險。

### Speed（依每週工程投入之端到端預期收益排序）

1. **SM100（B200）啟用並驗證 `AX_GDN_PREFILL_GRAPH=1`（`break` 模式）**
   - **目標**：B200 / SM100、Qwen3.8-27B NVFP4（`replay8` 與 `tree32`）、C4–C8 與 TTFT。
   - **機制**：將 SGLang 1.0.0 路由式 GDN extend 納入可中斷 prefill CUDA Graph，僅將 FlashInfer chunked prefill 留在分段間執行，避免空序列填充開銷（`ax_gdn_prefill_graph.py:15-23,151-223`；`defaults.py:757-778`）。0.5.23 上此法將主機 prefill 耗時由 23.2 降至 4.8 ms，C8 平均請求時間縮短 5.2–5.9%（`docs/decisions/2026-12-13-native-performance.md:28`）。`[evidence: 0.5.23 收益與 1.0.0 實作；hypothesis: 1.0.0 SM100 加速]`
   - **修改檔案**：`ax-engine-sglang/ax_engine_sglang/defaults.py`（`_plan_gdn_prefill_sm100`, L757–778）、`ax_gdn_prefill_graph.py`。
   - **驗收**：B200 控制組（`AX_GDN_PREFILL_GRAPH=0`）對照 `=1`，10 題凍結 prompt × 4 輪（C4/C8 各 80 請求，128 greedy tokens），C8 tok/s 與 TTFT 均優於控制組 >2% 且無啟動錯誤即採用。

2. **H200（SM90）啟用 `AX_NVFP4_HUMMING=1` 取代 Marlin FP4 GEMM 並評估 `AX_GDN_CHAIN_REPLAY=1`**
   - **目標**：H200 / SM90、Qwen3.8-27B NVFP4（`replay8` 與 `tree32`）、C1–C8。
   - **機制**：1.0.0 H200 使用 Marlin FP4 GEMM 導致 `replay8` 在 C1 落後 stock8 **−4.35%**（`results/h200_sglang_v1_speed/REPORT.md#configuration,#throughput`）。`defaults.py:357-390` 已支援於偵測到 `humming-kernels==0.1.20` 時自動啟用 Humming，0.5.23 曾將 H200 C8 對 vLLM 從 −2/−10/−14% 推升至 +6/+7/+1%（`defaults.py:361-364`）。`[evidence: 0.5.23 Humming 增益與 1.0.0 Marlin 退步；hypothesis: 1.0.0 Humming+Replay C4/C8 表現]`
   - **修改檔案**：`ax-engine-sglang/ax_engine_sglang/defaults.py`（`_plan_nvfp4_humming`, L357–403；`_plan_tree_replay`, L492–545）、pod 安裝腳本。
   - **驗收**：H200 上以 Marlin 為控制組，對照 `AX_NVFP4_HUMMING=1`（含 `AX_GDN_CHAIN_REPLAY=0/1`），C1/C2/C4/C8 各 10+ 題、128 greedy tokens；C1 翻正且 C8 領先 stock8 即採用。

3. **為符合條件的 SM100/SM120 DFlash2 預設開啟 `AX_DFLASH_DRAFT_VOCAB=1`**
   - **目標**：B200（SM100）與 RTX PRO 6000（SM120）、Qwen3.8-27B NVFP4（`replay8` / `DFLASH`）、C1–C8。
   - **機制**：將 DFlash2 `lm_head`（248,320 列）依 NVFP4 scale tile 壓縮為 `SUBSET_SIZE`（前 148,352 + 尾 384 列，`ax_dflash_draft_vocab.py:19-22,108-119`），於獨立 CUDA Graph pool 重播（`L212-222`），降低草稿 head GEMM 與 top-k 延遲。目前僅 opt-in（`config.py:67,216`），未接入 `defaults.py`。`[evidence: 壓縮詞表與雙圖池實作；hypothesis: 端到端 tok/s 淨收益]`
   - **修改檔案**：`ax-engine-sglang/ax_engine_sglang/defaults.py`、`ax_dflash_draft_vocab.py`。
   - **驗收**：B200/PRO 6000 控制組（`=0`）對照 `=1`，C1/C4/C8 涵蓋中英文/非子集 token 混合 prompt（≥24 題），量測端到端 tok/s 與回退正確性。

---

### Stability（生產環境風險與測試缺口）

1. **`ax_dflash_draft_vocab.py` 雙 CUDA Graph Pool 切換未上機驗證（崩潰/記憶體錯誤風險）** `[evidence]`
   - **位置與觸發**：`ax_dflash_draft_vocab.py:189-255`。同一請求若於近 64 token 出現子集外 token，會在原生與 `ax-dflash-draft-vocab` 兩個 `graph_pool_handle` 間動態切換並共用 `FlashInferAttnBackend` metadata buffers（`L190-195,212-222`）。此路徑從未在真實 GPU 伺服與圖重播中驗證（`docs/reviews/2026-12-16-dflash-vocab-history-qa-brief.md:23`），若 buffer refresh 或 `_replay_graph_key` 不一致將導致 CUDA illegal memory access 或錯誤注意力。

2. **`fc1_branch64.py` 深度超限截斷與 `ax_chain.py` 狀態未復原（靜默錯值/狀態污染風險）** `[evidence]`
   - **位置與觸發**：`fc1_branch64.py:166-176` 以 `width = min(n, w.block_size)` 切片 `hidden` 與 `positions.view(bs, w.block_size)[:, :width]`；當 `tree_nodes=32`（或 `64`）而 `block_size=16` 且單步接受長度 >16 時，超出 `width` 的位置缺乏對應 `positions` 與寫入空間，會截斷或錯位草稿 KV。此外，`ax_chain.py:305-323,849-852` 在每輪就地修改 `w.block_size`、`runner.captured_req_width` 與 `mr.attn_backend`，若驗證中途拋出例外而未經 `begin_round` 復原，後續輪次將沿用錯誤寬度或後端。

3. **無鏡像 Triton 路徑上界失效時靜默截斷遮罩（錯輸出風險）** `[evidence]`
   - **位置與觸發**：`fc1_branch64.py:13-42,67-75` 與 `ax_btree.py:165-182`。生產環境預設 `AX_CHECK=0`，`_tree_bound` 直接信任 `nxt_kv_lens_cpu` 作為 GPU `prefix` 上界；若搶佔、重排或 overlap 導致實際 `prefix > bound`，`ax_btree.py:171-181` 仍依裝置端 `prefix` 計算 `start`，並以 `mask=inb & (start + offs < Total)` 靜默丟棄越界寫入，造成注意力遮罩損毀而不報錯。

- **今日兩項 Bug 的測試缺口與補救**：
  - `d5106f0`（`tree_ops.py:89` 與 `ax_btree.py:115` 寫死 `range(4)` 導致深度 >31 遺失祖先閉包）漏測原因：現有 `test_btree.py` 僅測深度 ≤31，且兩處拓撲獨立實作。應建立掃描 `N ∈ {16, 32, 33, 64}` 的隨機有根樹屬性測試，比對暴力 parent-walk 參考實作。
  - `f736ac2`（`ax_dflash_draft_vocab.py` 舊 `RECHECK=8` 游標在大量截斷後重填時漏掃）漏測原因：單元測試僅測單筆 `append`/`pop`。應將 40,000 次隨機 `del`/切片覆寫/`extend` 狀態機 fuzz 測試（對照 `history_in_subset`）納入常規 CPU 測試集。

---

### Measurement gaps（阻塞決策的缺失數據，依優先順序）

1. **B200（SM100）`AX_GDN_PREFILL_GRAPH=1` 搭配 FlashInfer 實測**（`docs/decisions/2026-12-13-native-performance.md:72-74`）：最優先，直接決定 SM100 預設值。`[evidence]`
2. **今日兩項修正的 GPU 端到端冒煙測試**：`N=64` 深樹 CUDA Graph 重播（`d5106f0`）與 `AX_DFLASH_DRAFT_VOCAB=1` 動態子集/全詞表雙圖池切換（`f736ac2`）。`[evidence]`
3. **H200 與 RTX PRO 6000 在 SGLang 1.0.0 的 C4/C8 吞吐與延遲**：目前僅有 C1/C2（`docs/performance.md:54-98`），需連同 H200 `AX_NVFP4_HUMMING=1` 與 `AX_GDN_CHAIN_REPLAY=1` 補齊。`[evidence]`
4. **RTX 5090（32 GB）於 SGLang 1.0.0 下的 `replay8` 記憶體與吞吐**：Stock DFlash2 因 SSM snapshot OOM（`results/rtx_5090_sglang_v1_speed/REPORT.md#throughput`），需確認省去 10.1 GB snapshot 的 `replay8` 在 1.0.0 是否可穩定開服並取代無法跑的 stock 基線。`[hypothesis]`

---

### Stop（應停止投入的方向）

1. **停止將外掛主機邏輯或 GDN 核心重寫為 Rust、CPU 組合語言或手寫 GPU SASS**（`docs/decisions/2026-12-13-native-performance.md:5,11-15,50-63`；`docs/decisions/2026-12-14-tree-verification.md:85-95`）：Thor 實測 Rust Radix 索引於固定批次僅快 0.02%，28 種暫存器溢出/指令重排變體不是改變 BF16 輸出就是比現有 Triton 核心更慢，性價比極低。`[evidence]`
2. **停止調校 `AX_POLICY_MODE=adaptive` 與 `AX_BTREE_NODES_BY_BATCH=adaptive`**：前者與 SM100/110/120 預設的 GDN replay 不相容（`README.md:130`）；後者在 Thor C8 實測僅 +4.31%，明確落後靜態查表 `2:32,5:16` 的 +7.77%（`results/sglang_v1_tree_thor_2026-12-14/REPORT.md#repeated-server-launches,#letting-ax-select-the-attention-backend`）。`[evidence]`
