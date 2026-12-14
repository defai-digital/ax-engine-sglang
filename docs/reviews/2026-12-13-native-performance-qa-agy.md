### 總結判斷

在 `194721900035` 基準下，**不建議投資 Rust 主機端擴充、CPU 組合語言與手寫 SASS；僅 GPU inline PTX 適合保留作為 Triton 無法表達特定指令時的局部工具**。現有瓶頸主要來自 CUDA graph break、host-device 同步與記憶體頻寬，而非主機端算力或指令排程。

---

### 逐項投資價值評估

1. **Rust 主機端擴充：不值得**
   - **依據**：`ax-engine-sglang/pyproject.toml`（L6-13）為純 Python/Triton 外掛；`docs/decisions/2026-11-17-maintenance-boundaries.md`（L5-8, L34-35）明確將 Rust/MLX 留在另一 repo 且互不匯入。
   - **實測 vs 假設**：主機熱路徑如 `ax_chain.py`（L217-220）在 Thor 上僅耗 ~0.4 ms（相對 115 ms/輪），真正的 3.6–4.2% 退化來自舊版每輪同步讀取 GPU 張量（`results/thor_batched_trees/REPORT.md`「Tree size from measurements」L496-498），改用非同步 pinned copy（`ax_chain.py` L249-255）與 GPU 端 mask kernel（`ax_fast.py` L45-60、`ax_btree.py` L148-160）即已消除。`ax_gdn_prefill_graph.py`（L72-98）的 `host_tables` 僅處理小規模整數陣列；B200 舊版（SGLang 0.5.23）22.1 ms 的 host 時間來自 64 次 eager graph break，而非純 CPU 計算（`results/b200_gdn_prefill_graph/REPORT.md`「Where the eight-client prefill step went」L22-29）。重寫 Rust **無法**消除 graph break 或同步點（推論）。

2. **CPU 組合語言：完全不值得**
   - 主機端無密集向量計算，batch 維度（通常 ≤ 8）遠小於 FFI 與 CUDA launch 邊界成本。

3. **GPU inline PTX：僅局部值得（已有先例，需嚴格控管）**
   - `ax_norm_fp4.py`（L31-49）以 `tl.inline_asm_elementwise` 呼叫 `rcp.approx.ftz.f32` 與 `cvt.rn.satfinite.e2m1x2.f32` 融合 RMSNorm 與 NVFP4 量化。然而實測顯示此近似指令會改變輸出（B200 24 題中改變 18 題，且 C8 code 請求時間由 0.264 升至 0.271 s，故維持 opt-in；`results/b200_gdn_prefill_break/REPORT.md`「Results」L112-117）。

4. **手寫 SASS：不值得**
   - 需同時支援 SM100（B200）、SM110（Thor）、SM120（RTX PRO 6000），SASS 缺乏跨代可移植性。核心 GEMM/GDN 皆由 FlashInfer/CUTLASS/Triton 執行；實測顯示 GDN fold（`results/rtx_pro_6000_plan_reuse/REPORT.md`「GDN fold tile sweep」L84-99）與 Thor NVFP4 MoE GEMM（估算 218–245 GB/s 對比 273 GB/s 峰值，`results/minimax_thor_speed/REPORT.md`「Where target verification spends its GPU time」L445-451）皆受限於記憶體頻寬，而非指令排程。

---

### 最有說服力的反例

- **GPU 利用率／加總時間陷阱**：Thor 上 FlashInfer 與 Triton attention 的 GPU 忙碌率為 93.7% vs 99.6%，但真正差異來自 host planning gap（`results/thor_batched_trees/REPORT.md`「One tree round at one client」L317-322）；B200 trace 受 PDL 影響，inclusive 與 exclusive 時間差異極大（43 vs 6.6 µs，`results/b200_gdn_prefill_break/REPORT.md` L18-21），皆不可直接視為可加速比例。
- **跨版本失效**：`ax_gdn_prefill_graph.py`（L142）在 SGLang 0.5.23 有效，但在 SGLang 1.0.0 因移除 `mamba2_layer_cache` 而啟動失敗，B200 實測被迫關閉（`results/b200_sglang_v1_speed/REPORT.md`「AX startup compatibility」L10-14）。
- **微調無效／負優化**：RTX PRO 6000 上的 `AX_DFLASH_PLAN_REUSE=1` 反而使 C8 吞吐下降 1.45%（`results/rtx_pro_6000_plan_reuse/REPORT.md`「SGLang plan reuse」L3-14）。

---

### 優先處理的具體位置

1. **`ax_gdn_prefill_graph.py`（L142 等處）**：對接 SGLang 1.0.0 的 mamba cache 介面，使 B200 無需關閉 `AX_GDN_PREFILL_GRAPH`。
2. **`ax_chain.py`／`defaults.py`（如 `AX_BTREE_NODES_BY_BATCH`、`AX_CHAIN_WIDTH`）**：在頻寬受限的硬體（如 Thor）優先優化驗證行數與樹節點策略，而非改寫底層語言。

---

### 可改變判斷的基準實驗與正確性檢查

- **基準實驗**：(1) 修復 `ax_gdn_prefill_graph.py` 後，在 **SGLang 1.0.0** 上以配對交替啟動比較 `=1` vs `=0` 的端到端 TTFT 與 tok/s（不可直接套用 0.5.23 數據）；(2) 用無同步 timeline 確認在無 graph break 下是否仍有 >5% 純 CPU dispatch 瓶頸（才重估 Rust），或存在非頻寬受限的純 ALU 熱點（才重估 PTX）。
- **正確性檢查**：對照 `ax_fast.py` `AX_CHECK=1`、`minimax_thor_speed/REPORT.md`（L123-127）的 eager/graph bitwise 比對，以及 greedy 輸出一致率檢查（如 `AX_NORM_FP4` 的輸出偏移檢查）。
